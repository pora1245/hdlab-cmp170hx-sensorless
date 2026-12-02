#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fit initial per-card profiles (card_profiles.json) for the v3 sensorless governor from historical
multi-card telemetry (pure stdlib). The estimator itself is imported from cmp_sensorless_governor.py so the
fitted numbers are evaluated with exactly the code that runs in production.

Use it while ALL cards still have working sensors (or with recordings in which some cards were bypassed --
bypassed readings < 5 W are automatically excluded as both ground truth and leader). Every file in
--data-dir is one dataset (used for leave-one-dataset-out cross-validation), so record several different
workloads (idle, serving, burn-in, different power limits) into separate files.

Accepted input files (auto-detected):
  *.csv   a) headerless nvidia-smi CSV, e.g. recorded with
             nvidia-smi --query-gpu=timestamp,index,pci.bus_id,memory.total,memory.used,power.limit,power.draw,\\
               pcie.link.gen.current,pcie.link.width.current,temperature.gpu,clocks.sm,utilization.gpu \\
               --format=csv,noheader,nounits -lms 1000 > burn.csv
             (timestamp may be epoch seconds or nvidia-smi's "YYYY/MM/DD HH:MM:SS.mmm")
          b) CSV with a header containing time|timestamp, pci.bus_id|bus|index, power.draw|power_w,
             temperature.gpu|temperature_c, clocks.sm|clock_mhz, utilization.gpu|util_pct (index needs --index-map)
  *.jsonl a) calibrate_card_profiles.py traces: {"t": epoch, "cards": {"0000:81:00.0": {"P","f","T","u"}, ...}}
          b) {"t": epoch, "smi": {"<any>": {"pci.bus_id", "power.draw[.instant]", "temperature.gpu",
              "clocks.sm", "utilization.gpu", "enforced.power.limit"}, ...}}

Steps
  1. static   : P = p8_idle_w + leak_w_per_c*T + p0_idle_delta_w*[f>420]   trimmed LS on all-idle samples
  2. pairwise : peer_scale[s][b] = LS-through-origin of (P_s - Pstatic_s) on dyn_b*(f_s/f_b)^gamma ; bounded
  3. gamma    : per card, grid 1.70..2.00 by MAE (lower gamma is the safer side when clocks are nearly equal)
  4. weights  : peer_weight[s][b] ~ 1/MSE_b (normalised; renormalised at runtime over live leaders)
  5. solo     : solo_dyn_w_at_ref = max dense-load dyn power normalised to 1095 MHz (f^2) * 1.02
                (from --solo-sets, ideally a full-power burn-in; default: all datasets)
  6. thermal  : slot-relative baselines/warn thresholds vs each peer and vs the average of each peer subset
  7. target   : recommended_target_w = clamp(300 - max(15, |min(0, p1_err_ema_loaded)|), 265, 285)
  8. report   : leave-one-dataset-out MAE / bias / p1 / p99 for every card x dataset x leader subset

Usage:
  python3 fit_historical_profiles.py --data-dir ./telemetry --card-meta cards.json \\
      --out card_profiles.json --report fit_report.json
  cards.json (optional): {"0000:81:00.0": {"name": "81", "slot": 3, "sm_count": 128}, ...}
"""
import argparse, collections, csv, datetime, glob, itertools, json, math, os, statistics, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cmp_sensorless_governor as gov                              # noqa: E402  (estimator = production code)

GAMMAS = [1.70, 1.75, 1.80, 1.85, 1.90, 1.95, 2.00]
SCALE_BOUNDS = (0.85, 1.20)
EMA_S = gov.EMA_S
BYPASS_W = 5.0
CARDS = ()                     # BDFs, set in main()
BDF = {}                       # identity map kept for readability of the fitting code
META = {}
CAP_W = {}


# ------------------------------------------------------------------ loaders
def _ts(x):
    x = x.strip()
    try:
        return float(x)
    except ValueError:
        pass
    for fmt in ("%Y/%m/%d %H:%M:%S.%f", "%Y/%m/%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.datetime.strptime(x, fmt).timestamp()
        except ValueError:
            pass
    return datetime.datetime.fromisoformat(x).timestamp()


def _num(x):
    return float(str(x).strip().split()[0])


def _csv(path, index_map):
    g = collections.defaultdict(dict)
    with open(path) as fh:
        first = fh.readline(); fh.seek(0)
        header = any(c.isalpha() for c in first.split(",")[0]) and not first[:4].isdigit()
        if not header:
            # headerless nvidia-smi: ts, idx, bus, mem.total, mem.used, power.limit, power.draw, gen, width, temp, sm, util
            for r in csv.reader(fh):
                if len(r) < 12: continue
                try:
                    g[round(_ts(r[0]), 3)][gov.norm_bdf(r[2])] = dict(P=_num(r[6]), lim=_num(r[5]), T=_num(r[9]), f=_num(r[10]), u=_num(r[11]))
                except ValueError: pass
        else:
            rd = csv.DictReader(fh)
            key = lambda row, *names: next((row[n] for n in names if n in row and row[n] not in (None, "")), None)
            for row in rd:
                row = {k.strip(): v for k, v in row.items() if k}
                try:
                    bus = key(row, "pci.bus_id", "bus")
                    bdf = gov.norm_bdf(bus) if bus else index_map.get(str(key(row, "index")).strip())
                    if not bdf: continue
                    lim = key(row, "enforced.power.limit", "power.limit", "limit_w")
                    g[round(_ts(key(row, "timestamp", "time")), 3)][bdf] = dict(
                        P=_num(key(row, "power.draw.instant", "power.draw", "power_w")),
                        lim=_num(lim) if lim else 0.0, T=_num(key(row, "temperature.gpu", "temperature_c")),
                        f=_num(key(row, "clocks.sm", "clock_mhz")), u=_num(key(row, "utilization.gpu", "util_pct")))
                except (TypeError, ValueError): pass
    return sorted(g.items())


def _jsonl(path):
    out = []
    with open(path) as fh:
        for line in fh:
            try: j = json.loads(line)
            except ValueError: continue
            if "cards" in j and isinstance(j["cards"], dict):
                d = {gov.norm_bdf(b): dict(P=float(x["P"]), lim=float(x.get("lim", 0.0)), T=float(x["T"]), f=float(x["f"]), u=float(x["u"]))
                     for b, x in j["cards"].items() if x}
                out.append((j["t"], d))
            elif "smi" in j and isinstance(j["smi"], dict):
                d = {}
                for x in j["smi"].values():
                    try:
                        d[gov.norm_bdf(x["pci.bus_id"])] = dict(
                            P=_num(x.get("power.draw.instant", x.get("power.draw"))),
                            lim=_num(x.get("enforced.power.limit", x.get("power.limit", 0))),
                            T=_num(x["temperature.gpu"]), f=_num(x["clocks.sm"]), u=_num(x["utilization.gpu"]))
                    except (KeyError, ValueError, TypeError): pass
                out.append((j["t"], d))
    return out


def load_all(d, index_map, cards_arg):
    raw = {}
    for p in sorted(glob.glob(os.path.join(d, "*.csv")) + glob.glob(os.path.join(d, "*.jsonl"))):
        name = os.path.splitext(os.path.basename(p))[0]
        rows = _csv(p, index_map) if p.endswith(".csv") else _jsonl(p)
        if rows: raw[name] = rows
    if not raw: raise SystemExit(f"no usable *.csv / *.jsonl in {d}")
    if cards_arg:
        cards = [gov.norm_bdf(b) for b in cards_arg.split(",") if b.strip()]
    else:                                   # cards present in every dataset
        sets = [set().union(*[set(dd) for _, dd in v]) for v in raw.values()]
        cards = sorted(set.intersection(*sets))
    if len(cards) < 2: raise SystemExit(f"need >= 2 cards present in every dataset, found {cards}")
    out = {}
    for k, v in raw.items():
        rows = [(t, dd) for t, dd in v if all(c in dd for c in cards)]
        # truth: bypassed sensors read ~1.55 W -> neither ground truth nor usable leader
        if rows: out[k] = [(t, dd, {c: dd[c]["P"] > BYPASS_W for c in cards}) for t, dd in rows]
    return out, cards


# ------------------------------------------------------------------ math helpers
def lstsq(X, y, lam=1e-9):
    n = len(X[0]); A = [[sum(r[i] * r[j] for r in X) + (lam if i == j else 0) for j in range(n)] for i in range(n)]
    b = [sum(r[i] * t for r, t in zip(X, y)) for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(A[r][c])); A[c], A[p] = A[p], A[c]; b[c], b[p] = b[p], b[c]
        for r in range(n):
            if r != c:
                k = A[r][c] / A[c][c]; A[r] = [a - k * q for a, q in zip(A[r], A[c])]; b[r] -= k * b[c]
    return [b[i] / A[i][i] for i in range(n)]


def q(xs, p):
    xs = sorted(xs); return xs[min(len(xs) - 1, max(0, int(round(p * (len(xs) - 1)))))]


def stats(err):
    if not err: return None
    e = sorted(err); n = len(e)
    return dict(n=n, mae=round(sum(map(abs, e)) / n, 2), bias=round(sum(e) / n, 2), p1=round(q(e, 0.01), 2),
                p99=round(q(e, 0.99), 2), min=round(e[0], 2), max=round(e[-1], 2))


def ceil_half(x): return math.ceil(x * 2.0) / 2.0


def obs(x): return dict(P=x["P"], f=x["f"], T=x["T"], u=x["u"], umem=0)


def short(b): return META.get(b, {}).get("name") or b[5:7]


# ------------------------------------------------------------------ fitting
def fit_static(sets, c, names):
    rows = [d[c] for k in names for t, d, tr in sets[k] if tr[c] and max(d[o]["u"] for o in CARDS) == 0]
    if len(rows) < 10: raise SystemExit(f"{c}: only {len(rows)} all-idle samples with a live sensor; record some idle time")
    X = [[1.0, x["T"], 1.0 if x["f"] > gov.P0_MHZ else 0.0] for x in rows]; y = [x["P"] for x in rows]
    idx = list(range(len(rows)))
    for _ in range(4):                                  # trimmed LS: drop post-load transients (u==0 but still hot/high)
        w = lstsq([X[i] for i in idx], [y[i] for i in idx])
        res = [abs(sum(a * b for a, b in zip(w, X[i])) - y[i]) for i in range(len(rows))]
        idx = [i for i in range(len(rows)) if res[i] < 3.0] or idx
    resid = [sum(a * b for a, b in zip(w, X[i])) - y[i] for i in idx]
    return dict(p8_idle_w=round(w[0], 3), leak_w_per_c=round(w[1], 4), p0_idle_delta_w=round(w[2], 3),
                p0_mhz_threshold=gov.P0_MHZ), dict(n_idle=len(rows), n_used=len(idx), idle_mae=round(sum(map(abs, resid)) / len(resid), 2))


def make_cards(statics, gammas, scales, weights, extra=None):
    cards = {}
    for c in CARDS:
        p = dict(statics[c]); p["dvfs_gamma"] = gammas[c]
        p["peer_scale"] = {BDF[b]: scales[c].get(b, 1.0) for b in CARDS if b != c}
        p["peer_weight"] = {BDF[b]: weights[c].get(b, 1.0 / max(1, len(CARDS) - 1)) for b in CARDS if b != c}
        p.update(solo_ref_mhz=1095, solo_dyn_w_at_ref=265.0, solo_gamma=2.0)
        if extra: p.update(extra.get(c, {}))
        cards[BDF[c]] = p
    return cards


def fit_pairs(sets, c, names, statics, gamma):
    """peer_scale + 1/MSE weights for card c from each peer b (bounded LS through origin)."""
    cards = make_cards(statics, {k: gamma for k in CARDS}, {k: {} for k in CARDS}, {k: {} for k in CARDS})
    me = BDF[c]; scales, mse = {}, {}
    for b in CARDS:
        if b == c: continue
        xs, ys = [], []
        for k in names:
            for t, d, tr in sets[k]:
                if not (tr[c] and tr[b]) or (d[c]["u"] <= 0 and d[b]["u"] <= 0): continue
                s = obs(d[c]); ps = gov.p_static(cards[me], s["T"], s["f"])
                xs.append(gov.peer_dyn(cards[me], cards[BDF[b]], BDF[b], s, obs(d[b])))   # peer_scale = 1 here
                ys.append(d[c]["P"] - ps)
        if len(xs) < 50: continue
        k_ = sum(p * r for p, r in zip(xs, ys)) / max(1e-9, sum(p * p for p in xs))
        k_ = min(SCALE_BOUNDS[1], max(SCALE_BOUNDS[0], k_))
        scales[b] = round(k_, 4); mse[b] = sum((k_ * p - r) ** 2 for p, r in zip(xs, ys)) / len(xs)
    inv = {b: 1.0 / max(1.0, m) for b, m in mse.items()}; z = sum(inv.values()) or 1.0
    return scales, {b: round(v / z, 4) for b, v in inv.items()}


def eval_card(sets, cards, c, names, leader_set, ema_s=EMA_S):
    """est_ema - actual for card c on datasets `names` using exactly the leaders in leader_set."""
    me = BDF[c]; err_all, err_load = [], []
    for k in names:
        ema = None; t_last = None
        for t, d, tr in sets[k]:
            if not tr[c] or not all(tr[b] for b in leader_set): ema = None; continue
            s = obs(d[c]); lo = {BDF[b]: obs(d[b]) for b in leader_set}
            _, coupled, _, _ = gov.estimate(cards, me, s, lo)
            dt = 1.0 if t_last is None else max(1e-3, t - t_last); t_last = t
            a = min(1.0, dt / ema_s); ema = coupled if ema is None else ema + a * (coupled - ema)
            e = ema - d[c]["P"]; err_all.append(e)
            if d[c]["u"] > 20: err_load.append(e)
    return err_all, err_load


def leader_subsets(sets, c, k):
    avail = [b for b in CARDS if b != c and all(tr[b] for _, _, tr in sets[k]) and any(tr[c] for _, _, tr in sets[k])]
    if not any(tr[c] for _, _, tr in sets[k]): return []
    out = []
    for n in range(len(avail), 1, -1):
        out += [tuple(x) for x in itertools.combinations(avail, n)]
    if not out and avail: out = [tuple(avail)]
    return out


def fit_all(sets, names):
    statics, sinfo = {}, {}
    for c in CARDS: statics[c], sinfo[c] = fit_static(sets, c, names)
    gammas, scales, weights = {}, {}, {}
    for c in CARDS:
        best = None
        for g in GAMMAS:
            sc, wt = fit_pairs(sets, c, names, statics, g)
            gm = {k: g for k in CARDS}; cards = make_cards(statics, gm, {**{k: {} for k in CARDS}, c: sc}, {**{k: {} for k in CARDS}, c: wt})
            errs = []
            for k in names:
                for ls in leader_subsets(sets, c, k)[:1]:
                    errs += eval_card(sets, cards, c, [k], ls)[0]
            mae = sum(map(abs, errs)) / max(1, len(errs))
            if best is None or mae < best[0] - 1e-9: best = (mae, g, sc, wt)
        gammas[c], scales[c], weights[c] = best[1], best[2], best[3]
    return statics, sinfo, gammas, scales, weights


def fit_solo(sets, statics, solo_sets):
    out = {}
    for c in CARDS:
        prof = statics[c]; vals = []; cover = []
        for k in sets:
            for t, d, tr in sets[k]:
                x = d[c]
                if not tr[c] or x["u"] < 90 or x["f"] < 900: continue
                v = (x["P"] - gov.p_static(prof, x["T"], x["f"])) * (1095.0 / x["f"]) ** 2
                (vals if k in solo_sets else cover).append(v)
        if not vals: raise SystemExit(f"{c}: no dense-load samples (util>=90, f>=900) in --solo-sets {sorted(solo_sets)}")
        ref = round(max(vals) * 1.02, 1)
        out[c] = dict(solo_ref_mhz=1095, solo_dyn_w_at_ref=ref, solo_gamma=2.0,
                      _solo_info=dict(solo_sets=sorted(solo_sets), solo_n=len(vals), solo_max=round(max(vals), 1),
                                      solo_p50=round(q(vals, .5), 1), other_sets_n=len(cover),
                                      other_sets_max=round(max(cover), 1) if cover else None,
                                      other_sets_exceed=sum(1 for v in cover if v > ref)))
    return out


def fit_thermal(sets):
    """Slot-relative temperature thresholds from loaded samples where the compared cards are PMU-limited (real sensors)."""
    out = {}
    for c in CARDS:
        peers = [b for b in CARDS if b != c]
        res = dict(hard_delta_c=2.0, min_core_c=gov.REL_MIN_CORE_C, sustain_s=gov.REL_SUSTAIN_S, peer={}, avg={})
        groups = [(b,) for b in peers] + [g for n in range(len(peers), 1, -1) for g in itertools.combinations(peers, n)]
        for g in groups:
            diffs, sustained, nsec = [], [], 0.0
            for k in sets:
                run = collections.deque(maxlen=4); t_prev = None
                for t, d, tr in sets[k]:
                    ok = tr[c] and all(tr[b] for b in g) and d[c]["u"] > 20 and all(d[b]["u"] > 20 for b in g)
                    if not ok: run.clear(); t_prev = None; continue
                    v = d[c]["T"] - sum(d[b]["T"] for b in g) / len(g); diffs.append(v)
                    if t_prev is not None and t - t_prev < 10: nsec += t - t_prev
                    t_prev = t; run.append(v)
                    if len(run) == run.maxlen: sustained.append(min(run))     # ~5 s sustained level
            if len(diffs) < 100: continue
            med = statistics.median(diffs); smax = max(sustained) if sustained else max(diffs)
            warn = max(ceil_half(smax + 0.5), ceil_half(med + 3.0))
            ent = dict(baseline_c=round(med, 2), p99_c=round(q(diffs, .99), 2), max_c=round(max(diffs), 2),
                       sustained_max_c=round(smax, 2), warn_diff_c=warn, hard_diff_c=warn + res["hard_delta_c"],
                       n=len(diffs), loaded_s=round(nsec))
            if len(g) == 1: res["peer"][BDF[g[0]]] = ent
            else: res["avg"]["+".join(sorted(BDF[b] for b in g))] = ent
        out[c] = res
    return out


def dataset_cap(rows, default):
    lims = [d[c]["lim"] for _, d, tr in rows for c in CARDS if tr[c] and d[c].get("lim")]
    return int(round(statistics.median(lims))) if lims else int(default)


def main():
    global CARDS, BDF, META, CAP_W
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="directory of *.csv / *.jsonl telemetry files (one dataset per file)")
    ap.add_argument("--cards", default="", help="comma list of BDFs (default: cards present in every dataset)")
    ap.add_argument("--card-meta", default="", help='JSON {bdf: {"name":..., "slot":..., "sm_count":...}}')
    ap.add_argument("--index-map", default="", help="for index-only CSVs: 1=0000:81:00.0,2=0000:A1:00.0,...")
    ap.add_argument("--solo-sets", default="", help="dataset names (file stems) used for the solo worst-case envelope "
                                                     "(ideally a full-power burn-in); default: all")
    ap.add_argument("--default-cap-w", type=float, default=300.0, help="power limit assumed for files without a limit column")
    ap.add_argument("--out", default="card_profiles.json")
    ap.add_argument("--report", default="fit_report.json")
    a = ap.parse_args()
    index_map = dict(x.split("=", 1) for x in a.index_map.split(",") if "=" in x)
    index_map = {k.strip(): gov.norm_bdf(v) for k, v in index_map.items()}
    sets, cards = load_all(a.data_dir, index_map, a.cards)
    CARDS = tuple(cards); BDF = {c: c for c in CARDS}
    META = {gov.norm_bdf(k): v for k, v in (json.load(open(a.card_meta)) if a.card_meta else {}).items()}
    CAP_W = {k: dataset_cap(v, a.default_cap_w) for k, v in sets.items()}
    names = list(sets)
    solo_sets = set(x.strip() for x in a.solo_sets.split(",") if x.strip()) or set(names)
    print("cards:", [short(c) for c in CARDS], "datasets:", {k: len(v) for k, v in sets.items()}, "caps:", CAP_W)

    # ---- leave-one-dataset-out cross-validation (honest out-of-sample metrics)
    cv = collections.defaultdict(dict); cv_loaded = collections.defaultdict(list); cv_all = collections.defaultdict(list)
    if len(names) >= 2:
        for test in names:
            train = [k for k in names if k != test]
            try: st_, _, gm, sc, wt = fit_all(sets, train)
            except SystemExit as e: print(f"cv fold {test} skipped: {e}"); continue
            cards_ = make_cards(st_, gm, sc, wt)
            for c in CARDS:
                for ls in leader_subsets(sets, c, test):
                    ea, el = eval_card(sets, cards_, c, [test], ls)
                    key = "+".join(short(x) for x in ls)
                    cv[short(c)][f"{test}|{key}"] = dict(all=stats(ea), loaded=stats(el), cap_w=CAP_W[test])
                    cv_all[(c, key, CAP_W[test])] += ea; cv_loaded[(c, key, CAP_W[test])] += el
    else:
        print("only one dataset: no leave-one-out cross-validation (recommended_target_w falls back to in-sample tails)")

    # ---- final fit on everything
    statics, sinfo, gammas, scales, weights = fit_all(sets, names)
    solo = fit_solo(sets, statics, solo_sets); therm = fit_thermal(sets)
    cards_ = make_cards(statics, gammas, scales, weights, {c: {k: v for k, v in solo[c].items() if not k.startswith("_")} for c in CARDS})
    insample = {}
    for c in CARDS:
        insample[short(c)] = {}
        for k in names:
            for ls in leader_subsets(sets, c, k):
                ea, el = eval_card(sets, cards_, c, [k], ls)
                insample[short(c)][f"{k}|{'+'.join(short(x) for x in ls)}"] = dict(all=stats(ea), loaded=stats(el))
                if not cv_loaded: cv_loaded[(c, "+".join(short(x) for x in ls), CAP_W[k])] += el

    doc = dict(schema="cmp-card-profiles/v3", revision=time.strftime("%Y%m%dT%H%M%S") + "-hist-fit",
               generated_by="fit_historical_profiles.py",
               model="P_static=p8_idle_w+leak_w_per_c*T+p0_idle_delta_w*[f>p0_mhz_threshold]; "
                     "dyn_b=max(0,P_b-P_static_b)*peer_scale[b]*(f_self/f_b)^dvfs_gamma (f ratio clamped 0.2..2.5; 0 if self idle "
                     "u==0,f<=300 while u_b>20); est=P_static+sum(w_b*dyn_b)/sum(w_b); solo=P_static+solo_dyn_w_at_ref*(f/solo_ref_mhz)^solo_gamma",
               cards={})
    summary = {}
    for c in CARDS:
        p = cards_[BDF[c]]
        m = META.get(c, {})
        p = dict(name=short(c), bdf=c, slot=m.get("slot"), sm_count=m.get("sm_count"), **p)
        p["rel_temp"] = therm[c]
        # recommended target from out-of-sample underestimation tail on loaded samples (>= 2 leaders, any cap)
        tails = {f"{key}@{cap}W": stats(e) for (cc, key, cap), e in cv_loaded.items() if cc == c and e}
        p1 = min(v["p1"] for v in tails.values()) if tails else -15.0
        margin = max(15.0, abs(min(0.0, p1)))
        p["recommended_target_w"] = round(min(285.0, max(265.0, 300.0 - margin)), 1)
        p["calibration"] = dict(source="historical", static_fit=sinfo[c], solo_fit=solo[c]["_solo_info"],
                                cv_loaded_p1_worst_w=p1, safety_margin_w=round(margin, 2), live_runs=[])
        doc["cards"][BDF[c]] = p
        summary[short(c)] = dict(target=p["recommended_target_w"], gamma=p["dvfs_gamma"], tails=tails,
                                 cv_all={f"{key}@{cap}W": stats(e) for (cc, key, cap), e in cv_all.items() if cc == c and e})
    tmp = a.out + ".tmp"
    with open(tmp, "w") as fh: json.dump(doc, fh, indent=1, sort_keys=False)
    os.replace(tmp, a.out)
    with open(a.report, "w") as fh: json.dump(dict(cv=cv, insample=insample, summary=summary), fh, indent=1)

    # ---- human summary
    print(f"\nwrote {a.out}  (report {a.report})\n")
    if cv_all:
        print("out-of-sample (leave-one-dataset-out) est_ema - actual, ALL samples | LOADED (self util>20) samples")
        print(f"{'card':5} {'leaders':14} {'cap':>4} | {'n':>5} {'MAE':>6} {'bias':>6} {'p1':>7} {'p99':>6} | {'nL':>5} {'MAE':>6} {'bias':>6} {'p1':>7} {'p99':>6}")
        for c in CARDS:
            for (cc, key, cap), e in sorted(cv_all.items()):
                if cc != c or not e: continue
                s1 = stats(e); s2 = stats(cv_loaded[(cc, key, cap)]) or dict(n=0, mae=0, bias=0, p1=0, p99=0)
                print(f"{short(c):5} {key:14} {cap:>4} | {s1['n']:5} {s1['mae']:6.2f} {s1['bias']:6.2f} {s1['p1']:7.2f} {s1['p99']:6.2f} | "
                      f"{s2['n']:5} {s2['mae']:6.2f} {s2['bias']:6.2f} {s2['p1']:7.2f} {s2['p99']:6.2f}")
    print("\nper-card fit:")
    for c in CARDS:
        p = doc["cards"][BDF[c]]
        print(f" {short(c)}: p8={p['p8_idle_w']} leak={p['leak_w_per_c']} p0d={p['p0_idle_delta_w']} gamma={p['dvfs_gamma']} "
              f"scale={ {short(k): v for k, v in p['peer_scale'].items()} } w={ {short(k): v for k, v in p['peer_weight'].items()} } "
              f"solo={p['solo_dyn_w_at_ref']} target={p['recommended_target_w']} (p1 {p['calibration']['cv_loaded_p1_worst_w']})")
        rt = p["rel_temp"]
        for k, v in list(rt["peer"].items()) + list(rt["avg"].items()):
            nm = "+".join(short(x) for x in k.split("+"))
            print(f"     T_{short(c)}-T[{nm}] median {v['baseline_c']:+.1f} p99 {v['p99_c']:+.1f} sustained-max {v['sustained_max_c']:+.1f} "
                  f"-> warn {v['warn_diff_c']:+.1f} hard {v['hard_diff_c']:+.1f}  ({v['loaded_s']} s)")


if __name__ == "__main__":
    main()
