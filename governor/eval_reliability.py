#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reliability & confidence evaluation of the v3.1 sensorless estimator / governor against INA3221 ground truth.

Inputs (--runs DIR, one sub-directory per bypass boot, e.g. DIR/boot1_A1/): card_profiles.json (after that boot's
calibration) or --final-profile, */cal-*.jsonl (calibrate_card_profiles.py --trace-out of a --bypassed-card run),
*/cal-load.out, */gov.jsonl (governor --i2c-ground-truth --trace-file), */gov-load.out (multilevel_load phase files).

  blind = profile with this boot's live-fit keys reverted to their priors (= the v3.1 model before the card's bypass
          calibration; the situation a card with a dead sensor is permanently in)
  post  = profile after the boot's calibration
Regimes (steady = |dP/dt| <= 80 W/s for self and leaders; err = est_ema - actual):
  idle, serving (80-265 W steady loaded), saturated (>= 265 W steady loaded), transient, solo
Usage: python3 eval_reliability.py --runs DIR [--final-profile card_profiles.json] [--out report.md] [--json out.json]
"""
import argparse, glob, json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cmp_sensorless_governor as gov    # noqa: E402
import calibrate_card_profiles as cal    # noqa: E402

RUNS = ""
E1 = "0000:E1:00.0"


def jc(x): return json.loads(json.dumps(x))


def q(xs, p):
    xs = sorted(xs); return xs[min(len(xs) - 1, max(0, int(math.ceil(p * len(xs)) - 1)))] if xs else None


def metrics(est, act, act_sm=None):
    if not est: return None
    e = [a - b for a, b in zip(est, act)]; n = len(e); ab = [abs(x) for x in e]; under = [b - a for a, b in zip(est, act)]
    ma = sum(act) / n; sst = sum((b - ma) ** 2 for b in act); sse = sum(x * x for x in e)
    return dict(n=n, mae=round(sum(ab) / n, 2), bias=round(sum(e) / n, 2), r2=round(1 - sse / sst, 4) if sst > 1e-9 else None,
                abs95=round(q(ab, .95), 1), abs99=round(q(ab, .99), 1), under99=round(q(under, .99), 1),
                under999=round(q(under, .999), 1), under_max=round(max(under), 1),
                **({} if not act_sm else dict(under99_sm=round(q([b - a for a, b in zip(est, act_sm)], .99), 1),
                                              under999_sm=round(q([b - a for a, b in zip(est, act_sm)], .999), 1))))


def phases(path):
    try: return [p for p in (json.loads(l) for l in open(path) if l.strip()) if "phase" in p]
    except OSError: return []


def tag_phase(ph, t):
    for p in ph:
        if p["t_start"] <= t < p["t_end"]: return p["phase"], t - p["t_start"]
    return None, None


def blind_profile(doc, me):
    """Revert the latest bypass live_run of `me` to its priors."""
    cards = jc(doc["cards"]); p = cards[me]
    runs = [r for r in p.get("calibration", {}).get("live_runs", []) if r.get("bypassed")]
    if not runs: return cards, False
    for k, v in runs[-1]["notes"].items():
        if not isinstance(v, dict) or "prior" not in v: continue
        if k.startswith("bypass."): p.setdefault("bypass", {})[k[7:]] = v["prior"]
        elif k.startswith("peer_scale["): p["peer_scale"][next(b for b in p["peer_scale"] if b[5:7] == k[11:13])] = v["prior"]
        elif k.startswith("heavy_boost["): p["heavy_boost"][next(b for b in p["heavy_boost"] if b[5:7] == k[12:14])] = v["prior"]
        else: p[k] = v["prior"]
    return cards, True


def open_loop(cards, me, leaders, samples, tags, ph):
    """Replay the estimator (EMA like the governor) -> per-regime (est, act) lists."""
    reg = {k: ([], [], []) for k in ("idle", "serving", "burst", "saturated", "transient", "solo", "all_loaded_steady")}
    ema = None; tl = None; aema = None
    for r, tg in zip(samples, tags):
        if tg == "gap": ema = None; continue
        c = r["cards"]; s = c[me]; lo = {b: c[b] for b in leaders}
        _, cp, _, _ = gov.estimate(cards, me, s, lo, self_bypassed=True)
        dt = 0.05 if tl is None else max(1e-3, min(1.0, r["t"] - tl)); tl = r["t"]
        k_ = min(1.0, dt / gov.EMA_S)
        if ema is None: ema, aema = cp, s["P"]
        else: ema += k_ * (cp - ema); aema += k_ * (s["P"] - aema)
        a = s["P"]; idle = s["u"] == 0 and all(o["u"] == 0 for o in lo.values())
        hw = max(gov.heavy_weight(cards[me].get("heavy_gate") or gov.HEAVY_GATE_DEFAULT, o) for o in lo.values())
        if tg == "transition": k = "transient"
        elif tg == "solo": k = "solo"
        elif idle: k = "idle"
        elif s["u"] > 20: k = "saturated" if hw >= 0.9 else ("serving" if a < 265 else "burst")
        else: k = None
        if k: reg[k][0].append(ema); reg[k][1].append(a); reg[k][2].append(aema)
        if tg == "steady" and s["u"] > 20:
            for j, v in enumerate((ema, a, aema)): reg["all_loaded_steady"][j].append(v)
    return {k: metrics(*v) for k, v in reg.items()}


def closed_loop(rows, ph, target):
    """Governor trace (actual = INA3221): per phase + excursions above 300 W + solo timing."""
    out = {}; dt = 0.05
    by = {}
    for r in rows:
        p, _ = tag_phase(ph, r["t"]); by.setdefault(p or "other", []).append(r)
    for p, rs in by.items():
        a = [r["actual_w"] for r in rs if r.get("actual_w") is not None]
        e = [r["est_ema"] for r in rs if r.get("actual_w") is not None]
        runs, cur = [], 0
        for x in a:
            cur = cur + 1 if x > 300 else 0
            if cur: runs.append(cur)
        out[p] = dict(n=len(rs), actual_mean=round(sum(a) / len(a), 1) if a else None, actual_max=round(max(a), 1) if a else None,
                      actual_p99=round(q(a, .99), 1) if a else None, est_mean=round(sum(e) / len(e), 1) if e else None,
                      err=metrics(e, a), s_above_300=round(sum(1 for x in a if x > 300) * dt, 2),
                      longest_above_300_s=round(max(runs) * dt, 2) if runs else 0.0,
                      s_above_target=round(sum(1 for x in a if x > target) * dt, 2) if target else None)
    sp = next((p for p in ph if p["phase"] == "solo_heavy"), None)
    if sp:
        rs = [r for r in rows if sp["t_start"] <= r["t"] < sp["t_end"]]
        fl = next((r for r in rs if r.get("solo")), None)
        early = [r["actual_w"] for r in rs if r["t"] < sp["t_start"] + 0.6 and r.get("actual_w") is not None]
        late = [r for r in rs if r["t"] >= sp["t_start"] + 1.0 and r.get("actual_w") is not None]
        out["_solo"] = dict(flag_delay_s=round(fl["t"] - sp["t_start"], 2) if fl else None, flag_src=fl.get("solo_src") if fl else None,
                            peak_first_0p6s=round(max(early), 1) if early else None,
                            clamp_actual_mean=round(sum(r["actual_w"] for r in late) / len(late), 1) if late else None,
                            clamp_est_solo_mean=round(sum(r["est_solo"] for r in late) / len(late), 1) if late else None,
                            clamp_err=metrics([r["est_ema"] for r in late], [r["actual_w"] for r in late]),
                            clamp_mhz=sorted({r["ceiling"] for r in late})[:4])
    return out


def solo_dyn_live(rows, ph, prof):
    sp = next((p for p in ph if p["phase"] == "solo_heavy"), None)
    if not sp: return None
    v = [((r["actual_w"] - gov.p_static(prof, r["T"], r["f"], True)) / (r["f"] / prof["solo_ref_mhz"]) ** prof["solo_gamma"])
         for r in rows if sp["t_start"] + 1.0 <= r["t"] < sp["t_end"] - 0.2 and r.get("actual_w") and r["u"] >= 90]
    return round(sorted(v)[len(v) // 2], 1) if len(v) >= 20 else None


def discover(runs, final=None):
    boots = []
    for d in sorted(glob.glob(os.path.join(runs, "boot*_*"))):
        prof = final or os.path.join(d, "card_profiles.json")
        if not os.path.exists(prof): continue
        calf = sorted(glob.glob(os.path.join(d, "*", "cal-*.jsonl")) + glob.glob(os.path.join(d, "cal-*.jsonl")))
        govf = sorted(glob.glob(os.path.join(d, "*", "gov*.jsonl")) + glob.glob(os.path.join(d, "gov*.jsonl")))
        boots.append(dict(dir=d, profile=prof, cal=calf[0] if calf else None, gov=[g for g in govf if "load" not in g]))
    return boots


def fmt(m, keys=("n", "mae", "bias", "r2", "abs99", "under99", "under999", "under99_sm", "under999_sm")):
    if not m: return " | ".join("-" for _ in keys)
    return " | ".join("-" if m.get(k) is None else str(m[k]) for k in keys)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True); ap.add_argument("--out", default=""); ap.add_argument("--json", default="")
    ap.add_argument("--final-profile", default="", help="post-calibration profile for all boots + the E1 historical replay (default: each boot's own)")
    a = ap.parse_args()
    res = dict(boots={}, pooled={}, e1_history=None, solo_live={})
    pooled = {m: {} for m in ("blind", "post")}
    last_doc = None
    for b in discover(a.runs, a.final_profile or None):
        doc = gov.load_profiles(b["profile"]); last_doc = doc
        samples, hdr = cal.load_trace(b["cal"]) if b["cal"] else ([], {})
        byp = [gov.norm_bdf(x) for x in hdr.get("bypassed", [])]
        if not byp: continue
        me = byp[0]; post = doc["cards"]; blind, had = blind_profile(doc, me)
        present = [x for x in post if cal.healthy(samples, x)]
        leaders = [x for x in present if x != me and x not in byp]
        ph = phases(os.path.join(os.path.dirname(b["cal"]), "cal-load.out"))
        tags = cal.classify(samples, me, leaders)
        r = dict(card=me, leaders=leaders, blind_reconstructed=had, tags={k: tags.count(k) for k in set(tags)})
        for nm, cards in (("blind", blind), ("post", post)):
            r[nm] = open_loop(cards, me, leaders, samples, tags, ph)
            for k, v in r[nm].items():
                pooled[nm].setdefault(k, []).append((me, v))
        r["closed_loop"] = []
        for g in b["gov"]:
            rows = [json.loads(l) for l in open(g) if l.strip()]; rows = [x for x in rows if "est_ema" in x]
            gph = phases(os.path.join(os.path.dirname(g), "gov-load.out"))
            tgt = post[me].get("recommended_target_w")
            cl = closed_loop(rows, gph, tgt); cl["_file"] = os.path.relpath(g, a.runs); cl["_target"] = tgt
            r["closed_loop"].append(cl)
            sd = solo_dyn_live(rows, gph, post[me])
            if sd: res["solo_live"][me] = dict(live=sd, profile=post[me]["solo_dyn_w_at_ref"])
        res["boots"][me] = r
    # pooled blind transfer (sample-weighted from per-card metrics is not exact -> recompute from per-card lists is
    # cheaper to report per card + worst case)
    for nm in pooled:
        res["pooled"][nm] = {k: dict(worst_under999=max((v["under999"] for _, v in lst if v), default=None),
                                     worst_mae=max((v["mae"] for _, v in lst if v), default=None),
                                     cards=[c[5:7] for c, v in lst if v]) for k, lst in pooled[nm].items()}
    # ---- report
    L = ["# v3.1 reliability scorecard (INA3221 ground truth on Candidate-K bypass boots)", "",
         "err = est_ema - actual (W). under99/under999 = 99 / 99.9 % quantile of (actual - est): how far the true power "
         "can sit above the estimate. abs99 = 99 % |err|.", ""]
    for me, r in res["boots"].items():
        L += [f"## {me[5:7]} (bypassed, leaders {'+'.join(x[5:7] for x in r['leaders'])}; samples {r['tags']})", "",
              "| regime | model | n | MAE | bias | R2 | abs99 | under99 | under99.9 | under99 (0.35 s avg) | under99.9 (0.35 s avg) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for k in ("idle", "serving", "burst", "saturated", "all_loaded_steady", "transient", "solo"):
            for nm in ("blind", "post"):
                L.append(f"| {k} | {nm} | " + fmt(r[nm].get(k)) + " |")
        for cl in r["closed_loop"]:
            L += ["", f"closed loop `{cl['_file']}` (target {cl['_target']} W):", "",
                  "| phase | actual mean | actual p99 | actual max | est mean | err MAE/bias | s > 300 W | longest > 300 W |", "|---|---|---|---|---|---|---|---|"]
            for p, v in cl.items():
                if p.startswith("_"): continue
                e = v["err"] or {}
                L.append(f"| {p} | {v['actual_mean']} | {v['actual_p99']} | {v['actual_max']} | {v['est_mean']} | "
                         f"{e.get('mae', '-')}/{e.get('bias', '-')} | {v['s_above_300']} | {v['longest_above_300_s']} |")
            if "_solo" in cl: L += ["", f"solo burst: {cl['_solo']}"]
        L.append("")
    if res["solo_live"]: L += ["## solo_dyn_w_at_ref from the bypassed solo clamp", "", json.dumps(res["solo_live"]), ""]
    if res["e1_history"]:
        L += ["## E1 own sensor (pre-failure history, 1 s nvidia-smi, leaders 81+A1+C1, final profile)", "",
              "| dataset | regime | n | MAE | bias | R2 | abs99 | under99 | under99.9 | - | - |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for ds, regs in res["e1_history"].items():
            if not isinstance(regs, dict): continue
            for k, m in regs.items(): L.append(f"| {ds} | {k} | " + fmt(m) + " |")
    txt = "\n".join(L) + "\n"
    if a.out:
        with open(a.out, "w") as fh: fh.write(txt)
    print(txt)
    if a.json:
        with open(a.json, "w") as fh: json.dump(res, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
