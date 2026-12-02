#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
r"""Live fine-tuning of card_profiles.json for the v3.1 sensorless governor (pure stdlib + ctypes NVML).

Samples every CMP card (the BDFs in card_profiles.json) every 0.05 s while a workload runs, computes the governor's
own estimate (cmp_sensorless_governor.estimate, EMA_S smoothing) for each TARGET card from the other healthy cards, compares
it with that card's ground truth, fine-tunes p8_idle_w / p0_idle_delta_w / peer_scale / heavy_boost with a bounded
blend toward the prior (never overfits one workload), recomputes recommended_target_w, writes card_profiles.json
atomically (timestamped backup) and prints a before/after table.

Ground truth per target card
  healthy card          its own NVML sensor (actual > 10 W)
  --bypassed-card BDF   (with --i2c-ground-truth) a card booted on Candidate-K (NVML shows the 1.55 W dummy, PMU
                        power brake OFF): its INA3221 is read directly over /dev/i2c (same reader + formula as the
                        governor). Its static terms are fitted into profile["bypass"] (Candidate-K firmware), the
                        dynamic coupling (peer_scale, heavy_boost) into the normal keys. Because that card has NO
                        hardware power brake, an i2c power guard (--guard-w, default 295 W) emulates the PMU cap by
                        lowering its locked clock ceiling; I2C failures -> 600 MHz, > 2 s -> the load is stopped.
                        Clocks are reset on exit.

Fit hygiene (v3.1)
  * samples where any involved card's |dP/dt| > --max-dpdt (80 W/s, centred over --dpdt-window 0.5 s) are
    "transition"; samples where self is busy while all leaders are quiet (or the reverse) are "solo". Both are
    excluded from peer_scale / heavy_boost / safety_margin_w and reported separately ("spike" stats) - the governor's
    closed-loop spike behaviour is measured with its own trace (--summarize-gov-trace).
  * heavy_boost[b] is fitted only on steady samples with the leader at its power cap (heavy gate >= 0.9), peer_scale
    only on steady samples with the gate closed (< 0.1).

Workload options (only the CMP BDFs listed in the profile file are sampled; other GPUs are never touched):
  --load-cmd "<shell>"   spawn any command (e.g. docker run ... <torch image> python3 - ...) and sample until it exits
  --builtin-load         run the embedded multi-level PyTorch load on the healthy (+ guarded bypassed) CMP cards
  --print-load-script    print the embedded load script (pipe into a container: ... python3 - <t0>)
  (none)                 just sample for --duration seconds while you run the load yourself
Offline: --from-trace samples.jsonl re-fits from a recorded sample file (--trace-out writes one).
Maintenance: --upgrade-v31 adds the v3.1 keys (heavy_boost/heavy_gate/ina3221) to an existing (live-tuned) profile
             without touching anything else.  --summarize-gov-trace FILE [--phases load.out] summarises a governor
             --trace-file run (est vs actual, steady/transition/solo, peak/clamp watts).

Examples
  # healthy cards (pre-v3.1 style)
  sudo python3 calibrate_card_profiles.py --cards 0000:81:00.0,0000:A1:00.0,0000:C1:00.0 --duration 75 \
       --load-cmd "docker run --rm -i ... python3 - \$(( $(date +%s) + 5 ))" --trace-out /tmp/cal.jsonl
  # bypass boot 1: A1 on Candidate-K, 81 + C1 healthy leaders, E1 idle (auto-excluded: 1.55 W)
  sudo python3 calibrate_card_profiles.py --i2c-ground-truth --bypassed-card 0000:A1:00.0 --duration 90 \
       --load-cmd "..." --trace-out /tmp/bypass-a1.jsonl
  # bypass boot of the 128-SM card -> also refreshes the 126-SM sensorless twin
  sudo python3 calibrate_card_profiles.py --i2c-ground-truth --bypassed-card 0000:81:00.0 \
       --twin 0000:81:00.0=0000:E1:00.0 --load-cmd "..."
  python3 calibrate_card_profiles.py --from-trace bypass-a1.jsonl --no-write
"""
import argparse, json, math, os, shutil, signal, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cmp_sensorless_governor as gov                           # noqa: E402  (same estimator + INA reader as production)

VERSION = "v3.1"
BYPASS_W = 10.0
SCALE_BOUNDS = (0.85, 1.20)
BOOST_BOUNDS = (0.75, 1.35)

# v3.1 heavy-load boost defaults: steady dense-GEMM samples at the shared 300 W cap, k = actual_dyn / v3.0 predicted
# dyn per (self <- leader) pair, measured on one 4-card GA100 server (EXAMPLE values: refit on your cards).
# They track the SM-count ratio (81<-A1 1.153 vs 128/110 = 1.164, E1<-81 0.985 vs 126/128 = 0.984).
V31_HEAVY_BOOST = {
    "0000:81:00.0": {"0000:A1:00.0": 1.153, "0000:C1:00.0": 1.1308, "0000:E1:00.0": 1.0206},
    "0000:A1:00.0": {"0000:81:00.0": 0.8742, "0000:C1:00.0": 0.9968, "0000:E1:00.0": 0.9086},
    "0000:C1:00.0": {"0000:81:00.0": 0.8914, "0000:A1:00.0": 1.0105, "0000:E1:00.0": 0.9164},
    "0000:E1:00.0": {"0000:81:00.0": 0.985, "0000:A1:00.0": 1.111, "0000:C1:00.0": 1.1006},
}
V31_PROVENANCE = ("heavy_boost: steady 300 W-cap dense GEMM, ratio of sums actual_dyn/predicted_dyn; a live 50 ms 3-card run + "
                  "a 1 s 4-card 300 W burn-in log. Holdout traces (128-SM card): heavy err -27.6 -> +2.5 W, <260 W MAE 8.1 -> 8.2 W.")

LOAD_SCRIPT = r'''
import sys, time, torch, torch.multiprocessing as mp
# phases (wall-clock synced across GPUs): name, seconds
PH = [("p8_idle", 6), ("p0_idle", 6), ("hbm_copy", 8), ("gemm_d45", 8), ("gemm_d70", 6), ("gemm_heavy", 12), ("idle", 4)]
def work(dev, t0):
    torch.cuda.set_device(dev)
    a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16); b = torch.randn_like(a)
    x = torch.empty(1 << 30, dtype=torch.uint8, device="cuda"); y = torch.empty_like(x)
    s = torch.randn(64, 64, device="cuda")
    torch.cuda.synchronize()
    while time.time() < t0: time.sleep(0.01)
    start = t0
    for name, dur in PH:
        end = start + dur
        while time.time() < end:
            if name in ("p8_idle", "idle"): time.sleep(0.05); continue
            if name == "p0_idle": s.add_(1.0); torch.cuda.synchronize(); time.sleep(0.02); continue
            if name == "hbm_copy":
                for _ in range(4): y.copy_(x)
                torch.cuda.synchronize(); continue
            duty = {"gemm_d45": 0.45, "gemm_d70": 0.70, "gemm_heavy": 1.0}[name]
            t1 = time.time()
            for _ in range(2): torch.mm(a, b)
            torch.cuda.synchronize()
            busy = time.time() - t1
            if duty < 1.0: time.sleep(busy * (1.0 - duty) / duty)
        print(f"dev{dev} {name} done", flush=True); start = end
if __name__ == "__main__":
    t0 = float(sys.argv[1]) if len(sys.argv) > 1 else time.time() + 5
    n = torch.cuda.device_count()          # the caller restricts CUDA_VISIBLE_DEVICES to the profile's cards
    ps = [mp.Process(target=work, args=(d, t0)) for d in range(n)]
    [p.start() for p in ps]; [p.join() for p in ps]
'''


def q(xs, p):
    xs = sorted(xs); return xs[min(len(xs) - 1, max(0, int(round(p * (len(xs) - 1)))))]


def stats(e):
    if not e: return None
    n = len(e)
    return dict(n=n, mae=round(sum(map(abs, e)) / n, 2), bias=round(sum(e) / n, 2), p1=round(q(e, .01), 2), p99=round(q(e, .99), 2),
                min=round(min(e), 2), max=round(max(e), 2))


def jcopy(x): return json.loads(json.dumps(x))


# ------------------------------------------------------------------ i2c power guard (bypassed card only)
class I2cGuard:
    """Emulates the PMU power brake of a Candidate-K card during calibration, from its INA3221 watts.
    Only ever moves the locked-clock ceiling of that one card; reset on stop()."""
    def __init__(self, nv, h, guard_w, failsafe_mhz=600, gamma=1.7, write=None):
        self.nv, self.h, self.guard_w, self.failsafe, self.g = nv, h, float(guard_w), failsafe_mhz, gamma
        self.write = write or (lambda hi: nv.set_lock(h, gov.MIN_MHZ, hi))
        self.ceiling = gov.MAX_MHZ; self.fail = 0; self.below = 0; self.trips = 0; self.max_w = 0.0; self.t_write = -1e9
        self._apply(gov.MAX_MHZ, force=True)

    def _apply(self, mhz, force=False):
        mhz = max(gov.MIN_MHZ, min(gov.MAX_MHZ, int(mhz)))
        if force or mhz != self.ceiling or time.monotonic() - self.t_write > 5.0:
            self.write(mhz); self.t_write = time.monotonic()
        self.ceiling = mhz

    def update(self, w, f):
        """w: i2c watts or None; f: current SM clock. Returns 'abort' after 2 s without a reading."""
        if w is None:
            self.fail += 1
            if self.fail >= 3: self._apply(min(self.ceiling, self.failsafe))
            return "abort" if self.fail >= 40 else None
        self.fail = 0; self.max_w = max(self.max_w, w)
        fe = max(gov.MIN_MHZ, min(f, self.ceiling))
        if w > self.guard_w + 100.0:                              # absurd reading/excursion -> fail-safe clock
            self.trips += 1; self.below = 0; self._apply(min(self.ceiling, self.failsafe))
        elif w > self.guard_w:                                    # PMU-like: solve the clock for guard_w at once
            self.trips += 1; self.below = 0
            self._apply(min(self.ceiling, gov.q15(fe * (self.guard_w / w) ** (1.0 / self.g)) - 15))
        elif w < self.guard_w - 10.0:                             # rise toward guard-5 W, <= 60 MHz per tick
            self.below += 1
            if self.below >= 2:
                up = gov.q15(fe * ((self.guard_w - 5.0) / max(w, 1.0)) ** (1.0 / self.g))
                self._apply(min(gov.MAX_MHZ, self.ceiling + 60, max(self.ceiling, up)))
        else:
            self.below = 0; self._apply(self.ceiling)
        return None

    def stop(self):
        try: self.nv.reset_lock(self.h)
        except Exception as e: print(f"!! guard: clock reset failed: {e!r} -> run cmp_sensorless_governor.py --reset-clocks", file=sys.stderr)


# ------------------------------------------------------------------ sampling
def sample_live(bdfs, duration, period, proc=None, trace_out=None, inas=None, guards=None, header=None):
    """inas: {bdf: Ina3221} for bypassed cards (P = i2c watts, P_nvml kept); guards: {bdf: I2cGuard}."""
    nv = gov.Nvml(); hs = {}; inas = inas or {}; guards = guards or {}
    for b in bdfs:
        try: hs[b] = nv.handle(b)
        except gov.NvmlError as e: print(f"skip {b}: {e}", file=sys.stderr)
    out = []; fh = open(trace_out, "w") if trace_out else None
    if fh and header: fh.write(json.dumps(dict(header=header)) + "\n")
    t_end = time.monotonic() + duration; stop = [False]
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__(0, True))
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
    while not stop[0] and time.monotonic() < t_end:
        t0 = time.monotonic(); rec = dict(t=round(time.time(), 3), cards={})
        for b, h in hs.items():
            try:
                u, um = nv.util(h); T = nv.temp(h); f = nv.sm(h); pn = nv.power(h, b)
                c = dict(P=round(pn, 2), f=f, T=T, u=u, umem=um, hbm=nv.hbm(h, b, T), lim=nv.limit(h))
                if b in inas:
                    w = inas[b].read(); c["P_nvml"] = c["P"]; c["P"] = None if w is None else round(w, 2); c["src"] = "i2c"
                    if inas[b].ms is not None: c["i2c_ms"] = inas[b].ms
                    if b in guards:
                        if guards[b].update(w, f) == "abort":
                            print(f"!! {b}: no INA3221 reading for 2 s -> stopping the load", file=sys.stderr)
                            if proc is not None and proc.poll() is None: proc.terminate()
                            stop[0] = True
                        c["guard_mhz"] = guards[b].ceiling
                rec["cards"][b] = c if c["P"] is not None else None
            except gov.NvmlError:
                rec["cards"][b] = None
        out.append(rec)
        if fh: fh.write(json.dumps(rec) + "\n")
        if proc is not None and proc.poll() is not None:          # load finished: keep a 2 s tail, then stop
            t_end = min(t_end, time.monotonic() + 2.0); proc = None
        time.sleep(max(0.0, period - (time.monotonic() - t0)))
    if fh: fh.close()
    return out


def load_trace(path):
    """-> (samples, header or {})."""
    hdr, out = {}, []
    with open(path) as fh:
        for l in fh:
            if not l.strip(): continue
            j = json.loads(l)
            if "header" in j: hdr = j["header"]
            elif "cards" in j: out.append(j)
    return out, hdr


# ------------------------------------------------------------------ sample classification (v3.1)
def dpdt_series(samples, b, win_s):
    """Centred |dP/dt| [W/s] per sample for card b (None where unknown)."""
    ts = [r["t"] for r in samples]; ps = [(r["cards"].get(b) or {}).get("P") for r in samples]
    out = [None] * len(samples); j0 = j1 = 0; h = win_s / 2.0
    for i, t in enumerate(ts):
        while ts[j0] < t - h: j0 += 1
        while j1 + 1 < len(ts) and ts[j1 + 1] <= t + h: j1 += 1
        if ps[i] is None or ps[j0] is None or ps[j1] is None or ts[j1] - ts[j0] < 0.6 * win_s: continue
        out[i] = abs(ps[j1] - ps[j0]) / (ts[j1] - ts[j0])
    return out


def spike_series(samples, b, win_s, max_dev):
    """True where card b's P deviates > max_dev W from the median of its centred win_s window (1-3 tick spikes that a
    centred difference misses, e.g. a 350 W INA3221 blip at a load step)."""
    ts = [r["t"] for r in samples]; ps = [(r["cards"].get(b) or {}).get("P") for r in samples]
    out = [False] * len(samples); j0 = j1 = 0; h = win_s / 2.0
    for i, t in enumerate(ts):
        while ts[j0] < t - h: j0 += 1
        while j1 + 1 < len(ts) and ts[j1 + 1] <= t + h: j1 += 1
        if ps[i] is None: continue
        w = sorted(p for p in ps[j0:j1 + 1] if p is not None)
        if len(w) >= 3 and abs(ps[i] - w[len(w) // 2]) > max_dev: out[i] = True
    return out


def classify(samples, me, leaders, max_dpdt=80.0, win_s=0.5, max_dev=25.0):
    """Per-sample tag: gap | solo | transition | steady."""
    dd = {b: dpdt_series(samples, b, win_s) for b in [me] + list(leaders)}
    sk = {b: spike_series(samples, b, win_s, max_dev) for b in [me] + list(leaders)} if max_dev else {}
    tags = []
    for i, r in enumerate(samples):
        c = r["cards"]; s = c.get(me)
        if not s or any(not c.get(b) for b in leaders): tags.append("gap"); continue
        lo = [c[b] for b in leaders]
        busy = (s["u"] >= gov.SOLO_SELF_UTIL or s.get("umem", 0) >= gov.SOLO_SELF_MEM_UTIL) and s["f"] > gov.SOLO_SELF_MHZ
        quiet = all(o["P"] < gov.SOLO_LEADER_W and o["u"] < gov.SOLO_LEADER_UTIL for o in lo)
        lbusy = all(o["u"] >= 20 for o in lo)
        if (busy and quiet) or (lbusy and s["u"] < 5 and s.get("umem", 0) < 5): tags.append("solo"); continue
        d = [dd[b][i] for b in dd]
        if any(x is None or x > max_dpdt for x in d) or any(sk[b][i] for b in sk): tags.append("transition"); continue
        tags.append("steady")
    return tags


# ------------------------------------------------------------------ evaluation / fit
def healthy(samples, b):
    v = [r["cards"].get(b) for r in samples if r["cards"].get(b)]
    return len(v) > 10 and sorted(x["P"] for x in v)[len(v) // 2] >= BYPASS_W


def errors(cards, me, leaders, samples, tags, byp=False, ema_s=gov.EMA_S):
    """est_ema - actual (as logged by the governor), split by sample tag; plus the matched-smoothing error
    est_ema - EMA(actual) on loaded steady samples (both seen through the same EMA_S window) used for the target."""
    ema = act = None; t_last = None
    out = {k: [] for k in ("all", "loaded", "loaded_steady", "loaded_steady_smoothed", "transition", "solo", "heavy_steady", "lt260_steady")}
    for r, tg in zip(samples, tags):
        c = r["cards"]
        if tg == "gap": ema = None; continue
        s = c[me]; lo = {b: c[b] for b in leaders}
        _, cp, _, _ = gov.estimate(cards, me, s, lo, self_bypassed=byp)
        dt = 0.05 if t_last is None else max(1e-3, min(1.0, r["t"] - t_last)); t_last = r["t"]
        k = min(1.0, dt / ema_s)
        if ema is None: ema, act = cp, s["P"]
        else: ema += k * (cp - ema); act += k * (s["P"] - act)
        e = ema - s["P"]; out["all"].append(e)
        loaded = s["u"] > 20
        if loaded: out["loaded"].append(e)
        if tg == "transition": out["transition"].append(e)
        elif tg == "solo": out["solo"].append(e)
        elif loaded:
            out["loaded_steady"].append(e); out["loaded_steady_smoothed"].append(ema - act)
            hw = max(gov.heavy_weight(cards[me].get("heavy_gate") or gov.HEAVY_GATE_DEFAULT, o) for o in lo.values())
            if hw >= 0.9 and s["u"] >= 90: out["heavy_steady"].append(e)
            if s["P"] < 260: out["lt260_steady"].append(e)
    return out


def bounded(prior, live, blend, max_shift, lo=-1e9, hi=1e9):
    v = prior + max(-max_shift, min(max_shift, blend * (live - prior)))
    return min(hi, max(lo, v))


def default_boost(cards, me, b):
    sm_s, sm_b = cards[me].get("sm_count"), cards.get(b, {}).get("sm_count")
    return V31_HEAVY_BOOST.get(me, {}).get(b) or (round(sm_s / sm_b, 4) if sm_s and sm_b else 1.0)


def refit(cards, me, leaders, samples, tags, a, byp=False):
    """Return (new_profile, notes). Bounded blend toward prior. byp: me is a bypassed card -> statics go to prof['bypass']."""
    prof = jcopy(cards[me]); notes = {}
    st = prof.setdefault("bypass", {}) if byp else prof                       # where the static terms live
    base = dict(prof, **(prof.get("bypass", {}) if byp else {}))              # effective statics for the fit
    thr = base.get("p0_mhz_threshold", gov.P0_MHZ)
    allidle = [r["cards"] for r, tg in zip(samples, tags) if tg == "steady" and
               all(r["cards"].get(b) and r["cards"][b]["u"] == 0 for b in [me] + leaders)]
    p8 = [c[me] for c in allidle if c[me]["f"] <= thr]
    p0 = [c[me] for c in allidle if c[me]["f"] > thr]
    tagp = "bypass." if byp else ""
    for key, rows, lo_, hi_ in (("p8_idle_w", p8, -1e9, 1e9), ("p0_idle_delta_w", p0, 0.0, 30.0)):
        if len(rows) >= a.min_idle:
            r = sorted(x["P"] - gov.p_static(base, x["T"], x["f"]) for x in rows); off = r[len(r) // 2]
            pr = base[key]
            new = bounded(pr, pr + off, a.blend, a.max_static_shift, lo_, hi_)
            notes[tagp + key] = dict(prior=pr, live=round(pr + off, 3), new=round(new, 3), n=len(rows))
            st[key] = round(new, 3); base[key] = st[key]
        else:
            notes[tagp + key] = dict(kept=base[key], reason=f"only {len(rows)} idle samples")
    if byp:
        for k in ("p8_idle_w", "p0_idle_delta_w"):
            if k in st: notes[f"bypass.{k}_vs_healthy"] = round(st[k] - prof[k], 3)
        if not st: prof.pop("bypass", None)
    gate = prof.get("heavy_gate") or gov.HEAVY_GATE_DEFAULT
    steady = [(r["cards"], tg) for r, tg in zip(samples, tags) if tg == "steady"]
    for b in leaders:                                                         # peer_scale: steady, heavy gate closed
        xs, ys = [], []
        unit = jcopy(prof); unit["peer_scale"] = {b: 1.0}; unit.pop("heavy_boost", None)
        for c, _ in steady:
            s = c.get(me); lo = c.get(b)
            if not s or not lo or (s["u"] <= 0 and lo["u"] <= 0) or gov.heavy_weight(gate, lo) >= 0.1: continue
            xs.append(gov.peer_dyn(unit, cards.get(b, prof), b, s, lo)); ys.append(s["P"] - gov.p_static(prof, s["T"], s["f"], byp))
        pr = prof["peer_scale"].get(b, 1.0)
        if len(xs) >= a.min_loaded and sum(x * x for x in xs) > 0:
            live = sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs)
            new = bounded(pr, live, a.blend, a.max_scale_shift, *SCALE_BOUNDS)
            notes[f"peer_scale[{b[5:7]}]"] = dict(prior=pr, live=round(live, 4), new=round(new, 4), n=len(xs))
            prof["peer_scale"][b] = round(new, 4)
        else: notes[f"peer_scale[{b[5:7]}]"] = dict(kept=pr, reason=f"only {len(xs)} steady non-heavy samples")
    hb = prof.setdefault("heavy_boost", {}); prof.setdefault("heavy_gate", dict(gov.HEAVY_GATE_DEFAULT))
    for b in leaders:                                                         # heavy_boost: steady, leader at its cap
        sp = sy = 0.0; n = 0
        unit = jcopy(prof); unit.pop("heavy_boost", None)
        for c, _ in steady:
            s = c.get(me); lo = c.get(b)
            if not s or not lo or s["u"] < 90 or gov.heavy_weight(gate, lo) < 0.9: continue
            sp += gov.peer_dyn(unit, cards.get(b, prof), b, s, lo); sy += s["P"] - gov.p_static(prof, s["T"], s["f"], byp); n += 1
        pr = hb.get(b, default_boost(cards, me, b))
        if n >= a.min_heavy and sp > 0:
            live = sy / sp; new = bounded(pr, live, a.blend_boost, a.max_boost_shift, *BOOST_BOUNDS)
            notes[f"heavy_boost[{b[5:7]}]"] = dict(prior=pr, live=round(live, 4), new=round(new, 4), n=n)
            hb[b] = round(new, 4)
        else:
            hb.setdefault(b, pr); notes[f"heavy_boost[{b[5:7]}]"] = dict(kept=hb[b], reason=f"only {n} steady heavy samples")
    return prof, notes


def target_from(el, prior, min_n=200):
    if len(el) < min_n: return prior, None
    p1 = q(el, .01); margin = max(15.0, abs(min(0.0, p1)))
    return round(min(285.0, max(265.0, 300.0 - margin)), 1), round(margin, 2)


def run_fit(doc, samples, targets, a, bypassed=()):
    cards = doc["cards"]; present = [b for b in cards if healthy(samples, b)]
    results = {}
    for me in targets:
        if me not in cards: print(f"!! {me}: no profile"); continue
        if me not in present: print(f"!! {me}: no ground truth (NVML bypassed and no --i2c-ground-truth) -> cannot calibrate"); continue
        leaders = [b for b in present if b != me and b not in bypassed]       # production leaders = NVML-healthy cards
        if len(leaders) < 1: print(f"!! {me}: no healthy leaders"); continue
        byp = me in bypassed
        tags = classify(samples, me, leaders, a.max_dpdt, a.dpdt_window, getattr(a, "max_spike", 25.0))
        cnt = {k: tags.count(k) for k in ("steady", "transition", "solo", "gap")}
        before = errors(cards, me, leaders, samples, tags, byp)
        prof, notes = refit(cards, me, leaders, samples, tags, a, byp)
        trial = dict(cards); trial[me] = prof
        after = errors(trial, me, leaders, samples, tags, byp)
        tgt, margin = target_from(after["loaded_steady_smoothed"], prof.get("recommended_target_w", 280.0))
        prof["recommended_target_w"] = tgt
        results[me] = dict(profile=prof, notes=notes, leaders=leaders, bypassed=byp, tags=cnt,
                           before={k: stats(v) for k, v in before.items()}, after={k: stats(v) for k, v in after.items()},
                           spike=dict(transition=stats(after["transition"]), solo=stats(after["solo"])), safety_margin_w=margin)
    return results


def print_table(results):
    cols = ("all", "loaded_steady", "heavy_steady", "lt260_steady", "transition", "solo")
    print(f"\n{'card':5} {'leaders':9} {'':6} | " + " | ".join(f"{c[:13]:>13} n/MAE/bias" for c in cols))
    for me, r in results.items():
        ld = "+".join(b[5:7] for b in r["leaders"])
        for ph in ("before", "after"):
            cells = []
            for c in cols:
                s = r[ph].get(c)
                cells.append(f"{s['n']:6}/{s['mae']:5.1f}/{s['bias']:+6.1f}" if s else f"{'-':>24}")
            print(f"{me[5:7]:5} {ld:9} {ph:6} | " + " | ".join(cells))
        print(f"        samples: {r['tags']}  ground truth: {'INA3221 via /dev/i2c (bypassed card)' if r['bypassed'] else 'NVML'}")
        print("        (err = est_ema - actual; *_steady excludes |dP/dt| > max and solo; margin from p1 of est_ema - EMA(actual) on loaded_steady)")
        for k, v in r["notes"].items(): print(f"        {k}: {v}")
        sp = r["spike"]
        for k in ("transition", "solo"):
            if sp[k]: print(f"        spike[{k}] (not used for the margin): n={sp[k]['n']} p1={sp[k]['p1']} min={sp[k]['min']} max={sp[k]['max']}")
        print(f"        recommended_target_w = {r['profile']['recommended_target_w']} (safety margin {r['safety_margin_w']})")


def apply_twin(doc, results, a):
    """Derive a sensorless card's target (and Candidate-K static deltas) from its live-calibrated twin (E1 <- 81)."""
    if not a.twin or "=" not in a.twin: return None
    src, dst = (gov.norm_bdf(x) for x in a.twin.split("=", 1))
    if src not in results or dst in results or dst not in doc["cards"]: return None
    m = results[src]["safety_margin_w"]
    if m is None: return None
    lo, hi = (float(x) for x in a.twin_clamp.split(","))
    margin = max(m + a.twin_extra, a.twin_min_margin)
    tgt = round(min(hi, max(lo, 300.0 - margin)), 1)
    p = jcopy(doc["cards"][dst]); prior = p.get("recommended_target_w")
    p["recommended_target_w"] = tgt
    sp = results[src]["profile"]; bdelta = None
    if results[src].get("bypassed") and sp.get("bypass"):                    # Candidate-K static offsets: same firmware
        bdelta = {k: round(sp["bypass"][k] - sp[k], 3) for k in ("p8_idle_w", "p0_idle_delta_w") if k in sp["bypass"]}
        p["bypass"] = dict(p.get("bypass", {}), **{k: round(p[k] + v, 3) for k, v in bdelta.items()})
    cal = p.setdefault("calibration", {})
    note = dict(src=src, src_live_margin_w=m, safety_margin_w=round(margin, 2), prior_target_w=prior, target_w=tgt,
                bypass_static_delta=bdelta, src_bypassed=results[src].get("bypassed", False),
                rule=f"max(src_margin+{a.twin_extra}, {a.twin_min_margin}) clamped to [{lo}, {hi}]", time=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    cal["safety_margin_w"] = round(margin, 2); cal.setdefault("twin_runs", []).append(note)
    doc["cards"][dst] = p
    return note


def save_doc(path, doc):
    if os.path.exists(path):
        bak = f"{path}.bak-{time.strftime('%Y%m%d-%H%M%S')}"; shutil.copy2(path, bak); print(f"backup: {bak}")
    out = {k: v for k, v in doc.items() if not k.startswith("_")}
    tmp = path + ".tmp"
    with open(tmp, "w") as fh: json.dump(out, fh, indent=1)
    fh = os.open(tmp, os.O_RDONLY); os.fsync(fh); os.close(fh)
    os.replace(tmp, path); print(f"wrote {path} (revision {doc.get('revision')})")


def write_profiles(path, doc, results, meta):
    for me, r in results.items():
        p = r["profile"]; cal = p.setdefault("calibration", {}); runs = cal.setdefault("live_runs", [])
        runs.append(dict(meta, leaders=r["leaders"], bypassed=r["bypassed"], tags=r["tags"], before=r["before"], after=r["after"],
                         spike=r["spike"], notes=r["notes"], safety_margin_w=r["safety_margin_w"]))
        cal["source"] = "historical+live" + ("+i2c-bypass" if r["bypassed"] else ""); cal["last_live"] = meta["time"]
        if r["safety_margin_w"] is not None: cal["safety_margin_w"] = r["safety_margin_w"]
        doc["cards"][me] = p
    doc["revision"] = time.strftime("%Y%m%dT%H%M%S") + ("-live-i2c" if any(r["bypassed"] for r in results.values()) else "-live")
    doc["schema"] = "cmp-card-profiles/v3.1"
    save_doc(path, doc)


def upgrade_v31(doc):
    """Add v3.1 keys (never overwrites existing values). Returns list of changes."""
    ch = []
    if "ina3221" not in doc:
        doc["ina3221"] = dict(gov.INA_DEFAULT, addr="0x40", port=2,
                              fit="4 cards, 36..310 W, 570 steady samples vs NVML; W = gain*sum(Vbus*Vshunt/shunt_ohm)+offset_w; "
                                  "LOCO MAE 1.6-2.8 W (naive 5 mOhm + 1.55 W: +1.2 W idle, -3..-6 W at 300 W)")
        ch.append("doc.ina3221")
    for b, p in doc["cards"].items():
        if "heavy_gate" not in p: p["heavy_gate"] = dict(gov.HEAVY_GATE_DEFAULT); ch.append(f"{b[5:7]}.heavy_gate")
        hb = p.setdefault("heavy_boost", {})
        for x in p.get("peer_scale", {}):
            if x not in hb: hb[x] = default_boost(doc["cards"], b, x); ch.append(f"{b[5:7]}.heavy_boost[{x[5:7]}]={hb[x]}")
        p.setdefault("calibration", {}).setdefault("heavy_boost_source", V31_PROVENANCE)
    if ch: doc["schema"] = "cmp-card-profiles/v3.1"
    return ch


# ------------------------------------------------------------------ governor trace summary (closed-loop audit)
def summarize_gov_trace(path, phases_path=None, target=None):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    rows = [r for r in rows if "est_ema" in r]
    ph = []
    if phases_path:
        ph = [json.loads(l) for l in open(phases_path) if l.strip()]; ph = [p for p in ph if "phase" in p]
    def tag(t):
        for p in ph:
            if p["t_start"] <= t < p["t_end"]: return p["phase"]
        return "all"
    groups = {}
    for r in rows: groups.setdefault(tag(r["t"]), []).append(r)
    print(f"{'phase':16} {'n':>5} {'actual mean/max':>16} {'est mean':>9} {'err MAE/bias':>13} {'err p1':>7} {'ceil min':>8} {'solo':>5} {'src':>5}")
    for name, rs in groups.items():
        a = [r["actual_w"] for r in rs if r.get("actual_w") is not None]; e = [r["err_w"] for r in rs if r.get("err_w") is not None]
        es = [r["est_ema"] for r in rs]; srcs = {r.get("actual_src") for r in rs if r.get("actual_src")}
        s = stats(e)
        print(f"{name:16} {len(rs):5} {(sum(a)/len(a) if a else float('nan')):7.1f}/{(max(a) if a else float('nan')):7.1f} "
              f"{sum(es)/len(es):9.1f} {(s['mae'] if s else float('nan')):6.1f}/{(s['bias'] if s else float('nan')):+6.1f} "
              f"{(s['p1'] if s else float('nan')):7.1f} {min(r['ceiling'] for r in rs):8} {sum(1 for r in rs if r.get('solo')):5} {','.join(sorted(srcs)) or '-':>5}")
    if target:
        over = [r for r in rows if r.get("actual_w") is not None and r["actual_w"] > target]
        print(f"ticks with actual > target {target}: {len(over)} ({len(over) * 0.05:.2f} s); actual > 300 W: "
              f"{sum(1 for r in rows if (r.get('actual_w') or 0) > 300)} ticks")
    solo = [r for r in rows if r.get("solo")]
    if solo:
        t0 = solo[0]["t"]; pre = [r for r in rows if t0 - 1.0 <= r["t"] < t0]
        print(f"solo: first flag at t={t0:.2f}; actual peak in [-1 s, +2 s]: "
              f"{max((r['actual_w'] or 0) for r in rows if t0 - 1.0 <= r['t'] <= t0 + 2.0):.1f} W; ceiling at flag {solo[0]['ceiling']}")
    return 0


def builtin_load_proc(doc, t0, include=()):
    try: import torch  # noqa: F401
    except ImportError: raise SystemExit("torch not importable on host: use --load-cmd (e.g. docker ... python3 -) or --print-load-script")
    nv = gov.Nvml(); uuids = []
    nv.nv.nvmlDeviceGetUUID.argtypes = [nv.H, gov.ctypes.c_char_p, gov.ctypes.c_uint]
    for b in doc["cards"]:
        try:
            h = nv.handle(b)
            if nv.power(h, b) < BYPASS_W and b not in include: continue   # never load a sensorless card unguarded
            buf = gov.ctypes.create_string_buffer(96); nv.ck(nv.nv.nvmlDeviceGetUUID(h, buf, 96), "uuid"); uuids.append(buf.value.decode())
        except gov.NvmlError: pass
    if not uuids: raise SystemExit("no healthy CMP cards found")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(uuids))   # profile CMP cards only -> other GPUs invisible
    return subprocess.Popen([sys.executable, "-c", LOAD_SCRIPT, str(t0)], env=env)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cards", default="", help="comma list of TARGET BDFs; default: --bypassed-card if given, else all healthy")
    ap.add_argument("--profiles", default=None, help="card_profiles.json (default: $PROFILES_PATH or next to script)")
    ap.add_argument("--duration", type=float, default=75.0)
    ap.add_argument("--period", type=float, default=0.05)
    ap.add_argument("--load-cmd", default="")
    ap.add_argument("--builtin-load", action="store_true")
    ap.add_argument("--print-load-script", action="store_true")
    ap.add_argument("--trace-out", default="")
    ap.add_argument("--from-trace", default="")
    ap.add_argument("--i2c-ground-truth", action="store_true", help="read --bypassed-card watts from its INA3221 over /dev/i2c")
    ap.add_argument("--bypassed-card", default="", help="comma list of BDFs booted on Candidate-K (NVML 1.55 W); needs --i2c-ground-truth")
    ap.add_argument("--guard-w", type=float, default=295.0, help="i2c power guard on the bypassed card (emulated PMU cap); 0 = off (unsafe)")
    ap.add_argument("--max-dpdt", type=float, default=80.0, help="W/s: samples above are 'transition' (excluded from the fit/margin)")
    ap.add_argument("--dpdt-window", type=float, default=0.5, help="seconds, centred window for dP/dt")
    ap.add_argument("--max-spike", type=float, default=25.0, help="W: |P - window median| above this is also 'transition' (0 = off)")
    ap.add_argument("--blend", type=float, default=0.5, help="weight of the live estimate vs prior (statics, peer_scale)")
    ap.add_argument("--blend-boost", type=float, default=0.7, help="weight of the live estimate vs prior for heavy_boost")
    ap.add_argument("--max-static-shift", type=float, default=4.0, help="max W change of p8/p0 per run")
    ap.add_argument("--max-scale-shift", type=float, default=0.08, help="max change of peer_scale per run")
    ap.add_argument("--max-boost-shift", type=float, default=0.12, help="max change of heavy_boost per run")
    ap.add_argument("--min-idle", type=int, default=40, help="min idle ticks (0.05 s) to touch static terms")
    ap.add_argument("--min-loaded", type=int, default=200, help="min steady non-heavy loaded ticks to touch peer_scale")
    ap.add_argument("--min-heavy", type=int, default=60, help="min steady heavy (leader at cap) ticks to touch heavy_boost")
    ap.add_argument("--twin", default=os.environ.get("CAL_TWIN", ""),
                    help="SRC=DST, e.g. 0000:81:00.0=0000:E1:00.0: when SRC is calibrated live and DST is not (sensorless twin "
                         "with a similar SM count), set DST "
                         "safety_margin_w = max(SRC margin + --twin-extra, --twin-min-margin) and target clamped to --twin-clamp "
                         "(+ Candidate-K static deltas when SRC was a bypassed card); '' = off")
    ap.add_argument("--twin-extra", type=float, default=3.0)
    ap.add_argument("--twin-min-margin", type=float, default=18.0)
    ap.add_argument("--twin-clamp", default="272,283")
    ap.add_argument("--upgrade-v31", action="store_true", help="add v3.1 keys to --profiles and exit")
    ap.add_argument("--summarize-gov-trace", default="", help="governor --trace-file to summarise (closed-loop audit)")
    ap.add_argument("--phases", default="", help="multilevel_load phase file for --summarize-gov-trace")
    ap.add_argument("--target-w", type=float, default=None, help="target for --summarize-gov-trace overshoot count")
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    if a.print_load_script: print(LOAD_SCRIPT); return 0
    if a.summarize_gov_trace: return summarize_gov_trace(a.summarize_gov_trace, a.phases or None, a.target_w)
    doc = gov.load_profiles(a.profiles)
    path = doc["_path"]
    if a.upgrade_v31:
        ch = upgrade_v31(doc); print("\n".join(ch) or "already v3.1")
        if ch and not a.no_write: save_doc(path, doc)
        return 0
    added = upgrade_v31(doc)                                      # in-memory: heavy_boost priors for the fit
    if added: print(f"(profile had no v3.1 keys; using defaults for {len(added)} entries)")
    bypassed = [gov.norm_bdf(b) for b in a.bypassed_card.split(",") if b.strip()]
    if bypassed and not a.i2c_ground_truth and not a.from_trace: raise SystemExit("--bypassed-card needs --i2c-ground-truth")
    if a.from_trace:
        samples, hdr = load_trace(a.from_trace)
        if not bypassed: bypassed = [gov.norm_bdf(b) for b in hdr.get("bypassed", [])]
        src = dict(kind="trace", file=a.from_trace, header=hdr or None)
    else:
        inas, guards, info = {}, {}, {}
        nv = gov.Nvml() if bypassed else None
        try:
            for b in bypassed:
                h = nv.handle(b); pn = nv.power(h, b)
                if pn >= gov.BYPASS_SELF_W:
                    raise SystemExit(f"{b}: NVML reads {pn:.1f} W -> not bypassed; calibrate it as a normal healthy card")
                ina = gov.Ina3221(b, cal=gov.ina_cal(doc, doc["cards"].get(b)))
                try: info[b] = ina.open(verify=True)
                except OSError as e: raise SystemExit(f"{b}: INA3221 not readable over /dev/i2c: {e}")
                w = ina.read(); print(f"{b}: INA3221 {info[b]['dev']} mfr {info[b]['mfr']} -> {w and round(w, 1)} W (NVML {pn:.2f} W)")
                if w is None or not (20.0 <= w <= 120.0): raise SystemExit(f"{b}: implausible idle reading {w} W - refusing")
                inas[b] = ina
                if a.guard_w > 0: guards[b] = I2cGuard(nv, h, a.guard_w)
                else: print(f"!! {b}: --guard-w 0: NO power brake on this card during the load", file=sys.stderr)
            proc = None; t0 = time.time() + 5
            if a.builtin_load: proc = builtin_load_proc(doc, t0, include=list(guards))
            elif a.load_cmd: proc = subprocess.Popen(a.load_cmd, shell=True)
            print(f"sampling {len(doc['cards'])} CMP cards every {a.period}s for <= {a.duration}s ...", flush=True)
            hdr = dict(version=VERSION, bypassed=bypassed, i2c=info, guard_w=a.guard_w if guards else None, time=time.time())
            try: samples = sample_live(list(doc["cards"]), a.duration, a.period, proc, a.trace_out or None, inas, guards, hdr)
            finally:
                if proc is not None and proc.poll() is None: proc.terminate()
        finally:
            for g in guards.values(): g.stop()
            for i in inas.values(): i.close()
        src = dict(kind="live", load=("builtin" if a.builtin_load else a.load_cmd or "external"), trace=a.trace_out or None,
                   bypassed=bypassed, i2c=info or None, guard_w=a.guard_w if bypassed else None)
        if bypassed:
            for b, g in guards.items(): print(f"guard {b}: max {g.max_w:.1f} W, {g.trips} trip ticks, final ceiling {g.ceiling}")
    targets = [gov.norm_bdf(b) for b in a.cards.split(",") if b.strip()] or bypassed or [b for b in doc["cards"] if healthy(samples, b)]
    print(f"{len(samples)} samples, targets {targets}, bypassed {bypassed or '-'}")
    results = run_fit(doc, samples, targets, a, tuple(bypassed))
    if not results: print("nothing calibrated"); return 2
    print_table(results)
    twin = apply_twin(doc, results, a)
    if twin: print(f"\ntwin target: {twin}")
    meta = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), version=VERSION, samples=len(samples), period=a.period, blend=a.blend,
                max_dpdt=a.max_dpdt, source=src)
    if a.no_write: print("\n--no-write: profiles unchanged")
    else: write_profiles(path, doc, results, meta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
