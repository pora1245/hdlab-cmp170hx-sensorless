#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
r"""Live fine-tuning of card_profiles.json for the v3 sensorless governor (pure stdlib + ctypes NVML).

Samples every CMP card (the BDFs in card_profiles.json) every 0.05 s while a workload runs, computes the
governor's own estimate (cmp_sensorless_governor.estimate, EMA_S smoothing) for each TARGET card from the other healthy
cards, compares with that card's real sensor, fine-tunes p8_idle_w, p0_idle_delta_w and peer_scale with a
bounded blend toward the historical prior (never overfits one workload), recomputes recommended_target_w,
writes card_profiles.json atomically (with a timestamped backup) and prints a before/after table.

Target cards must have a LIVE sensor (actual > 10 W), e.g. the healthy cards before you reboot into the
bypass: --cards 0000:81:00.0,0000:A1:00.0,0000:C1:00.0
After the sensorless card is physically repaired (booted WITHOUT the bypass):  --cards 0000:E1:00.0
Twin rule: a sensorless card cannot be measured, so its target is derived from a healthy card with a
similar SM count (--twin SRC=DST, e.g. a 128-SM healthy card for a 126-SM sensorless card).

Workload options (only the CMP BDFs listed in the profile file are sampled; other GPUs are never touched):
  --load-cmd "<shell>"   spawn any command (e.g. docker run ... <torch image> python3 - ...) and sample until it exits
  --builtin-load         run the embedded multi-level PyTorch load on the healthy CMP cards (needs torch on host)
  --print-load-script    print the embedded load script (pipe into a container: ... python3 - <t0>)
  (none)                 just sample for --duration seconds while you run the load yourself
Offline: --from-trace samples.jsonl re-fits from a recorded sample file (--trace-out writes one).

Examples
  sudo python3 calibrate_card_profiles.py --cards 0000:81:00.0,0000:A1:00.0,0000:C1:00.0 --duration 75 \
       --load-cmd "docker run --rm -i ... python3 - \$(( $(date +%s) + 5 ))" --trace-out /tmp/cal.jsonl
  sudo python3 calibrate_card_profiles.py --cards 0000:E1:00.0 --builtin-load
  python3 calibrate_card_profiles.py --from-trace cal.jsonl --cards 0000:81:00.0 --no-write
"""
import argparse, json, math, os, shutil, signal, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cmp_sensorless_governor as gov                           # noqa: E402  (same estimator as production)

BYPASS_W = 10.0
SCALE_BOUNDS = (0.85, 1.20)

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
    return dict(n=n, mae=round(sum(map(abs, e)) / n, 2), bias=round(sum(e) / n, 2), p1=round(q(e, .01), 2), p99=round(q(e, .99), 2))


# ------------------------------------------------------------------ sampling
def sample_live(bdfs, duration, period, proc=None, trace_out=None):
    nv = gov.Nvml(); hs = {}
    for b in bdfs:
        try: hs[b] = nv.handle(b)
        except gov.NvmlError as e: print(f"skip {b}: {e}", file=sys.stderr)
    out = []; fh = open(trace_out, "w") if trace_out else None
    t_end = time.monotonic() + duration; stop = [False]
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__(0, True))
    while not stop[0] and time.monotonic() < t_end:
        t0 = time.monotonic(); rec = dict(t=round(time.time(), 3), cards={})
        for b, h in hs.items():
            try:
                u, um = nv.util(h); T = nv.temp(h)
                rec["cards"][b] = dict(P=round(nv.power(h, b), 2), f=nv.sm(h), T=T, u=u, umem=um, hbm=nv.hbm(h, b, T))
            except gov.NvmlError as e:
                rec["cards"][b] = None
        out.append(rec)
        if fh: fh.write(json.dumps(rec) + "\n")
        if proc is not None and proc.poll() is not None:          # load finished: keep a 2 s tail, then stop
            t_end = min(t_end, time.monotonic() + 2.0); proc = None
        time.sleep(max(0.0, period - (time.monotonic() - t0)))
    if fh: fh.close()
    return out


def load_trace(path):
    with open(path) as fh:
        return [json.loads(l) for l in fh if l.strip()]


# ------------------------------------------------------------------ evaluation / fit
def healthy(samples, b):
    v = [r["cards"].get(b) for r in samples if r["cards"].get(b)]
    return len(v) > 10 and sorted(x["P"] for x in v)[len(v) // 2] >= BYPASS_W


def errors(cards, me, leaders, samples, ema_s=gov.EMA_S):
    """est_ema - actual (as logged by the governor) for all / loaded (util>20) samples, plus the matched-smoothing
    error est_ema - EMA(actual) on loaded samples (both seen through the same EMA_S window) used for the target."""
    ema = act = None; t_last = None; ea, el, es = [], [], []
    for r in samples:
        c = r["cards"]; s = c.get(me)
        if not s or any(not c.get(b) for b in leaders): ema = None; continue
        lo = {b: c[b] for b in leaders}
        _, cp, _, _ = gov.estimate(cards, me, s, lo)
        dt = 0.05 if t_last is None else max(1e-3, min(1.0, r["t"] - t_last)); t_last = r["t"]
        k = min(1.0, dt / ema_s)
        if ema is None: ema, act = cp, s["P"]
        else: ema += k * (cp - ema); act += k * (s["P"] - act)
        e = ema - s["P"]; ea.append(e)
        if s["u"] > 20: el.append(e); es.append(ema - act)
    return ea, el, es


def bounded(prior, live, blend, max_shift, lo=-1e9, hi=1e9):
    v = prior + max(-max_shift, min(max_shift, blend * (live - prior)))
    return min(hi, max(lo, v))


def refit(cards, me, leaders, samples, a):
    """Return (new_profile, notes). Bounded blend toward prior."""
    prof = json.loads(json.dumps(cards[me])); notes = {}
    allidle = [r["cards"] for r in samples if all(r["cards"].get(b) and r["cards"][b]["u"] == 0 for b in [me] + leaders)]
    p8 = [c[me] for c in allidle if c[me]["f"] <= prof.get("p0_mhz_threshold", 420)]
    p0 = [c[me] for c in allidle if c[me]["f"] > prof.get("p0_mhz_threshold", 420)]
    if len(p8) >= a.min_idle:
        r = sorted(x["P"] - gov.p_static(prof, x["T"], x["f"]) for x in p8); off = r[len(r) // 2]
        new = bounded(prof["p8_idle_w"], prof["p8_idle_w"] + off, a.blend, a.max_static_shift)
        notes["p8_idle_w"] = dict(prior=prof["p8_idle_w"], live=round(prof["p8_idle_w"] + off, 3), new=round(new, 3), n=len(p8))
        prof["p8_idle_w"] = round(new, 3)
    else: notes["p8_idle_w"] = dict(kept=prof["p8_idle_w"], reason=f"only {len(p8)} P8-idle samples")
    if len(p0) >= a.min_idle:
        r = sorted(x["P"] - gov.p_static(prof, x["T"], x["f"]) for x in p0); off = r[len(r) // 2]
        new = bounded(prof["p0_idle_delta_w"], prof["p0_idle_delta_w"] + off, a.blend, a.max_static_shift, 0.0, 30.0)
        notes["p0_idle_delta_w"] = dict(prior=prof["p0_idle_delta_w"], live=round(prof["p0_idle_delta_w"] + off, 3), new=round(new, 3), n=len(p0))
        prof["p0_idle_delta_w"] = round(new, 3)
    else: notes["p0_idle_delta_w"] = dict(kept=prof["p0_idle_delta_w"], reason=f"only {len(p0)} P0-idle samples")
    for b in leaders:
        xs, ys = [], []
        unit = json.loads(json.dumps(prof)); unit["peer_scale"] = {b: 1.0}
        for r in samples:
            c = r["cards"]; s = c.get(me); lo = c.get(b)
            if not s or not lo or (s["u"] <= 0 and lo["u"] <= 0): continue
            xs.append(gov.peer_dyn(unit, cards.get(b, prof), b, s, lo)); ys.append(s["P"] - gov.p_static(prof, s["T"], s["f"]))
        pr = prof["peer_scale"].get(b, 1.0)
        if len(xs) >= a.min_loaded and sum(x * x for x in xs) > 0:
            live = sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs)
            new = bounded(pr, live, a.blend, a.max_scale_shift, *SCALE_BOUNDS)
            notes[f"peer_scale[{b[5:7]}]"] = dict(prior=pr, live=round(live, 4), new=round(new, 4), n=len(xs))
            prof["peer_scale"][b] = round(new, 4)
        else: notes[f"peer_scale[{b[5:7]}]"] = dict(kept=pr, reason=f"only {len(xs)} loaded samples")
    return prof, notes


def target_from(el, prior):
    if len(el) < 200: return prior, None
    p1 = q(el, .01); margin = max(15.0, abs(min(0.0, p1)))
    return round(min(285.0, max(265.0, 300.0 - margin)), 1), round(margin, 2)


def run_fit(doc, samples, targets, a):
    cards = doc["cards"]; present = [b for b in cards if healthy(samples, b)]
    rows, results = [], {}
    for me in targets:
        if me not in cards: print(f"!! {me}: no profile"); continue
        if me not in present: print(f"!! {me}: no live sensor (bypassed/absent) -> cannot calibrate"); continue
        leaders = [b for b in present if b != me]
        if len(leaders) < 1: print(f"!! {me}: no healthy leaders"); continue
        b_all, b_load, b_sm = errors(cards, me, leaders, samples)
        prof, notes = refit(cards, me, leaders, samples, a)
        trial = dict(cards); trial[me] = prof
        a_all, a_load, a_sm = errors(trial, me, leaders, samples)
        tgt, margin = target_from(a_sm, prof.get("recommended_target_w", 280.0))
        prof["recommended_target_w"] = tgt
        results[me] = dict(profile=prof, notes=notes, leaders=leaders, before=dict(all=stats(b_all), loaded=stats(b_load), loaded_smoothed=stats(b_sm)),
                           after=dict(all=stats(a_all), loaded=stats(a_load), loaded_smoothed=stats(a_sm)), safety_margin_w=margin)
    return results


def print_table(results):
    print(f"\n{'card':5} {'leaders':12} {'':6} | {'n':>6} {'MAE':>6} {'bias':>6} {'p1':>7} {'p99':>6} | {'nLoad':>6} {'MAE':>6} {'bias':>6} {'p1':>7} {'p99':>6} | {'p1_sm':>7}")
    for me, r in results.items():
        ld = "+".join(b[5:7] for b in r["leaders"])
        for ph in ("before", "after"):
            z = dict(n=0, mae=0, bias=0, p1=0, p99=0)
            s1, s2, s3 = r[ph]["all"] or z, r[ph]["loaded"] or z, r[ph]["loaded_smoothed"] or z
            print(f"{me[5:7]:5} {ld:12} {ph:6} | {s1['n']:6} {s1['mae']:6.2f} {s1['bias']:6.2f} {s1['p1']:7.2f} {s1['p99']:6.2f} | "
                  f"{s2['n']:6} {s2['mae']:6.2f} {s2['bias']:6.2f} {s2['p1']:7.2f} {s2['p99']:6.2f} | {s3['p1']:7.2f}")
        print("        (err = est_ema - actual_w; p1_sm = est_ema - EMA(actual) on loaded samples -> recommended_target_w)")
        for k, v in r["notes"].items(): print(f"        {k}: {v}")
        print(f"        recommended_target_w = {r['profile']['recommended_target_w']} (safety margin {r['safety_margin_w']})")


def apply_twin(doc, results, a):
    """Derive a sensorless card's target from its live-calibrated twin (e.g. E1 <- 81). Returns note or None."""
    if not a.twin or "=" not in a.twin: return None
    src, dst = (gov.norm_bdf(x) for x in a.twin.split("=", 1))
    if src not in results or dst in results or dst not in doc["cards"]: return None
    m = results[src]["safety_margin_w"]
    if m is None: return None
    lo, hi = (float(x) for x in a.twin_clamp.split(","))
    margin = max(m + a.twin_extra, a.twin_min_margin)
    tgt = round(min(hi, max(lo, 300.0 - margin)), 1)
    p = json.loads(json.dumps(doc["cards"][dst])); prior = p.get("recommended_target_w")
    p["recommended_target_w"] = tgt
    cal = p.setdefault("calibration", {})
    note = dict(src=src, src_live_margin_w=m, safety_margin_w=round(margin, 2), prior_target_w=prior, target_w=tgt,
                rule=f"max(src_margin+{a.twin_extra}, {a.twin_min_margin}) clamped to [{lo}, {hi}]", time=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    cal["safety_margin_w"] = round(margin, 2); cal.setdefault("twin_runs", []).append(note)
    doc["cards"][dst] = p
    return note


def write_profiles(path, doc, results, meta):
    if os.path.exists(path):
        bak = f"{path}.bak-{time.strftime('%Y%m%d-%H%M%S')}"; shutil.copy2(path, bak); print(f"backup: {bak}")
    for me, r in results.items():
        p = r["profile"]; cal = p.setdefault("calibration", {}); runs = cal.setdefault("live_runs", [])
        runs.append(dict(meta, leaders=r["leaders"], before=r["before"], after=r["after"], notes=r["notes"], safety_margin_w=r["safety_margin_w"]))
        cal["source"] = "historical+live"; cal["last_live"] = meta["time"]
        if r["safety_margin_w"] is not None: cal["safety_margin_w"] = r["safety_margin_w"]
        doc["cards"][me] = p
    doc["revision"] = time.strftime("%Y%m%dT%H%M%S") + "-live"
    out = {k: v for k, v in doc.items() if not k.startswith("_")}
    tmp = path + ".tmp"
    with open(tmp, "w") as fh: json.dump(out, fh, indent=1)
    fh = os.open(tmp, os.O_RDONLY); os.fsync(fh); os.close(fh)
    os.replace(tmp, path); print(f"wrote {path} (revision {doc['revision']})")


def builtin_load_proc(doc, t0):
    try: import torch  # noqa: F401
    except ImportError: raise SystemExit("torch not importable on host: use --load-cmd (e.g. docker ... python3 -) or --print-load-script")
    nv = gov.Nvml(); uuids = []
    nv.nv.nvmlDeviceGetUUID.argtypes = [nv.H, gov.ctypes.c_char_p, gov.ctypes.c_uint]
    for b in doc["cards"]:
        try:
            h = nv.handle(b)
            if nv.power(h, b) < BYPASS_W: continue                # never load a sensorless card unguarded
            buf = gov.ctypes.create_string_buffer(96); nv.ck(nv.nv.nvmlDeviceGetUUID(h, buf, 96), "uuid"); uuids.append(buf.value.decode())
        except gov.NvmlError: pass
    if not uuids: raise SystemExit("no healthy CMP cards found")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(uuids))   # profile CMP cards only -> other GPUs invisible
    return subprocess.Popen([sys.executable, "-c", LOAD_SCRIPT, str(t0)], env=env)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cards", default="", help="comma list of TARGET BDFs (must have live sensors); default: all healthy")
    ap.add_argument("--profiles", default=None, help="card_profiles.json (default: $PROFILES_PATH or next to script)")
    ap.add_argument("--duration", type=float, default=75.0)
    ap.add_argument("--period", type=float, default=0.05)
    ap.add_argument("--load-cmd", default="")
    ap.add_argument("--builtin-load", action="store_true")
    ap.add_argument("--print-load-script", action="store_true")
    ap.add_argument("--trace-out", default="")
    ap.add_argument("--from-trace", default="")
    ap.add_argument("--blend", type=float, default=0.5, help="weight of the live estimate vs historical prior (0..1)")
    ap.add_argument("--max-static-shift", type=float, default=4.0, help="max W change of p8/p0 per run")
    ap.add_argument("--max-scale-shift", type=float, default=0.08, help="max change of peer_scale per run")
    ap.add_argument("--min-idle", type=int, default=40, help="min idle ticks (0.05 s) to touch static terms")
    ap.add_argument("--min-loaded", type=int, default=200, help="min loaded ticks to touch peer_scale")
    ap.add_argument("--twin", default=os.environ.get("CAL_TWIN", ""),
                    help="SRC=DST, e.g. 0000:81:00.0=0000:E1:00.0: when SRC is calibrated live and DST is not (sensorless twin "
                         "with a similar SM count), set DST "
                         "safety_margin_w = max(SRC margin + --twin-extra, --twin-min-margin) and target clamped to --twin-clamp; '' = off")
    ap.add_argument("--twin-extra", type=float, default=3.0)
    ap.add_argument("--twin-min-margin", type=float, default=18.0)
    ap.add_argument("--twin-clamp", default="272,283")
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    if a.print_load_script: print(LOAD_SCRIPT); return 0
    doc = gov.load_profiles(a.profiles)
    path = doc["_path"]
    if a.from_trace:
        samples = load_trace(a.from_trace); src = dict(kind="trace", file=a.from_trace)
    else:
        proc = None; t0 = time.time() + 5
        if a.builtin_load: proc = builtin_load_proc(doc, t0)
        elif a.load_cmd: proc = subprocess.Popen(a.load_cmd, shell=True)
        print(f"sampling {len(doc['cards'])} CMP cards every {a.period}s for <= {a.duration}s ...", flush=True)
        try: samples = sample_live(list(doc["cards"]), a.duration, a.period, proc, a.trace_out or None)
        finally:
            if proc is not None and proc.poll() is None: proc.terminate()
        src = dict(kind="live", load=("builtin" if a.builtin_load else a.load_cmd or "external"), trace=a.trace_out or None)
    targets = [gov.norm_bdf(b) for b in a.cards.split(",") if b.strip()] or [b for b in doc["cards"] if healthy(samples, b)]
    print(f"{len(samples)} samples, targets {targets}")
    results = run_fit(doc, samples, targets, a)
    if not results: print("nothing calibrated"); return 2
    print_table(results)
    twin = apply_twin(doc, results, a)
    if twin: print(f"\ntwin target: {twin}")
    meta = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), samples=len(samples), period=a.period, blend=a.blend, source=src)
    if a.no_write: print("\n--no-write: profiles unchanged")
    else: write_profiles(path, doc, results, meta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
