#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Multi-phase synchronized (+ optional solo) PyTorch load for calibrating / validating the sensorless governor.

Runs the same wall-clock-aligned phase plan on every visible GPU, so power changes happen at the same moment
on all cards (like tensor-parallel inference). Needs PyTorch with CUDA; the host itself may not have torch,
so the script also works when piped into a container: `... python3 - <args> < multilevel_load.py`.

Restrict the GPUs it may touch with CUDA_VISIBLE_DEVICES / docker --gpus (UUIDs or indices). Use
CUDA_DEVICE_ORDER=PCI_BUS_ID if you pass indices. --gpus additionally filters by PCI BDF and the script
refuses to run if a visible device is not in that list.

Phases (seconds):
  sync : p8_idle 6 | p0_idle 6 | copy 8 (HBM-bound) | gemm_med 8 (duty 45%) | gemm_med2 6 (duty 70%)
         | gemm_heavy 12 (bf16 8192^3, ~300 W on a CMP 170HX) | idle_tail 4
  solo : solo_pre_idle 3 | solo_heavy 5 (ONLY --solo-bdf runs) | solo_post_idle 4
Phase markers are printed as JSON lines on stdout.

!!! Use only on cards whose sensors are live, or on a sensorless card while the governor is ACTIVE.
!!! For calibration use mode "sync" only: solo phases are transients and pollute the coefficient fit.

Examples
  # host with torch, three healthy cards, start in 5 s
  python3 multilevel_load.py --start-in 5 --mode sync --gpus 0000:81:00.0,0000:A1:00.0,0000:C1:00.0
  # inside a container (positional legacy form: <start_epoch> <solo_bdf> <sync|solo|both>)
  docker run --rm -i --ipc=host --gpus '"device=GPU-xxxx,GPU-yyyy,GPU-zzzz"' --entrypoint python3 <torch-image> \\
      - $(( $(date +%s) + 8 )) 0000:81:00.0 both < governor/multilevel_load.py
"""
import argparse
import json
import sys
import threading
import time

SYNC = [("p8_idle", 6), ("p0_idle", 6), ("copy", 8), ("gemm_med", 8), ("gemm_med2", 6), ("gemm_heavy", 12), ("idle_tail", 4)]
SOLO = [("solo_pre_idle", 3), ("solo_heavy", 5), ("solo_post_idle", 4)]
DUTY = {"gemm_med": 0.45, "gemm_med2": 0.70}
IDLE = ("p8_idle", "solo_pre_idle", "solo_post_idle", "idle_tail")


def norm_bdf(b):
    b = str(b).strip().upper()
    if b.count(":") == 2 and len(b.split(":")[0]) == 8:
        b = b[4:]
    if b.count(":") == 1:
        b = "0000:" + b
    return b


def bdf_of(torch, dev):
    p = torch.cuda.get_device_properties(dev)
    bus = getattr(p, "pci_bus_id", None)
    if isinstance(bus, int):
        return "%04X:%02X:%02X.0" % (getattr(p, "pci_domain_id", 0), bus, getattr(p, "pci_device_id", 0))
    return norm_bdf(bus)


def work(torch, dev, t0, solo_bdf, mode, bdf):
    torch.cuda.set_device(dev)
    a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    b = torch.randn_like(a)
    x = torch.empty(1 << 30, dtype=torch.uint8, device="cuda")
    y = torch.empty_like(x)
    tiny = torch.zeros(1, device="cuda")
    while time.time() < t0:
        time.sleep(0.01)
    plan = (SYNC if mode in ("sync", "both") else []) + (SOLO if mode in ("solo", "both") else [])
    start = t0
    for name, dur in plan:
        end = start + dur
        if dev == 0:
            print(json.dumps({"phase": name, "t_start": round(start, 3), "t_end": round(end, 3)}), flush=True)
        runner = name != "solo_heavy" or bdf == solo_bdf
        while time.time() < end:
            if name in IDLE or not runner:
                time.sleep(0.05)
                continue
            if name == "p0_idle":
                tiny.add_(1); torch.cuda.synchronize(); time.sleep(0.05)       # keeps context/P0, ~no load
                continue
            if name == "copy":
                y.copy_(x); torch.cuda.synchronize()
                continue
            duty = DUTY.get(name, 1.0)
            t1 = time.time()
            torch.mm(a, b); torch.cuda.synchronize()
            if duty < 1.0:   # per-kernel duty control (ms scale): steady mid-level power, no beating vs the 100 ms sensor
                time.sleep((time.time() - t1) * (1.0 - duty) / duty)
        start = end


def parse():
    if len(sys.argv) >= 4 and sys.argv[3] in ("sync", "solo", "both") and not sys.argv[1].startswith("-"):
        return argparse.Namespace(start=float(sys.argv[1]), solo_bdf=sys.argv[2], mode=sys.argv[3], gpus="", start_in=None)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=float, default=None, help="wall-clock epoch at which phase 1 starts (sync across processes)")
    ap.add_argument("--start-in", type=float, default=None, help="start N seconds from now (default 5)")
    ap.add_argument("--mode", choices=("sync", "solo", "both"), default="sync")
    ap.add_argument("--solo-bdf", default="", help="BDF that runs alone in the solo phase (mode solo/both)")
    ap.add_argument("--gpus", default="", help="comma list of allowed BDFs; refuse if any other device is visible")
    a = ap.parse_args()
    if a.start is None:
        a.start = time.time() + (a.start_in if a.start_in is not None else 5.0)
    return a


def main():
    a = parse()
    import torch
    n = torch.cuda.device_count()
    bdfs = [bdf_of(torch, d) for d in range(n)]
    solo = norm_bdf(a.solo_bdf) if a.solo_bdf else ""
    print(json.dumps({"devices": bdfs, "t0": a.start, "solo": solo, "mode": a.mode}), flush=True)
    if n < 1:
        sys.exit("no CUDA device visible")
    if a.gpus:
        allowed = {norm_bdf(x) for x in a.gpus.split(",") if x.strip()}
        bad = [b for b in bdfs if b not in allowed]
        if bad:
            sys.exit(f"refusing: visible devices {bad} are not in --gpus {sorted(allowed)}")
    if a.mode in ("solo", "both") and solo not in bdfs:
        sys.exit(f"--solo-bdf {solo or '(empty)'} is not among the visible devices {bdfs}")
    ts = [threading.Thread(target=work, args=(torch, d, a.start, solo, a.mode, bdfs[d])) for d in range(n)]
    for t in ts:
        t.start()          # threads, not processes: CUDA cannot be forked and stdin-fed scripts cannot spawn
    for t in ts:
        t.join()


if __name__ == "__main__":
    main()
