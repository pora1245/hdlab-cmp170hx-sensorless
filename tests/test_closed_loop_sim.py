# SPDX-License-Identifier: Apache-2.0
"""Closed-loop simulation of governor/cmp_sensorless_governor.py with a fake NVML (no GPU needed).

The real govern() loop runs (50 ms ticks, real wall clock, ~5.5 s per scenario) against a simple physical
card model: P = static(T, f) + 255 W * (f / 1095 MHz)^1.9 while busy. The follower obeys the clock lock
the governor writes, exactly like nvmlDeviceSetGpuLockedClocks would make it.

  A  sensorless follower (reads a dummy 1.55 W), three healthy leaders, TP4 lockstep burst
  B  follower with a LIVE sensor (pre-reboot validation): actual_w/err_w logged but never used for
     control; LEADERS=auto must drop the absent card
  C  solo load on the follower while all leaders idle (worst-case envelope + debounce)
  D  a leader GPU is lost mid-run -> fail-safe clock + KILL_CMD after KILL_AFTER_S
"""
import contextlib
import importlib
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOV_DIR = os.path.join(ROOT, "governor")
sys.path.insert(0, GOV_DIR)
PROFILES = os.path.join(GOV_DIR, "card_profiles.example.json")
SENSORLESS, TWIN, LOST = "0000:E1:00.0", "0000:81:00.0", "0000:C1:00.0"


def physics(f, heavy, T=55.0):
    static = 29.0 + 0.27 * T + (8.4 if f > 420 else 0)
    return static + (255.0 * (f / 1095.0) ** 1.9 if heavy else 0.0)


class FakeNvml:
    scenario = "A"
    t0 = None
    ceiling = {}
    writes = []
    truth = []

    def __init__(self):
        FakeNvml.t0 = FakeNvml.t0 or time.monotonic()

    def phase(self):
        t = time.monotonic() - FakeNvml.t0
        if FakeNvml.scenario == "C":
            return ("solo" if 1.0 <= t < 4.0 else "idle"), t
        return ("heavy" if 1.0 <= t < 4.0 else "idle"), t

    def _err(self, msg):
        from cmp_sensorless_governor import NvmlError
        return NvmlError(msg)

    def handle(self, bdf):
        if FakeNvml.scenario == "B" and bdf == SENSORLESS:
            raise self._err("handle: Not Found (6)")
        if FakeNvml.scenario == "D" and bdf == LOST and self.phase()[1] > 2.0:
            raise self._err("handle: GPU lost (15)")
        return bdf

    def _state(self, b):
        ph, t = self.phase()
        fol = os.environ["FOLLOWER"]
        if b == fol:
            busy = ph in ("heavy", "solo")
            f = min(self.ceiling.get(b, 1470), 1470) if busy else 210
            P = physics(f, busy, 55 if busy else 35)
            FakeNvml.truth.append((t, f, P))
            if FakeNvml.scenario in ("A", "C", "D"):
                P = 1.55                                  # bypassed sensor: dummy reading
            return dict(P=P, f=f, T=50 if busy else 35, u=100 if busy else 0)
        heavy = ph == "heavy"
        if FakeNvml.scenario == "D" and b == LOST and t > 2.0:
            raise self._err("GPU lost")
        return dict(P=300.0 if heavy else 40.0, f=1095 if heavy else 210, T=55 if heavy else 35, u=100 if heavy else 0)

    def sm(self, h): return self._state(h)["f"]
    def temp(self, h): return self._state(h)["T"]
    def limit(self, h): return 300.0

    def util(self, h):
        s = self._state(h)
        return s["u"], 40 if s["u"] else 0

    def power(self, h, key): return self._state(h)["P"]
    def hbm(self, h, key, core): return float(core) + 3

    def set_lock(self, h, lo, hi):
        self.ceiling[h] = hi
        FakeNvml.writes.append((round(time.monotonic() - FakeNvml.t0, 2), hi))

    def reset_lock(self, h): self.ceiling.pop(h, None)


def run(scenario, follower, tmpdir, dur=5.5):
    env = dict(FOLLOWER=follower, LEADERS="auto", PROFILES_PATH=PROFILES, STATE_FILE="", LOG_EVERY="1",
               KILL_CMD="true", KILL_AFTER_S="1.0", TARGET_W="auto", EXPECT_LEADERS="")
    saved = {k: os.environ.get(k) for k in env}
    saved_argv = sys.argv
    os.environ.update(env)
    trace = os.path.join(tmpdir, f"trace_{scenario}.jsonl")
    sys.argv = ["cmp_sensorless_governor.py", "--trace-file", trace]
    try:
        import cmp_sensorless_governor as gov
        gov = importlib.reload(gov)                       # re-read the environment
        FakeNvml.scenario, FakeNvml.t0, FakeNvml.ceiling, FakeNvml.writes, FakeNvml.truth = scenario, None, {}, [], []
        gov.Nvml = FakeNvml
        gov.stop = False
        timer = threading.Timer(dur, lambda: setattr(gov, "stop", True))
        timer.start()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            try:
                gov.govern()
            except SystemExit:
                pass
        timer.cancel()
    finally:
        sys.argv = saved_argv
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    logs = [json.loads(l) for l in buf.getvalue().splitlines() if l.startswith("{")]
    rows = []
    if os.path.exists(trace):
        with open(trace) as fh:
            rows = [json.loads(l) for l in fh if l.strip()]
    heavy = [P for t, f, P in FakeNvml.truth if 1.6 <= t < 4.0]   # after the first 0.6 s of the burst
    return dict(logs=logs, rows=rows, heavy=heavy, writes=list(FakeNvml.writes))


class ClosedLoopSimTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.res = {sc: run(sc, fol, cls.tmp.name) for sc, fol in
                   (("A", SENSORLESS), ("B", TWIN), ("C", SENSORLESS), ("D", SENSORLESS))}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_a_sensorless_burst_capped(self):
        A = self.res["A"]
        start = next(l for l in A["logs"] if l["ev"] == "start")
        self.assertEqual(start["target_src"], "auto")
        self.assertEqual(start["target_w"], 280.7)                    # example profile, sensorless card (twin rule)
        self.assertTrue(A["heavy"] and max(A["heavy"]) <= 300.0, f"true power {max(A['heavy']):.1f} W")
        self.assertTrue(all(r["actual_w"] is None for r in A["rows"]), "bypassed card logs actual_w=null")

    def test_a_open_ceiling_when_idle(self):
        A = self.res["A"]
        self.assertTrue(any(r["ceiling"] == 1470 for r in A["rows"][-10:]), "re-opens after the burst")
        self.assertGreater(len([1 for r in A["rows"] if r["ceiling"] == 1470 and r["u"] == 0]), 10)
        self.assertLess(len(A["writes"]), len(A["rows"]) / 2, "lock written on change only, not every tick")

    def test_b_audit_only_and_auto_leaders(self):
        B = self.res["B"]
        self.assertTrue(any(r["actual_w"] for r in B["rows"]), "live sensor is logged")
        self.assertTrue(all(abs(r["err_w"] - (r["est_ema"] - r["actual_w"])) < 0.02 for r in B["rows"] if r["actual_w"]),
                        "err_w = est_ema - actual_w")
        start = next(l for l in B["logs"] if l["ev"] == "start")
        self.assertIn(SENSORLESS, start["dropped"], "absent card dropped by LEADERS=auto")

    def test_c_solo_clamp(self):
        C = self.res["C"]
        self.assertTrue(any(r["solo"] for r in C["rows"]), "solo mode engaged")
        self.assertTrue(C["heavy"] and max(C["heavy"]) <= 300.0, f"solo true power {max(C['heavy']):.1f} W")

    def test_d_failsafe_and_kill(self):
        D = self.res["D"]
        self.assertTrue(any(l["ev"] == "failsafe" for l in D["logs"]), "fail-safe engaged")
        self.assertTrue(any(l["ev"] == "kill" for l in D["logs"]), "KILL_CMD fired")
        fs = [l["ceiling"] for l in D["logs"] if l["ev"] == "failsafe"]
        self.assertTrue(all(c <= 600 for c in fs), f"fail-safe ceilings {fs[:5]}")


class SelfTest(unittest.TestCase):
    def test_builtin_self_test(self):
        import subprocess
        out = subprocess.run([sys.executable, os.path.join(GOV_DIR, "cmp_sensorless_governor.py"), "--self-test"],
                             capture_output=True, text=True, env=dict(os.environ, PROFILES_PATH=PROFILES), timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        res = json.loads(out.stdout.strip().splitlines()[-1])
        self.assertTrue(res["ok"])
        self.assertGreaterEqual(res["checks"], 115)


if __name__ == "__main__":
    unittest.main()
