# SPDX-License-Identifier: Apache-2.0
"""v3.1 features, offline (no GPU, no /dev/i2c):

  * --i2c-ground-truth in the real govern() loop: a bypassed follower's INA3221 watts are logged as actual_w
    (actual_src "i2c"), I2C errors give null rows and never crash, a missing adapter leaves the governor running,
    and a follower whose own sensor is live never touches /dev/i2c
  * calibrate_card_profiles.py --bypassed-card pipeline on a synthetic 3-card trace: Candidate-K statics go to
    profile["bypass"], healthy statics stay untouched, heavy_boost is fitted at the cap, the twin step copies the
    static offsets; the i2c power guard holds a toy card at its limit and fails safe on I2C loss
  * profiles without v3.1 keys give exactly the v3.0 estimate
"""
import contextlib, importlib, io, json, math, os, sys, tempfile, threading, time, types, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOV_DIR = os.path.join(ROOT, "governor")
sys.path.insert(0, GOV_DIR); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
PROFILES = os.path.join(GOV_DIR, "card_profiles.example.json")
import test_closed_loop_sim as sim                      # noqa: E402  (FakeNvml + physics)

SENSORLESS, TWIN = sim.SENSORLESS, sim.TWIN


class FakeIna:
    """Stands in for gov.Ina3221: returns the fake follower's true power; gaps every 7th read and for 2.0-2.5 s."""
    n = 0; opened = 0
    def __init__(self, bdf, cal=None, **kw): self.ms = None; self.last_err = None
    def open(self, verify=True):
        FakeIna.opened += 1
        return dict(bdf=bdf_norm(SENSORLESS), bus=15, dev="/dev/i2c-15", addr="0x40", mfr="0x5449", die="0x3220", refresh_ticks=10, cal={})
    def read(self):
        FakeIna.n += 1; t = time.monotonic() - sim.FakeNvml.t0
        if FakeIna.n % 7 == 0 or 2.0 <= t < 2.5: self.last_err = "OSError(121)"; return None
        self.ms = 8.4; return sim.FakeNvml.truth[-1][2] if sim.FakeNvml.truth else None
    def close(self): pass


class DeadIna(FakeIna):
    def open(self, verify=True): raise OSError("no 'NVIDIA i2c adapter 2' for this card")


def bdf_norm(b): return b


def run_i2c(scenario, follower, ina_cls, tmpdir, i2c_on=True, dur=5.5):
    env = dict(FOLLOWER=follower, LEADERS="auto", PROFILES_PATH=PROFILES, STATE_FILE="", LOG_EVERY="1",
               KILL_CMD="true", KILL_AFTER_S="1.0", TARGET_W="auto", EXPECT_LEADERS="", I2C_GROUND_TRUTH="1" if i2c_on else "0")
    saved = {k: os.environ.get(k) for k in env}; saved_argv = sys.argv
    os.environ.update(env)
    trace = os.path.join(tmpdir, f"trace_i2c_{scenario}_{ina_cls.__name__}.jsonl")
    sys.argv = ["cmp_sensorless_governor.py", "--trace-file", trace]
    try:
        import cmp_sensorless_governor as gov
        gov = importlib.reload(gov)
        sim.FakeNvml.scenario, sim.FakeNvml.t0, sim.FakeNvml.ceiling, sim.FakeNvml.writes, sim.FakeNvml.truth = scenario, None, {}, [], []
        gov.Nvml = sim.FakeNvml; gov.Ina3221 = ina_cls; gov.stop = False
        FakeIna.n = 0; FakeIna.opened = 0
        timer = threading.Timer(dur, lambda: setattr(gov, "stop", True)); timer.start()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            try: gov.govern()
            except SystemExit: pass
        timer.cancel()
    finally:
        sys.argv = saved_argv
        for k, v in saved.items():
            if v is None: os.environ.pop(k, None)
            else: os.environ[k] = v
    logs = [json.loads(l) for l in buf.getvalue().splitlines() if l.startswith("{")]
    rows = []
    if os.path.exists(trace):
        with open(trace) as fh: rows = [json.loads(l) for l in fh if l.strip()]
    heavy = [P for t, f, P in sim.FakeNvml.truth if 1.6 <= t < 4.0]
    return dict(logs=logs, rows=rows, heavy=heavy, start=next(l for l in logs if l["ev"] == "start"), opened=FakeIna.opened)


class I2cAuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.E = run_i2c("A", SENSORLESS, FakeIna, cls.tmp.name)          # bypassed follower, flaky I2C
        cls.F = run_i2c("A", SENSORLESS, DeadIna, cls.tmp.name)          # adapter missing
        cls.G = run_i2c("B", TWIN, FakeIna, cls.tmp.name)                # follower with a live sensor

    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def test_audit_rows_and_graceful_errors(self):
        E = self.E
        self.assertEqual(E["start"]["i2c"]["state"], "on")
        aud = [r for r in E["rows"] if r["actual_src"] == "i2c" and r["actual_w"] is not None]
        self.assertGreater(len(aud), 50)
        self.assertTrue(any(r["actual_w"] is None for r in E["rows"]), "I2C errors -> null rows")
        self.assertFalse(any(l["ev"] == "crash" for l in E["logs"]))
        self.assertTrue(E["heavy"] and max(E["heavy"]) <= 300.0, "control unaffected by the audit")
        self.assertTrue(any("i2c_ok" in l for l in E["logs"] if l["ev"] == "tick"))

    def test_missing_adapter(self):
        F = self.F
        self.assertEqual(F["start"]["i2c"]["state"], "unavailable")
        self.assertTrue(all(r["actual_w"] is None for r in F["rows"]) and len(F["rows"]) > 50)
        self.assertTrue(max(F["heavy"]) <= 300.0)

    def test_live_sensor_never_touches_i2c(self):
        G = self.G
        self.assertEqual(G["start"]["i2c"]["state"], "skipped")
        self.assertEqual(G["opened"], 0)
        self.assertTrue(all(r["actual_src"] in ("nvml", None) for r in G["rows"]))


class BypassCalibrationTest(unittest.TestCase):
    """Synthetic 3-card trace: two healthy leaders (NVML) + one bypassed card whose truth comes from 'INA3221'."""
    def setUp(self):
        import cmp_sensorless_governor as gov; import calibrate_card_profiles as cal
        self.gov, self.cal = importlib.reload(gov), importlib.reload(cal)
        self.doc = gov.load_profiles(PROFILES); self.cal.upgrade_v31(self.doc)

    def synth(self, me, leaders, extra_idle_w=1.5, boost=1.10):
        cards = self.doc["cards"]; t = 1000.0; out = []
        phases = [("idle", 6, 0.0, 1140), ("copy", 8, 0.55, 1470), ("heavy", 12, 1.0, None), ("idle2", 6, 0.0, 1140)]
        for name, dur, load, fl in phases:
            for i in range(int(dur / 0.05)):
                t += 0.05; rec = dict(t=round(t, 3), cards={})
                for b in leaders:
                    f = fl if fl else 1125
                    T = 55.0 if load else 40.0
                    P = self.gov.p_static(cards[b], T, f) + (300.0 - self.gov.p_static(cards[b], T, f)) * load * (1.0 if name == "heavy" else 0.72)
                    rec["cards"][b] = dict(P=round(P, 2), f=f, T=T, u=100 if load else 0, umem=40 if load else 0, hbm=T + 5, lim=300.0)
                f = fl if fl else 1060; T = 55.0 if load else 40.0
                lo = {b: rec["cards"][b] for b in leaders}
                ps = self.gov.p_static(cards[me], T, f) + (0.0 if load else extra_idle_w)
                dyn = sum(max(0.0, lo[b]["P"] - self.gov.p_static(cards[b], lo[b]["T"], lo[b]["f"])) * cards[me]["peer_scale"].get(b, 1.0)
                          * (boost if name == "heavy" else 1.0) * (f / lo[b]["f"]) ** cards[me]["dvfs_gamma"] for b in leaders) / len(leaders) if load else 0.0
                rec["cards"][me] = dict(P=round(ps + dyn, 2), P_nvml=1.55, src="i2c", f=f, T=T, u=100 if load else 0, umem=40 if load else 0, hbm=T + 5, lim=300.0)
                out.append(rec)
        return out

    def args(self, **kw):
        a = dict(max_dpdt=80.0, dpdt_window=0.5, max_spike=25.0, blend=0.5, blend_boost=0.7, max_static_shift=4.0, max_scale_shift=0.08,
                 max_boost_shift=0.12, min_idle=40, min_loaded=100, min_heavy=60, twin="0000:81:00.0=0000:E1:00.0",
                 twin_extra=3.0, twin_min_margin=18.0, twin_clamp="272,283")
        a.update(kw); return types.SimpleNamespace(**a)

    def test_bypass_fit_and_twin(self):
        me, leaders = "0000:81:00.0", ["0000:A1:00.0", "0000:C1:00.0"]
        samples = self.synth(me, leaders)
        healthy_before = {k: self.doc["cards"][me][k] for k in ("p8_idle_w", "p0_idle_delta_w")}
        res = self.cal.run_fit(self.doc, samples, [me], self.args(), bypassed=(me,))
        r = res[me]; p = r["profile"]
        self.assertTrue(r["bypassed"]); self.assertEqual(r["leaders"], leaders)
        self.assertEqual({k: p[k] for k in healthy_before}, healthy_before, "healthy statics untouched")
        self.assertIn("bypass", p); self.assertGreater(p["bypass"]["p0_idle_delta_w"], healthy_before["p0_idle_delta_w"], "+1.5 W idle seen")
        for b in leaders: self.assertIn(f"heavy_boost[{b[5:7]}]", r["notes"])
        for b in leaders:
            n = r["notes"][f"heavy_boost[{b[5:7]}]"]
            self.assertTrue("new" in n and n["n"] >= 60 and 0.75 <= n["new"] <= 1.35, f"heavy_boost fitted at the cap: {n}")
        self.assertLess(abs(r["after"]["heavy_steady"]["bias"]), 3.0)
        tw = self.cal.apply_twin(self.doc, res, self.args())
        self.assertIsNotNone(tw); self.assertTrue(272.0 <= tw["target_w"] <= 283.0)
        self.assertIn("bypass", self.doc["cards"]["0000:E1:00.0"], "twin copies Candidate-K static offsets")

    def test_i2c_guard(self):
        writes = []
        class NV:
            def reset_lock(self, h): writes.append("reset")
        g = self.cal.I2cGuard(NV(), None, 295.0, write=lambda hi: writes.append(hi))
        P = lambda f: 45 + 330 * (f / 1470.0) ** 1.7
        for _ in range(60): f = min(1470, g.ceiling); g.update(P(f), f)
        self.assertLessEqual(P(min(1470, g.ceiling)), 296.0); self.assertGreaterEqual(g.ceiling, 1150)
        for _ in range(12): g.update(60.0, 1140)
        self.assertEqual(g.ceiling, 1470, "re-opens once the load is gone")
        for _ in range(3): g.update(None, 1140)
        self.assertLessEqual(g.ceiling, 600, "I2C loss -> fail-safe clock")
        self.assertIn("abort", [g.update(None, 1140) for _ in range(40)])
        g.stop(); self.assertEqual(writes[-1], "reset")


class BackwardCompatTest(unittest.TestCase):
    def test_v30_profile_identical(self):
        import cmp_sensorless_governor as gov
        doc = gov.load_profiles(PROFILES); cards = json.loads(json.dumps(doc["cards"]))
        for p in cards.values():
            for k in ("heavy_boost", "heavy_gate", "bypass"): p.pop(k, None)
        me = SENSORLESS; L = [b for b in cards if b != me]
        for lo_f, lo_p in ((1125, 299.0), (1470, 250.0), (210, 40.0)):
            lo = {b: dict(P=lo_p, f=lo_f, T=55, u=100 if lo_p > 60 else 0, umem=0, lim=300.0) for b in L}
            s = dict(f=1060, T=55, u=100)
            prof = cards[me]; ps = prof["p8_idle_w"] + prof["leak_w_per_c"] * 55 + prof["p0_idle_delta_w"]
            num = den = 0.0
            for b in L:
                pb = cards[b]; psb = pb["p8_idle_w"] + pb["leak_w_per_c"] * 55 + (pb["p0_idle_delta_w"] if lo_f > 420 else 0)
                r = min(2.5, max(0.2, 1060 / lo_f)); w = prof["peer_weight"][b]
                num += w * max(0.0, lo_p - psb) * prof["peer_scale"][b] * r ** prof["dvfs_gamma"]; den += w
            self.assertAlmostEqual(gov.estimate(cards, me, s, lo, self_bypassed=True)[1], ps + num / den, places=9)


if __name__ == "__main__":
    unittest.main()
