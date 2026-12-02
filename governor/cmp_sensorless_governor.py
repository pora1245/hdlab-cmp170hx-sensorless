#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""cmp-sensorless-governor v3.1 -- calibrated multi-sensor power governor for an NVIDIA CMP 170HX (GA100)
whose INA3221 power sensor (PMU I2C port 2, address 0x40) is dead and which was booted with the
VBIOS "Candidate K" sensor bypass (see tools/build_vbios_overrides.py).

Why: with the bypass the card no longer hits NVIDIA Xid 62 / "PMU halted" / RmInitAdapter failed
(0x62:0x40:2130), and Candidate K removes the "SW Power Cap 210 MHz" lock -- but the card's own PMU
now sees a dummy ~1.55 W and CANNOT enforce its power limit. This host process does it instead.

The follower card (dead INA3221 sensor bus, booted with the sensor bypass) cannot enforce its own
power limit: its PMU sees a dummy ~1.55 W. In TP4 all cards run the same kernels at the same time,
so the healthy leaders' live sensors stand in for its load, through a per-card calibrated model
(card_profiles.json, fitted on historical 4-card data and refined live by calibrate_card_profiles.py):

  P_static(c)    = p8_idle_w + leak_w_per_c*T_core + (p0_idle_delta_w if sm_mhz > 420)
  dyn_from_b     = max(0, P_b - P_static(b)) * peer_scale[b] * (f_self/f_b)**dvfs_gamma
                   (0 when self is truly idle: u_gpu==0 and f_self<=300 while u_gpu_b>20)
  est_coupled    = P_static(self) + sum(peer_weight[b]*dyn_from_b) / sum(peer_weight[b])
  est_solo       = P_static(self) + solo_dyn_w_at_ref*(f_self/solo_ref_mhz)**solo_gamma
                   used (max with coupled) after SOLO_DEBOUNCE_S (0.15 s) of "self busy, every leader idle"
  est_ema        = EMA(est_raw, EMA_S)

Control (TARGET_W = auto -> follower profile recommended_target_w, or explicit number):
  est_ema <= target and no thermal trim -> open ceiling MAX_MHZ (no idle lock, 0 ms boost latency)
  est_ema >  target -> f_cap = f_self*((target-ps)/(est_raw-ps))**(1/gamma) (15 MHz grid), drop at once, never
                       raise while est_ema > target; FAST_TRIP: est_raw > target+60 W acts the same tick (no EMA lag);
                       rises <= RISE_MHZ/tick and never above the model solution; jump to MAX_MHZ after
                       JUMP_TICKS ticks with est_ema AND the model's prediction at MAX_MHZ < target - JUMP_MARGIN_W.
  Thermal stage 1  relative (slot-calibrated vs peers) warn sustained 5 s at T>=50 C -> +30 MHz/s trim
  Thermal stage 2  T>=76 C or HBM>=82 C or relative >= warn+hard_delta -> +90 MHz/s trim, immediate
                   (trim decays 30 MHz/s once 1.5 C below warn, 120 MHz/s while idle / below 50 C)
  Stage 3 failsafe T>=85 C or HBM>=90 C or leader limit > LEADER_MAX_LIMIT_W or NVML error/stale/no
                   leaders -> min(current, FAILSAFE_MHZ) (never raises); KILL_CMD after KILL_AFTER_S.

v3.1 additions (all backwards compatible: a v3.0 card_profiles.json gives bit-identical estimates):
  * heavy-load boost: dyn_from_b *= heavy_boost[b] ** w_b, w_b = gate(leader b power-capped AND clock-depressed)
      w_b = clamp((P_b-(lim_b-p_lo_below))/(p_lo_below-p_hi_below)) * clamp((f_hi-f_b)/(f_hi-f_lo))
    At a shared 300 W cap a card's clock reflects its SM count / V-F bin, which the (f ratio)^gamma term misreads as
    a power difference (81: est 266 vs actual 299 W under dense GEMM). heavy_boost[b] (~SM ratio, fitted live) only
    acts when the leader sits at its cap below ~1300 MHz, so decode/serving (leaders ~1470 MHz) is untouched.
  * bypass statics: profile "bypass": {p8_idle_w, p0_idle_delta_w, leak_w_per_c} replace the healthy static terms of
    the FOLLOWER while its own sensor is bypassed (Candidate-K firmware, no p8 override / 210 MHz floor).
  * --i2c-ground-truth / I2C_GROUND_TRUTH=1 (OFF by default): when the follower is bypassed (NVML < 5 W) read its
    INA3221 (0x40 on "NVIDIA i2c adapter 2 at <bus>:00.0") directly: shunt regs every tick, bus-voltage regs every
    I2C_BUS_REFRESH_TICKS. W = gain * sum(V_bus*V_shunt/shunt_ohm) + offset_w (fit vs NVML on 4 cards: gain 1.0221, offset
    -0.623 W). AUDIT ONLY (actual_w/err_w, actual_src="i2c"); any OSError -> actual_w null, never a crash.
    Optional test-boot interlock I2C_FAILSAFE_W (default 0 = off): i2c W above it for I2C_FAILSAFE_S -> fail-safe
    clock (only ever lowers; not part of the estimator or the target math).

Ground-truth audit: if the follower's own sensor reads real power (> 10 W) it is ONLY logged
(actual_w, err_w = est_ema - actual_w), never used in control. Bypassed (< 5 W) -> actual_w: null (or i2c, above).

Modes: (default) govern | --dry-run (log only, no clock writes) | --failsafe (one-shot lock, ExecStopPost)
       | --reset-clocks (nvmlDeviceResetGpuLockedClocks on FOLLOWER, exit) | --self-test (offline asserts)
       | --trace-file <path> (50 ms JSONL samples) | --i2c-ground-truth | --i2c-probe (read INA3221 once, exit)
Pure Python 3 stdlib + ctypes(libnvidia-ml.so.1). Importable without NVML (estimator reused by the
fitting / calibration tools).

Environment (all optional except FOLLOWER; see systemd/cmp-sensorless-governor.default):
  FOLLOWER=0000:E1:00.0        BDF of the sensorless card (required)
  LEADERS=auto|bdf,bdf,...     healthy cards whose live sensors stand in for the follower's load
  EXPECT_LEADERS=3             refuse to start unless exactly this many usable leaders were found
  PROFILES_PATH=...            card_profiles.json (default /opt/cmp-sensorless-governor/card_profiles.json)
  TARGET_W=auto|<watts>        auto = recommended_target_w of the follower profile
  SOLO_DEBOUNCE_S=0.15  SOLO_DT_C=3  LEADER_MAX_LIMIT_W=305  FAILSAFE_MHZ=600  MAX_MHZ=1470  KILL_CMD="<shell>"
  I2C_GROUND_TRUTH=0|1         (= --i2c-ground-truth) audit-only INA3221 read of a bypassed follower whose I2C bus
                               still works (test boots of healthy cards); never on a card with a dead sensor bus
  I2C_FAILSAFE_W=0             optional test-boot interlock (0 = off)
"""
import collections, ctypes, json, math, os, re, signal, socket, subprocess, sys, time

E = os.environ.get
VERSION = "v3.1"
EXAMPLE_PROFILES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "card_profiles.example.json")
FOLLOWER = E("FOLLOWER", "").strip().upper()
LEADERS_ENV = E("LEADERS", "auto").strip()
EXPECT_LEADERS = E("EXPECT_LEADERS", "").strip()
MIN_LEADERS = int(E("MIN_LEADERS", "2"))
PROFILES_PATH = E("PROFILES_PATH", "/opt/cmp-sensorless-governor/card_profiles.json")
TARGET_ENV = E("TARGET_W", "auto").strip()
LEADER_MAX_LIMIT_W = float(E("LEADER_MAX_LIMIT_W", "305"))
LEADER_BYPASS_W = float(E("LEADER_BYPASS_W", "10"))      # a real CMP never reads < ~36 W, bypassed dummy = 1.55 W
PERIOD = float(E("PERIOD", "0.05"))
STALE_S = float(E("STALE_S", "0.25"))
MIN_MHZ = int(E("MIN_MHZ", "210"))
MAX_MHZ = int(E("MAX_MHZ", "1470"))
FAILSAFE_MHZ = int(E("FAILSAFE_MHZ", "600"))
RISE_MHZ = int(E("RISE_MHZ", "120"))
JUMP_MARGIN_W = float(E("JUMP_MARGIN_W", "25"))
JUMP_TICKS = int(E("JUMP_TICKS", "4"))
RISE_HYST_W = float(E("RISE_HYST_W", "4"))               # rise only toward target - this (no 15 MHz chatter)
FAST_TRIP_W = float(E("FAST_TRIP_W", "60"))              # raw est > target + this -> act this tick (skip EMA lag)
EMA_S = float(E("EMA_S", "0.35"))
LOCK_REFRESH_S = float(E("LOCK_REFRESH_S", "5"))
SOLO_LEADER_W = float(E("SOLO_LEADER_W", "68"))
SOLO_LEADER_UTIL = float(E("SOLO_LEADER_UTIL", "5"))
SOLO_SELF_UTIL = float(E("SOLO_SELF_UTIL", "25"))
SOLO_SELF_MEM_UTIL = float(E("SOLO_SELF_MEM_UTIL", "15"))
SOLO_SELF_MHZ = float(E("SOLO_SELF_MHZ", "500"))
SOLO_DEBOUNCE_S = float(E("SOLO_DEBOUNCE_S", "0.15"))   # 3 ticks; TP4 lockstep skew is < 5 ms -> no false solo
SOLO_DT_C = float(E("SOLO_DT_C", "3"))                   # v3.1 thermal-step solo trigger (0 = off)
SOLO_DT_WIN_S = float(E("SOLO_DT_WIN_S", "0.35"))
SOLO_DT_HOLD_S = float(E("SOLO_DT_HOLD_S", "1.0"))
REL_SUSTAIN_S = float(E("REL_SUSTAIN_S", "5"))
REL_MIN_CORE_C = float(E("REL_MIN_CORE_C", "50"))
REL_TRIM_MHZ_S = float(E("REL_TRIM_MHZ_S", "30"))
REL_DECAY_BELOW_C = float(E("REL_DECAY_BELOW_C", "1.5"))
HARD_TRIM_MHZ_S = float(E("HARD_TRIM_MHZ_S", "90"))
IDLE_DECAY_MHZ_S = float(E("IDLE_DECAY_MHZ_S", "120"))  # trim decay while self idle / below REL_MIN_CORE_C
TEMP_HARD_C = float(E("TEMP_HARD_C", "76"))
HBM_HARD_C = float(E("HBM_HARD_C", "82"))
TEMP_FAIL_C = float(E("TEMP_FAIL_C", "85"))
HBM_FAIL_C = float(E("HBM_FAIL_C", "90"))
TRIM_FLOOR_MHZ = int(E("TRIM_FLOOR_MHZ", "600"))
FRATIO_MIN, FRATIO_MAX = 0.2, 2.5
KILL_AFTER_S = float(E("KILL_AFTER_S", "5"))
KILL_CMD = E("KILL_CMD", "")
LOG_EVERY = float(E("LOG_EVERY", "10"))
STATE = E("STATE_FILE", "/run/cmp-sensorless-governor.ceiling")
DEFAULT_TARGET_W = 280.0
P0_MHZ = 420
BYPASS_SELF_W = float(E("BYPASS_SELF_W", "5"))           # follower NVML power below this = sensor bypassed
I2C_PORT = int(E("I2C_PORT", "2"))
I2C_ADDR = int(E("I2C_ADDR", "0x40"), 0)
I2C_BUS_REFRESH_TICKS = int(E("I2C_BUS_REFRESH_TICKS", "10"))
I2C_FAILSAFE_W = float(E("I2C_FAILSAFE_W", "0"))          # 0 = off (default). test-boot interlock, only lowers
I2C_FAILSAFE_S = float(E("I2C_FAILSAFE_S", "0.3"))
# INA3221 -> board watts. Verified against NVML on 4 cards (36..310 W, 570 steady samples): gain 1.0221, offset -0.623 W
# (= effective 4.89 mOhm). The naive 5 mOhm + 1.55 W reads +1.2 W at idle and -3..-6 W at 300 W.
INA_DEFAULT = dict(shunt_ohm=0.005, gain=1.0221, offset_w=-0.623)
# heavy-load gate defaults (leader at its power cap AND clock depressed below ~1300 MHz)
HEAVY_GATE_DEFAULT = dict(f_hi=1300.0, f_lo=1180.0, p_lo_below=50.0, p_hi_below=15.0)
STATIC_KEYS = ("p8_idle_w", "leak_w_per_c", "p0_idle_delta_w", "p0_mhz_threshold")


def _argval(flag):
    if flag in sys.argv:
        i = sys.argv.index(flag)
        if i + 1 < len(sys.argv): return sys.argv[i + 1]
    for a in sys.argv:
        if a.startswith(flag + "="): return a.split("=", 1)[1]
    return None


DRY = "--dry-run" in sys.argv
TRACE_FILE = _argval("--trace-file") or E("TRACE_FILE", "")
I2C_GT = "--i2c-ground-truth" in sys.argv or E("I2C_GROUND_TRUTH", "0").strip().lower() in ("1", "true", "yes", "on")


def log(**kw):
    kw["t"] = round(time.time(), 3); print(json.dumps(kw), flush=True)


# ------------------------------------------------------------------ profiles + estimator (pure)
def norm_bdf(b):
    b = b.strip().upper()
    if b.count(":") == 2 and len(b.split(":")[0]) == 8: b = b[4:]       # 00000000:81:00.0 -> 0000:81:00.0
    return b


def load_profiles(path=None):
    cands = [path or PROFILES_PATH, os.path.join(os.path.dirname(os.path.abspath(__file__)), "card_profiles.json")]
    for p in cands:
        if p and os.path.exists(p):
            with open(p) as fh: doc = json.load(fh)
            doc["cards"] = {norm_bdf(k): v for k, v in doc["cards"].items()}
            doc["_path"] = p
            return doc
    raise FileNotFoundError(f"card_profiles.json not found in {cands}")


def p_static(prof, T, f, bypass=False):
    """Static power. bypass=True (the follower itself, sensor bypassed) uses the profile's optional "bypass" statics
    (Candidate-K firmware: no p8 override, 210 MHz floor) for any key present there, else the healthy terms."""
    bp = prof.get("bypass") if bypass else None
    if bp: prof = dict(prof, **{k: v for k, v in bp.items() if k in STATIC_KEYS})
    return prof["p8_idle_w"] + prof["leak_w_per_c"] * T + (prof["p0_idle_delta_w"] if f > prof.get("p0_mhz_threshold", P0_MHZ) else 0.0)


def heavy_weight(gate, lo):
    """0..1: how firmly leader obs `lo` sits at its power cap with a depressed clock (dense-compute regime)."""
    lim = float(lo.get("lim") or 300.0)
    plb = float(gate.get("p_lo_below", 50.0)); phb = float(gate.get("p_hi_below", 15.0))
    wp = (lo["P"] - (lim - plb)) / max(1e-6, plb - phb)
    fh = float(gate.get("f_hi", 1300.0)); fl = float(gate.get("f_lo", 1180.0))
    wf = (fh - lo["f"]) / max(1e-6, fh - fl)
    return min(1.0, max(0.0, wp)) * min(1.0, max(0.0, wf))


def heavy_factor(prof, peer, lo):
    hb = prof.get("heavy_boost")
    if not hb or peer not in hb: return 1.0
    w = heavy_weight(prof.get("heavy_gate") or HEAVY_GATE_DEFAULT, lo)
    return float(hb[peer]) ** w if w > 0 else 1.0


def peer_dyn(prof, peer_prof, peer, s, lo):
    """Dynamic power of `self` (obs s) predicted from one leader `peer` (obs lo)."""
    if s["u"] <= 0 and s["f"] <= 300 and lo["u"] > 20: return 0.0           # self truly idle
    d = max(0.0, lo["P"] - p_static(peer_prof, lo["T"], lo["f"]))
    r = min(FRATIO_MAX, max(FRATIO_MIN, max(s["f"], 1.0) / max(lo["f"], 1.0)))
    return d * prof["peer_scale"].get(peer, 1.0) * heavy_factor(prof, peer, lo) * r ** prof["dvfs_gamma"]


def estimate(cards, me, s, leaders, self_bypassed=False):
    """cards: {bdf: profile}; me: follower bdf; s: dict(f,T,u[,umem]); leaders: {bdf: dict(P,f,T,u[,lim])}.
    Returns (ps, est_coupled, est_solo, per_peer)."""
    prof = cards[me]; ps = p_static(prof, s["T"], s["f"], self_bypassed)
    num = den = 0.0; per = {}
    for b, lo in leaders.items():
        pp = cards.get(b, prof)
        dyn = peer_dyn(prof, pp, b, s, lo); w = prof["peer_weight"].get(b, 1.0 / max(1, len(leaders)))
        per[b] = ps + dyn; num += w * dyn; den += w
    coupled = ps + (num / den if den > 0 else 0.0)
    solo = ps + prof["solo_dyn_w_at_ref"] * (max(s["f"], 1.0) / prof["solo_ref_mhz"]) ** prof["solo_gamma"]
    return ps, coupled, solo, per


def rel_thermal_excess(prof, s, leaders):
    """Max over slot-calibrated comparisons of (T_self - T_ref) - warn_threshold. None if nothing to compare.
    Baselines were fitted on loaded samples only, so only compare while self and the peers are busy (util > 20)."""
    if s["u"] <= 20: return None
    leaders = {b: o for b, o in leaders.items() if o["u"] > 20}
    if not leaders: return None
    ex = None; T = s["T"]
    keys = sorted(leaders)
    grp = "+".join(keys)
    th = prof.get("rel_temp", {})
    if grp in th.get("avg", {}):
        ref = sum(leaders[b]["T"] for b in keys) / len(keys)
        ex = (T - ref) - th["avg"][grp]["warn_diff_c"]
    for b in keys:
        c = th.get("peer", {}).get(b)
        if c:
            e = (T - leaders[b]["T"]) - c["warn_diff_c"]
            ex = e if ex is None else max(ex, e)
    return ex


def solve_cap(f_self, est, ps, target, gamma):
    f = max(f_self, MIN_MHZ) * (max(0.0, target - ps) / max(1.0, est - ps)) ** (1.0 / gamma)
    return int(round(f / 15.0) * 15)


def q15(x): return int(math.floor(x / 15.0) * 15)


class Controller:
    """Pure control law. update() takes one 50 ms sample and returns the wanted ceiling + diagnostics."""
    def __init__(self, cards, me, target_w, period=PERIOD, self_bypassed=False):
        self.cards, self.me, self.prof, self.target = cards, me, cards[me], float(target_w)
        self.period = period; self.self_bypassed = bool(self_bypassed)
        self.ema = None; self.t_last = None; self.solo_since = None; self.hot_since = None
        self.trim = 0.0; self.below = 0; self.ceiling = MAX_MHZ
        self.hard_delta = float(self.prof.get("rel_temp", {}).get("hard_delta_c", 2.0))
        self.twin = collections.deque(); self.dt_until = -1e9

    def update(self, t, s, leaders):
        dt = self.period if self.t_last is None else min(1.0, max(1e-3, t - self.t_last)); self.t_last = t
        ps, coupled, solo_est, per = estimate(self.cards, self.me, s, leaders, self.self_bypassed)
        busy = (s["u"] >= SOLO_SELF_UTIL or s.get("umem", 0) >= SOLO_SELF_MEM_UTIL) and s["f"] > SOLO_SELF_MHZ
        quiet = all(lo["P"] < SOLO_LEADER_W and lo["u"] < SOLO_LEADER_UTIL for lo in leaders.values())
        if busy and quiet:
            if self.solo_since is None: self.solo_since = t
        else: self.solo_since = None
        solo_util = self.solo_since is not None and t - self.solo_since >= SOLO_DEBOUNCE_S - 1e-9
        # v3.1 thermal-step solo detector: a lone burst heats the die +4..5 C within ~0.1 s, while NVML utilization and
        # clock lag ~0.4 s (measured on a bypass boot: solo flag at +0.58 s, INA3221 peak 356 W at +0.38 s). Leaders quiet + self
        # T up >= SOLO_DT_C within SOLO_DT_WIN_S -> solo now, held SOLO_DT_HOLD_S (until utilization catches up).
        self.twin.append((t, s["T"]))
        while self.twin and self.twin[0][0] < t - SOLO_DT_WIN_S - 1e-9: self.twin.popleft()
        dstep = s["T"] - min(x[1] for x in self.twin)
        if SOLO_DT_C > 0 and quiet and dstep >= SOLO_DT_C - 1e-9: self.dt_until = t + SOLO_DT_HOLD_S
        solo_dt = quiet and t < self.dt_until
        solo = solo_util or solo_dt
        raw = max(coupled, solo_est) if solo else coupled
        a = min(1.0, dt / EMA_S)
        self.ema = raw if self.ema is None else self.ema + a * (raw - self.ema)
        # thermal
        ex = rel_thermal_excess(self.prof, s, leaders) if s["T"] >= REL_MIN_CORE_C else None
        hard = s["T"] >= TEMP_HARD_C or s.get("hbm", s["T"]) >= HBM_HARD_C or (ex is not None and ex >= self.hard_delta)
        stage = 0
        if hard:
            self.trim += HARD_TRIM_MHZ_S * dt; stage = 2
        if ex is not None and ex >= 0:
            if self.hot_since is None: self.hot_since = t
            if t - self.hot_since >= REL_SUSTAIN_S - 1e-9 and not hard:
                self.trim += REL_TRIM_MHZ_S * dt; stage = 1
        else:
            self.hot_since = None
            if not hard:
                if ex is None and (s["u"] <= 20 or s["T"] < REL_MIN_CORE_C):
                    self.trim = max(0.0, self.trim - IDLE_DECAY_MHZ_S * dt)
                elif ex is None or ex <= -REL_DECAY_BELOW_C:
                    self.trim = max(0.0, self.trim - REL_TRIM_MHZ_S * dt)
        self.trim = min(self.trim, MAX_MHZ - TRIM_FLOOR_MHZ)
        # power. est_ema drives the decision (fast trip: a raw estimate far above target acts at once, no EMA lag);
        # the cap is solved from the raw estimate, which is consistent with the current clock f_self (no undershoot).
        cur = self.ceiling; g = self.prof["dvfs_gamma"]
        est = max(self.ema, raw) if (solo or raw > self.target + FAST_TRIP_W) else self.ema   # solo: raw trips at once
        if est > self.target:
            want = min(cur, solve_cap(s["f"], max(raw, self.target + 0.5), ps, self.target, g)) if raw > self.target else cur
            self.below = 0; mode = "cap"
        else:
            # jump to the open ceiling only if the model says even MAX_MHZ stays well below target
            pred_max = ps + max(0.0, raw - ps) * (MAX_MHZ / max(s["f"], MIN_MHZ)) ** g
            ok = self.ema < self.target - JUMP_MARGIN_W and pred_max < self.target - JUMP_MARGIN_W
            self.below = self.below + 1 if ok else 0
            if cur >= MAX_MHZ or self.below >= JUMP_TICKS:
                want = MAX_MHZ; mode = "open"
            else:
                want = min(MAX_MHZ, max(cur, solve_cap(s["f"], raw, ps, self.target - RISE_HYST_W, g)), cur + RISE_MHZ); mode = "rise"
        if self.trim > 0: want = min(want, q15(MAX_MHZ - self.trim))
        want = max(MIN_MHZ, min(MAX_MHZ, int(want)))
        self.ceiling = want
        return dict(ps=ps, coupled=coupled, solo_est=solo_est, solo=solo, raw=raw, ema=self.ema, ceiling=want, mode=mode,
                    trim=round(self.trim, 1), stage=stage, rel_excess=None if ex is None else round(ex, 2), per=per,
                    solo_src=("dT" if solo_dt and not solo_util else "util") if solo else None)


# ------------------------------------------------------------------ NVML (lazy)
class NvmlError(Exception): pass


class Nvml:
    NOT_SUPPORTED = 3
    FI_POWER_INSTANT = 186
    FI_MEMORY_TEMP = 82

    def __init__(self):
        nv = ctypes.CDLL("libnvidia-ml.so.1"); self.nv = nv; H = ctypes.c_void_p; self.H = H

        class FVal(ctypes.Union):
            _fields_ = [("dVal", ctypes.c_double), ("uiVal", ctypes.c_uint), ("ulVal", ctypes.c_ulong),
                        ("ullVal", ctypes.c_ulonglong), ("sllVal", ctypes.c_longlong), ("siVal", ctypes.c_int)]

        class FV(ctypes.Structure):
            _fields_ = [("fieldId", ctypes.c_uint), ("scopeId", ctypes.c_uint), ("timestamp", ctypes.c_longlong),
                        ("latencyUsec", ctypes.c_longlong), ("valueType", ctypes.c_int), ("nvmlReturn", ctypes.c_int),
                        ("value", FVal)]

        class Util(ctypes.Structure):
            _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]
        assert ctypes.sizeof(FV) == 40
        self.FV, self.Util = FV, Util
        P = ctypes.POINTER
        for name, args in [("nvmlInit_v2", []), ("nvmlDeviceGetHandleByPciBusId_v2", [ctypes.c_char_p, P(H)]),
                           ("nvmlDeviceGetClockInfo", [H, ctypes.c_int, P(ctypes.c_uint)]),
                           ("nvmlDeviceGetTemperature", [H, ctypes.c_int, P(ctypes.c_uint)]),
                           ("nvmlDeviceGetEnforcedPowerLimit", [H, P(ctypes.c_uint)]),
                           ("nvmlDeviceGetPowerUsage", [H, P(ctypes.c_uint)]),
                           ("nvmlDeviceGetUtilizationRates", [H, P(Util)]),
                           ("nvmlDeviceGetFieldValues", [H, ctypes.c_int, P(FV)]),
                           ("nvmlDeviceSetGpuLockedClocks", [H, ctypes.c_uint, ctypes.c_uint]),
                           ("nvmlDeviceResetGpuLockedClocks", [H])]:
            f = getattr(nv, name); f.argtypes = args; f.restype = ctypes.c_int
        nv.nvmlErrorString.restype = ctypes.c_char_p; nv.nvmlErrorString.argtypes = [ctypes.c_int]
        self.ck(nv.nvmlInit_v2(), "nvmlInit")
        self._no_instant, self._no_hbm = set(), set()

    def ck(self, rc, what):
        if rc != 0: raise NvmlError(f"{what}: {self.nv.nvmlErrorString(rc).decode()} ({rc})")

    def handle(self, bdf):
        h = self.H(); self.ck(self.nv.nvmlDeviceGetHandleByPciBusId_v2(bdf.encode(), ctypes.byref(h)), f"handle {bdf}"); return h

    def _u32(self, fn, *a):
        v = ctypes.c_uint(); self.ck(fn(*a, ctypes.byref(v)), fn.__name__); return v.value

    def sm(self, h): return self._u32(self.nv.nvmlDeviceGetClockInfo, h, 1)
    def temp(self, h): return self._u32(self.nv.nvmlDeviceGetTemperature, h, 0)
    def limit(self, h): return self._u32(self.nv.nvmlDeviceGetEnforcedPowerLimit, h) / 1000.0

    def util(self, h):
        u = self.Util(); self.ck(self.nv.nvmlDeviceGetUtilizationRates(h, ctypes.byref(u)), "GetUtilizationRates")
        return u.gpu, u.memory

    def _field(self, h, fid):
        f = self.FV(); f.fieldId = fid
        rc = self.nv.nvmlDeviceGetFieldValues(h, 1, ctypes.byref(f))
        if rc != 0 or f.nvmlReturn != 0: return None
        vt = f.valueType
        return {0: f.value.dVal, 1: f.value.uiVal, 2: f.value.ulVal, 3: f.value.ullVal, 4: f.value.sllVal, 5: f.value.siVal}.get(vt)

    def power(self, h, key):
        if key not in self._no_instant:
            v = self._field(h, self.FI_POWER_INSTANT)
            if v is not None: return v / 1000.0
            self._no_instant.add(key)
        return self._u32(self.nv.nvmlDeviceGetPowerUsage, h) / 1000.0

    def hbm(self, h, key, core):
        if key not in self._no_hbm:
            v = self._field(h, self.FI_MEMORY_TEMP)
            if v is not None and 0 < v < 150: return float(v)
            self._no_hbm.add(key)
        return float(core)

    def set_lock(self, h, lo, hi): self.ck(self.nv.nvmlDeviceSetGpuLockedClocks(h, lo, hi), "SetGpuLockedClocks")
    def reset_lock(self, h): self.ck(self.nv.nvmlDeviceResetGpuLockedClocks(h), "ResetGpuLockedClocks")


# ------------------------------------------------------------------ INA3221 over /dev/i2c (audit only, v3.1)
I2C_SLAVE_FORCE, I2C_SMBUS, I2C_SMBUS_READ, I2C_SMBUS_WORD_DATA = 0x0706, 0x0720, 1, 3


class _SmbData(ctypes.Union):
    _fields_ = [("byte", ctypes.c_ubyte), ("word", ctypes.c_ushort), ("block", ctypes.c_ubyte * 34)]


class _SmbIoctl(ctypes.Structure):
    _fields_ = [("rw", ctypes.c_ubyte), ("cmd", ctypes.c_ubyte), ("size", ctypes.c_uint), ("data", ctypes.POINTER(_SmbData))]


def find_i2c_bus(bdf, port=None, root="/sys/bus/i2c/devices"):
    """/dev/i2c-N number of 'NVIDIA i2c adapter <port> at <bus>:<dev>.<fn>' for this PCI BDF. Raises OSError."""
    port = I2C_PORT if port is None else port
    b = norm_bdf(bdf).lower(); bus, devfn = b.split(":")[1], b.split(":")[2]
    pat = re.compile(r"NVIDIA i2c adapter %d at ([0-9a-f]{2}):([0-9a-f]{2}\.[0-7])\s*$" % port, re.I)
    try: names = sorted(os.listdir(root))
    except OSError as e: raise OSError(f"cannot list {root}: {e}")
    for n in names:
        if not n.startswith("i2c-"): continue
        try:
            with open(os.path.join(root, n, "name")) as fh: m = pat.match(fh.read().strip())
        except OSError: continue
        if m and m.group(1).lower() == bus and m.group(2).lower() == devfn: return int(n[4:])
    raise OSError(f"no 'NVIDIA i2c adapter {port} at {bus}:{devfn}' under {root}")


def ina_cal(doc, prof=None):
    c = dict(INA_DEFAULT); c.update({k: v for k, v in (doc or {}).get("ina3221", {}).items() if k in INA_DEFAULT})
    if prof: c.update({k: v for k, v in prof.get("ina3221", {}).items() if k in INA_DEFAULT})
    return c


def ina_watts(bus_v, shunt_v, cal=None):
    """Board watts from 3 bus voltages [V] and 3 shunt voltages [V]."""
    c = cal or INA_DEFAULT
    return c["gain"] * sum(v * s / c["shunt_ohm"] for v, s in zip(bus_v, shunt_v)) + c["offset_w"]


class Ina3221:
    """Read-only INA3221 wattmeter. read() never raises: any OSError -> None (and a reopen after a backoff).
    Shunt registers (0x01/0x03/0x05) every call, bus registers (0x02/0x04/0x06, ~12 V) every `refresh` calls
    (and after any error): ~3 SMBus words per 50 ms tick instead of 6 (~8.5 ms instead of ~17 ms)."""
    MFR_ID, DIE_ID = 0x5449, 0x3220
    SHUNT_REGS, BUS_REGS = (0x01, 0x03, 0x05), (0x02, 0x04, 0x06)

    def __init__(self, bdf, port=None, addr=None, refresh=None, cal=None, sys_root="/sys/bus/i2c/devices",
                 dev_fmt="/dev/i2c-%d", backoff_s=1.0, max_consec_fail=3, now=time.monotonic):
        self.bdf = norm_bdf(bdf); self.port = I2C_PORT if port is None else port
        self.addr = I2C_ADDR if addr is None else addr
        self.refresh = max(1, I2C_BUS_REFRESH_TICKS if refresh is None else refresh)
        self.cal = dict(INA_DEFAULT, **(cal or {})); self.sys_root, self.dev_fmt = sys_root, dev_fmt
        self.backoff_s, self.max_consec_fail, self.now = backoff_s, max_consec_fail, now
        self.fd = None; self.bus_no = None; self.vbus = None; self.n = 0; self.ok = 0; self.fail = 0; self.consec = 0
        self.next_open = 0.0; self.last_err = None; self.ms = None; self.last_w = None; self.mfr = self.die = None

    # transport (overridden by the self-test)
    def _open_dev(self, path): return os.open(path, os.O_RDWR)
    def _close_dev(self, fd): os.close(fd)
    def _set_addr(self, fd):
        import fcntl; fcntl.ioctl(fd, I2C_SLAVE_FORCE, self.addr)
    def _read_word(self, reg):
        import fcntl
        d = _SmbData(); a = _SmbIoctl(I2C_SMBUS_READ, reg, I2C_SMBUS_WORD_DATA, ctypes.pointer(d))
        fcntl.ioctl(self.fd, I2C_SMBUS, a); v = d.word
        return ((v & 0xFF) << 8) | (v >> 8)                     # INA3221 registers are big-endian

    @staticmethod
    def _s16(x): return x - 65536 if x > 32767 else x

    def open(self, verify=True):
        """Locate + open the adapter, check the manufacturer id once. Raises OSError (caller decides)."""
        self.close()
        self.bus_no = find_i2c_bus(self.bdf, self.port, self.sys_root)
        fd = self._open_dev(self.dev_fmt % self.bus_no)
        try: self._set_addr(fd)
        except Exception:
            try: self._close_dev(fd)
            except OSError: pass
            raise
        self.fd = fd
        try:
            if verify:
                self.mfr = self._read_word(0xFE); self.die = self._read_word(0xFF)
                if self.mfr != self.MFR_ID:
                    raise OSError(f"0x{self.addr:02x} on i2c-{self.bus_no}: manufacturer id 0x{self.mfr:04x} != 0x{self.MFR_ID:04x}")
        except Exception:
            self.close(); raise
        self.vbus = None; self.consec = 0
        return dict(bdf=self.bdf, bus=self.bus_no, dev=self.dev_fmt % self.bus_no, addr=f"0x{self.addr:02x}",
                    mfr=f"0x{self.mfr:04x}" if self.mfr is not None else None,
                    die=f"0x{self.die:04x}" if self.die is not None else None, refresh_ticks=self.refresh, cal=self.cal)

    def close(self):
        if self.fd is not None:
            try: self._close_dev(self.fd)
            except OSError: pass
        self.fd = None

    def read_regs(self, full=False):
        """(bus_V[3], shunt_V[3]); bus registers only when due (or full=True). Raises OSError."""
        if full or self.vbus is None or self.n % self.refresh == 0:
            self.vbus = [(self._s16(self._read_word(r)) >> 3) * 0.008 for r in self.BUS_REGS]
        sh = [(self._s16(self._read_word(r)) >> 3) * 40e-6 for r in self.SHUNT_REGS]
        self.n += 1
        return self.vbus, sh

    def read(self):
        """Board watts or None. Never raises."""
        try:
            if self.fd is None:
                if self.now() < self.next_open: return None
                self.open(verify=True)
            t0 = time.perf_counter()
            vb, sh = self.read_regs()
            w = ina_watts(vb, sh, self.cal)
            self.ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.ok += 1; self.consec = 0; self.last_w = w
            return w
        except Exception as e:                                   # OSError, ValueError, ... -> audit gap, never a crash
            self.fail += 1; self.consec += 1; self.last_err = repr(e)[:160]; self.vbus = None; self.last_w = None
            if self.consec >= self.max_consec_fail or self.fd is None:
                self.close(); self.next_open = self.now() + self.backoff_s
            return None


def sd_notify(msg):
    path = E("NOTIFY_SOCKET")
    if not path: return
    if path.startswith("@"): path = "\0" + path[1:]
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s: s.connect(path); s.sendall(msg.encode())
    except OSError: pass


def kill(reason):
    log(ev="kill", reason=reason, cmd=KILL_CMD, dry=DRY)
    if KILL_CMD and not DRY:
        try: subprocess.run(KILL_CMD, shell=True, timeout=60)
        except Exception as e: log(ev="kill-error", err=repr(e))


def save_ceiling(mhz):
    if not STATE: return
    try:
        with open(STATE, "w") as f: f.write(str(mhz))
    except OSError: pass


def load_ceiling():
    try:
        with open(STATE) as f: return int(f.read())
    except (OSError, ValueError): return FAILSAFE_MHZ


class Lock:
    """Clock-lock writer. Writes only on change or every LOCK_REFRESH_S. Fail-safe never raises."""
    def __init__(self, write_fn, cur, now=time.monotonic):
        self.write_fn, self.cur, self.now, self.t_write, self.writes = write_fn, cur, now, -1e9, 0

    def apply(self, mhz, force=False):
        mhz = max(MIN_MHZ, min(MAX_MHZ, int(mhz)))
        if force or mhz != self.cur or self.now() - self.t_write >= LOCK_REFRESH_S:
            if not DRY: self.write_fn(MIN_MHZ, mhz)
            self.t_write = self.now(); self.writes += 1
            if mhz != self.cur: save_ceiling(mhz)
        self.cur = mhz; return mhz

    def failsafe(self, force=False): return self.apply(min(self.cur, FAILSAFE_MHZ), force=force)


# ------------------------------------------------------------------ runtime
def resolve_target(prof):
    if TARGET_ENV.lower() in ("", "auto"):
        return float(prof.get("recommended_target_w", DEFAULT_TARGET_W)), "auto"
    return float(TARGET_ENV), "env"


def resolve_leaders(nvml, cards):
    if LEADERS_ENV.lower() == "auto":
        cand = [b for b in sorted(cards) if b != FOLLOWER]
    else:
        cand = [norm_bdf(b) for b in LEADERS_ENV.split(",") if b.strip()]
    good, dropped = [], {}
    for b in cand:
        try:
            h = nvml.handle(b); p = nvml.power(h, b)
            if p < LEADER_BYPASS_W: dropped[b] = f"bypassed sensor ({p:.2f} W)"; continue
            good.append(b)
        except NvmlError as e:
            dropped[b] = str(e)
            if LEADERS_ENV.lower() != "auto": raise SystemExit(f"explicit leader {b} unusable: {e}")
    if len(set(good)) != len(good) or FOLLOWER in good:
        raise SystemExit(f"bad leaders {good} (follower {FOLLOWER} must be excluded)")
    if EXPECT_LEADERS and len(good) != int(EXPECT_LEADERS):
        raise SystemExit(f"leaders {good} != EXPECT_LEADERS={EXPECT_LEADERS} (dropped {dropped})")
    if len(good) < MIN_LEADERS:
        raise SystemExit(f"only {len(good)} usable leaders {good} < MIN_LEADERS={MIN_LEADERS} (dropped {dropped})")
    return good, dropped


def failsafe_oneshot():
    try:
        nvml = Nvml(); h = nvml.handle(FOLLOWER)
        lk = Lock(lambda lo, hi: nvml.set_lock(h, lo, hi), load_ceiling()); m = lk.failsafe(force=True)
        log(ev="failsafe-oneshot", follower=FOLLOWER, ceiling=m)
        return 0
    except Exception as e:
        kill(f"failsafe oneshot failed: {e!r}"); return 1


def reset_clocks():
    try:
        nvml = Nvml(); nvml.reset_lock(nvml.handle(FOLLOWER))
        try: os.unlink(STATE)
        except OSError: pass
        log(ev="reset-clocks", follower=FOLLOWER, ok=True); return 0
    except Exception as e:
        log(ev="reset-clocks", follower=FOLLOWER, ok=False, err=repr(e)); return 1


stop = False
def _sig(*_):
    global stop; stop = True


class Window:
    def __init__(self): self.reset()
    def reset(self):
        self.n = 0; self.faults = 0; self.solo = 0; self.capped = 0; self.est_max = 0.0; self.cmin = 99999; self.cmax = 0
        self.err = []; self.act_max = None; self.i2c_ok = 0; self.i2c_fail = 0; self.i2c_ms = None
    def add(self, d, actual, err):
        self.n += 1; self.solo += d["solo"]; self.capped += d["ceiling"] < MAX_MHZ
        self.est_max = max(self.est_max, d["ema"]); self.cmin = min(self.cmin, d["ceiling"]); self.cmax = max(self.cmax, d["ceiling"])
        if err is not None: self.err.append(err); self.act_max = actual if self.act_max is None else max(self.act_max, actual)
    def summary(self, ina=None):
        o = dict(n=self.n, faults=self.faults, solo_ticks=self.solo, capped_ticks=self.capped, est_max=round(self.est_max, 1),
                 ceil_min=self.cmin if self.n else None, ceil_max=self.cmax if self.n else None)
        if ina is not None:
            o.update(i2c_ok=self.i2c_ok, i2c_fail=self.i2c_fail, i2c_ms_max=self.i2c_ms, i2c_last_err=ina.last_err if self.i2c_fail else None)
        if self.err:
            e = sorted(self.err); k = len(e)
            o.update(err_mean=round(sum(e) / k, 2), err_mae=round(sum(map(abs, e)) / k, 2), err_min=round(e[0], 2),
                     err_max=round(e[-1], 2), actual_max=round(self.act_max, 1))
        return o


def govern():
    signal.signal(signal.SIGTERM, _sig); signal.signal(signal.SIGINT, _sig)
    doc = load_profiles(); cards = doc["cards"]
    if FOLLOWER not in cards: raise SystemExit(f"no profile for follower {FOLLOWER} in {doc['_path']}")
    prof = cards[FOLLOWER]; target, tsrc = resolve_target(prof)
    nvml = Nvml(); fh = nvml.handle(FOLLOWER)
    lock = Lock(lambda lo, hi: nvml.set_lock(fh, lo, hi), FAILSAFE_MHZ); lock.apply(FAILSAFE_MHZ, force=True)
    leaders, dropped = resolve_leaders(nvml, cards)
    lh = {b: nvml.handle(b) for b in leaders}
    missing = [b for b in leaders if b not in cards]
    try: p_self = nvml.power(fh, FOLLOWER)
    except NvmlError: p_self = 0.0
    self_bypassed = p_self < BYPASS_SELF_W
    ina = None; i2c_info = None
    if I2C_GT:                                                    # audit wattmeter (never touched unless asked)
        if not self_bypassed:
            i2c_info = dict(state="skipped", reason=f"follower sensor live ({p_self:.2f} W): NVML is the ground truth")
        else:
            try:
                ina = Ina3221(FOLLOWER, cal=ina_cal(doc, prof)); i2c_info = dict(state="on", **ina.open(verify=True))
            except Exception as e:
                ina = None; i2c_info = dict(state="unavailable", err=repr(e)[:200])
    ctl = Controller(cards, FOLLOWER, target, self_bypassed=self_bypassed)
    trace = open(TRACE_FILE, "a", buffering=1 << 16) if TRACE_FILE else None
    log(ev="start", version=VERSION, follower=FOLLOWER, leaders=leaders, dropped=dropped, profiles=doc["_path"],
        profile_rev=doc.get("revision"), target_w=target, target_src=tsrc, period=PERIOD, ema_s=EMA_S, dry=DRY,
        failsafe_mhz=FAILSAFE_MHZ, max_mhz=MAX_MHZ, leader_max_limit_w=LEADER_MAX_LIMIT_W, kill_cmd=KILL_CMD,
        leaders_without_profile=missing, trace=TRACE_FILE or None, follower_nvml_w=round(p_self, 2),
        self_bypassed=self_bypassed, bypass_statics="bypass" in prof, heavy_boost=prof.get("heavy_boost"),
        i2c=i2c_info, i2c_failsafe_w=I2C_FAILSAFE_W or None)
    sd_notify("READY=1")
    ctl.ceiling = lock.cur
    fault_since, last_log, last_flush, util_warned = None, time.monotonic(), time.monotonic(), False
    over_since, interlock_until = None, 0.0
    tq = collections.deque(maxlen=64); win = Window()
    while not stop:
        t0 = time.monotonic(); reason = None; lobs = {}; s = None
        try:
            limits = []
            for b in leaders:
                h = lh[b]; u, um = nvml.util(h); lim = nvml.limit(h)
                lobs[b] = dict(P=nvml.power(h, b), f=nvml.sm(h), T=nvml.temp(h), u=u, umem=um, lim=lim); limits.append(lim)
            ft = nvml.temp(fh)
            try: fu, fum = nvml.util(fh)
            except NvmlError:
                fu, fum = 100, 0                                  # conservative: never "truly idle"
                if not util_warned: log(ev="warn", msg="follower utilization unreadable -> assuming busy"); util_warned = True
            s = dict(f=nvml.sm(fh), T=ft, u=fu, umem=fum, hbm=nvml.hbm(fh, FOLLOWER, ft))
            try: act = nvml.power(fh, FOLLOWER)                   # audit only; bypassed card may refuse -> None
            except NvmlError: act = 0.0
            tq.append((t0, ft))
            valid = {b: o for b, o in lobs.items() if o["P"] >= LEADER_BYPASS_W}
            if time.monotonic() - t0 > STALE_S: reason = f"stale sample {time.monotonic() - t0:.3f}s"
            elif max(limits) > LEADER_MAX_LIMIT_W: reason = f"leader limit {max(limits):.0f}W > {LEADER_MAX_LIMIT_W:.0f}W"
            elif ft >= TEMP_FAIL_C: reason = f"follower temp {ft}C"
            elif s["hbm"] >= HBM_FAIL_C: reason = f"follower hbm {s['hbm']}C"
            elif len(valid) < MIN_LEADERS: reason = f"usable leaders {len(valid)} < {MIN_LEADERS}"
        except NvmlError as e:
            reason = f"nvml: {e}"
            try: lh = {b: nvml.handle(b) for b in leaders}; fh = nvml.handle(FOLLOWER)
            except NvmlError: pass
        try:
            if reason:
                if fault_since is None: fault_since = time.monotonic()
                m = lock.failsafe(); win.faults += 1
                log(ev="failsafe", reason=reason, ceiling=m)
                if time.monotonic() - fault_since > KILL_AFTER_S: kill(f"fault > {KILL_AFTER_S}s: {reason}")
            else:
                fault_since = None
                ctl.ceiling = lock.cur                             # resync after a fail-safe episode
                d = ctl.update(t0, s, valid)
                want = d["ceiling"]
                if t0 < interlock_until: want = min(want, FAILSAFE_MHZ)   # opt-in i2c interlock (only lowers)
                ceil = lock.apply(want)
                # ---- audit only: nothing below feeds back into the estimator / controller ----
                if ina is not None:
                    actual = ina.read(); src = "i2c"                 # ~8.5 ms, None on any I2C error
                    if actual is not None: win.i2c_ok += 1; win.i2c_ms = max(win.i2c_ms or 0.0, ina.ms or 0.0)
                    else: win.i2c_fail += 1
                    if I2C_FAILSAFE_W > 0 and actual is not None and actual > I2C_FAILSAFE_W:
                        over_since = t0 if over_since is None else over_since
                        if t0 - over_since >= I2C_FAILSAFE_S - 1e-9 and t0 >= interlock_until:
                            interlock_until = t0 + 2.0; lock.apply(min(lock.cur, FAILSAFE_MHZ))
                            log(ev="i2c-interlock", actual_w=round(actual, 1), limit_w=I2C_FAILSAFE_W, ceiling=lock.cur)
                    else: over_since = None
                else:
                    actual = act if act > 10.0 else None; src = "nvml" if actual is not None else None
                err = round(d["ema"] - actual, 2) if actual is not None else None
                win.add(d, actual, err)
                dTdt = None
                if len(tq) >= 2 and tq[-1][0] - tq[0][0] > 0.5: dTdt = round((tq[-1][1] - tq[0][1]) / (tq[-1][0] - tq[0][0]), 3)
                if trace:
                    trace.write(json.dumps(dict(t=round(time.time(), 3), f=s["f"], T=s["T"], hbm=s["hbm"], u=s["u"], umem=s["umem"],
                        dTdt=dTdt, ps=round(d["ps"], 2), est_coupled=round(d["coupled"], 2), est_solo=round(d["solo_est"], 2),
                        solo=d["solo"], solo_src=d["solo_src"], est_raw=round(d["raw"], 2), est_ema=round(d["ema"], 2),
                        actual_w=None if actual is None else round(actual, 2), actual_src=src, err_w=err,
                        i2c_ms=ina.ms if ina is not None else None, nvml_w=round(act, 2),
                        ceiling=ceil, mode=d["mode"], trim=d["trim"], stage=d["stage"], rel_excess=d["rel_excess"],
                        per_peer={b[5:7]: round(v, 1) for b, v in d["per"].items()},
                        leaders={b[5:7]: [round(o["P"], 1), o["f"], o["T"], o["u"], o["umem"], o["lim"]] for b, o in lobs.items()})) + "\n")
                    if time.monotonic() - last_flush > 1.0: trace.flush(); last_flush = time.monotonic()
                if time.monotonic() - last_log >= LOG_EVERY:
                    log(ev="tick", target_w=target, est_w=round(d["ema"], 1), est_coupled=round(d["coupled"], 1), solo=d["solo"],
                        actual_w=None if actual is None else round(actual, 1), actual_src=src, err_w=err, ceiling=ceil, mode=d["mode"],
                        follower_mhz=s["f"], follower_c=s["T"], follower_hbm_c=s["hbm"], follower_u=s["u"], dTdt=dTdt,
                        trim=d["trim"], stage=d["stage"], rel_excess=d["rel_excess"],
                        leader_w=[round(o["P"], 1) for o in lobs.values()], leader_mhz=[o["f"] for o in lobs.values()],
                        lock_writes=lock.writes, **win.summary(ina))
                    last_log = time.monotonic(); win.reset()
            sd_notify("WATCHDOG=1")
        except NvmlError as e:                                   # the clock write itself failed
            kill(f"clock write failed: {e}")
            raise
        time.sleep(max(0.0, PERIOD - (time.monotonic() - t0)))
    lock.failsafe(force=True)
    if trace: trace.close()
    if ina is not None: ina.close()
    log(ev="exit", ceiling=lock.cur, dry=DRY)


# ------------------------------------------------------------------ offline self-test
def _synthetic_cards():
    names = {"0000:81:00.0": 128, "0000:A1:00.0": 110, "0000:C1:00.0": 108, "0000:E1:00.0": 126}
    cards = {}
    for b in names:
        peers = [p for p in names if p != b]
        cards[b] = dict(sm_count=names[b], p8_idle_w=29.0, leak_w_per_c=0.28, p0_idle_delta_w=8.4, dvfs_gamma=1.7,
                        peer_scale={p: 1.0 for p in peers}, peer_weight={p: 1.0 / 3 for p in peers},
                        solo_ref_mhz=1095, solo_dyn_w_at_ref=265.0, solo_gamma=2.0, recommended_target_w=280.0,
                        rel_temp=dict(hard_delta_c=2.0, peer={p: dict(baseline_c=0.0, warn_diff_c=4.0) for p in peers}, avg={}))
    return cards


def self_test():
    global DRY, STATE
    DRY = False; STATE = ""                                  # no side effects on the live state file
    ok = 0
    def check(cond, msg):
        nonlocal ok
        if not cond: raise AssertionError(msg)
        ok += 1
    cards = _synthetic_cards(); me = "0000:E1:00.0"; L = [b for b in cards if b != me]
    idle_l = {b: dict(P=40.0, f=210, T=35, u=0, umem=0) for b in L}
    # 1 static + gating
    ps, cp, so, _ = estimate(cards, me, dict(f=210, T=35, u=0), idle_l)
    check(abs(ps - (29 + 0.28 * 35)) < 1e-6 and abs(cp - ps) < 2.0, f"idle est {cp} vs static {ps}")
    busy_l = {b: dict(P=300.0, f=1095, T=55, u=100, umem=60) for b in L}
    ps, cp, so, _ = estimate(cards, me, dict(f=210, T=35, u=0), busy_l)
    check(cp == ps, "truly-idle gating")
    # 2 coupled: same clock -> self ~ leader; higher clock -> scaled by (f ratio)^gamma
    ps, cp, so, _ = estimate(cards, me, dict(f=1095, T=55, u=100), busy_l)
    check(abs(cp - 300.0) < 1.0, f"lockstep est {cp}")
    _, cp2, _, _ = estimate(cards, me, dict(f=1470, T=55, u=100), busy_l)
    check(cp2 > cp * 1.4, f"open-ceiling est should rise {cp2}")
    # 3 cap solve: at f_cap the model predicts ~target
    f_cap = solve_cap(1470, cp2, ps, 280.0, 1.7)
    _, cp3, _, _ = estimate(cards, me, dict(f=f_cap, T=55, u=100), busy_l)
    check(abs(cp3 - 280.0) < 6.0 and f_cap < 1095, f"cap {f_cap} -> est {cp3}")
    # 4 controller: idle -> open ceiling (no idle lock); heavy -> drop at once; recovery -> jump
    c = Controller(cards, me, 280.0); t = 0.0
    for _ in range(20): t += 0.05; d = c.update(t, dict(f=210, T=35, u=0, umem=0, hbm=40), idle_l)
    check(d["ceiling"] == MAX_MHZ and d["mode"] == "open", f"idle ceiling {d}")
    cut_tick = None; f = MAX_MHZ
    for i in range(10):
        t += 0.05; d = c.update(t, dict(f=f, T=55, u=100, umem=60, hbm=60), busy_l); f = d["ceiling"]   # clock obeys lock
        if d["ceiling"] < MAX_MHZ and cut_tick is None: cut_tick = i
    check(cut_tick is not None and cut_tick <= 7 and d["ceiling"] <= 1095,
          f"heavy burst must be cut within ~0.35 s: tick {cut_tick} ceil {d['ceiling']} ema {d['ema']:.1f}")
    f = d["ceiling"]
    for _ in range(60): t += 0.05; d = c.update(t, dict(f=min(f, d["ceiling"]), T=55, u=100, umem=60, hbm=60), busy_l); f = d["ceiling"]
    check(abs(d["ema"] - 280) < 8 and 900 <= d["ceiling"] <= 1095, f"steady cap {d['ceiling']} ema {d['ema']:.1f}")
    prev = d["ceiling"]; rises = []
    for _ in range(40):
        t += 0.05; d = c.update(t, dict(f=d["ceiling"], T=45, u=0, umem=0, hbm=50), idle_l); rises.append(d["ceiling"])
    check(rises[-1] == MAX_MHZ, f"recovery to open ceiling {rises[-6:]}")
    check(all(b - a <= RISE_MHZ or b == MAX_MHZ for a, b in zip([prev] + rises, rises)), "rate-limited rise or jump")
    # 5 solo debounce: 0.5 s
    c = Controller(cards, me, 280.0); t = 0.0; first = None
    for i in range(60):
        t += 0.05; d = c.update(t, dict(f=1470 if i == 0 else d["ceiling"], T=45, u=100, umem=50, hbm=50), idle_l)
        if d["solo"] and first is None: first = i
    exp = int(round(SOLO_DEBOUNCE_S / 0.05))
    check(first is not None and exp - 1 <= first <= exp + 1, f"solo after {SOLO_DEBOUNCE_S} s (tick {first}, expect ~{exp})")
    check(d["ceiling"] <= 1095 and d["ema"] <= 285, f"solo clamp {d['ceiling']} ema {d['ema']:.1f}")
    _, _, so, _ = estimate(cards, me, dict(f=d["ceiling"], T=45, u=100), idle_l)
    check(so <= 290, f"solo est at clamp {so:.1f}")
    # 6 thermal stage 1 (5 s sustained) and stage 2 (immediate)
    c = Controller(cards, me, 280.0); t = 0.0
    hot_l = {b: dict(P=150.0, f=1300, T=55, u=100, umem=30) for b in L}
    for i in range(int(4.9 / 0.05)): t += 0.05; d = c.update(t, dict(f=1300, T=59.5, u=100, umem=30, hbm=60), hot_l)
    check(d["trim"] == 0 and d["stage"] == 0, f"no trim before 5 s {d['trim']}")
    for i in range(40): t += 0.05; d = c.update(t, dict(f=1300, T=59.5, u=100, umem=30, hbm=60), hot_l)
    check(d["stage"] == 1 and 40 <= d["trim"] <= 70 and d["ceiling"] <= MAX_MHZ - 45, f"stage1 trim {d['trim']} ceil {d['ceiling']}")
    t += 0.05; d = c.update(t, dict(f=1300, T=61.5, u=100, umem=30, hbm=60), hot_l)
    check(d["stage"] == 2, "stage2 relative hard")
    c = Controller(cards, me, 280.0); t = 0.05
    d = c.update(t, dict(f=1300, T=76, u=100, umem=30, hbm=60), hot_l)
    check(d["stage"] == 2 and d["trim"] > 0, "stage2 absolute 76C immediate")
    for i in range(400): t += 0.05; d = c.update(t, dict(f=1300, T=40, u=100, umem=30, hbm=50), hot_l)
    check(d["trim"] == 0, "trim decays")
    # 7 lock refresh: no rewrite every tick
    clk = [0.0]; writes = []
    lk = Lock(lambda lo, hi: writes.append(hi), 600, now=lambda: clk[0])
    for i in range(120): clk[0] = i * 0.05; lk.apply(1470)
    check(len(writes) == 2, f"lock writes {len(writes)} (expect initial + 5 s refresh)")
    lk.apply(1200); check(writes[-1] == 1200, "change written")
    lk.cur = 1470; lk.failsafe(); check(writes[-1] == FAILSAFE_MHZ, "failsafe lowers")
    lk.cur = 300; lk.failsafe(force=True); check(writes[-1] == 300, "failsafe never raises")
    # 8 real profile file (if present): schema + sanity on every card
    try: doc = load_profiles()
    except FileNotFoundError:
        doc = load_profiles(EXAMPLE_PROFILES) if os.path.exists(EXAMPLE_PROFILES) else None
    if doc:
        real = doc["cards"]
        for b in sorted(real):
            check(b in real, f"profile {b}")
            p = real[b]
            for k in ("p8_idle_w", "p0_idle_delta_w", "leak_w_per_c", "dvfs_gamma", "peer_scale", "peer_weight",
                      "solo_ref_mhz", "solo_dyn_w_at_ref", "solo_gamma", "recommended_target_w", "rel_temp"):
                check(k in p, f"{b} missing {k}")
            check(265.0 <= p["recommended_target_w"] <= 285.0, f"{b} target {p['recommended_target_w']}")
            check(1.0 <= p["dvfs_gamma"] <= 2.5, f"{b} gamma")
            peers = [x for x in real if x != b]
            lo = {x: dict(P=300.0, f=1095, T=55, u=100, umem=60) for x in peers}
            _, cp, _, _ = estimate(real, b, dict(f=1095, T=55, u=100), lo)
            check(250 <= cp <= 340, f"{b} lockstep est {cp:.1f}")
            _, cp, _, _ = estimate(real, b, dict(f=210, T=35, u=0), {x: dict(P=40.0, f=210, T=35, u=0) for x in peers})
            check(30 <= cp <= 50, f"{b} idle est {cp:.1f}")
            hb = p.get("heavy_boost")
            if hb:
                check(all(0.75 <= v <= 1.35 for v in hb.values()), f"{b} heavy_boost bounds {hb}")
                lo = {x: dict(P=290.0, f=1470, T=55, u=100, umem=60, lim=300.0) for x in peers}   # serving: gate closed
                check(estimate(real, b, dict(f=1470, T=55, u=100), lo)[1] ==
                      estimate({k: {kk: vv for kk, vv in v.items() if kk != "heavy_boost"} for k, v in real.items()},
                               b, dict(f=1470, T=55, u=100), lo)[1], f"{b} heavy gate must stay closed at 1470 MHz")
        if all(k in real for k in ("0000:81:00.0", "0000:A1:00.0", "0000:C1:00.0")) and real["0000:81:00.0"].get("heavy_boost"):
            # measured dense-GEMM steady state (all three at the 300 W cap): 81 = 299.4 W @ 1065 MHz; v3.0 said ~266 W
            lo = {"0000:A1:00.0": dict(P=298.3, f=1125, T=62, u=100, umem=60, lim=300.0),
                  "0000:C1:00.0": dict(P=298.8, f=1155, T=60, u=100, umem=60, lim=300.0)}
            _, cp, _, _ = estimate(real, "0000:81:00.0", dict(f=1065, T=55, u=99), lo)
            check(abs(cp - 299.4) <= 10.0, f"81 heavy-cap est {cp:.1f} vs actual 299.4")
    # 9 v3.1 heavy boost math + backwards compatibility
    # 9a thermal-step solo trigger: T 46 -> 51 C in one update, utilization still 0, leaders idle -> solo at once
    c = Controller(cards, me, 280.0); t = 0.0; first = None
    idle_l2 = {b: dict(P=50.0, f=1140, T=46, u=0, umem=0) for b in L}
    for i in range(30):
        t += 0.05; T = 46 if i < 10 else (51 if i < 14 else 54)
        d = c.update(t, dict(f=1140, T=T, u=0, umem=0, hbm=58), idle_l2)
        if d["solo"] and first is None: first = i
    check(first == 10 and d["solo_src"] == "dT", f"dT solo trigger on the first hot tick ({first}, {d['solo_src']})")
    c = Controller(cards, me, 280.0); t = 0.0; noisy = 0
    for i in range(200):
        t += 0.05; noisy += c.update(t, dict(f=1140, T=46 + (i % 3), u=0, umem=0, hbm=58), idle_l2)["solo"]
    check(noisy == 0, f"+-2 C sensor wander never triggers ({noisy})")
    c = Controller(cards, me, 280.0); t = 0.0; coupled_solo = 0
    for i in range(30):
        t += 0.05; coupled_solo += c.update(t, dict(f=1470, T=46 if i < 10 else 52, u=0, umem=0, hbm=58), busy_l)["solo"]
    check(coupled_solo == 0, "hot step with busy leaders (TP4 burst) is not solo")
    c0 = _synthetic_cards(); c1 = json.loads(json.dumps(c0))
    for b, p in c1.items():
        p["heavy_boost"] = {x: 1.15 for x in p["peer_scale"]}; p["heavy_gate"] = dict(HEAVY_GATE_DEFAULT)
    heavy_l = {b: dict(P=299.0, f=1125, T=60, u=100, umem=60, lim=300.0) for b in L}
    serve_l = {b: dict(P=285.0, f=1470, T=55, u=100, umem=60, lim=300.0) for b in L}
    sv = dict(f=1065, T=55, u=100)
    e0 = estimate(c0, me, sv, heavy_l); e1 = estimate(c1, me, sv, heavy_l)
    check(abs((e1[1] - e1[0]) - 1.15 * (e0[1] - e0[0])) < 1e-6, f"full gate -> x1.15 dyn ({e0[1]:.1f} -> {e1[1]:.1f})")
    check(estimate(c0, me, sv, serve_l)[1] == estimate(c1, me, sv, serve_l)[1], "gate closed at 1470 MHz leaders")
    check(heavy_weight(HEAVY_GATE_DEFAULT, dict(P=200.0, f=1100)) == 0.0, "gate closed below cap")
    w = heavy_weight(HEAVY_GATE_DEFAULT, dict(P=300.0, f=1240, lim=300.0)); check(abs(w - 0.5) < 1e-9, f"half gate {w}")
    # 10 bypass statics (Candidate-K follower) only affect the bypassed self
    c2 = json.loads(json.dumps(c0)); c2[me]["bypass"] = dict(p8_idle_w=35.0)
    check(abs(p_static(c2[me], 40, 210, True) - (35.0 + 0.28 * 40)) < 1e-9 and p_static(c2[me], 40, 210) == p_static(c0[me], 40, 210),
          "bypass statics")
    check(estimate(c2, me, dict(f=210, T=40, u=0), idle_l, self_bypassed=True)[0] - estimate(c2, me, dict(f=210, T=40, u=0), idle_l)[0] == 6.0,
          "bypass statics applied only when self_bypassed")
    # 11 INA3221: formula on two logged rows (NVML power.draw.instant 37.28 / 301.07 W)
    w_idle = ina_watts([12.16, 12.168, 12.168], [3840e-6, 5440e-6, 5440e-6])
    w_heavy = ina_watts([12.16, 12.0, 11.952], [4520e-6, 59120e-6, 59520e-6])
    check(abs(w_idle - 37.28) < 1.5 and abs(w_heavy - 301.07) < 2.0, f"ina watts {w_idle:.2f}/{w_heavy:.2f}")
    # 12 INA3221 reader on a fake sysfs + fake SMBus: cadence, id check, graceful OSError, reopen after backoff
    import tempfile
    with tempfile.TemporaryDirectory() as root:
        for n, name in ((3, "NVIDIA i2c adapter 2 at 25:00.0"), (13, "NVIDIA i2c adapter 2 at 81:00.0"),
                        (12, "NVIDIA i2c adapter 1 at 81:00.0"), (14, "NVIDIA i2c adapter 2 at a1:00.0")):
            os.makedirs(os.path.join(root, f"i2c-{n}")); open(os.path.join(root, f"i2c-{n}", "name"), "w").write(name + "\n")
        check(find_i2c_bus("0000:81:00.0", 2, root) == 13 and find_i2c_bus("0000:A1:00.0", 2, root) == 14, "find_i2c_bus")
        try: find_i2c_bus("0000:E1:00.0", 2, root); check(False, "missing adapter must raise")
        except OSError: check(True, "missing adapter raises OSError")
        clk = [0.0]

        def enc(raw): return raw                                       # registers already in host order in the fake
        regs = {0xFE: 0x5449, 0xFF: 0x3220, 1: (4520 // 40) << 3, 3: (59120 // 40) << 3, 5: (59520 // 40) << 3,
                2: int(12.16 / 0.008) << 3, 4: int(12.0 / 0.008) << 3, 6: int(11.952 / 0.008) << 3}

        class FakeIna(Ina3221):
            calls = []; fail_regs = set(); opens = 0
            def _open_dev(self, path): FakeIna.opens += 1; return 7
            def _close_dev(self, fd): pass
            def _set_addr(self, fd): pass
            def _read_word(self, reg):
                FakeIna.calls.append(reg)
                if reg in FakeIna.fail_regs: raise OSError(121, "Remote I/O error")
                return enc(regs[reg])
        ina = FakeIna("0000:81:00.0", sys_root=root, refresh=10, now=lambda: clk[0])
        info = ina.open(); check(info["bus"] == 13 and info["mfr"] == "0x5449", f"ina open {info}")
        FakeIna.calls.clear()
        ws = [ina.read() for _ in range(20)]
        nbus = sum(1 for r in FakeIna.calls if r in (2, 4, 6)); nsh = sum(1 for r in FakeIna.calls if r in (1, 3, 5))
        check(nbus == 6 and nsh == 60, f"bus regs every 10 ticks ({nbus}), shunt every tick ({nsh})")
        check(all(w is not None and abs(w - w_heavy) < 0.5 for w in ws), f"fake ina watts {ws[0]}")
        FakeIna.fail_regs = {3}
        r = [ina.read() for _ in range(5)]
        check(all(x is None for x in r) and ina.fd is None, "I2C errors -> None, closed after 3 consecutive")
        FakeIna.fail_regs = set(); o = FakeIna.opens
        check(ina.read() is None and FakeIna.opens == o, "no reopen during backoff")
        clk[0] += 1.5; w = ina.read()
        check(w is not None and FakeIna.opens == o + 1, "reopen + id re-check after backoff")
        regs[0xFE] = 0x1234; clk[0] += 5; ina.close()
        check(ina.read() is None, "wrong manufacturer id on reopen -> None, no exception")
        try: FakeIna("0000:81:00.0", sys_root=root).open(); check(False, "open must reject wrong id")
        except OSError: check(True, "open rejects wrong manufacturer id")
        regs[0xFE] = 0x5449
    log(ev="self-test", ok=True, checks=ok, profiles=doc["_path"] if doc else None)
    return 0


def i2c_probe(n=40):
    """Read-only: locate + verify the FOLLOWER's INA3221 and time full vs per-tick reads. Exit 0 if readable."""
    try: doc = load_profiles(); prof = doc["cards"].get(FOLLOWER)
    except FileNotFoundError: doc, prof = None, None
    ina = Ina3221(FOLLOWER, cal=ina_cal(doc, prof))
    try: info = ina.open(verify=True)
    except Exception as e:
        log(ev="i2c-probe", follower=FOLLOWER, ok=False, err=repr(e)[:200]); return 1
    full, tick, ws, fails = [], [], [], 0
    try:
        for _ in range(n):
            t = time.perf_counter()
            try: vb, sh = ina.read_regs(full=True); full.append((time.perf_counter() - t) * 1000)
            except OSError: fails += 1
        for _ in range(n):
            w = ina.read()
            if w is None: fails += 1
            else: ws.append(w); tick.append(ina.ms)
            time.sleep(0.01)
    finally: ina.close()
    nv_w = None
    try: nv = Nvml(); nv_w = round(nv.power(nv.handle(FOLLOWER), FOLLOWER), 2)
    except Exception: pass
    med = lambda x: round(sorted(x)[len(x) // 2], 2) if x else None
    log(ev="i2c-probe", follower=FOLLOWER, ok=bool(ws), **info, bus_v=[round(v, 3) for v in vb] if full else None,
        shunt_uv=[round(s * 1e6) for s in sh] if full else None, watts_median=med(ws), watts_min=round(min(ws), 1) if ws else None,
        watts_max=round(max(ws), 1) if ws else None, nvml_w=nv_w, full6_ms_median=med(full), tick_ms_median=med(tick),
        tick_ms_max=round(max(tick), 2) if tick else None, fails=fails)
    return 0 if ws else 1


if __name__ == "__main__":
    if "-h" in sys.argv or "--help" in sys.argv: print(__doc__); sys.exit(0)
    if "--self-test" in sys.argv: sys.exit(self_test())
    if not FOLLOWER: sys.exit("FOLLOWER is not set (BDF of the sensorless card, e.g. FOLLOWER=0000:E1:00.0); see --help")
    if "--reset-clocks" in sys.argv: sys.exit(reset_clocks())
    if "--failsafe" in sys.argv: sys.exit(failsafe_oneshot())
    if "--i2c-probe" in sys.argv: sys.exit(i2c_probe())
    try:
        govern(); sys.exit(0)
    except SystemExit: raise
    except Exception as e:
        log(ev="crash", err=repr(e)); sys.exit(1)               # ExecStopPost runs --failsafe
