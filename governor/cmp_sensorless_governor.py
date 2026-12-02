#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""cmp-sensorless-governor v3 -- calibrated multi-sensor power governor for an NVIDIA CMP 170HX (GA100)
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

Ground-truth audit: if the follower's own sensor reads real power (> 10 W) it is ONLY logged
(actual_w, err_w = est_ema - actual_w), never used in control. Bypassed (< 5 W) -> actual_w: null.

Modes: (default) govern | --dry-run (log only, no clock writes) | --failsafe (one-shot lock, ExecStopPost)
       | --reset-clocks (nvmlDeviceResetGpuLockedClocks on FOLLOWER, exit) | --self-test (offline asserts)
       | --trace-file <path> (50 ms JSONL samples)
Pure Python 3 stdlib + ctypes(libnvidia-ml.so.1). Importable without NVML (estimator reused by the
fitting / calibration tools).

Environment (all optional except FOLLOWER; see systemd/cmp-sensorless-governor.default):
  FOLLOWER=0000:E1:00.0        BDF of the sensorless card (required)
  LEADERS=auto|bdf,bdf,...     healthy cards whose live sensors stand in for the follower's load
  EXPECT_LEADERS=3             refuse to start unless exactly this many usable leaders were found
  PROFILES_PATH=...            card_profiles.json (default /opt/cmp-sensorless-governor/card_profiles.json)
  TARGET_W=auto|<watts>        auto = recommended_target_w of the follower profile
  SOLO_DEBOUNCE_S=0.15  LEADER_MAX_LIMIT_W=305  FAILSAFE_MHZ=600  MAX_MHZ=1470  KILL_CMD="<shell>"
"""
import collections, ctypes, json, math, os, signal, socket, subprocess, sys, time

E = os.environ.get
VERSION = "v3.0"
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


def _argval(flag):
    if flag in sys.argv:
        i = sys.argv.index(flag)
        if i + 1 < len(sys.argv): return sys.argv[i + 1]
    for a in sys.argv:
        if a.startswith(flag + "="): return a.split("=", 1)[1]
    return None


DRY = "--dry-run" in sys.argv
TRACE_FILE = _argval("--trace-file") or E("TRACE_FILE", "")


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


def p_static(prof, T, f):
    return prof["p8_idle_w"] + prof["leak_w_per_c"] * T + (prof["p0_idle_delta_w"] if f > prof.get("p0_mhz_threshold", P0_MHZ) else 0.0)


def peer_dyn(prof, peer_prof, peer, s, lo):
    """Dynamic power of `self` (obs s) predicted from one leader `peer` (obs lo)."""
    if s["u"] <= 0 and s["f"] <= 300 and lo["u"] > 20: return 0.0           # self truly idle
    d = max(0.0, lo["P"] - p_static(peer_prof, lo["T"], lo["f"]))
    r = min(FRATIO_MAX, max(FRATIO_MIN, max(s["f"], 1.0) / max(lo["f"], 1.0)))
    return d * prof["peer_scale"].get(peer, 1.0) * r ** prof["dvfs_gamma"]


def estimate(cards, me, s, leaders):
    """cards: {bdf: profile}; me: follower bdf; s: dict(f,T,u[,umem]); leaders: {bdf: dict(P,f,T,u)}.
    Returns (ps, est_coupled, est_solo, per_peer)."""
    prof = cards[me]; ps = p_static(prof, s["T"], s["f"])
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
    def __init__(self, cards, me, target_w, period=PERIOD):
        self.cards, self.me, self.prof, self.target = cards, me, cards[me], float(target_w)
        self.period = period
        self.ema = None; self.t_last = None; self.solo_since = None; self.hot_since = None
        self.trim = 0.0; self.below = 0; self.ceiling = MAX_MHZ
        self.hard_delta = float(self.prof.get("rel_temp", {}).get("hard_delta_c", 2.0))

    def update(self, t, s, leaders):
        dt = self.period if self.t_last is None else min(1.0, max(1e-3, t - self.t_last)); self.t_last = t
        ps, coupled, solo_est, per = estimate(self.cards, self.me, s, leaders)
        busy = (s["u"] >= SOLO_SELF_UTIL or s.get("umem", 0) >= SOLO_SELF_MEM_UTIL) and s["f"] > SOLO_SELF_MHZ
        quiet = all(lo["P"] < SOLO_LEADER_W and lo["u"] < SOLO_LEADER_UTIL for lo in leaders.values())
        if busy and quiet:
            if self.solo_since is None: self.solo_since = t
        else: self.solo_since = None
        solo = self.solo_since is not None and t - self.solo_since >= SOLO_DEBOUNCE_S - 1e-9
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
                    trim=round(self.trim, 1), stage=stage, rel_excess=None if ex is None else round(ex, 2), per=per)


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
        self.err = []; self.act_max = None
    def add(self, d, actual, err):
        self.n += 1; self.solo += d["solo"]; self.capped += d["ceiling"] < MAX_MHZ
        self.est_max = max(self.est_max, d["ema"]); self.cmin = min(self.cmin, d["ceiling"]); self.cmax = max(self.cmax, d["ceiling"])
        if err is not None: self.err.append(err); self.act_max = actual if self.act_max is None else max(self.act_max, actual)
    def summary(self):
        o = dict(n=self.n, faults=self.faults, solo_ticks=self.solo, capped_ticks=self.capped, est_max=round(self.est_max, 1),
                 ceil_min=self.cmin if self.n else None, ceil_max=self.cmax if self.n else None)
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
    ctl = Controller(cards, FOLLOWER, target)
    trace = open(TRACE_FILE, "a", buffering=1 << 16) if TRACE_FILE else None
    log(ev="start", version=VERSION, follower=FOLLOWER, leaders=leaders, dropped=dropped, profiles=doc["_path"],
        profile_rev=doc.get("revision"), target_w=target, target_src=tsrc, period=PERIOD, ema_s=EMA_S, dry=DRY,
        failsafe_mhz=FAILSAFE_MHZ, max_mhz=MAX_MHZ, leader_max_limit_w=LEADER_MAX_LIMIT_W, kill_cmd=KILL_CMD,
        leaders_without_profile=missing, trace=TRACE_FILE or None)
    sd_notify("READY=1")
    ctl.ceiling = lock.cur
    fault_since, last_log, last_flush, util_warned = None, time.monotonic(), time.monotonic(), False
    tq = collections.deque(maxlen=64); win = Window()
    while not stop:
        t0 = time.monotonic(); reason = None; lobs = {}; s = None
        try:
            limits = []
            for b in leaders:
                h = lh[b]; u, um = nvml.util(h)
                lobs[b] = dict(P=nvml.power(h, b), f=nvml.sm(h), T=nvml.temp(h), u=u, umem=um); limits.append(nvml.limit(h))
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
                ceil = lock.apply(d["ceiling"])
                actual = act if act > 10.0 else None                 # audit only — never used in control
                err = round(d["ema"] - actual, 2) if actual is not None else None
                win.add(d, actual, err)
                dTdt = None
                if len(tq) >= 2 and tq[-1][0] - tq[0][0] > 0.5: dTdt = round((tq[-1][1] - tq[0][1]) / (tq[-1][0] - tq[0][0]), 3)
                if trace:
                    trace.write(json.dumps(dict(t=round(time.time(), 3), f=s["f"], T=s["T"], hbm=s["hbm"], u=s["u"], umem=s["umem"],
                        dTdt=dTdt, ps=round(d["ps"], 2), est_coupled=round(d["coupled"], 2), est_solo=round(d["solo_est"], 2),
                        solo=d["solo"], est_raw=round(d["raw"], 2), est_ema=round(d["ema"], 2), actual_w=actual, err_w=err,
                        ceiling=ceil, mode=d["mode"], trim=d["trim"], stage=d["stage"], rel_excess=d["rel_excess"],
                        per_peer={b[5:7]: round(v, 1) for b, v in d["per"].items()},
                        leaders={b[5:7]: [round(o["P"], 1), o["f"], o["T"], o["u"], o["umem"]] for b, o in lobs.items()})) + "\n")
                    if time.monotonic() - last_flush > 1.0: trace.flush(); last_flush = time.monotonic()
                if time.monotonic() - last_log >= LOG_EVERY:
                    log(ev="tick", target_w=target, est_w=round(d["ema"], 1), est_coupled=round(d["coupled"], 1), solo=d["solo"],
                        actual_w=None if actual is None else round(actual, 1), err_w=err, ceiling=ceil, mode=d["mode"],
                        follower_mhz=s["f"], follower_c=s["T"], follower_hbm_c=s["hbm"], follower_u=s["u"], dTdt=dTdt,
                        trim=d["trim"], stage=d["stage"], rel_excess=d["rel_excess"],
                        leader_w=[round(o["P"], 1) for o in lobs.values()], leader_mhz=[o["f"] for o in lobs.values()],
                        lock_writes=lock.writes, **win.summary())
                    last_log = time.monotonic(); win.reset()
            sd_notify("WATCHDOG=1")
        except NvmlError as e:                                   # the clock write itself failed
            kill(f"clock write failed: {e}")
            raise
        time.sleep(max(0.0, PERIOD - (time.monotonic() - t0)))
    lock.failsafe(force=True)
    if trace: trace.close()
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
    log(ev="self-test", ok=True, checks=ok, profiles=doc["_path"] if doc else None)
    return 0


if __name__ == "__main__":
    if "-h" in sys.argv or "--help" in sys.argv: print(__doc__); sys.exit(0)
    if "--self-test" in sys.argv: sys.exit(self_test())
    if not FOLLOWER: sys.exit("FOLLOWER is not set (BDF of the sensorless card, e.g. FOLLOWER=0000:E1:00.0); see --help")
    if "--reset-clocks" in sys.argv: sys.exit(reset_clocks())
    if "--failsafe" in sys.argv: sys.exit(failsafe_oneshot())
    try:
        govern(); sys.exit(0)
    except SystemExit: raise
    except Exception as e:
        log(ev="crash", err=repr(e)); sys.exit(1)               # ExecStopPost runs --failsafe
