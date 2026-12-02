# Governor v3 / v3.1: estimator, control law, calibration and logs

`governor/cmp_sensorless_governor.py` is pure Python 3 standard library + `ctypes` (`libnvidia-ml.so.1`).
One process governs one sensorless card (`FOLLOWER`) from ≥ 2 healthy cards (`LEADERS`).

**v3.1** adds the following on top of v3:
- a heavy-load boost;
- Candidate-K static terms;
- a die-temperature solo trigger;
- a read-only `INA3221` ground-truth audit (`--i2c-ground-truth`);
- a bypass-boot calibration mode in `calibrate_card_profiles.py`.

A v3 `card_profiles.json` gives bit-identical estimates under v3.1: all new keys are optional.

How accurate this is against a real wattmeter: [reliability-scorecard.md](reliability-scorecard.md).

## 1. Estimator

Per card (from `card_profiles.json`):

```text
P_static(c)  = p8_idle_w + leak_w_per_c * T_core + (p0_idle_delta_w if sm_mhz > 420)
               (follower on Candidate K: any key in its "bypass" block replaces the healthy value)
dyn_from_b   = max(0, P_b - P_static(b)) * peer_scale[b] * heavy_boost[b] ** w_b
               * clamp(f_self / f_b, 0.2, 2.5) ** dvfs_gamma
               (0 if the follower is truly idle: util == 0, f <= 300 MHz, while util_b > 20)
w_b          = clamp((P_b - (limit_b - 50 W)) / 35 W, 0, 1) * clamp((1300 MHz - f_b) / 120 MHz, 0, 1)   # heavy gate
est_coupled  = P_static(self) + sum(peer_weight[b] * dyn_from_b) / sum(peer_weight[b])   # over live leaders
est_solo     = P_static(self) + solo_dyn_w_at_ref * (f_self / solo_ref_mhz) ** solo_gamma
est_raw      = max(est_coupled, est_solo)  in solo mode, else est_coupled
est_ema      = EMA(est_raw, EMA_S = 0.35 s)
```

### Heavy-load boost (v3.1)
**The problem.** When all cards sit at a shared 300 W cap, each card's clock settles according to its SM count and silicon V-F bin, not according to its power. The `(f ratio)^γ` term misreads that clock gap as a power gap. Under dense GEMM, v3 estimated the 128-SM card at 266 W when it really drew 299 W, an error of about −33 W.

**The fix.** `heavy_boost[b]` is a per-pair multiplier. It acts only while leader *b* is at its power cap with its clock pushed below about 1300 MHz (`heavy_gate`: `f_hi` 1300, `f_lo` 1180, `p_lo_below` 50, `p_hi_below` 15). During decode and serving the leaders sit near 1,470 MHz, so the gate stays shut.

**The fitted values follow the SM-count ratio.** Examples:

| Pair | Fitted boost | SM ratio |
|---|---|---|
| 128-SM card ← 110-SM leader | 1.153 | 128/110 = 1.164 |
| 126-SM card ← 128-SM leader | 0.985 | 126/128 = 0.984 |

**Result:** steady 300 W GEMM error drops from −33 / +15 / +13 W to −3 / +1 / +1 W. Error below 260 W is unchanged.

### Candidate-K static terms (v3.1)
Firmware booted with Candidate K has no `p8` override, which changes idle power by about 1 W. The block `"bypass": {p8_idle_w, p0_idle_delta_w, leak_w_per_c}` is used only for the follower, and only when its NVML power reads below `BYPASS_SELF_W` (5 W). The same card used as a leader always uses its healthy terms.

### Solo mode
The follower is busy while every leader is quiet (`< 68 W` and `< 5 %` util). Two triggers:
- **Utilisation trigger:** follower util ≥ 25 % (or memory util ≥ 15 %) at a clock above 500 MHz, held for `SOLO_DEBOUNCE_S` = 0.15 s.
- **Die-temperature trigger** (v3.1, `SOLO_DT_C` = 3): leaders quiet and the follower's core temperature up ≥ 3 °C within `SOLO_DT_WIN_S` (0.35 s). The flag is then held for `SOLO_DT_HOLD_S` (1 s) while NVML utilisation catches up.

**Why the temperature trigger is needed.** On a real bypassed card, NVML utilisation and the reported clock lag a solo burst by about 0.4 s, while the die heats up +5 °C within 0.1 s.

**Measured effect:** the solo flag moves from +0.46–0.58 s to +0.19 s, and the peak drops from 356–362 W to 290 W on a 108-SM card. Replaying 13 recorded traces produced zero false triggers during synchronised load steps.

`solo_dyn_w_at_ref` was refitted from real bypassed solo clamps, so the steady solo bias is about 0 W.

A leader reading `< LEADER_BYPASS_W` (10 W) is treated as bypassed and ignored; a real CMP never idles below about 36 W.

### Fitted values on the reference server (4 cards, 108–128 SM)
| Parameter | Value |
|---|---|
| Idle | 27–31 W + 0.23–0.41 W/°C |
| P0 step | ≈ 8 W |
| `peer_scale` | 0.96–1.05 |
| `dvfs_gamma` | 1.7 |
| `heavy_boost` | 0.87–1.15 |
| Solo envelope at 1,095 MHz | 208–264 W |

### Cross-validated accuracy (v3, leave-one-dataset-out, 1 s historical data)
Error = estimate − real sensor.

| card | leaders | cap | MAE all | MAE loaded | bias | p1 | p99 |
|---|---|---|---|---|---|---|---|
| 128 SM | 2 others | 300 W | 6.26 | 10.17 | +0.45 | −44.3 | +31.4 |
| 128 SM | 3 others | 300 W | 5.65 | 9.08 | +0.19 | −36.5 | +28.6 |
| 110 SM | 3 others | 300 W | 5.86 | 9.53 | −3.65 | −30.5 | +28.0 |
| 108 SM | 3 others | 300 W | 4.93 | 8.10 | +0.04 | −31.3 | +28.6 |
| 126 SM (sensorless later) | 3 others | 300 W | 5.01 | 8.14 | −0.35 | −31.7 | +27.6 |
| 126 SM | 2 others | 200 W | 7.12 | 8.16 | −1.06 | −28.0 | +27.4 |

The wide p1 tails in 1 s data come from bursty transitions sampled out of phase; 50 ms data narrows them. v3.1 was also checked against a real wattmeter on cards booted in true bypass mode (§4 and [reliability-scorecard.md](reliability-scorecard.md)).

## 2. Control law (every `PERIOD = 0.05 s`)

| Situation | Action |
|---|---|
| `est_ema ≤ target`, no thermal trim | **open ceiling `MAX_MHZ = 1470`** — no idle lock, instant boost |
| `est_ema > target` (or raw > target + `FAST_TRIP_W` 60 W, or solo: raw acts the same tick) | `f_cap = max(f, 210) · ((target − P_static) / (est_raw − P_static))^(1/γ)` on a 15 MHz grid; drop at once, never raise while above target |
| recovering | rise ≤ `RISE_MHZ` (120 MHz) per tick toward `target − RISE_HYST_W` (4 W); jump to 1,470 after `JUMP_TICKS` (4) ticks with `est_ema` **and** the model's prediction at 1,470 MHz both `< target − 25 W` |
| clock writes | `nvmlDeviceSetGpuLockedClocks(210, ceiling)` only on change or every `LOCK_REFRESH_S` (5 s) |

Thermal and fail-safe:

| Stage | Trigger | Action |
|---|---|---|
| 1 relative | `T_self − T_ref ≥ warn_diff_c` (slot-calibrated vs. each peer and vs. peer averages), sustained 5 s, `T ≥ 50 °C`, self and peers busy | trim +30 MHz/s; decays 30 MHz/s once 1.5 °C below warn |
| 2 hard | `T ≥ 76 °C` or `HBM ≥ 82 °C` or relative ≥ warn + 2 °C | trim +90 MHz/s immediately |
| idle | self idle / below 50 °C | trim decays 120 MHz/s |
| 3 fail-safe | `T ≥ 85 °C`, `HBM ≥ 90 °C`, leader limit > `LEADER_MAX_LIMIT_W` (305 W), stale sample > 0.25 s, NVML error, usable leaders < `MIN_LEADERS` | ceiling `min(current, FAILSAFE_MHZ = 600)` (never raises); `KILL_CMD` after `KILL_AFTER_S` (5 s) |
| exit / crash | SIGTERM, exception, watchdog | fail-safe lock; systemd `ExecStopPost=… --failsafe` re-applies it from `/run/cmp-sensorless-governor.ceiling`; if even that fails → `KILL_CMD` |
| i2c interlock (v3.1, opt-in) | `I2C_FAILSAFE_W > 0` and the INA3221 audit reading above it for `I2C_FAILSAFE_S` (0.3 s) | ceiling ≤ `FAILSAFE_MHZ` for 2 s (only lowers; for bypass test boots, off by default) |

## 3. INA3221 ground truth (v3.1, audit only)

`--i2c-ground-truth` (or `I2C_GROUND_TRUTH=1`) is **off by default**. When it is on:
- `/dev/i2c` is opened only if the follower's NVML power reads `< 5 W`, i.e. its sensor is bypassed.
- The adapter used is `NVIDIA i2c adapter 2 at <bus>:00.0`, address `0x40`.
- The manufacturer ID `0x5449` is checked once at start. The die ID `0x3220` is logged.

Board watts:

```text
W = gain * sum_ch(V_bus * V_shunt / shunt_ohm) + offset_w      shunt_ohm 0.005, gain 1.0221, offset_w -0.623
```

**How the formula was checked.** It was compared with NVML `power.draw.instant` on 4 healthy cards from 36 W to 310 W. Fitted on 3 cards and tested on the 4th, the average error is 1.6–2.8 W. The naive 5 mΩ + 1.55 W formula reads 1.2 W high at idle and 3–6 W low at 300 W. Override per file with the top-level `"ina3221"` block, or per card.

**Read cadence:** the shunt registers `0x01/0x03/0x05` every tick, the bus registers `0x02/0x04/0x06` every `I2C_BUS_REFRESH_TICKS` (10). That is about 8.5 ms of I2C time per tick instead of about 17 ms.

**Error handling:**
- Any I2C error logs `actual_w: null` for that tick.
- After 3 errors in a row the reader closes the device, waits 1 s, then reopens it and checks the ID again.
- The governor never crashes because of I2C.
- `--i2c-probe` is a one-shot check: it locates the adapter, verifies the ID and times the reads.

**Never** enable this on a card whose `I2CC` bus is the dead one. Production keeps it off.

## 4. Targets and calibration

### Target and twin rule
- `TARGET_W=auto` uses the follower profile's `recommended_target_w = clamp(300 − margin, 265, 285)`.
- `margin = max(15, |p1|)` of the matched-smoothing error (`est_ema − EMA(actual)`), taken on **steady** loaded samples.
- A sensorless card cannot be measured. `calibrate_card_profiles.py --twin SRC=DST` therefore derives its margin from a healthy card with a similar SM count: `margin_DST = max(margin_SRC + 3 W, 18 W)`, with the target clamped to 272–283 W.

| Version | 128-SM twin margin | Sensorless 126-SM card target |
|---|---|---|
| v3.1 (twin measured in true bypass mode) | 16.3 W | **280.7 W** |
| v3 (old margin, inflated by transitions and the heavy-load underestimate) | 29.5 W | 272.0 W |

### What `calibrate_card_profiles.py` does
- Samples all profile cards every 50 ms while a load runs.
- Fine-tunes `p8_idle_w`, `p0_idle_delta_w`, `peer_scale` and `heavy_boost`, each with a bounded blend toward its prior.
- Prints a before/after table and writes the profile atomically, with a timestamped backup.
- `--from-trace` re-fits offline from a recorded `--trace-out` file.

### Fit hygiene (v3.1)
- **Transition:** a sample counts as a transition if any involved card's `|dP/dt| > 80 W/s` (centred over 0.5 s), or if it deviates more than 25 W from its window median (`--max-spike`).
- **Solo:** samples where self is busy while all leaders are quiet are tagged solo.
- **Exclusion:** both kinds are left out of `peer_scale` / `heavy_boost` / margin and reported separately as "spike" statistics.
- **What each parameter is fitted on:** `peer_scale` on steady samples with the heavy gate shut; `heavy_boost` on steady samples with the leader at its cap.

### Bypass-boot mode (v3.1): `--i2c-ground-truth --bypassed-card <BDF>`
- Boot one *healthy* card on Candidate K. Its NVML reads 1.55 W and its PMU brake is off, but its `I2CC` bus still works.
- The sampler reads that card from its `INA3221` and the leaders from NVML. A sensorless card reading 1.55 W is dropped from the leaders automatically.
- Static terms go into the card's `bypass` block. With `--twin`, the Candidate-K static offsets are copied to the twin.
- The bypassed card has no hardware brake, so an **i2c guard** (`--guard-w`, default 295 W) emulates a PMU cap on it:
  - it solves the clock limit like a PMU would;
  - after 3 missing readings it drops to 600 MHz;
  - after 2 s without a reading it stops the load;
  - clocks are reset on exit.

### Other v3.1 options
- `--upgrade-v31` adds the v3.1 keys to an existing (live-tuned) profile without changing anything else.
- `--summarize-gov-trace <governor trace> --phases <load phase file> --target-w <W>` summarises a closed-loop run.

### Load phases
Use synchronised phases only (`multilevel_load.py --mode sync`). Solo phases and 100 ms duty-cycle beating against the sensor inflate the margin.

## 5. Validation history

| Stage | Setup | Result |
|---|---|---|
| offline | self-test + fake-NVML closed loop (incl. flaky / missing i2c, healthy follower i2c skip) | pass |
| live, dry run (v3) | 128-SM healthy card as virtual follower, 2 leaders, multi-level load | idle error 0.5 W MAE; HBM copy −2.5 W; heavy 300 W steady −20 W (structural; fixed in v3.1) |
| live, active (v3) | same, target 270.5 W, coupled heavy load + 5 s solo burst | 0 false trims, 0 faults; solo flag +0.56 s, true power ≤ 272 W from +0.75 s, steady 269 W |
| production, first hour (v3) | sensorless 126-SM card, 3 leaders, target 272 W, TP4 LLM serving | est peak 276 W, 79 capped ticks (≈ 4 s) in 90 s of load, lowest ceiling 1,380 MHz, 0 trims, 0 faults; smoke tests pass |
| production, 6 h (v3) | same | **452,994 ticks, 0 Xid, 98.5 % at 1,470 MHz, 0.0 % TP4 slowdown, max 61 °C / 66 °C HBM** |
| **true bypass, 3 cards (v3.1)** | 110 / 108 / 128-SM healthy cards each booted on Candidate K; INA3221 ground truth; 2 NVML leaders | see the table below |

v3.1 bypass-boot calibration. Average error and bias are in W:

| Card | MAE all, before → after | Steady heavy at cap (MAE / bias) | < 260 W (MAE / bias) | Recommended target (margin) |
|---|---|---|---|---|
| 110 SM | 7.1 → 6.6 | 1.8 / +1.2 | 7.0 / −3.1 | 279.3 W (20.7) |
| 108 SM | 7.2 → 6.9 | 2.0 / −1.6 | 8.1 / −3.3 | 283.2 W (16.8) |
| 128 SM | 7.7 → 6.5 | 3.9 / +3.5 (before +11.9) | 8.7 / +0.9 | 283.7 W (16.3) |
| 126 SM sensorless (twin of the 128 SM) | — | — | — | 280.7 W |

**Closed-loop results:**
- **Steady heavy phase:** actual power 272–280 W against the target, with the estimate 2–6 W high.
- **Steady saturated phase:** 0 % of ticks above 300 W.
- **Solo bursts:** before refitting, the solo estimate read 8–28 W high at the clamp. The refitted `solo_dyn_w_at_ref` values for the four cards (110 / 108 / 128 / 126 SM) are 227.2 / 208.3 / 263.6 / 257.6 W.
- **Blind vs calibrated:** calibrating a card on its own bypass boot improves steady accuracy by only 0.5–1.5 W.

## 6. Logs

- **Journal, every `LOG_EVERY` s:**
  ```text
  {"ev":"tick","target_w":280.7,"est_w":…,"ceiling":1470,"mode":"open","solo":false,"actual_w":null,"actual_src":null,
   "err_w":null,"follower_mhz":…,"follower_c":…,"follower_hbm_c":…,"trim":0,"stage":0,"leader_w":[…],"lock_writes":…,
   "n":…,"faults":0,"solo_ticks":0,"capped_ticks":…,"est_max":…,"ceil_min":…}
  ```
  With the i2c audit on, the tick also carries `i2c_ok`, `i2c_fail`, `i2c_ms_max` and `i2c_last_err`.
- **`start` event** (v3.1 fields):
  - `follower_nvml_w`, `self_bypassed`, `bypass_statics`, `heavy_boost`;
  - `i2c`: `{state: on|skipped|unavailable, bus, mfr, die, …}`;
  - `i2c_failsafe_w`.
- **Other events:** `failsafe`, `i2c-interlock`, `kill`, `failsafe-oneshot`, `reset-clocks`, `i2c-probe`, `exit`, `crash`.
- **`--trace-file x.jsonl`** (or `TRACE_FILE=`): one line per 50 ms tick, containing every estimator term, `solo_src` (`util` / `dT`), per-leader `[P, f, T, util, mem util, limit]`, ceiling, mode and thermal state. When ground truth exists it also has `actual_w`, `actual_src` (`nvml` or `i2c`), `err_w`, `nvml_w` and `i2c_ms`.

## 7. CLI and environment

```text
cmp_sensorless_governor.py                 govern (systemd)
            --dry-run                      estimate + log, never write clocks
            --trace-file <path>            50 ms JSONL samples
            --i2c-ground-truth             audit a bypassed follower with its INA3221 (also I2C_GROUND_TRUTH=1)
            --i2c-probe                    read the follower's INA3221 once (ID, watts, read latency) and exit
            --failsafe                     one-shot: lock follower to <= FAILSAFE_MHZ (ExecStopPost)
            --reset-clocks                 nvmlDeviceResetGpuLockedClocks on FOLLOWER, remove state file
            --self-test                    offline asserts (no GPU needed)
            --help

calibrate_card_profiles.py  --cards ... | --i2c-ground-truth --bypassed-card <BDF> [--guard-w 295]
            --load-cmd "<shell>" | --builtin-load      --trace-out f.jsonl | --from-trace f.jsonl
            --twin SRC=DST   --max-dpdt 80   --max-spike 25   --no-write
            --upgrade-v31    --summarize-gov-trace gov.jsonl --phases load.out --target-w W
```

| v3.1 environment | Default | Meaning |
|---|---|---|
| `I2C_GROUND_TRUTH` | `0` | INA3221 audit of a bypassed follower (never in production on a dead bus) |
| `I2C_FAILSAFE_W` / `I2C_FAILSAFE_S` | `0` (off) / `0.3` | opt-in test-boot interlock, only lowers the clock |
| `I2C_PORT` / `I2C_ADDR` / `I2C_BUS_REFRESH_TICKS` | `2` / `0x40` / `10` | adapter port, INA3221 address, bus-voltage refresh cadence |
| `SOLO_DT_C` / `SOLO_DT_WIN_S` / `SOLO_DT_HOLD_S` | `3` / `0.35` / `1.0` | die-temperature solo trigger (`0` = off) |
| `BYPASS_SELF_W` | `5` | follower NVML watts below this = sensor bypassed |
