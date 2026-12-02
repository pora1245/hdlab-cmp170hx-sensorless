# Governor v3: estimator, control law, calibration and logs

`governor/cmp_sensorless_governor.py` — pure Python 3 standard library + `ctypes` (`libnvidia-ml.so.1`).
One process governs one sensorless card (`FOLLOWER`) from ≥ 2 healthy cards (`LEADERS`).

## 1. Estimator

Per card (from `card_profiles.json`):

```text
P_static(c)  = p8_idle_w + leak_w_per_c * T_core + (p0_idle_delta_w if sm_mhz > 420)
dyn_from_b   = max(0, P_b - P_static(b)) * peer_scale[b] * clamp(f_self / f_b, 0.2, 2.5) ** dvfs_gamma
               (0 if the follower is truly idle: util == 0, f <= 300 MHz, while util_b > 20)
est_coupled  = P_static(self) + sum(peer_weight[b] * dyn_from_b) / sum(peer_weight[b])   # over live leaders
est_solo     = P_static(self) + solo_dyn_w_at_ref * (f_self / solo_ref_mhz) ** solo_gamma
est_raw      = max(est_coupled, est_solo)  in solo mode, else est_coupled
est_ema      = EMA(est_raw, EMA_S = 0.35 s)
```

* **Solo mode**: follower busy (`util ≥ 25 %` or `mem util ≥ 15 %`, clock > 500 MHz) while every leader is quiet
  (`< 68 W` and `< 5 %` util) for `SOLO_DEBOUNCE_S = 0.15 s` (3 ticks; TP4 lockstep skew is < 5 ms so it never
  triggers falsely in serving). `solo_dyn_w_at_ref` is the dense-GEMM worst case at 1,095 MHz (+2 %), because
  utilisation cannot tell a 139 W kernel from a 321 W one.
* A leader reading `< LEADER_BYPASS_W` (10 W) is treated as bypassed and ignored (a real CMP never idles < ~36 W).

Fitted values on the reference server (4 cards, 108–128 SM): idle 27–31 W + 0.23–0.41 W/°C, P0 step ≈ 8.3 W,
`peer_scale` 0.98–1.02, `dvfs_gamma` 1.7 (history favours the lowest value; lower is also the safer side),
solo envelope 239–274 W at 1,095 MHz.

Cross-validated accuracy (leave-one-dataset-out, 1 s historical data; error = estimate − real sensor):

| card | leaders | cap | MAE all | MAE loaded | bias | p1 | p99 |
|---|---|---|---|---|---|---|---|
| 128 SM | 2 others | 300 W | 6.26 | 10.17 | +0.45 | −44.3 | +31.4 |
| 128 SM | 3 others | 300 W | 5.65 | 9.08 | +0.19 | −36.5 | +28.6 |
| 110 SM | 3 others | 300 W | 5.86 | 9.53 | −3.65 | −30.5 | +28.0 |
| 108 SM | 3 others | 300 W | 4.93 | 8.10 | +0.04 | −31.3 | +28.6 |
| 126 SM (sensorless later) | 3 others | 300 W | 5.01 | 8.14 | −0.35 | −31.7 | +27.6 |
| 126 SM | 2 others | 200 W | 7.12 | 8.16 | −1.06 | −28.0 | +27.4 |

The wide p1 tails of 1 s data come from bursty transitions sampled out of phase; 50 ms live calibration narrows
them. Known structural bias: when a high-SM card is power-limited at 300 W its clock settles lower than the
leaders', and the `(f ratio)^γ` term then under-counts it (≈ −20 W steady on the 128-SM card). The target margin
covers it (§3).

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

## 3. Targets and calibration

* `TARGET_W=auto` → the follower profile's `recommended_target_w = clamp(300 − margin, 265, 285)`, where
  `margin = max(15, |p1|)` of the matched-smoothing error (`est_ema − EMA(actual)`) on loaded samples.
* A sensorless card cannot be measured, so `calibrate_card_profiles.py --twin SRC=DST` derives it from a healthy
  card with a similar SM count: `margin_DST = max(margin_SRC + 3 W, 18 W)`, target clamped to 272–283 W.
  Production: 128-SM twin live margin 29.5 W → 32.5 W → **272.0 W** for the 126-SM sensorless card
  (healthy cards: 270.5 / 280.8 / 285.0 W, used only when one of them is the virtual follower).
* `calibrate_card_profiles.py` samples all profile cards every 50 ms while a load runs, fine-tunes
  `p8_idle_w`, `p0_idle_delta_w` and `peer_scale` with a bounded blend toward the prior (`--blend 0.5`,
  `--max-static-shift 4 W`, `--max-scale-shift 0.08`), prints a before/after table and writes the profile
  atomically with a timestamped backup. `--from-trace` re-fits offline from a recorded `--trace-out` file.
* Use synchronized load phases only (`multilevel_load.py --mode sync`); solo phases and 100 ms duty-cycle beating
  against the sensor inflate the margin.

## 4. Validation history

| Stage | Setup | Result |
|---|---|---|
| offline | self-test (86 checks) + fake-NVML closed loop (4 scenarios) | pass |
| live, dry run | 128-SM healthy card as virtual follower, 2 leaders, multi-level load | idle error 0.5 W MAE; HBM copy −2.5 W; heavy 300 W steady −20 W (structural, covered by margin) |
| live, active | same, target 270.5 W, coupled heavy load + 5 s solo burst | 0 false trims, 0 faults; solo flag +0.56 s (NVML util averaging), clock capped the same tick, true power ≤ 272 W from +0.75 s, steady 269 W |
| production, first hour | sensorless 126-SM card, 3 leaders, target 272 W, TP4 LLM serving | est peak 276 W, 79 capped ticks (≈ 4 s) in 90 s of load, lowest ceiling 1,380 MHz, clock mean 1,465 MHz, 57 °C / 63 °C HBM, 0 trims, 0 faults; smoke tests pass, batch benchmark wall times within run-to-run noise of the all-healthy baseline |
| production, 6 h | same | **452,994 ticks, 0 Xid, 98.5 % at 1,470 MHz, 0.0 % TP4 slowdown, max 61 °C / 66 °C HBM** |

## 5. Logs

* journal, every `LOG_EVERY` s: `{"ev":"tick","target_w":272.0,"est_w":…,"ceiling":1470,"mode":"open","solo":false,
  "actual_w":null,"err_w":null,"follower_mhz":…,"follower_c":…,"follower_hbm_c":…,"trim":0,"stage":0,
  "leader_w":[…],"lock_writes":…,"n":…,"faults":0,"solo_ticks":0,"capped_ticks":…,"est_max":…,"ceil_min":…}`
* other events: `start` (resolved leaders, dropped leaders + reason, target and its source), `failsafe`
  (reason), `kill`, `failsafe-oneshot`, `reset-clocks`, `exit`, `crash`.
* `--trace-file x.jsonl` (or `TRACE_FILE=`): one line per 50 ms tick with every estimator term, per-leader
  readings, ceiling, mode, thermal state, and `actual_w` / `err_w` when the follower's own sensor is alive.

## 6. CLI

```text
cmp_sensorless_governor.py                 govern (systemd)
            --dry-run                      estimate + log, never write clocks
            --trace-file <path>            50 ms JSONL samples
            --failsafe                     one-shot: lock follower to <= FAILSAFE_MHZ (ExecStopPost)
            --reset-clocks                 nvmlDeviceResetGpuLockedClocks on FOLLOWER, remove state file
            --self-test                    offline asserts (no GPU needed)
            --help
```
