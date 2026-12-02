# NVIDIA CMP 170HX (GA100) `Xid 62` / `PMU halted` — Zero-Slowdown Sensorless Operation

**English** | [한국어](README.ko.md)

> Root cause, field fix and a production-tested workaround for **NVIDIA Xid 62 (`PMU halted`)** and
> **`RmInitAdapter failed (0x62:0x40:2130)`** on **CMP 170HX (GA100)** cards after a **VFI unlock**
> (`gpu-unlock`, fuse/“Goldilocks” voltage-glitch mod). The cause is a dead or degraded **`INA3221`** power
> monitor bus (**PMU I2C port 2 = `I2CC`, address `0x40`**). The workaround keeps such a card in service at
> full speed: **VBIOS “Candidate K” RAM overrides** (lift the **`SW Power Cap 210 MHz`** lock) plus a host-side
> **v3.1 calibrated multi-sensor, sensorless power governor**.

| Production result (4× CMP 170HX, TP4 LLM serving, 1 card sensorless) | |
|---|---|
| Uptime verified | **6+ h, 452,994 governor ticks (50 ms), 0 Xid** |
| Serving speed vs. stock 4 × 300 W | **0.0 % TP4 slowdown** |
| Sensorless card at the open **1,470 MHz** ceiling | **98.5 %** of ticks |
| Max temperature, sensorless card | **61 °C core / 66 °C HBM** |
| Estimator accuracy (cross-validated, loaded samples) | **MAE 8–10 W** per card |
| v3.1 vs. a real wattmeter (`INA3221` read over `/dev/i2c` on cards booted in true bypass mode) | **MAE 2.6 W at the 300 W cap, 6.2 W all steady load, R² 0.92; 0 % of steady-saturated ticks > 300 W** |

Everything here is clean-room, **Apache-2.0**, pure Python 3 standard library (+ `ctypes` for NVML / BAR0).
**No NVIDIA firmware is distributed**: the VBIOS overrides are generated from *your own* card's dump.

> [!CAUTION]
> The “Candidate K” VBIOS overrides **switch off the card's own power sensing and most of its power-limit
> policies**. Booted that way, the card reports a dummy `1.55 W` and can draw far more than 300 W on its own.
> **Never boot it without the governor running** and ordered before every GPU workload. Read
> [Risks and mandatory safety rules](#4-risks-caveats-and-mandatory-safety-rules) first. You use this at your own risk.

---

## Contents

1. [The problem: `Xid 62` deep dive and hardware root cause](#1-the-problem-xid-62-deep-dive-and-hardware-root-cause)
2. [Investigation timeline and eliminated hypotheses](#2-investigation-timeline-and-eliminated-hypotheses)
3. [How the sensorless system works](#3-how-the-sensorless-system-works)
4. [Risks, caveats and mandatory safety rules](#4-risks-caveats-and-mandatory-safety-rules)
5. [Step-by-step usage guide](#5-step-by-step-usage-guide)
6. [Repository layout and tests](#6-repository-layout-and-tests)

Deeper notes: [docs/vbios-power-tables.md](docs/vbios-power-tables.md) (VBIOS `BIT 'P'` tables, override format,
every candidate tried) · [docs/governor-v3.md](docs/governor-v3.md) (estimator, control law, calibration, logs) ·
[docs/reliability-scorecard.md](docs/reliability-scorecard.md) (accuracy and > 300 W risk measured against a real
wattmeter; [한국어](docs/reliability-scorecard.ko.md)).

---

## 1. The problem: `Xid 62` deep dive and hardware root cause

### 1.1 Symptoms and failure chain

A card that worked fine after its VFI unlock suddenly drops out — at idle, during an idle↔load transition, or in
the middle of LLM decoding — and from then on **fails at every boot**:

```text
NVRM: Xid (PCI:0000:e1:00): 62, pid=..., 00021459 00020f55 0001d33e 0001ce62 00001ce8 0001dab6 00000011
NVRM: Xid (PCI:0000:e1:00): 154, GPU recovery action changed from 0x0 (None) to 0x2 (PF FLR)
...                         (next boot)
NVRM: GPU 0000:e1:00.0: PMU has halted
NVRM: RmInitAdapter failed! (0x62:0x40:2130)
$ nvidia-smi -r -i 0000:e1:00.0   ->   "Resetting GPU ... is not supported"
```

1. **`Xid 62`** — the PMU (power-management falcon microcontroller inside the GPU) halts. The 7 hex words are the
   halt PC followed by its `TRACEPC` ring (confirmed with [`diag/pmu_trace.py`](diag/pmu_trace.py)).
2. **`Xid 154`** — the driver asks for a PF FLR (function-level reset); it does not help.
3. **`RmInitAdapter failed (0x62:0x40:2130)`** at the next driver load — `0x62` = the PMU halted again during
   init. Warm reboots, `nvidia-smi -r` (not supported on this board) and even 30–90 s cold AC power cycles do not
   bring it back.

Observed `Xid 62` signatures (all followed by `RmInitAdapter failed (0x62:0x40:2130)`):

| Form | Words | Seen |
|---|---|---|
| runtime halt | `00021459 00020f55 0001d33e 0001ce62 00001ce8 0001dab6 00000011` | 3 different cards |
| runtime halt (variant) | `00021459 00021441 00020f55 0001d33e 0001ce62 00001ce8 00000011` | during TP4 serving |
| boot failure B | `000165cc 00016609 0001d803 0001daf3 0000014d 00005bc7 00000011` | 2 cards at boot |
| boot failure C | `00021459 00020f55 0001720f 000170ac 00016524 00016609 00000011` | at boot |

### 1.2 The smoking gun: a NACK from `0x40` on I2C port 2

Reading the halted PMU and the PMGR I2C controller **read-only** through BAR0 ([`diag/i2creg.py`](diag/i2creg.py))
showed the same picture on every failing card:

| | PMU `CPUCTL` | I2C port 2 control | port 2 address | meaning |
|---|---|---|---|---|
| failing card | `0x50` (**halted**) | **`0x200000b0`** (bit 29 only) | **`0x40`** | PMU addressed the **INA3221** and got **NACK** |
| healthy card | `0x40`/`0x60` (running) | `0x000000b0` idle / `0xe00000b0` busy | `0x3040` | normal reads |

`0x200000b0` never appeared in ~4,300 samples on healthy cards. Ports 0, 1 and 3 looked identical on good and bad
cards. Booting the bad card with the sensor bypass (so it initialises) and scanning port 2 from the host
([`diag/i2cscan.py`](diag/i2cscan.py), [`diag/i2cprobe.py`](diag/i2cprobe.py)):

| Card | Port-2 responders (`0x23 0x24 0x25 0x26 0x40`) | INA3221 |
|---|---|---|
| healthy | all 5, every time | TI `0x5449` / die `0x3220`, 12.16–12.19 V on 3 channels |
| SLOT1 card (before cleaning) | addresses ACK but **data reads `0xFF`** (stuck-high SDA); sometimes only `0x25` | 0 / 20 reads |
| SLOT3 and SLOT4 cards | **none at all** — even the VRM controller `0x25` is silent | — |

So it is **not one dead chip**: the whole **bus path** is failing. The INA3221 itself sits at the far end of the
board next to the 12 V input; it was fine (it answered normally again after cleaning).

### 1.3 Hardware root cause: the VFI tap on `I2CC`

```text
                      CMP 170HX board (simplified)                       12 V input
   GA100 PMU ── I2C port 2 (1.8 V side) ──┐                               │
                                          │                               │
                                   ┌──────┴──────┐  I2CC_3V3_SDA/SCL      │ shunts
                                   │    Q808     │ ════════╦══════════════╪════════╗
                                   │ dual N-MOSFET│        ║              │        ║
                                   │ level shifter│        ║        ┌─────┴────┐   ║
                                   │  1.8 V↔3.3 V │        ║        │ INA3221  │   ║
                                   └─────────────┘        ║        │  @0x40   │   ║
                                        ▲                 ║        │ 3-ch pwr │   ║
              VFI unlock: Pico wires ───┘ soldered        ║        └──────────┘   ║
              to the I2CC SDA/SCL vias right next to Q808 ║                       ║
              (+ GND, PEX_RST_BUF*)                ┌──────┴──────┐        weak pull-ups
                                                   │  MP2888B    │        (~mA budget)
                                                   │ NVVDD VRM   │
                                                   │   @0x25     │  (+ 0x23 0x24 0x26)
                                                   └─────────────┘
```

* The VFI (voltage fault injection) unlock solders a Raspberry Pi Pico to the **`I2CC_3V3_SDA/SCL` vias next to
  `Q808`**, the dual N-MOSFET that level-shifts the PMU's 1.8 V I2C to the 3.3 V board bus. Over `I2CC` it
  commands the **MP2888B NVVDD VRM (`0x25`)** to glitch the core voltage at `PEX_RST` release.
* The same bus (PMU **I2C port 2**) carries the **INA3221 (`0x40`)**, the 3-channel monitor that measures the
  12 V input rails. The PMU polls it constantly; at init it *must* answer, or the PMU firmware halts → `Xid 62`.
* I2C is open-drain with weak pull-ups: a few µA–mA of **leakage** on SDA/SCL is enough to stop a slave from
  pulling the line low (NACK) or to keep data stuck high (`0xFF`).

### 1.4 Why it fails days later, and why cleaning fixed two cards out of three

* **Residual solder flux is hygroscopic.** It slowly absorbs moisture; with the DC bias between SDA/SCL, 3.3 V and
  GND this drives **electrochemical migration** and a growing leakage path right at the tap point. That is why a
  card can run for days after the mod and then fail — typically at an idle↔load transition, when the PMU does
  its I2C sequence under changing temperature.
* **Surface cleaning with isopropyl alcohol around the tap permanently fixed the SLOT3 and SLOT4 cards** (each
  had failed once; no relapse since, sensors back, 300 W, bypass removed).
* **The SLOT1 card relapsed — 6 days after the first cleaning and ~12 hours after the second.** It was also the
  only card with the “ACK but `0xFF` data” pattern. Most likely there is **flux trapped under `Q808`** (a surface
  wipe cannot reach it) and/or a **cracked solder joint / lifted pad / via crack** that opens and closes with
  thermal cycling. The physical cure is **hot-air reflow of the tap joints, ultrasonic flux removal, or replacing
  `Q808`**, then re-verification.
* **Repair acceptance test:** on port 2 all five devices answer on every scan, the INA3221 returns `0x5449` /
  `0x3220` and ~12 V on all three channels, and repeated cold power cycles + warm reboots show no `Xid 62`.

---

## 2. Investigation timeline and eliminated hypotheses

### 2.1 Timeline (4 × CMP 170HX, 80 GiB, PCIe Gen4 x16, 300 W, open driver + `gpu-unlock`)

| When | Card | What happened | Outcome |
|---|---|---|---|
| Day 0 | SLOT1 | `Xid 62 → 154` three times (bench start, after bench, idle) | every boot: `RmInitAdapter failed (0x62:0x40:2130)` |
| Day 0 night | SLOT1 | 3 drivers, unlock off, slower I2C, cold power cycle, slot swap | all fail — **the fault follows the card** |
| Day 0–1 | SLOT1 | boot with sensor bypass, scan bus | addresses ACK, data `0xFF`, INA3221 0/20 |
| Day 1 | SLOT1 | **1st surface cleaning** | host I2C reads normal again; boots without bypass in 5 of 7 reboots; 3,120 I2C reads at 300 W, 0 failures |
| Day 2–3 | SLOT4 | 3 halts during serving, then permanent | port 2 NACK `0x40`; bypass scan: **0 responders** |
| Day 3 | SLOT4 | **cleaning** | fixed, no relapse |
| Day 3 | SLOT3 | `Xid 62 → 154 → 45` during decoding | same signature, 0 responders |
| Day 3 | SLOT3 | sensorless operation with bypass + Candidate K + v2 follower, 4 cards at 200 W (~5 h) | **0 Xid, serving kept** |
| Day 3 | SLOT3 | **cleaning** | fixed, bypass removed, back to 300 W |
| Day 7 | SLOT1 | `Xid 62 → 154` in production (~6 days after cleaning #1) | port 2 NACK `0x40` again |
| Day 8 | SLOT1 | **2nd cleaning** | boots, then **`Xid 62` after ~12 h** of TP4 serving |
| Day 9 | SLOT1 | still failing after further handling | → **sensorless production with the v3 governor** |

### 2.2 What was tested and ruled out

| Hypothesis / test | Result |
|---|---|
| PCIe slot / riser (swap slots) | the fault **followed the card** |
| Warm reboot, cold AC power cycle 30–90 s | still `RmInitAdapter failed` |
| Driver: stock proprietary, open-module forks, unlock module disabled | identical `Xid 62` signature → driver-independent PMU firmware path |
| `gpu-unlock` HBM PLL governor / P8 idle state (idle↔load transition theory) | disabling both: still `Xid 62`; failures also at full load and at boot → dropped |
| I2C port 2 speed `400 → 60 kHz` (CCB speed-code override in VBIOS) | still `Xid 62` |
| Power / thermal / PCIe signal integrity | Xids at 25–36 W idle, 27–30 °C; AER/LnkSta clean |
| InfoROM corruption | no `Xid 63/64` → unlikely |
| Dead INA3221 chip | it answers normally after cleaning → it is the **bus**, not the chip |

### 2.3 Sensor bypass alone: boots, but `SW Power Cap` locks the card at 210 MHz

The first workaround was the classic **sensor bypass** as two VBIOS RAM overrides:
`PWR_DEVICE[1]` (the INA3221) class `0x01 → 0x00`, and power **channels 4–6** (its three rails) class
`sensor → estimated`. The PMU no longer talks to the INA3221, so the card initialises: `Xid 0`, 80 GiB, Gen4 —
but `nvidia-smi` shows **`1.55 W`** and, as soon as load arrives, **`SW Power Cap` (throttle reason `0x4`)
pins the SM clock to `210 MHz`** (92 % of samples under 4-card load). The policies that still referenced the
now-“estimated” rails mis-fired.

### 2.4 VBIOS reverse engineering: Candidate K

Parsing the `BIT 'P'` v2 tables ([`tools/parse_vbios_power_tables.py`](tools/parse_vbios_power_tables.py)) of
VBIOS `92.00.6D.00.0A` showed 20 power-policy rows (67 B each) over 20 channels:

| Row | Policy | Channel | Limit | Candidate K |
|---|---|---|---|---|
| 2 | **TGP** (total graphics power) | ch0 = 4+5+6+10 (board sum) | 100 / 250 / **300 W** | **kept** (cannot be disabled) |
| 3, 4, 5 | rail power | ch4 66 W, ch5 / ch6 175 W | | **disabled** |
| 8, 9 | 8-pin connector current | ch16 / ch17 | 18.4 A | **disabled** |
| 13 | **NVVDD current** | ch19 (VRM telemetry) | **270 A** | **kept** |
| 0, 1, 15 | very high ceilings | ch1 / ch12 | 5001 W / 1001 W | kept |

Rules learned on real hardware (each costs a reboot):

* **romOverride entry format:** `92 00 6D 00 0A` (VBIOS version) + 3-byte image offset (LE) + 2-byte length (BE) + data.
  The extended image (`0x26000..0x41a00`) must sum to 0 mod 256, fixed via its last byte.
* **Any entry with more than 75 data bytes is silently ignored.** A single 1,006 B “disable everything” patch
  appeared to load and changed nothing (candidates C, D, G). Rows must be split: two adjacent 67 B rows fit in
  one 68 B entry, a third does not → `J1` = rows 3–4, `J2` = row 5, `J3` = rows 8–9.
* **Disabling TGP (row 2) breaks init:** `GSP_INIT` fails with `0x40` (candidates E, P6).
* Disabling rows 0/1/15/13 together with the rest (10–11 entries) also failed init (candidates J, J').
* Disabling only NVVDD row 13 changed nothing (candidate A).
* **Candidate K = bypass + rows 3–5 + rows 8–9 off, no P8 entry, 7 entries: `SW Power Cap` gone.** Under
  identical 4-card load, 1,471 of 1,474 samples showed throttle reason 0 and the card's clock tracked the healthy
  cards (median difference 0 MHz). TGP, NVVDD 270 A and the thermal policies stay active.

[`tools/build_vbios_overrides.py`](tools/build_vbios_overrides.py) regenerates exactly these files from a dump and
was verified to reproduce all ten hardware-tested override files byte-for-byte (SHA-256 in
[`tests/test_vbios_override_builder.py`](tests/test_vbios_override_builder.py)).

### 2.5 From the v1/v2 follower to the v3 calibrated governor

Candidate K removes the clock lock, but the card is now **blind**: its own power limit cannot work. In
tensor-parallel (TP4) inference all four cards execute the same kernels at the same moment, so the healthy cards'
live sensors can stand in for the blind one.

| | v1 / v2 “follower” | **v3 calibrated multi-sensor governor** |
|---|---|---|
| Estimate | `1.22 × max(peer power)` | per-card physics: static (idle + leakage·T + P0 step) + each leader's dynamic power × `peer_scale` × `(f_self / f_leader)^γ`, weighted over all leaders |
| Power limits | all 4 cards forced to **200 W** | healthy cards stay at **300 W**; blind card capped at its calibrated `TARGET_W` (272 W; 280.7 W in v3.1) |
| Idle | clock locked to 900 MHz | **open 1,470 MHz ceiling** whenever the estimate is below target (0 ms boost latency) |
| Leader idle, follower busy | invisible | **solo mode** after 0.15 s: conservative per-clock worst-case envelope |
| Thermal | absolute only | **slot-relative** temperature vs. peers (calibrated baselines, e.g. `0.0 °C` delta warn) + absolute stages |
| Error | 65–75 W over-estimation | **MAE 8–10 W** (cross-validated) |
| Serving cost | **15–20 % TP4 slowdown** | **0.0 %** vs. stock 300 W, 6+ h / 452,994 ticks, `Xid 0` |

#### v3.1: measured against a real wattmeter

A healthy card booted on Candidate K behaves exactly like the broken one: NVML shows 1.55 W and the PMU brake is off. Its `I2CC` bus still works, though, so its true board power can be read straight from the `INA3221` over `/dev/i2c`. Three healthy cards (110, 108 and 128 SM) were booted this way one at a time, which gave real ground truth for the sensorless estimate. That led to four changes:

* **Heavy-load boost.**
  - The problem: at a shared 300 W cap, a card's clock reflects its SM count and V-F bin. The `(f ratio)^γ` term misread this as a power gap and underestimated the 128-SM card by −33 W under dense GEMM.
  - The fix: a per-pair `heavy_boost` (close to the SM-count ratio) applies only while the leader sits at its cap below about 1300 MHz.
  - Result: steady 300 W GEMM error is now −3 … +1 W, and serving is unchanged.
* **Die-temperature solo trigger** (`SOLO_DT_C=3`).
  - The problem: NVML utilisation lags a solo burst by about 0.4 s, but the die heats up +5 °C within 0.1 s.
  - Result: the solo flag comes at +0.19 s instead of +0.5 s, and a 108-SM card's burst peak drops from 361 W to 290 W.
* **`--i2c-ground-truth`.** A read-only `INA3221` audit (`W = 1.0221 · Σ V_bus·V_shunt/5 mΩ − 0.62 W`, checked to within 1.6–2.8 W). It is used only for logging, never for control, and is off in production.
* **Bypass-boot calibration** (`calibrate_card_profiles.py --i2c-ground-truth --bypassed-card`).
  - An `INA3221`-based guard replaces the missing PMU brake while the card is being measured.
  - Transitions and solo phases are filtered out of the fit.
  - The blind model was already within 0.5–1.5 W of the per-card fit. The 126-SM sensorless card's target, derived from its 128-SM twin, rose from 272 W to **280.7 W**.

| Card (true bypass, `INA3221` truth) | MAE before → after | Steady heavy at the cap (MAE / bias) | Recommended target |
|---|---|---|---|
| 110 SM | 7.1 → 6.6 W | 1.8 / +1.2 W | 279.3 W |
| 108 SM | 7.2 → 6.9 W | 2.0 / −1.6 W | 283.2 W |
| 128 SM | 7.7 → 6.5 W | 3.9 / +3.5 W | 283.7 W |
| 126 SM sensorless (twin of the 128 SM) | — | — | **280.7 W** |

Full regime-by-regime numbers, the probability of exceeding 300 W, and operating guidance are in [docs/reliability-scorecard.md](docs/reliability-scorecard.md).

---

## 3. How the sensorless system works

```mermaid
flowchart LR
    subgraph GPUs["4 x CMP 170HX, TP4 lockstep"]
        L1["leader card<br/>live INA3221"]
        L2["leader card<br/>live INA3221"]
        L3["leader card<br/>live INA3221"]
        F["sensorless card<br/>Candidate K VBIOS<br/>reads 1.55 W dummy"]
    end
    L1 & L2 & L3 -- "NVML every 50 ms: P, f, T, util" --> G
    F -- "NVML: f, T, HBM T, util" --> G
    P["card_profiles.json<br/>per-card calibration"] --> G
    G["cmp_sensorless_governor.py<br/>estimate -> EMA 0.35 s -> control law"] -- "nvmlDeviceSetGpuLockedClocks(210, ceiling)" --> F
    G -- "fault > 5 s" --> K["KILL_CMD<br/>stop inference containers"]
    S["systemd: Type=notify, WatchdogSec=5,<br/>ExecStopPost --failsafe"] --- G
```

Every 50 ms the governor:

1. **Estimates** the blind card's power from every healthy leader *b*:
   `P_static = p8_idle_w + leak_w_per_c·T + p0_idle_delta_w·[f > 420 MHz]`,
   `dyn_b = max(0, P_b − P_static(b)) · peer_scale[b] · heavy_boost[b]^w_b · (f_self / f_b)^γ` (γ ≈ 1.7).
   `w_b` is 1 only while leader *b* sits at its power cap below about 1300 MHz (v3.1 heavy-load gate).
   `est = P_static + Σ w_b·dyn_b / Σ w_b`. If the follower is busy while every leader idles (**solo mode**: after 0.15 s of utilisation, or at once on a ≥ 3 °C die-temperature jump), it uses `max(est, P_static + solo_dyn_w_at_ref · (f / 1095 MHz)²)`.
2. **Controls**: EMA 0.35 s; below `TARGET_W` → **open ceiling 1,470 MHz**; above → solve the clock that
   brings the model to target, drop at once (raw estimate > target + 60 W, or solo, acts the same tick), rise
   ≤ 120 MHz per tick, jump back to 1,470 only when the model predicts even 1,470 MHz stays 25 W under target.
   Lock writes only on change or every 5 s.
3. **Thermal stages**: (1) slot-relative warning sustained 5 s at ≥ 50 °C → trim 30 MHz/s; (2) ≥ 76 °C core or
   ≥ 82 °C HBM or relative + 2 °C → trim 90 MHz/s at once; (3) **fail-safe** ≥ 85 °C / HBM ≥ 90 °C, a leader
   power limit raised above 305 W, stale samples, NVML errors or lost leaders → clock ≤ 600 MHz (never raised),
   `KILL_CMD` after 5 s.
4. **Audits** itself. If the follower's own sensor is alive (pre-reboot test or a repaired card), `actual_w` and `err_w = est_ema − actual_w` are *logged only*, never used for control. With `--i2c-ground-truth` (v3.1, off by default), a bypassed follower whose `I2CC` bus still works is audited from its `INA3221` instead.

Details, parameters and log format: [docs/governor-v3.md](docs/governor-v3.md). Measured accuracy: [docs/reliability-scorecard.md](docs/reliability-scorecard.md).

---

## 4. Risks, caveats and mandatory safety rules

> [!WARNING]
> **Rule 1 — never boot Candidate K (`J1..J3`) without the governor active.** With Candidate K:
> * `nvidia-smi` / NVML report a **dummy ~`1.55 W`**; `power.limit` is shown but **not enforced**.
> * **TGP (row 2) is still “on” but blind**: its channel 0 is the sum of rails that are now *estimated*, so it
>   no longer limits real board power.
> * Rail-power and connector-current policies are **off**.
> * What remains is **NVVDD current (270 A)** and the VRM's own over-current protection. Those are
>   **electrical emergency trips on the core rail**, sized for short-circuit / fault conditions — **not a
>   300 W continuous board-power (TDP) limit**. They do not see HBM or the 12 V input and will happily let the
>   board run well beyond its thermal and connector design point.
> * Thermal shutdown and thermal slowdown still work; they are the last line, not a power limit.

1. **Install and enable the governor first, then the overrides, then reboot** (see §5). Order every GPU workload
   after it (`systemd/inference-after-governor.conf`). Keep `KILL_CMD` configured.
2. **GPU utilisation % is not power on Ampere.** `utilization.gpu` only says “a kernel was running”: we measured
   **61 % util = 321 W** (dense tensor-core GEMM) vs. **83 % util = 139 W** (light memory-bound kernel). GA100 has
   no NVML GPM metrics (`Not Supported`), so there is no per-SM activity counter. This is why the governor follows
   **leader power** in lockstep, and why **solo mode** (blind card busy, leaders idle) assumes the **worst case
   per clock** (dense GEMM envelope) — it may slightly over-throttle a light solo kernel, by design.
3. **Fixed temperature→power formulas fail under chassis fan curves.** On our chassis a card read
   **200 W @ 62 °C** in one run and **255 W @ 57 °C** in another: the fan controller ramped up with total
   load, so more power produced a *lower* temperature. The governor therefore never infers power from absolute
   temperature; it compares the blind card **to its peers in the same chassis at the same moment**
   (slot-relative deltas calibrated per slot, e.g. warn at `0.0 °C` above the average of two peers).
4. **TP4 lockstep assumption.** The estimator is accurate when all cards run the same model in tensor parallel.
   Independent workloads on the blind card fall back to the conservative solo envelope. Do not raise the leaders'
   power limits above `LEADER_MAX_LIMIT_W` (it triggers the fail-safe on purpose).
5. **Profiles are per physical card.** The example profile is from one server; re-fit and calibrate yours (`fit_historical_profiles.py`, `calibrate_card_profiles.py`). The blind card's own target comes from a healthy **twin** with a similar SM count, plus a margin.
   - v3.1, twin measured in true bypass mode: 128-SM twin margin 16.3 W → **280.7 W**.
   - v3: 29.5 W → 272.0 W.
6. **The underlying defect keeps evolving.** Uncleaned, corrosive flux can keep migrating and attack nearby
   traces (e.g. `PEX_RST_BUF*` next to the tap — a PCIe reset fault would take the card off the bus entirely).
   Treat sensorless operation as a **bridge until a physical repair**, inspect the area periodically.
7. **Do not conformal-coat before a verified clean.** Coating over residual flux traps moisture and ionic
   residue against the bus and can make the leakage worse. Ultrasonic clean, dry thoroughly, verify (repair
   acceptance test in §1.4), *then* coat if you must.
8. **Chassis fan control must not rely on `power.draw`.** The blind card reports ~1.55 W; a fan controller that
   keys off power will think it is idle. Drive fans from **core / HBM temperature and utilisation** (or from the
   healthy cards' power).
9. **Warranty / legality.** These cards are modified hardware; VBIOS RAM overrides are volatile (applied at every
   driver load, nothing is flashed) but you are operating outside every vendor specification.
10. **Bypass-boot calibration (v3.1) puts a healthy card into the same blind state.**
    - Load it only while the calibration's `INA3221` guard (`--guard-w`) **or** the governor is running, never both at once.
    - Give the governor test `I2C_FAILSAFE_W` (e.g. 330 W) as a backstop.
    - Use `--i2c-ground-truth` only on cards whose `I2CC` bus is healthy. **Never** use it on the card with the dead sensor; production keeps `I2C_GROUND_TRUTH=0`.
    - Run `--reset-clocks` afterwards, and restore the production `modprobe.d` file before returning to service.

---

## 5. Step-by-step usage guide

Requirements: Linux, an NVIDIA open kernel module build that accepts per-device `romOverride` entries via
`NVreg_RegistryBinaryFilePerDevice` (the mechanism `gpu-unlock` setups already use), Python ≥ 3.8, root.
PyTorch only for the optional load generator (host or container).

```bash
git clone https://github.com/pora1245/hdlab-cmp170hx-sensorless.git && cd hdlab-cmp170hx-sensorless
python3 -m unittest discover -s tests && python3 governor/cmp_sensorless_governor.py --self-test
```

### ① Diagnose `Xid 62`

```bash
journalctl -k -b -1 | grep -E "Xid|RmInitAdapter"            # when did it halt, which signature
sudo python3 diag/i2creg.py 0000:e1:00.0 0000:81:00.0         # failing card + a healthy one for comparison
#   verdict: XID62-INA3221: PMU halted after an I2C NACK from the INA3221 (port 2, addr 0x40) -> sensor-bus fault
sudo python3 diag/pmu_trace.py 0000:e1:00.0                   # halted PMU's TRACEPC vs. the logged Xid words
```

Optional, once the card can initialise (after ④ or on a diagnostic boot with the governor active):

```bash
sudo modprobe i2c-dev
sudo python3 diag/i2cscan.py --bus e1 --repeat 5    # healthy: ['0x23','0x24','0x25','0x26','0x40'] every pass
sudo python3 diag/i2cprobe.py --bus e1 --repeat 20  # healthy: mfr=0x5449 die=0x3220 bus_V≈12.17 V, 20/20
```

“Nothing answers” or “ACK but `0xFFFF`” = bus fault at the tap (§1.3) → plan a physical repair; meanwhile
continue below.

### ② Generate the VBIOS overrides and the `modprobe.d` file

```bash
sudo python3 tools/prom_dump.py 0000:e1:00.0 ./dump      # BAR0 is readable even after RmInitAdapter failed
sudo python3 tools/prom_dump.py 0000:81:00.0 ./dump      # a healthy card, to prove the files can be shared
python3 tools/parse_vbios_power_tables.py --summary ./dump/prom-0000:e1:00.0.bin
python3 tools/build_vbios_overrides.py --prom ./dump/prom-0000:e1:00.0.bin \
    --compare-prom ./dump/prom-0000:81:00.0.bin \
    --sensorless 0000:e1:00.0 --healthy 0000:81:00.0,0000:a1:00.0,0000:c1:00.0 --out ./overrides
```

Output: `overrides/healthy/{ecc,p8,chk-p8}`, `overrides/candidate-k/{ecc,e1-pwrdev,e1-pwrch,J1,J2,J3,K-chk}`,
`overrides/99-cmp170hx-sensorless.conf`, `SHA256SUMS`, `manifest.json`. The builder refuses unknown VBIOS
versions, already-patched dumps, any entry > 75 B, and checks the checksum of every bundle. Stage the firmware
files now (harmless without the `modprobe.d` file):

```bash
sudo install -d /lib/firmware/nvidia/cmp170hx-sensorless
sudo cp -r overrides/healthy overrides/candidate-k /lib/firmware/nvidia/cmp170hx-sensorless/
```

> [!IMPORTANT]
> Only one `NVreg_RegistryBinaryFilePerDevice` definition takes effect. If a `gpu-unlock` overrides service
> generates its own (e.g. under `/run/modprobe.d/`), disable it: the generated file already contains the
> healthy cards' standard `ecc` / `p8` / `chk-p8` entries.

### ③ Validate live on a healthy GPU *before* rebooting

Use a healthy card as a **virtual follower**: its real sensor stays alive and becomes ground truth (`actual_w`,
`err_w`), while the governor controls it exactly as it would control the blind card.

```bash
# 3a. profiles: offline fit from recorded telemetry (optional), then 50 ms live calibration on healthy cards
python3 governor/fit_historical_profiles.py --data-dir ./telemetry --card-meta cards.json --out card_profiles.json
cp governor/card_profiles.example.json card_profiles.json     # or start from the example and calibrate:
sudo python3 governor/calibrate_card_profiles.py --profiles card_profiles.json \
    --cards 0000:81:00.0,0000:a1:00.0,0000:c1:00.0 --twin 0000:81:00.0=0000:e1:00.0 --duration 75 \
    --load-cmd "python3 governor/multilevel_load.py --start-in 5 --mode sync --gpus 0000:81:00.0,0000:a1:00.0,0000:c1:00.0" \
    --trace-out /tmp/cal.jsonl            # add --no-write for a trial run; writes a timestamped backup

# 3b. dry run (logs only, no clock writes) with load running
sudo FOLLOWER=0000:81:00.0 LEADERS=0000:a1:00.0,0000:c1:00.0 PROFILES_PATH=$PWD/card_profiles.json \
    python3 governor/cmp_sensorless_governor.py --dry-run --trace-file /tmp/dry.jsonl
# 3c. active control incl. a 5 s solo burst on the virtual follower, then release its clocks
sudo FOLLOWER=0000:81:00.0 LEADERS=0000:a1:00.0,0000:c1:00.0 PROFILES_PATH=$PWD/card_profiles.json \
    python3 governor/cmp_sensorless_governor.py --trace-file /tmp/active.jsonl &
python3 governor/multilevel_load.py --start-in 5 --mode both --solo-bdf 0000:81:00.0 \
    --gpus 0000:81:00.0,0000:a1:00.0,0000:c1:00.0
sudo kill %1; sudo FOLLOWER=0000:81:00.0 python3 governor/cmp_sensorless_governor.py --reset-clocks
python3 - <<'EOF'      # quick verdict: estimate error and true power under control
import json; r=[json.loads(l) for l in open("/tmp/active.jsonl")]; a=[x for x in r if x["actual_w"]]
print("ticks", len(r), "err mean %.1f W" % (sum(x["err_w"] for x in a)/len(a)), "max actual %.0f W" % max(x["actual_w"] for x in a))
EOF
```

Pass criteria we used: idle error < 1 W, no false thermal trims, no fail-safe, solo burst clamped within
~0.75 s, steady capped power ≈ target. (On a healthy virtual follower its own PMU still enforces 300 W too.)

### ④ Install the governor, order it before inference, then switch on Candidate K

```bash
sudo install -d /opt/cmp-sensorless-governor
sudo install -m 0755 governor/cmp_sensorless_governor.py governor/calibrate_card_profiles.py /opt/cmp-sensorless-governor/
sudo install -m 0644 card_profiles.json /opt/cmp-sensorless-governor/
sudo install -m 0644 systemd/cmp-sensorless-governor.default /etc/default/cmp-sensorless-governor   # edit FOLLOWER/LEADERS/KILL_CMD
sudo install -m 0644 systemd/cmp-sensorless-governor.service /etc/systemd/system/
sudo install -D -m 0644 systemd/inference-after-governor.conf /etc/systemd/system/<your-inference>.service.d/after-governor.conf
sudo systemctl daemon-reload && sudo systemctl enable cmp-sensorless-governor.service
# only now: hand the overrides to the driver at the next boot
sudo install -m 0644 overrides/99-cmp170hx-sensorless.conf /etc/modprobe.d/
sudo update-initramfs -u            # if the nvidia module is loaded from the initramfs (Debian/Ubuntu)
sudo reboot
```

After the reboot:

```bash
journalctl -k -b | grep -cE "Xid|RmInitAdapter failed"                  # expect 0
nvidia-smi --query-gpu=pci.bus_id,power.draw,clocks.sm,clocks_event_reasons.active --format=csv
#   the sensorless card shows ~1.55 W; no SW Power Cap (0x4) under load
systemctl status cmp-sensorless-governor; journalctl -u cmp-sensorless-governor -f
#   {"ev": "tick", "target_w": 280.7, "est_w": ..., "ceiling": 1470, "mode": "open", "faults": 0, ...}
```

Rollback: remove `/etc/modprobe.d/99-cmp170hx-sensorless.conf`, `update-initramfs -u`, reboot (the card returns
to `Xid 62` until repaired). Keep the governor enabled until the overrides are gone.

### ⑤ Optional (v3.1): ground-truth calibration on Candidate-K bypass boots

This measures the estimator against a real wattmeter. Each healthy card X is booted once on Candidate K, so it is as blind as the broken card. Its intact `I2CC` bus still lets Linux read its `INA3221`. The sensorless card stays on Candidate K the whole time and idles.

```bash
# per healthy card X (one reboot each): X and the sensorless card get candidate-k, the others stay healthy
python3 tools/build_vbios_overrides.py --prom ./dump/prom-0000:e1:00.0.bin --out ./overrides-bypass-X \
    --sensorless 0000:e1:00.0,0000:X1:00.0 --healthy <the other healthy BDFs>
sudo install -m 0644 overrides-bypass-X/99-cmp170hx-sensorless.conf /etc/modprobe.d/ && sudo update-initramfs -u && sudo reboot
# stop inference first; after the reboot X reads 1.55 W in nvidia-smi. Run from the repo root:
P=/opt/cmp-sensorless-governor/card_profiles.json; G=governor
sudo python3 $G/calibrate_card_profiles.py --profiles $P --upgrade-v31                     # once: add v3.1 keys
sudo FOLLOWER=0000:X1:00.0 PROFILES_PATH=$P python3 $G/cmp_sensorless_governor.py --i2c-probe   # ID 0x5449, ~40-50 W idle
# (a) calibrate: X from its INA3221 with the 295 W INA3221 guard as its brake; leaders from NVML
sudo python3 $G/calibrate_card_profiles.py --profiles $P --i2c-ground-truth --bypassed-card 0000:X1:00.0 \
    --duration 90 --trace-out /tmp/cal-X.jsonl --load-cmd "python3 $G/multilevel_load.py --start-in 5 --mode sync --gpus <X + leaders>"
#     for the healthy twin of the sensorless card add: --twin 0000:81:00.0=0000:e1:00.0
# (b) closed loop: governor on X (INA3221 audit only) with synced heavy load + a 5 s solo burst on X
sudo FOLLOWER=0000:X1:00.0 LEADERS=auto EXPECT_LEADERS=2 PROFILES_PATH=$P I2C_FAILSAFE_W=330 \
    python3 $G/cmp_sensorless_governor.py --i2c-ground-truth --trace-file /tmp/gov-X.jsonl &
python3 $G/multilevel_load.py --start-in 5 --mode both --solo-bdf 0000:X1:00.0 --gpus <X + leaders> | tee /tmp/load-X.out
sudo kill %1; sudo FOLLOWER=0000:X1:00.0 python3 $G/cmp_sensorless_governor.py --reset-clocks
python3 $G/calibrate_card_profiles.py --summarize-gov-trace /tmp/gov-X.jsonl --phases /tmp/load-X.out --target-w <target>
```

When every card is done, reinstall the production `99-cmp170hx-sensorless.conf` (only the broken card on candidate-k), `update-initramfs -u`, and reboot. Reference results: §2.5 and [docs/reliability-scorecard.md](docs/reliability-scorecard.md).

### ⑥ After a physical repair: re-calibrate the card

1. Switch the repaired card from `candidate-k` to the `healthy` bundle (re-run ② with it in `--healthy`), reboot.
2. Verify: `diag/i2cscan.py` (5/5 responders every pass), `diag/i2cprobe.py` (20/20 valid reads), no `Xid` over
   several cold and warm boots.
3. Refresh its profile with its now-live sensor:
   `sudo python3 /opt/cmp-sensorless-governor/calibrate_card_profiles.py --profiles /opt/cmp-sensorless-governor/card_profiles.json --cards 0000:e1:00.0 --load-cmd "..."`
   (use `--mode sync` loads only — solo phases are transients that pollute the fit).
4. With no sensorless card left, `systemctl disable --now cmp-sensorless-governor` and drop the inference
   drop-in. Keep the profile: if the bus fails again, you are one reboot away from sensorless operation.

---

## 6. Repository layout and tests

```text
governor/  cmp_sensorless_governor.py   v3.1 governor (stdlib + ctypes NVML), --self-test, --i2c-ground-truth, --i2c-probe
           calibrate_card_profiles.py   50 ms live calibration, bypass-boot INA3221 mode + guard, twin rule, --upgrade-v31
           fit_historical_profiles.py   offline profile fitter (leave-one-dataset-out CV) from CSV/JSONL telemetry
           multilevel_load.py           synchronized multi-phase (+ solo) PyTorch load for calibration/validation
           card_profiles.example.json   example 4-card v3.1 profile, bypass-boot calibrated (re-fit for your hardware!)
diag/      i2creg.py  pmu_trace.py  i2cscan.py  i2cprobe.py        Xid 62 triage (BAR0 read-only / i2c-dev)
tools/     prom_dump.py  parse_vbios_power_tables.py  build_vbios_overrides.py
systemd/   cmp-sensorless-governor.service  cmp-sensorless-governor.default  inference-after-governor.conf
tests/     test_closed_loop_sim.py (fake-NVML closed loop)  test_v31_features.py (INA3221 reader, heavy boost,
           solo trigger, bypass calibration, i2c guard)  test_vbios_override_builder.py
docs/      vbios-power-tables.md  governor-v3.md  reliability-scorecard.md  reliability-scorecard.ko.md
```

```bash
python3 -m unittest discover -s tests -v          # ~1 min (closed-loop scenarios run in real time)
python3 governor/cmp_sensorless_governor.py --self-test
CMP_PROM_DUMP=./dump/prom-0000:e1:00.0.bin python3 -m unittest tests.test_vbios_override_builder -v
#   ^ optional: proves your 92.00.6D.00.0A dump reproduces the hardware-verified override files bit-for-bit
```

## License and disclaimer

Apache License 2.0 — see [LICENSE](LICENSE). Not affiliated with or endorsed by NVIDIA. “NVIDIA”, “CMP” and
“GA100” are trademarks of NVIDIA Corporation. Modifying GPU firmware behaviour and running hardware outside its
power design can damage it; the authors accept no liability.
