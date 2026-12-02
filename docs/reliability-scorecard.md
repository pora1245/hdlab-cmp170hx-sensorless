**English** | [한국어](reliability-scorecard.ko.md)

# Reliability scorecard: sensorless governor vs. a real wattmeter

How trustworthy is the sensorless estimate, and how close to 300 W does a card with a dead sensor really run? This page measures it against true board power.

**The test setup:**
- Three healthy CMP 170HX cards (110, 108 and 128 SM) were each booted on the Candidate-K overrides, one at a time.
- In that state NVML shows the 1.55 W dummy and the PMU power brake is off, exactly like a card whose `INA3221` is dead.
- But on these cards the `I2CC` bus still worked. The true board power was therefore read straight from the `INA3221` (address `0x40`) over `/dev/i2c`, while the governor ran from the healthy leaders' NVML readings.

**The governor version tested:** v3.1. It adds:
- a heavy-load boost on top of v3;
- a die-temperature solo trigger;
- a read-only `--i2c-ground-truth` audit mode.

## How INA3221 readings become board watts
`W = 1.0221 × Σ_ch (V_bus · V_shunt / 0.005 Ω) − 0.62 W`, i.e. an effective shunt of 4.89 mΩ.

**Accuracy:** checked against NVML `power.draw.instant` from 36 W to 310 W on 4 cards. Fitted on 3 cards and tested on the 4th, the average error is 1.6–2.8 W.

**Why not the simple formula:** 5 mΩ + 1.55 W reads 1.2 W high at idle and 3–6 W low at 300 W.

**Read cadence:** the shunt registers (`0x01/0x03/0x05`) every 50 ms tick, the bus registers (`0x02/0x04/0x06`) every 10 ticks. That is about 8.5 ms of I2C time per tick.

## Definitions used in every table
- **err** = estimate − actual. Negative means the estimate is low, which is the unsafe side.
- **under99 / under99.9**: how far the true power sat above the estimate in the worst 1 % / 0.1 % of samples.
- **0.35 s avg**: the same measure after smoothing the actual power over 0.35 s, the governor's own window. This is the number that matters for sustained power.
- **blind**: the model before the card's own calibration. A card with a dead sensor is always in this state.

## 1. Blind transfer: the three cards pooled, standing in for a dead-sensor card
| Regime | n (50 ms) | MAE blind → calibrated | Bias blind → calibrated | under99 / under99.9 (0.35 s avg), blind | R² |
|---|---|---|---|---|---|
| Idle (P8/P0 on Candidate-K) | 2549 | 1.8 → 1.6 W | +0.9 → +0.8 W | 10.2 / 12.7 W | — |
| Serving-like 80–265 W, leaders below cap | 652 | 8.5 → 7.8 W | −3.7 → −2.5 W | 23.1 / 28.3 W | 0.72 |
| Duty-cycled bursts ≥ 265 W, leaders below cap | 317 | 10.7 → 10.7 W | −5.5 → −3.9 W | 20.4 / 21.8 W | — |
| **Saturated: leaders at the 300 W cap (prefill, dense GEMM)** | 681 | **5.5 → 2.6 W** | **+3.1 → +1.0 W** | **5.2 / 17.9 W** | — |
| All steady coupled load | 1650 | 7.7 → 6.2 W | −1.3 → −1.3 W | 20.2 / 27.6 W | **0.90 → 0.92** |
| Transient edges (< 0.5 s steps) | 427 | 37.8 W | −2.5 W | 35.8 / 49.9 W | 0.33 |

**What the heavy-load boost fixed.** Under dense GEMM the plain v3 model estimated −33 W on the 128-SM card. The cause: at a shared 300 W cap, a card's clock reflects its SM count, and the clock-ratio term misreads that as a power difference. With the v3.1 boost, which only switches on while the leader sits at its cap below about 1300 MHz, saturated bias is −3 … +12 W blind and −2 … +3 W after calibration.

**How much calibration adds.** A card's own calibration improves the average error by only 0.5–1.5 W. The blind model is already close to its best.

## 2. Closed loop: governor on the bypassed card, INA3221 for audit only
Two runs, target about 283 W, 50 ms ticks:

| Regime | Ticks | Share > 300 W | Peak | Longest run > 300 W |
|---|---|---|---|---|
| Saturated steady (dense GEMM at cap) | 439 | **0 %** | 285–292 W | 0 |
| All coupled steady (≥ 1 s into a phase) | 1196 | 0.84 % | 308 W | 0.3 s (70 % duty-cycled GEMM only) |
| Coupled load edges (first 1 s of a step) | 159 | 14.5 % | 387 W | 0.15–0.45 s |
| Solo burst, first 1 s | 40 | 5.0 % | 344 W | 0.1 s |
| Solo steady clamp | 160 | 0 % | 279 W | 0 |

**Steady saturated accuracy:** steady actual power is 279–280 W for a target of 283 W, and the estimate runs 2–3 W high.

**Solo trigger, old vs new:**

| Trigger | Solo flag after | Peak |
|---|---|---|
| NVML utilisation (v3) | 0.46–0.58 s | 356–362 W |
| Die-temperature jump of +3 °C within 0.35 s (v3.1) | 0.19 s | 290–344 W |

**Healthy cards spike too.** The healthy leaders, with their own PMU brake active, also reached 352 W at the same load edges.

## 3. Direct evidence for the dead-sensor card (its own sensor before it failed; real TP4 LLM serving; 3 leaders; 1 s samples)
| Data | Regime | MAE | Bias | R² | under99 |
|---|---|---|---|---|---|
| Serving run 1 | 80–265 W | 6.6 W | +1.3 W | 0.92 | 17 W |
| Serving run 1 | ≥ 265 W | 6.7 W | −2.3 W | — | 33 W |
| Serving run 2 | all loaded | 7.6 W | +3.7 W | 0.90 | 20 W |
| Dense GEMM at cap | saturated | 4.2 W | +0.15 W | — | 12 W |

The 1 s samples were taken one card at a time, so part of these tails comes from that timing gap and not from the model.

## 4. Operating guidance for a dead-sensor card
1. **Target.** Use `TARGET_W=auto`, which is 300 W minus the live margin of its calibrated twin card (16 W) minus 3 W, i.e. about 280 W. TP4 serving at c=32 peaks at about 276 W estimated, so it is not throttled. Only prefill and saturated bursts get capped.
2. **True watts while the estimate is held at ≤ 280 W:**

   | Load | 99 % bound (0.35 s avg) | 99.9 % bound (0.35 s avg) |
   |---|---|---|
   | Saturated prefill | ≈ 286 W | ≈ 299 W |
   | Coupled serving | ≈ 301 W | ≈ 309 W |

   The serving tail is ripple from duty-cycled bursts lasting less than a second.
3. **Probability of exceeding 300 W:**
   - Steady TP4 load: under 1 % of 50 ms ticks, in bursts of 0.3 s or less.
   - Steady saturated: 0 % in the runs measured.
4. **Safe without caveats:** idle; decode and serving at 80–265 W (the target is never reached); sustained prefill at the cap.
5. **Remaining sub-second excursions above 300 W:**
   - The first 0.1–0.45 s of large synchronised load steps (up to 335–387 W, the same as the healthy cards).
   - 50–70 % duty-cycled GEMM.
   - A solo burst on the dead-sensor card alone: up to 0.2 s. This does not happen in TP4.
6. **Keep these in place:**
   - The relative thermal trims and the 76 °C / 82 °C hard limits.
   - `LEADER_MAX_LIMIT_W`.
   - `EXPECT_LEADERS` = all healthy cards. 3 leaders average out more error than the 2 used in these tests.

**Caveats:**
- The workload was synthetic (multilevel GEMM, copy and duty-cycled phases).
- During calibration the bypassed card was held near 295 W by an `INA3221`-based clock guard.
- The dead-sensor card's heavy-load boost comes from its healthy history, not from a bypass boot. On its 128-SM twin, that same situation read about 10 W high, so it errs on the safe side.
