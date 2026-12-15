# The simulated FSR under the silicone dome

Code: `software/src/erp/calibration/fsr.py` (`FSRModel`, `fit_fsr_model`,
`FSR402_SILICONE`). Fit and rig check: `scripts/ajustar_fsr.py`. Tests:
`software/tests/test_fsr_model.py`. Written 2026-12-09, machine A, `erp` env.

## Why it exists

MuJoCo's `<touch>` sensor on `Silicone_fsr.xml` reports the **contact force**.
That force was tuned (through `solref`/`solimp`) to match the bench's **load
cells**. The FSR402 is a different signal. During a press it does three things
the contact force does not:

- it stays at its rest floor (142 mV) well after contact;
- it then rises along its own curve;
- it flattens near 1.3–1.5 V.

This model is the transfer from "how far the dome is pressed in" to "what the FSR
pin reads". A simulated press can then emit the same `FSR.v_mv` the Teensy sends.

The model is not hooked up to any filter: `EKF`, `EKFFSR`, the arm XMLs and the
golden fixture are untouched.

## Two coordinates

| Symbol | Meaning | Zero at |
|---|---|---|
| **p** | geometric penetration of the dome into the solid (m) | MuJoCo's geometric contact, `contact.dist = 0` |
| **δ** | indentation past h1 (m), `δ = p − contact_origin_m` | h1, where the bench load cell first passed 0.1 N |

- On `Silicone_fsr.xml`, p = `R_esfera − z_centro` (`pos_centro` sensor), which
  equals `−contact.dist`.
- p is also **the bench's stage travel z**: the sphere model was fitted with its
  contact at z = 0. The replay gives `max |p − z| = 6.9e-18 m`, and
  `test_silicone_model_penetration_is_the_stage_travel` pins it.
- Every public method takes **p**. The shift to δ happens inside the model, so a
  caller cannot forget it or apply it twice.

## The chain p → δ → F → mV → Ω

1. **Dead zone.** If δ < `dead_zone_m`, the output is 0 N, 0 mV above rest, and
   R = 222 394 Ω. This covers both "no contact" and "contact, but not yet past
   h1".
2. **Jump.** At δ = `dead_zone_m` the reading jumps to `jump_force_n`.
3. **Rise.** Above the dead zone,
   `F = jump_force_n + gain_n · ((δ − dead_zone_m) / 1 mm) ^ exponent`.
4. **To voltage.** `mV = interp(F, force_table_n, mv_table)`. The interpolation
   clamps at the table's last entry, and that clamp is the saturation.
5. **To resistance.** The bench divider, with the FSR from 3.3 V to the pin and
   10 kΩ from the pin to ground: `R = 10 kΩ · (3300 − V) / V`, where
   V = 142 + mV. The CSV's `R_ohm` column is exactly this (max relative error
   4.2e-6 over 19 538 rows), so R carries no information that V lacks.

The force in steps 2–3 is **the FSR's reading expressed as force**, not the
contact force. At the threshold, MuJoCo's touch reads about 1.7 N while the
model jumps to 2.3 N.

## The constants (`FSR402_SILICONE`)

| Constant | Value | Where it comes from |
|---|---|---|
| `contact_origin_m` | 0.519 mm | **chosen**: mean h1 over the 50 cycles of `h1-h2-celda1kg.csv` |
| `dead_zone_m` | 0.553 mm | **chosen**: mean h2 − h1 (h2 = FSR passes 100 mV) |
| `jump_force_n` | 2.3 N | **chosen**: mean load-cell force at h2 (2.323 N) |
| `gain_n` | 4.755 N/mm^n | **fitted** |
| `exponent` | 0.95 | **fitted** (grid 0.50 … 2.00 in steps of 0.01) |
| `force_table_n`, `mv_table` | 15 points, 1.83–8.71 N → 128–1313 mV | **fitted**: medians in 0.5 N bins, made monotone |
| `v_rest_mv`, `v_supply_mv`, `r_fixed_ohm` | 142 mV, 3300 mV, 10 kΩ | the bench divider |

- **Threshold.** The FSR fires at p = 0.519 + 0.553 = **1.072 mm** of geometric
  penetration. That is the mean h2, i.e. where the bench FSR crossed 100 mV.
- **Fitting data.** Everything was fitted on the loading branch (fase 1) of the
  **odd** cycles of `ensayo-fsr-20261109-1931_celda1kg.csv`. δ is z − h1 with
  each cycle's own h1, and the force base is the median force at z < 0 in that
  cycle's loading.

## What the rig check measured

The rig check uses the **even** cycles, which the fit never saw. Each one is
replayed kinematically through `Silicone_fsr.xml`: impose z, call `mj_forward`,
read p. The model's mV is then compared with the bench's V − 142.

| Variant | rms load | rms hold | rms unload | rms before h2 | onset − h2 (mm) |
|---|---|---|---|---|---|
| **model** | **49.8** | 63.3 | 615.0 | **17.4** | **+0.012 ± 0.041** (worst 0.100) |
| geometric origin (δ = p) | 349.1 | 46.7 | 318.2 | 226.5 | −0.507 ± 0.041 (worst 0.561) |
| no dead zone | 62.0 | 60.9 | 618.3 | 24.7 | −0.200 ± 0.040 (worst 0.260) |
| no jump (continuous from 0 mV) | 40.1 | 65.0 | 618.2 | 15.3 | +0.012 ± 0.041 |

rms values are in mV. Rest reads exactly 0 in every variant.

How to read the table:

- **The two falsifications score worse where it matters.**
  - The geometric origin turns on a whole h1 early (−0.51 mm). It is 13× worse
    before h2 and 7× worse on loading.
  - With no dead zone, the FSR turns on 0.2 mm early.
  - The tests carry both.
- **The geometric origin beats the model on hold and unload.** That is not a point
  in its favour: on unloading the bench sits high, so firing too early happens to
  land closer.
- **The jump costs about 10 mV of loading rms.** The continuous variant scores
  40.1 against 49.8, because the bench V leaves rest smoothly. The jump was a
  deliberate choice (2026-12-09), so the continuous variant is listed as the price
  of that choice, not as a falsification.
- **F(δ) alone** has a held-out rms of 0.394 N past the threshold.

## How to refit

```bash
python scripts/ajustar_fsr.py              # fit, rig check, falsifications, paste-ready constant
python scripts/ajustar_fsr.py --graficar   # + F(δ), V(F), and one cycle in time
```

The script edits nothing. It prints a `FSR402_SILICONE = FSRModel(...)` block
and says whether that block matches the packaged one. If you change the data or
the chosen constants:

1. Paste the new block into `fsr.py` and update the provenance comment above it.
2. Update the measured numbers in `test_fsr_model.py` and in this file.

`test_refit_reproduces_the_packaged_constants` fails until the pasted block and
the data agree.

## How to tune

| Knob | Script flag | What it moves |
|---|---|---|
| `contact_origin_m` | `--origen` (mm) | Where δ starts. It shifts the whole curve along p without changing its shape. |
| `dead_zone_m` | `--zona-muerta` (mm) | How far past h1 the FSR stays silent. It moves the onset, and therefore the onset error. |
| `jump_force_n` | `--salto` (N) | Where on the V(F) table the FSR lands when it fires, so the size of the step. 2.3 N lands at about 185 mV. |
| `exponent`, `gain_n` | refit | The steepness and curvature of the rise. These are fitted; tune them by changing the data, not by hand. |

After changing any of these, rerun the script. Check that onset − h2 stays near 0
and that the two falsifications still score worse.

## Known limits

- **No hysteresis.** The model has one branch, the loading branch. On unloading the
  bench FSR stays high far below where it fired on the way in. The table compares
  the median bench reading with the model at the same z:

  | z (mm) | unloading (mV) | loading (mV) | model (mV) |
  |---|---|---|---|
  | 0.9 | 1100 | 0 | 0 |
  | 1.1 | 1245 | 132 | 218 |
  | 1.5 | 1314 | 545 | 542 |

  The model reads the loading branch, so it under-reads unloading by up to ~1.1 V.
  That error is reported, not fitted.
- **Lag in the fitting data.** The bench's load cells lag the stage by about
  0.13 s. As a result:
  - near the top of the stroke the loading force flattens (~7.4 N), while the
    hold settles at ~8.7 N;
  - the fitted curve inherits that flattening.

  Time-based corrections were rejected on purpose; the model reads p only.
- **Wear.** The force at h2 drifts from 2.98 N (first 10 cycles) to 2.60 N (last
  10). The constants are means over all 50 cycles.
- **Per-cycle scatter.** h2 − h1 ranges from 0.48 to 0.66 mm, so a single press can
  fire up to ~0.1 mm away from that cycle's h2.
- **It does not fire on the arm as configured.** `fsr_tip` with the `herramienta`
  contact class sinks at most ~0.44 mm at 24–32 N. That is short of h1 alone, so on
  `MyPalletizer260_fsr.xml` this model reads 0 always. Using it on the arm would
  first need a dome compliance like the bench's, which means a contact-model
  change, out of scope here.
