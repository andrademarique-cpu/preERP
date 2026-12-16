# FSR on vs FSR off: stair bench

Metric | FSR on (`20261216-013018`) | FSR off, same data (replayed) (`20261216-013018`) | FSR off, its own run (`20261216-002735`)
--- | --- | --- | ---
Complete cycles | 10 | 10 | 10
RMSE J1 base [deg] | 0.92 | 0.92 | 2.26
RMSE J2 [deg] | 0.60 | 0.61 | 0.66
RMSE J3 [deg] | 0.85 | 0.85 | 0.95
Bias J2 [deg] | -0.25 | -0.24 | -0.39
Bias J3 [deg] | +0.31 | +0.31 | +0.67
Effector RMSE [mm] | 4.0 | 4.0 | 7.9
Estimate inside a step [mm*s] | 2.8 | 9.7 | 10.7
Deepest penetration [mm] | 3.3 | 4.5 | 4.6
NEES J2+J3 mean (ideal 2) | 41.8 | 43.3 | 52.0
NEES J1 mean (ideal 1) | 0.03 | 0.03 | 0.15
NIS mean (ideal 12) | 49.2 | 49.2 | 48.2
Innovation lag-1 (ideal 0) | 0.50 | 0.50 | 0.49
NEES avg over cycles inside 95% bounds | 0% | 0% | 3%
Contact corrections ON / OFF | 1439 / 896 | 0 / 0 | 0 / 0
Reference offset [ms] | -25 | -25 | -20

RMSE over cycles is the root of the mean squared per-cycle RMSE; bias, NEES, NIS and lag-1 are means of the per-cycle values.

## Caveats

- The reference is the arm's `get_angles` readback (servo potentiometers), not truth; its uncertainty is not measured (R_ref = 0).
- "FSR off, same data" replays the FSR session's own measurements without the FSR row: the only difference from "FSR on" is the FSR. It is the fair comparison.
- "FSR off, its own run" is a different run: J1 drift and homing differ by chance.
- The two sessions ran DIFFERENT plan files (sha256 96647a9e8f vs d0ae3d4a7f), e.g. a re-planned step; compare the runs with that in mind.
- One session started the filter at the read rest pose and the other at [0, 0, 0] (`--init-zero` behaviour before 2026-12-16).

## Figures

- `rmse_per_cycle.png`, `bias_per_cycle.png`: accuracy per cycle.
- `consistency_per_cycle.png`: NEES, NIS, share inside the 95% bounds, whiteness.
- `session_metrics.png`: effector RMSE and how far the estimate sinks into steps.
- `error_3sigma.png`: error over the session with the filter's own +-3 sigma.
- `distance_cycle.png`: one cycle's dome-to-step distance, with and without the FSR.
- `per_cycle.csv`, `summary.csv`: the numbers behind every figure.
