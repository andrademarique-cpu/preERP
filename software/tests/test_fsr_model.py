"""The simulated FSR under the silicone dome (``erp.calibration.fsr``).

Three layers, each paired with a broken variant that fails it:

* **synthetic** -- the shape the model promises: rest below h1 + dead zone,
  an exact jump at the threshold, monotone and saturating above it;
* **bench** -- refitting the committed recording reproduces the packaged
  constants bit for bit, and those constants switch on where the bench FSR did;
* **MuJoCo** -- the penetration ``Silicone_fsr.xml`` reports for an imposed
  stage travel *is* that travel, the identity the whole model leans on.

The bench layer reads Git-LFS CSVs and skips on a pointer; it needs no mujoco.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from erp.calibration import FSR402_SILICONE, FSRModel, fit_fsr_model
from erp.io.paths import resolve_repo_path

MM = 1e-3

SIMPLE = FSRModel(
    contact_origin_m=0.5 * MM,
    dead_zone_m=0.5 * MM,
    jump_force_n=2.0,
    gain_n=4.0,
    exponent=1.0,
    force_table_n=(1.0, 2.0, 4.0, 8.0),
    mv_table=(100.0, 200.0, 600.0, 1300.0),
)


# --- synthetic ---------------------------------------------------------------


def test_rest_until_h1_plus_dead_zone() -> None:
    p = np.array([-1.0, 0.0, 0.3, 0.5, 0.9, 0.999999]) * MM
    assert np.all(SIMPLE.millivolts(p) == 0.0)
    assert np.all(SIMPLE.force(p) == 0.0)


def test_geometric_origin_fires_inside_the_dead_zone() -> None:
    # The broken variant: indentation counted from geometric contact. At
    # p = 0.8 mm the bench FSR is still at rest; this variant already reads.
    broken = dataclasses.replace(SIMPLE, contact_origin_m=0.0)
    assert SIMPLE.millivolts(0.8 * MM) == 0.0
    assert broken.millivolts(0.8 * MM) > 0.0


def test_no_dead_zone_fires_just_past_h1() -> None:
    broken = dataclasses.replace(SIMPLE, dead_zone_m=0.0)
    assert SIMPLE.millivolts(0.6 * MM) == 0.0
    assert broken.millivolts(0.6 * MM) > 0.0


def test_jumps_exactly_to_the_jump_force_at_the_threshold() -> None:
    assert SIMPLE.threshold_m == pytest.approx(1.0 * MM)
    assert SIMPLE.force(SIMPLE.threshold_m) == SIMPLE.jump_force_n
    # V at the jump is the table's value at 2 N: a step, not a ramp from 0.
    assert SIMPLE.millivolts(SIMPLE.threshold_m) == pytest.approx(200.0)
    assert SIMPLE.millivolts(SIMPLE.threshold_m - 1e-9) == 0.0


def test_monotone_and_saturating_above_the_threshold() -> None:
    p = np.linspace(1.0, 4.0, 300) * MM
    f, v = SIMPLE.force(p), SIMPLE.millivolts(p)
    assert np.all(np.diff(f) > 0.0)
    assert np.all(np.diff(v) >= 0.0)
    assert SIMPLE.millivolts(10.0 * MM) == SIMPLE.mv_table[-1]


def test_resistance_is_the_bench_divider() -> None:
    # 10 kohm * (3300 - 142) / 142: the bench CSV's rest value.
    assert SIMPLE.resistance_ohm(0.0) == pytest.approx(222394.366, rel=1e-9)
    p = np.linspace(1.0, 3.0, 20) * MM
    assert np.all(np.diff(SIMPLE.resistance_ohm(p)) <= 0.0)


def test_tables_are_validated() -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(SIMPLE, force_table_n=(1.0, 1.0, 4.0, 8.0))
    with pytest.raises(ValueError):
        dataclasses.replace(SIMPLE, mv_table=(100.0, 50.0, 600.0, 1300.0))


def test_the_tables_are_read_only() -> None:
    with pytest.raises(ValueError):
        SIMPLE.mv_table[0] = 0.0


def test_fit_recovers_a_known_model() -> None:
    rng = np.random.default_rng(0)
    truth = dataclasses.replace(SIMPLE, exponent=1.3, gain_n=3.5)
    delta = rng.uniform(-0.3, 2.0, 4000) * MM
    p = delta + truth.contact_origin_m
    force = truth.force(p)
    mv = truth.millivolts(p)
    fit = fit_fsr_model(
        delta, force, mv,
        contact_origin_m=truth.contact_origin_m,
        dead_zone_m=truth.dead_zone_m,
        jump_force_n=truth.jump_force_n,
    )
    assert fit.exponent == pytest.approx(1.3)
    assert fit.gain_n == pytest.approx(3.5, rel=1e-9)


# --- bench -------------------------------------------------------------------


def _load(path: Path) -> np.ndarray:
    with open(path, encoding="utf-8") as fh:
        if fh.readline().startswith("version https://git-lfs"):
            pytest.skip(f"{path.name} is a Git-LFS pointer; run `git lfs pull`")
    return np.genfromtxt(path, delimiter=",", names=True)


@pytest.fixture(scope="module")
def bench() -> dict[str, np.ndarray]:
    ens = _load(resolve_repo_path("electronics", "FSR", "ensayo-fsr-20261109-1931_celda1kg.csv"))
    hh = _load(resolve_repo_path("electronics", "FSR", "h1-h2-celda1kg.csv"))
    z = ens["z_mm"] / 1e3
    phase = ens["fase"].astype(int)
    cycle = ens["ciclo"].astype(int)
    h1 = np.full_like(z, np.nan)
    h2 = np.full_like(z, np.nan)
    force = np.full_like(z, np.nan)
    for k, a, b in zip(hh["ciclo"].astype(int), hh["h1_mm"], hh["h2_mm"], strict=True):
        s = cycle == k
        h1[s], h2[s] = a / 1e3, b / 1e3
        force[s] = ens["F_N"][s] - np.median(ens["F_N"][s & (phase == 1) & (ens["z_mm"] < 0.0)])
    return {"z": z, "phase": phase, "cycle": cycle, "h1": h1, "h2": h2,
            "force": force, "mv": ens["V_mV"] - 142.0}


def test_refit_reproduces_the_packaged_constants(bench: dict[str, np.ndarray]) -> None:
    m = (bench["cycle"] % 2 == 1) & (bench["phase"] == 1)
    fit = fit_fsr_model(
        bench["z"][m] - bench["h1"][m], bench["force"][m], bench["mv"][m],
        contact_origin_m=0.519 / 1e3, dead_zone_m=0.553 / 1e3, jump_force_n=2.3,
    )
    for f in dataclasses.fields(FSRModel):
        np.testing.assert_allclose(
            np.asarray(getattr(fit, f.name)), np.asarray(getattr(FSR402_SILICONE, f.name)),
            rtol=1e-12, atol=0.0, err_msg=f.name,
        )


def _onset_error_mm(model: FSRModel, bench: dict[str, np.ndarray]) -> np.ndarray:
    """First loading z where the model reads, minus that cycle's h2; even cycles."""
    out = []
    for k in range(2, 51, 2):
        s = (bench["cycle"] == k) & (bench["phase"] == 1)
        on = np.flatnonzero(model.millivolts(bench["z"][s]) > 0.0)
        out.append(bench["z"][s][on[0]] - bench["h2"][s][0])
    return np.array(out) / MM


def test_switches_on_where_the_bench_fsr_did(bench: dict[str, np.ndarray]) -> None:
    # Measured 2026-12-09: +0.012 +- 0.041 mm, worst 0.100.
    err = _onset_error_mm(FSR402_SILICONE, bench)
    assert abs(err.mean()) < 0.05
    assert np.abs(err).max() < 0.15


def test_geometric_origin_switches_on_a_whole_h1_early(bench: dict[str, np.ndarray]) -> None:
    # The falsification of the test above: -0.507 mm on average, i.e. ~h1.
    broken = dataclasses.replace(FSR402_SILICONE, contact_origin_m=0.0)
    err = _onset_error_mm(broken, bench)
    assert err.mean() < -0.4


def test_reads_rest_before_h2_on_held_out_cycles(bench: dict[str, np.ndarray]) -> None:
    s = (bench["cycle"] % 2 == 0) & (bench["phase"] == 1) & (bench["z"] < bench["h2"])
    good = np.sqrt(np.mean((FSR402_SILICONE.millivolts(bench["z"][s]) - bench["mv"][s]) ** 2))
    broken = dataclasses.replace(FSR402_SILICONE, contact_origin_m=0.0)
    bad = np.sqrt(np.mean((broken.millivolts(bench["z"][s]) - bench["mv"][s]) ** 2))
    # Measured 2026-12-09: 17.4 mV against 226.5 mV.
    assert good < 30.0 < bad


# --- MuJoCo ------------------------------------------------------------------


@pytest.mark.mujoco
def test_silicone_model_penetration_is_the_stage_travel() -> None:
    import mujoco as mj

    from erp.sim.plant import sensor_layout

    model = mj.MjModel.from_xml_path(
        str(resolve_repo_path("mechanical", "mujoco_assets", "Silicone_fsr.xml"))
    )
    data = mj.MjData(model)
    row = sensor_layout(model)["pos_centro"]
    radius = float(model.geom_size[model.geom("esfera").id][0])
    mj.mj_resetDataKeyframe(model, data, model.key("apoyada").id)
    q0 = float(data.qpos[0])
    for z in np.linspace(-0.5, 2.5, 13) * MM:
        data.qpos[0] = q0 - z
        mj.mj_forward(model, data)
        assert radius - float(data.sensordata[row][2]) == pytest.approx(z, abs=1e-9)
        if z > 0.0:
            assert data.ncon == 1
            assert -float(data.contact.dist[0]) == pytest.approx(z, abs=1e-9)
