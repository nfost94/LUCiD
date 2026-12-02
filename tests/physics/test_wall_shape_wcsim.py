"""tabulated_lambertian_wcsim: WCSim's blacksheet reflectance against wavelength on the Lambertian wall.

config/surfaces/blacksheet_wcsim.json (scripts/make_blacksheet_wcsim.py) holds WCSim v1.12.34's
REFLECTIVITY_blacksheet x BSRFF 2.5 relative to its plateau value below 400 nm. The model:

- reflects at the wall with wall_scale on the plateau (<= 399.95 nm) and with WCSim's ratio above it
  (0.150 / 0.1125 at 459.9 nm, the peak);
- leaves the PMT reflection exactly as tabulated_lambertian has it;
- is registered with independent PMT detection, like tabulated_lambertian.
"""

import jax
import jax.numpy as jnp
import numpy as np

from lucid.simulation.reflection import (
    HC_EV_NM,
    INDEPENDENT_SENSOR_DETECTION_MODELS,
    get_reflection_model,
    load_wall_shape_table,
    tabulated_lambertian_reflection,
)

DIRECTION = jnp.array([0.0, 0.6, -0.8])
NORMAL = jnp.array([0.0, 0.0, 1.0])
KEY = jax.random.PRNGKey(0)


def _params(model):
    from lucid.detector_params import DetectorParams

    dp = DetectorParams.from_flat(wall_reflection_rate=0.1125, sensor_reflection_rate=1.0)
    _, build = get_reflection_model(model, n_medium=1.34)
    return build(dp)


def _wall(params, lam):
    return float(tabulated_lambertian_reflection(DIRECTION, NORMAL, False, params, lam, KEY)[0])


def _sensor(params, lam):
    return float(tabulated_lambertian_reflection(DIRECTION, NORMAL, True, params, lam, KEY)[0])


def test_table_plateau_and_peak():
    table = load_wall_shape_table()
    lam = HC_EV_NM / np.asarray(table.energies_ev)
    shape = np.asarray(table.shape)
    np.testing.assert_allclose(shape[lam <= 399.96], 1.0)
    np.testing.assert_allclose(shape.max(), 0.150 / 0.1125, rtol=1e-5)


def test_wall_follows_wcsim_and_flat_model_does_not():
    wcsim, flat = _params("tabulated_lambertian_wcsim"), _params("tabulated_lambertian")
    for lam in (350.0, 395.0, 399.0):
        np.testing.assert_allclose(_wall(wcsim, lam), 0.1125, rtol=1e-6)
    np.testing.assert_allclose(_wall(wcsim, 459.9), 0.150, rtol=1e-4)
    for lam in (350.0, 459.9, 600.0):
        np.testing.assert_allclose(_wall(flat, lam), 0.1125, rtol=1e-6)


def test_pmt_reflection_unchanged():
    wcsim, flat = _params("tabulated_lambertian_wcsim"), _params("tabulated_lambertian")
    for lam in (350.0, 400.0, 440.0):
        assert _sensor(wcsim, lam) == _sensor(flat, lam)


def test_registered_with_independent_detection():
    fn, _ = get_reflection_model("tabulated_lambertian_wcsim", n_medium=1.34)
    assert fn is tabulated_lambertian_reflection
    assert "tabulated_lambertian_wcsim" in INDEPENDENT_SENSOR_DETECTION_MODELS
