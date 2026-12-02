"""reflection_wavelength='photon': the reflection model evaluated at each photon's own wavelength.

With the angular model (Schlick wall + multilayer-Fresnel cathode, whose cathode index disperses
with wavelength) on the SK-like detector:

- a monochromatic source gives the same charges whether the reflection wavelength is fixed at
  the source's wavelength or taken from each photon (the per-photon path reduces to the fixed one);
- fixing the reflection wavelength elsewhere changes them (the reflection does read it);
- 'photon' is refused in scalar mode and any other string is refused.
"""

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.helpers.paths import REPO

pytestmark = pytest.mark.slow

GEOM = os.path.join(REPO, "config", "SK_like_geom_config.json")
PHYSICS = os.path.join(REPO, "config", "SK_like_physics_config.json")
GRID_KW = dict(n_cap=150, n_angular=250, n_height=150)
N_PHOTONS = 50_000
SOURCE_NM = 405.0


def _simulator(reflection_wavelength, wavelength_mode=True):
    from lucid.simulation import setup_event_simulator

    return setup_event_simulator(
        GEOM,
        N_PHOTONS,
        source="light_source",
        temperature=None,
        K=6,
        physics_config=PHYSICS,
        default_detector_params=False,
        wavelength_mode=wavelength_mode,
        reflection_model="angular",
        reflection_wavelength=reflection_wavelength,
        **GRID_KW,
    )


@pytest.fixture(scope="module")
def setup():
    from lucid.detector_params import DetectorParams
    from lucid.geometry import generate_detector
    from lucid.sources import isotropic_source

    n = len(generate_detector(GEOM).all_points)
    dp = DetectorParams.from_flat(
        scatter_length=50.0,
        wall_reflection_rate=0.2,
        sensor_reflection_rate=0.2,
        absorption_length=50.0,
        qe=0.065,
        qe_corrections=jnp.ones(n),
    )
    source = isotropic_source(position=[0.0, 0.0, 0.0], intensity=50_000_000, wavelength=SOURCE_NM)
    return dp, source


def _charges(sim, dp, source):
    charges, _ = sim(source, dp, jax.random.PRNGKey(3))
    return np.asarray(charges)


def test_monochromatic_photon_equals_fixed(setup):
    dp, source = setup
    fixed = _charges(_simulator(SOURCE_NM), dp, source)
    photon = _charges(_simulator("photon"), dp, source)
    assert fixed.sum() > 0
    np.testing.assert_allclose(photon, fixed, rtol=1e-5, atol=1e-6)


def test_reflection_reads_the_wavelength(setup):
    dp, source = setup
    photon = _charges(_simulator("photon"), dp, source)
    elsewhere = _charges(_simulator(600.0), dp, source)
    assert not np.allclose(photon, elsewhere, rtol=1e-5, atol=1e-6)


def test_photon_needs_wavelength_mode():
    with pytest.raises(ValueError, match="wavelength_mode"):
        _simulator("photon", wavelength_mode=False)


def test_unknown_string_refused():
    with pytest.raises(ValueError, match="reflection_wavelength"):
        _simulator("per_photon")
