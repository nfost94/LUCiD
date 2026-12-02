"""The equal-weight profile sources (MeasuredProfileSource): stratified polar draws for an expectation, independent
photons by default, and fitted_profile_source drawing a profile function with its halo and edge resolved."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lucid.sources import (
    PROFILE_FORMS,
    fitted_profile_source,
    measured_profile_source,
    profile_intensity,
)
from lucid.sources.load_HKLI_profile import N_FINE_U

THETA = np.arange(0.0, 181.0)
PHI = np.arange(0.0, 360.0, 2.0)
BASE = np.exp(-((np.abs(THETA - 90.0) / 30.0) ** 2)) + 0.01
# A collimator's fitted function (C13: w p a0 s hp n h1 lam): a flat top to a 0.04 deg edge at 2.71 deg, a power-law halo
COL = [2.830, 4.886, 2.712, 0.04, 8.468e-4, 1.851, 7.324e-3, 0.1499]
N = 200_000
K = 50


@pytest.fixture
def scan_dir(tmp_path):
    np.savez(tmp_path / "synthetic.npz", axis1_vals=THETA, axis2_vals=PHI, grid=np.tile(BASE, (len(PHI), 1)),
             device_type="diffuser")
    return tmp_path


def _slices(src, n=N, key=0):
    """Each ray's slice of the marginal CDF, of K equal ones, counted."""
    d, _, w = src(n, jax.random.PRNGKey(key))
    q = np.interp(np.asarray(d)[:, 0], np.asarray(src.fine_u), np.asarray(src.marginal_cdf))
    return np.bincount(np.minimum((q * K).astype(int), K - 1), minlength=K), np.asarray(w)


def test_stratified_puts_the_same_number_of_rays_in_every_slice(scan_dir):
    src = measured_profile_source(np.zeros(3), np.array([1.0, 0.0, 0.0]), "synthetic", scan_dir, stratified=True)
    counts, w = _slices(src)
    assert np.abs(counts - N // K).max() <= 2              # one ray in each of N slices of the CDF
    assert np.all(w == w[0])                               # equal weights: the profile is in the directions


def test_independent_by_default(scan_dir):
    """The default draws independent photons: the slices' counts scatter binomially."""
    src = measured_profile_source(np.zeros(3), np.array([1.0, 0.0, 0.0]), "synthetic", scan_dir)
    counts, _ = _slices(src)
    assert counts.std() > 0.5 * np.sqrt(N / K)
    assert abs(counts.mean() - N / K) < 1e-9


def test_both_draw_the_same_profile(scan_dir):
    """The mean of the polar cosine over many draws is the same either way (to the independent draws' error)."""
    a = measured_profile_source(np.zeros(3), np.array([1.0, 0.0, 0.0]), "synthetic", scan_dir, stratified=True)
    b = measured_profile_source(np.zeros(3), np.array([1.0, 0.0, 0.0]), "synthetic", scan_dir)
    ua = np.asarray(a(N, jax.random.PRNGKey(1))[0])[:, 0]
    ub = np.asarray(b(N, jax.random.PRNGKey(1))[0])[:, 0]
    assert abs(ua.mean() - ub.mean()) < 4 * ub.std() / np.sqrt(N)


def test_stratified_is_a_traced_field():
    """The source passes through jit as a pytree with ``stratified`` in it."""
    src = fitted_profile_source(np.zeros(3), np.array([1.0, 0.0, 0.0]), COL, 90.0, stratified=True)
    d = jax.jit(lambda s, k: s(1000, k)[0])(src, jax.random.PRNGKey(0))
    assert d.shape == (1000, 3)


def _expected_fractions(edges_deg):
    """The profile's share of the light in each range of alpha, by quadrature in u on a fine grid (not the source's)."""
    a = np.linspace(0.0, 90.0, 2_000_001)
    v = np.asarray(profile_intensity(jnp.asarray(a, dtype=jnp.float32),
                                     jnp.zeros(90).at[:8].set(jnp.asarray(COL, dtype=jnp.float32)),
                                     PROFILE_FORMS.index("composite")), dtype=np.float64)
    u = np.cos(np.radians(a))
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * -np.diff(u))])
    return np.diff(np.interp(edges_deg, a, cum)) / cum[-1]


def test_fitted_source_draws_the_collimators_function_with_its_halo():
    """Independent photons from the composite with its halo out to 90 deg: the share of rays in the core, across the
    0.04 deg edge in 0.05 deg steps and out through the halo agrees with the function's (4 sigma, binomial)."""
    src = fitted_profile_source(np.zeros(3), np.array([1.0, 0.0, 0.0]), COL, 90.0)
    n = 2_000_000
    d = np.asarray(src(n, jax.random.PRNGKey(3))[0])
    alpha = np.degrees(np.arccos(np.clip(d[:, 0], -1.0, 1.0)))
    edges = np.concatenate([[0.0, 1.0, 2.0, 2.5], np.arange(2.55, 2.951, 0.05), [3.2, 4.0, 6.0, 10.0, 20.0, 45.0, 90.0]])
    got = np.histogram(alpha, bins=edges)[0] / n
    want = _expected_fractions(edges)
    sig = np.sqrt(want * (1.0 - want) / n)
    assert np.all(np.abs(got - want) < 4.0 * sig + 2e-4 * want), np.c_[edges[:-1], got, want, (got - want) / sig]
    assert want[-3:].sum() > 1e-3                              # the halo beyond 10 deg is there to be drawn


def test_fitted_source_stacks_with_a_scans(scan_dir):
    """The same table shapes as a scan's, so the sources stack."""
    a = fitted_profile_source(np.zeros(3), np.array([1.0, 0.0, 0.0]), COL, 90.0)
    b = measured_profile_source(np.zeros(3), np.array([1.0, 0.0, 0.0]), "synthetic", scan_dir)
    assert a.fine_u.shape == b.fine_u.shape == (N_FINE_U,)
    assert a.cond.shape == b.cond.shape
    jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), a, b)


def test_fitted_source_rejects_bad_forms():
    with pytest.raises(ValueError):
        fitted_profile_source(np.zeros(3), np.array([1.0, 0.0, 0.0]), COL, 90.0, profile="nope")
    with pytest.raises(ValueError):
        fitted_profile_source(np.zeros(3), np.array([1.0, 0.0, 0.0]), [0.0, 1.0], 90.0, profile="table_halo")
