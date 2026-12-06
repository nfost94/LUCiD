"""The digit expectation (digitizer.digit_response_kernels, computed; hits.digit_expectation) against the digitiser itself.

Each test draws pulses of Poisson PEs with a known time profile, plus dark, and runs them through the real windowing (digitizer.digitize_event, with the HK dead time), the readout
(apply_readout_resolution), the discriminator and the charge step. The expected digits, from the profile's rate alone, must match them: their number, their time, their charge and the
distribution of that charge, in a single window and across a dead time with later windows. The gradient through the digit expectation must be finite, also for a bright PMT.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import ndtr

from lucid.simulation.digitizer import (
    _remove_bin_spread,
    apply_charge_precision,
    apply_discriminator,
    apply_readout_resolution,
    digit_response_kernels,
    digitize_event,
    generate_dark_noise,
    resolve_model_config,
    single_pe_time_response,
)
from lucid.simulation.hits import digit_expectation

BIN = 1.0
MODEL = resolve_model_config(
    {"model": "hk_wcsim", "deadtime_ns": 560.0, "tdc_ns": 0.1, "pe_precision": 0.3}
)
DARK_KHZ = 4.6725
WINDOW_BINS, DEAD_BINS = int(MODEL["integration_window_ns"] / BIN), int(MODEL["deadtime_ns"] / BIN)
_KERNELS = {}


def _pe_cut(top):  # the rule of digitizer.pulse_charge_response
    return int(np.ceil(top + 10.0 * np.sqrt(top) + 10.0))


def _kernels(n_max):
    if n_max not in _KERNELS:
        _KERNELS[n_max] = digit_response_kernels(MODEL, BIN, n_max)
    return _KERNELS[n_max]


def _rate(peaks, n_bins):
    """Expected PEs per bin: Gaussian peaks (mu, centre ns, sigma ns), and the dark rate."""
    edges = np.arange(n_bins + 1) * BIN
    rate = np.full(n_bins, DARK_KHZ * 1e-6 * BIN)
    for mu, centre, sigma in peaks:
        rate += mu * np.diff(ndtr((edges - centre) / sigma))
    return rate


def _expect(rate, kernels):
    d, c, f, w = digit_expectation(
        jnp.asarray(rate[None], jnp.float32),
        jnp.asarray(kernels.time, jnp.float32),
        jnp.asarray(kernels.charge_time, jnp.float32),
        jnp.asarray(kernels.charge_pmf, jnp.float32),
        kernels.centre,
        WINDOW_BINS,
        DEAD_BINS,
    )
    return (
        np.asarray(d[0], float),
        np.asarray(c[0], float),
        np.asarray(f[0], float),
        np.asarray(w[0], float),
    )


def _simulate(peaks, n_bins, n_pulses, rng):
    """The digits of `n_pulses` pulses: each pulse is one sensor with Poisson PEs in each peak and dark over the window. Returns (pulse, time, charge) of every digit."""
    return _simulate_ns(peaks, n_bins * BIN, n_pulses, rng)


def _simulate_ns(peaks, length_ns, n_pulses, rng):
    sensor, times = [], []
    for mu, centre, sigma in peaks:
        counts = rng.poisson(mu, size=n_pulses)
        sensor.append(np.repeat(np.arange(n_pulses), counts))
        times.append(rng.normal(centre, sigma, size=int(counts.sum())))
    d_s, d_t, _ = generate_dark_noise(n_pulses, DARK_KHZ, 0.0, length_ns, rng)
    sensor, times = np.concatenate(sensor + [d_s]), np.concatenate(times + [d_t])
    res = digitize_event(sensor, times, np.ones(len(times)), n_pulses, MODEL)
    pe, t = apply_readout_resolution(res.digit_pe_true, res.digit_time, MODEL, rng)
    keep = apply_discriminator(pe, MODEL, rng)
    q = np.asarray(apply_charge_precision(pe, MODEL), dtype=float)
    return res.digit_sensor_idx[keep], t[keep], q[keep]


def _check(peaks, n_bins, n_pe, n_pulses=40_000, seed=0, regions=((0.0, 1e9),)):
    rng = np.random.default_rng(seed)
    kernels = _kernels(n_pe)
    rate = _rate(peaks, n_bins)
    d, c, f, w = _expect(rate, kernels)
    assert np.all(np.isfinite(d)) and np.all(np.isfinite(c)) and np.all(np.isfinite(f))
    _, t, q = _simulate(peaks, n_bins, n_pulses, rng)
    centres = (np.arange(n_bins) + 0.5) * BIN
    for lo, hi in regions:  # digits in each time region
        m, ms = (centres >= lo) & (centres < hi), (t >= lo) & (t < hi)
        exp_n, sim_n = n_pulses * d[m].sum(), ms.sum()
        assert abs(sim_n - exp_n) <= 5 * np.sqrt(max(exp_n, 1.0)) + 0.01 * exp_n, (
            lo,
            hi,
            exp_n,
            sim_n,
        )
    exp_n, sim_n = n_pulses * d.sum(), len(t)
    assert abs(sim_n - exp_n) <= 5 * np.sqrt(exp_n) + 0.01 * exp_n, (exp_n, sim_n)
    exp_q, sim_q = c.sum() / d.sum(), q.mean()  # the mean charge of a digit
    assert abs(sim_q - exp_q) <= 5 * q.std() / np.sqrt(len(q)) + 0.01 * exp_q, (exp_q, sim_q)
    exp_t, sim_t = (centres * d).sum() / d.sum(), t.mean()  # the mean time of a digit
    assert abs(sim_t - exp_t) <= 5 * t.std() / np.sqrt(len(t)) + 0.3, (exp_t, sim_t)
    level = np.minimum(np.rint(q / kernels.charge_step).astype(int), len(kernels.charge_levels) - 1)
    sim_h, exp_h = (
        np.bincount(level, minlength=len(f)),
        n_pulses * f,
    )  # the distribution of the charge
    big = exp_h >= 30
    assert big.any()
    assert np.all(np.abs(sim_h - exp_h)[big] <= 5 * np.sqrt(exp_h[big]) + 0.02 * exp_h[big]), np.c_[
        exp_h[big], sim_h[big]
    ]


def test_one_window_matches_the_digitiser_at_low_and_high_charge():
    for mu in (0.4, 3.0, 15.0):
        _check([(mu, 100.0, 8.0)], n_bins=300, n_pe=_pe_cut(mu))


def test_dead_time_and_later_windows_match_the_digitiser():
    # A first window opened at 100 ns is dead until 860 ns: the 400 ns peak only gives a digit if the first peak had no PE, the 900 ns peak after it can open a window again.
    _check(
        [(1.0, 100.0, 8.0), (1.0, 400.0, 8.0), (1.0, 900.0, 8.0)],
        n_bins=1500,
        n_pe=_pe_cut(3.0),
        regions=((0.0, 250.0), (250.0, 700.0), (700.0, 1500.0)),
    )


def test_the_charge_of_the_second_peak_is_in_the_early_digits():
    # Two close peaks: the digit is timed at the first peak and carries both peaks' charge; a digit at the second peak needs no PE in the first.
    peaks = [(2.0, 100.0, 5.0), (2.0, 140.0, 5.0)]
    rate = _rate(peaks, 300)
    d, c, f, w = _expect(rate, _kernels(_pe_cut(4.0)))
    early, late = (np.arange(300) < 120), (np.arange(300) >= 120)
    assert d[late].sum() < 0.2 * d[early].sum()
    assert (
        c[early].sum() / d[early].sum() > 3.0
    )  # both peaks' PEs in the early digit: about 4 PE less the discriminator's and the charge step's loss
    _check(peaks, n_bins=300, n_pe=_pe_cut(4.0), regions=((0.0, 120.0), (120.0, 300.0)))


def test_kernels_are_consistent_with_the_digitiser_and_each_other():
    k = _kernels(12)
    # not exact: the bin-spread removal clips its negative entries to 0, which adds up to ~1e-3 at 1 ns bins
    assert np.allclose(k.time.sum(1), k.charge_pmf.sum(1), rtol=2e-3)
    assert np.allclose(k.charge_time.sum(1), k.charge_pmf @ k.charge_levels, rtol=2e-3)
    one, centre = single_pe_time_response(MODEL, BIN)
    assert abs(k.time[0].sum() - one.sum()) < 0.01 and k.centre == centre
    assert k.time[0].sum() < k.time[1].sum() < 1.0 + 1e-9  # two PEs are kept more often than one


def test_gradient_through_the_digit_expectation_is_finite_for_a_bright_pmt():
    kernels = _kernels(_pe_cut(25.0))
    rate = jnp.asarray(_rate([(25.0, 100.0, 8.0)], 300), jnp.float32)
    args = (
        jnp.asarray(kernels.time, jnp.float32),
        jnp.asarray(kernels.charge_time, jnp.float32),
        jnp.asarray(kernels.charge_pmf, jnp.float32),
    )

    def total_charge(scale):
        return digit_expectation(
            (scale * rate)[None], *args, kernels.centre, WINDOW_BINS, DEAD_BINS
        )[1].sum()

    def mean_time(scale):
        d = digit_expectation((scale * rate)[None], *args, kernels.centre, WINDOW_BINS, DEAD_BINS)[
            0
        ][0]
        return (d * (jnp.arange(300) + 0.5)).sum() / d.sum()

    g_q, g_t = jax.grad(total_charge)(1.0), jax.grad(mean_time)(1.0)
    assert np.isfinite(float(g_q)) and np.isfinite(float(g_t))
    assert 12.0 < float(g_q) < 38.0  # the recorded charge grows with the rate, about one PE per PE
    assert float(g_t) < 0.0  # more light, an earlier first PE and so an earlier digit


def test_digit_time_histogram_matches_the_digitiser_bin_by_bin():
    """A sharp peak (sigma 1.5 ns) on 1 ns bins, 400k pulses through the real digitiser: the expected digits per bin must match the simulated histogram, in particular on the late side where the jitter's
    exponential tail is. The PE times are continuous; the binned rate does not say where in its bin a PE is, and the kernels (started from the bin's centre) have the bin's spread removed."""
    rng = np.random.default_rng(5)
    peaks, n_bins, n_pulses = [(0.6, 100.0, 1.5)], 300, 400_000
    kernels = digit_response_kernels(MODEL, BIN, _pe_cut(0.6))
    d, c, f, w = _expect(_rate(peaks, n_bins), kernels)
    _, t, q = _simulate(peaks, n_bins, n_pulses, rng)
    sim_h = np.histogram(t, bins=np.arange(n_bins + 1) * BIN)[0].astype(float)
    exp_h = n_pulses * d
    big = exp_h >= 30
    z = (sim_h - exp_h)[big] / np.sqrt(exp_h[big])
    late = (np.arange(n_bins) >= 102) & (
        np.arange(n_bins) < 140
    )  # beyond the peak's own width: the jitter's tail
    ratio_late = sim_h[late].sum() / exp_h[late].sum()
    sigma_late = 1.0 / np.sqrt(exp_h[late].sum())
    print(
        f"chi2 / bins = {(z**2).mean():.2f} over {big.sum()} bins; late side simulated / expected = {ratio_late:.4f} (sigma {sigma_late:.4f})"
    )
    assert (z**2).mean() < 1.6, (z**2).mean()
    assert abs(ratio_late - 1.0) < 4 * sigma_late + 0.002, (ratio_late, sigma_late)


@pytest.mark.parametrize("bin_ns", (0.5, 0.25))
def test_leading_edge_of_the_digits_against_the_bin_width(bin_ns):
    """A sharp edge (sigma 0.7 ns) on 0.5 and 0.25 ns bins, 1.5M pulses of continuous PE times through the real digitiser. Prints the running excess of simulated over expected digits at the edge and its 1-sigma band.
    The 0.5 ns bin is a multiple of the TDC step and has the bin's spread removed from the kernels: the dip was -769 digits (-4.2 sigma) without that, -4745 before the TDC phase was put in the kernels, -342 (-1.9 sigma)
    now. The 0.25 ns bin is not a multiple of the 0.1 ns TDC step, so its bin edges are off the TDC grid, which the kernels do not handle (the dip stays about -2300 digits, with or without the bin spread)."""
    rng = np.random.default_rng(11)
    mu, centre, sigma, length, n_pulses = 0.4, 50.0, 0.7, 300.0, 1_500_000
    n_bins = int(round(length / bin_ns))
    edges = np.arange(n_bins + 1) * bin_ns
    rate = np.full(n_bins, DARK_KHZ * 1e-6 * bin_ns) + mu * np.diff(ndtr((edges - centre) / sigma))
    kernels = digit_response_kernels(MODEL, bin_ns, _pe_cut(mu))
    d, c, f, w = digit_expectation(
        jnp.asarray(rate[None], jnp.float32),
        jnp.asarray(kernels.time, jnp.float32),
        jnp.asarray(kernels.charge_time, jnp.float32),
        jnp.asarray(kernels.charge_pmf, jnp.float32),
        kernels.centre,
        int(round(200.0 / bin_ns)),
        int(round(560.0 / bin_ns)),
    )
    expected = n_pulses * np.asarray(d[0], float)
    _, t, q = _simulate_ns([(mu, centre, sigma)], length, n_pulses, rng)
    simulated = np.histogram(t, bins=edges)[0].astype(float)
    cum, band = np.cumsum(simulated - expected), np.sqrt(np.cumsum(expected))
    k = int(np.argmin(cum / band))
    mean_shift = (simulated * (edges[:-1] + bin_ns / 2)).sum() / simulated.sum() - (
        expected * (edges[:-1] + bin_ns / 2)
    ).sum() / expected.sum()
    print(
        f"bin {bin_ns} ns: running excess min {cum.min():.0f} digits ({cum.min() / band[np.argmin(cum)]:+.1f} sigma) at t = {edges[k]:.2f} ns; band there {band[k]:.0f}; "
        f"mean time simulated - expected {mean_shift:+.4f} ns; digits {simulated.sum():.0f} / {expected.sum():.0f}"
    )
    assert abs(mean_shift) < 0.03, (
        mean_shift
    )  # 0.059 ns before the TDC phase was put in the kernels, 0.009 ns now
    limit = {0.5: 0.0012, 0.25: 0.006}[
        bin_ns
    ]  # of the digits: -0.17% without the bin spread removed at 0.5 ns, -0.075% with it; -0.5% at 0.25 ns
    assert cum.min() > -limit * simulated.sum(), cum.min()


def test_removing_the_bin_spread_takes_one_bins_variance_and_keeps_the_sum_and_the_mean():
    """A Gaussian binned at its centres has the variance sigma^2 + bin^2 / 12 (Sheppard); the kernels' correction takes that spread out, to second order, and leaves the sum and the mean."""
    for h, s in ((0.5, 1.0), (0.5, 0.8), (1.0, 1.5)):
        x = np.arange(-80, 81) * h
        p = ndtr((x + h / 2 - 0.3) / s) - ndtr((x - h / 2 - 0.3) / s)
        q = _remove_bin_spread(p[None])[0]

        def variance(w):
            return (w * x**2).sum() / w.sum() - ((w * x).sum() / w.sum()) ** 2

        assert abs(variance(p) - (s**2 + h**2 / 12)) < 1e-4
        assert abs(variance(q) - s**2) < 1e-4, (variance(q), s**2)
        assert abs(q.sum() - 1.0) < 1e-6 and abs((q * x).sum() - 0.3) < 1e-6
        assert q.min() >= 0.0


@pytest.mark.parametrize("bin_ns", [0.5, 0.1])
def test_kernel_sum_is_the_discriminator_at_any_bin(bin_ns):
    """A 1-PE window's kernel sums to the discriminator's efficiency whatever the bin, also at one TDC step (0.1 ns),
    where every digit's time sits on a bin edge: binned by float edges, rounding put them in either bin (a comb the
    bin-spread removal then inflated by ~6%)."""
    from lucid.simulation.digitizer import digit_charge_moments

    eff = digit_charge_moments(MODEL, 1)[0][1]
    k = digit_response_kernels(MODEL, bin_ns, 1)
    row = np.asarray(k.time[0])
    assert abs(row.sum() - eff) < 1e-9, (row.sum(), eff)
    lit = row > 0.05 * row.max()
    span = np.flatnonzero(lit)
    assert np.all(row[span[0]:span[-1] + 1] > 0.0)                 # no empty bins inside the kernel's body: no comb


def _gained(g):
    return dict(MODEL, spe=dict(MODEL["spe"], **{k: g * MODEL["spe"][k] for k in ("mu", "sig", "tau")}))


def _raw_kernels(model, bin_ns, n_max, t_lo_ns=-10.0, t_hi_ns=60.0):
    """digit_response_kernels' time and charge-time kernels before the bin spread is removed."""
    from lucid.simulation.digitizer import _tdc_preimage, _time_kernels

    centre = int(round(-t_lo_ns / bin_ns))
    n_bins = centre + int(round(t_hi_ns / bin_ns)) + 1
    edges = _tdc_preimage((np.arange(n_bins + 1) - centre) * bin_ns, model["tdc_ns"], "floor")
    return _time_kernels(model, n_max, edges, 0.5 * bin_ns, 0.5 * model["tdc_ns"]), centre, n_bins


@pytest.mark.parametrize("g", (np.exp(-0.45), 1.0, np.exp(0.45)))
def test_kernels_match_the_digitisers_draws_bin_by_bin(g):
    """The computed kernels against windows of m PEs drawn through the digitiser's own functions (the readout, the
    discriminator's efficiency, the charge step, the TDC at a uniform phase on positive times), 1M draws per m: the
    time kernel and the charge-weighted one bin by bin (chi2), and the charge PMF level by level."""
    from lucid.simulation.digitizer import discriminator_efficiency

    model = _gained(g)
    bin_ns, n_max, draws = 0.5, 4, 1_000_000
    (time_k, charge_k), centre, n_bins = _raw_kernels(model, bin_ns, n_max)
    pmf = digit_response_kernels(model, bin_ns, n_max)
    rng = np.random.default_rng(7)
    tdc = model["tdc_ns"]
    offset = (n_bins + centre) * bin_ns
    per = round(bin_ns / tdc)
    for m in range(1, n_max + 1):
        pe, t = apply_readout_resolution(np.full(draws, float(m)), offset + 0.5 * bin_ns + tdc * rng.uniform(-0.5, 0.5, draws), model, rng)
        j = np.floor_divide(np.rint((t - offset) / tdc).astype(np.int64), per) + centre
        keep = discriminator_efficiency(pe, model)
        q = np.asarray(apply_charge_precision(pe, model), dtype=float)
        inside = (j >= 0) & (j < n_bins)
        for weight, kern in ((keep, time_k), (keep * q, charge_k)):
            sim = np.bincount(j[inside], weights=weight[inside], minlength=n_bins)
            sim2 = np.bincount(j[inside], weights=weight[inside] ** 2, minlength=n_bins)
            exp = draws * kern[m - 1]
            big = exp > 50
            chi2 = (((sim - exp)[big]) ** 2 / sim2[big]).mean()
            assert chi2 < 1.0 + 5.0 * np.sqrt(2.0 / big.sum()), (m, chi2, big.sum())
            assert abs(sim.sum() / exp.sum() - 1.0) < 5 * np.sqrt(sim2.sum()) / exp.sum(), m
        level = np.minimum(np.rint(q / pmf.charge_step).astype(int), len(pmf.charge_levels) - 1)
        sim = np.bincount(level, weights=keep, minlength=len(pmf.charge_levels))
        exp = draws * pmf.charge_pmf[m - 1]
        big = exp > 50
        assert ((sim - exp)[big] ** 2 / exp[big]).mean() < 1.0 + 5.0 * np.sqrt(2.0 / big.sum()), m


def test_single_pe_response_matches_the_digitisers_draws():
    """single_pe_time_response against one PE at t = 0 drawn through the digitiser's functions (the TDC truncating
    toward zero, no phase), 2M draws: bin by bin."""
    from lucid.simulation.digitizer import discriminator_efficiency

    bin_ns, draws = 0.5, 2_000_000
    kernel, centre = single_pe_time_response(MODEL, bin_ns)
    rng = np.random.default_rng(9)
    pe, t = apply_readout_resolution(np.ones(draws), np.zeros(draws), MODEL, rng)
    edges = (np.arange(len(kernel) + 1) - centre - 0.5) * bin_ns
    w = discriminator_efficiency(pe, MODEL)
    sim = np.histogram(t, bins=edges, weights=w)[0]
    sim2 = np.histogram(t, bins=edges, weights=w**2)[0]
    exp = draws * kernel
    big = exp > 50
    assert ((sim - exp)[big] ** 2 / sim2[big]).mean() < 1.0 + 5.0 * np.sqrt(2.0 / big.sum())


def test_kernels_do_not_depend_on_the_quadrature(monkeypatch):
    """Finer pieces, more nodes and a wider density reach move the kernels by less than 1e-10 of their largest bin."""
    import lucid.simulation.digitizer as dg

    model = _gained(np.exp(0.3))
    base = digit_response_kernels(model, 0.5, 6)
    monkeypatch.setattr(dg, "_KERNEL_PIECE", 0.04)
    monkeypatch.setattr(dg, "_KERNEL_NODES", 12)
    monkeypatch.setattr(dg, "_DENSITY_REACH", 15.0)
    fine = digit_response_kernels(model, 0.5, 6)
    for a, b in ((base.time, fine.time), (base.charge_time, fine.charge_time)):
        assert np.abs(a - b).max() < 1e-10 * np.abs(b).max()


@pytest.mark.parametrize("g", (np.exp(-0.45), 1.0, np.exp(0.45)))
def test_kernel_sums_are_the_charge_moments(g):
    """Over a span holding every digit the time kernel (before the bin-spread removal) sums to the probability that the
    digit fires and the charge-weighted one to its mean recorded charge (digit_charge_moments, closed form); so does
    the charge PMF."""
    from lucid.simulation.digitizer import digit_charge_moments

    model = _gained(g)
    p, c, _ = digit_charge_moments(model, 8)
    (time_k, charge_k), _, _ = _raw_kernels(model, 0.5, 8, t_lo_ns=-20.0, t_hi_ns=200.0)
    np.testing.assert_allclose(time_k.sum(1), p[1:], rtol=1e-11)
    np.testing.assert_allclose(charge_k.sum(1), c[1:], rtol=1e-11)
    k = digit_response_kernels(model, 0.5, 8)
    np.testing.assert_allclose(k.charge_pmf.sum(1), p[1:], rtol=1e-12)
    np.testing.assert_allclose(k.charge_pmf @ k.charge_levels, c[1:], rtol=1e-10)
