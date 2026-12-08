"""What the sensors report: one hits function per (hits, detection) pair, in the registry ``HITS``.

The photon loop ends in a flat list of deposits: deposit ``i`` puts weight ``flat_weights[i]`` on
sensor ``flat_indices[i]`` at time ``flat_times[i]`` (ns). A hits function turns that list into
what the sensors report. Every one has the same signature::

    fn(flat_weights, flat_indices, flat_times, num_sensors, key, qe, qe_corrections, response,
       flat_segment_idx, flat_indirect, *, <setup options>)

``key`` is the PRNG key for its own draws, ``qe`` the per-deposit QE, ``qe_corrections`` the
per-sensor QE corrections, ``response`` the call's ``DetectorParams.response`` (its ``tts``),
``flat_segment_idx`` the per-deposit segment index (None unless the photons carry one) and
``flat_indirect`` whether the photon had scattered or reflected before the deposit. Each reads
what it needs and returns one of the NamedTuples below. ``detection`` says how QE, the TTS and the
charge resolution enter: ``'expected'`` as expectations (smooth, differentiable), ``'sampled'`` as
draws. The keyword-only options are set at setup from ``hits_config``; the simulator's own
``n_photons`` and ``charge_resolution`` reach the functions that take them (:func:`bind_hits`).

A new kind of hits is one function with this signature and one ``HITS`` entry.
"""

import inspect
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from lucid.utils import smear_charges_SK_like, smear_charges_spe


class FirstArrival(NamedTuple):
    """Per sensor: the charge (PE) and the first-arrival time (ns); 0 on unlit sensors."""

    charge: jnp.ndarray
    time: jnp.ndarray


class PhotonList(NamedTuple):
    """Per deposit: the log QE-weight (-1e10 when invalid), the time (ns, 0 when invalid) and the
    sensor; then the per-sensor charge."""

    log_w: jnp.ndarray
    times: jnp.ndarray
    indices: jnp.ndarray
    charge: jnp.ndarray


class SegmentTruth(NamedTuple):
    """Per sensor: the charge and the first arrival without and with the TTS. Per deposit, for the
    host-side per-(segment, sensor) groupby: the weight (0 when QE failed), the time without and
    with the TTS (inf when QE failed), the sensor and the segment index."""

    charge: jnp.ndarray
    time_true: jnp.ndarray
    time_reco: jnp.ndarray
    deposit_weight: jnp.ndarray
    deposit_time_true: jnp.ndarray
    deposit_time_reco: jnp.ndarray
    deposit_sensor: jnp.ndarray
    deposit_segment: jnp.ndarray


class Waveform(NamedTuple):
    """The ``(num_sensors, n_time_bins)`` waveform, the detections outside the window, and the
    detections (a count when sampled, the total charge when expected)."""

    waveform: jnp.ndarray
    n_dropped: jnp.ndarray
    n_detected: jnp.ndarray


class FirstHit(NamedTuple):
    """Per sensor: the expected charge (PE, all times); per sensor and time bin, per pulse, the
    distribution of the sensor's first PE (:func:`first_hit_density`) and the expected waveform."""

    charge: jnp.ndarray
    first_hit: jnp.ndarray
    waveform: jnp.ndarray


class PhotonHits(NamedTuple):
    """Per emitted photon: whether it was detected, its sensor (-1 if not), its hit time (ns, 0 if
    not) and whether it had scattered or reflected before."""

    detected: jnp.ndarray
    sensor_id: jnp.ndarray
    hit_time: jnp.ndarray
    indirect: jnp.ndarray


def _smear_charge(total_charge, charge_resolution, key):
    """Apply the configured per-sensor charge-resolution model.

    ``charge_resolution`` (config-driven; no boolean flags):
      * ``None``          — no smearing (raw Poisson photoelectron counts).
      * ``"Abe_2013"``    — SK charge-dependent fractional Gaussian (Abe 2013, Table 2).
      * ``"Bellamy_94"``  — per-photoelectron SPE spectrum (WCSim SK PMT; Bellamy 1994).
    """
    if charge_resolution is None:
        return total_charge
    if charge_resolution == "Abe_2013":
        return smear_charges_SK_like(total_charge, key=key)
    if charge_resolution == "Bellamy_94":
        return smear_charges_spe(total_charge, key=key)
    raise ValueError(
        f"charge_resolution must be None|'Abe_2013'|'Bellamy_94', got {charge_resolution!r}"
    )


# ===================================================================
# First arrival, photon list, segment truth
# ===================================================================


def _exclusive_cumsum_in_runs(x, run_id):
    """Cumulative sum of ``x`` over the earlier entries of the same run, for ``run_id`` sorted so
    that each run is contiguous. A segmented scan, so no run's sum depends on another's."""
    starts = jnp.concatenate([jnp.array([True]), run_id[1:] != run_id[:-1]])

    def add(a, b):
        return jnp.where(b[1], b[0], a[0] + b[0]), a[1] | b[1]

    inclusive, _ = jax.lax.associative_scan(add, (x, starts))
    return inclusive - x


def _mean_first_arrival_hard(w, t, idx, num_sensors, norm):
    """E[first arrival | at least one] when deposit i is Poisson(w_i) photo-electrons at t_i.

    Sorted by time on each sensor, the first photo-electron comes from deposit k with probability
    exp(-R_k) (1 - exp(-w_k)), R_k the weight arriving before it; these sum to 1 - exp(-mu)."""
    order = jnp.lexsort((t, idx))
    w_s, t_s, i_s = w[order], t[order], idx[order]
    p_first = jnp.exp(-_exclusive_cumsum_in_runs(w_s, i_s)) * -jnp.expm1(-w_s)
    return jax.ops.segment_sum(p_first * t_s, i_s, num_segments=num_sensors) / norm


def _mean_first_arrival_smeared(w, t, idx, num_sensors, mu, norm, t_lo, t_hi, sigma, n_nodes):
    """The same mean when each photo-electron's time is smeared by N(0, sigma^2).

    The expected count before t is R(t) = sum_i w_i Phi((t - t_i) / sigma), as in
    :func:`lucid.losses.first_arrival_window_nll`, and P(first > t | at least one) =
    (exp(-R(t)) - exp(-mu)) / (1 - exp(-mu)). Its integral over [t_lo, t_hi] (6 sigma beyond the
    sensor's earliest and latest deposit, where it is 1 and 0) plus t_lo is the mean. The nodes
    are t_lo + (t_hi - t_lo) x^2 on a uniform x, dense where the first arrival falls."""
    x = jnp.linspace(0.0, 1.0, n_nodes)
    span = t_hi - t_lo

    def survival(xg):
        tg = t_lo + span * xg * xg
        R = jax.ops.segment_sum(
            w * 0.5 * (1.0 + jax.scipy.special.erf((tg[idx] - t) / (sigma * jnp.sqrt(2.0)))),
            idx,
            num_segments=num_sensors,
        )
        R = jnp.minimum(R, mu)
        return jnp.exp(-R) * -jnp.expm1(-(mu - R)) / norm

    h = jax.lax.map(survival, x)  # (n_nodes, num_sensors)
    dt_dx = 2.0 * span[None, :] * x[:, None]
    f = h * dt_dx
    integral = jnp.sum(0.5 * (f[1:] + f[:-1]), axis=0) * (x[1] - x[0])
    return t_lo + integral


def first_arrival_expected(
    flat_weights,
    flat_indices,
    flat_times,
    num_sensors,
    key,
    qe,
    qe_corrections,
    response,
    flat_segment_idx,
    flat_indirect,
    *,
    threshold=1e-10,
    n_nodes=128,
):
    """Expected per-sensor charge and the mean of the predicted first-arrival distribution.

    Each deposit is Poisson-distributed photo-electrons (mean ``w_i`` = weight x QE) at its
    arrival time, each smeared by the transit-time spread ``tts`` (ns): the photon model of the
    reconstruction's first-arrival likelihood (:func:`lucid.losses.first_arrival_window_nll`).
    The time is E[first arrival | at least one photo-electron], a smooth function of the weights
    and times; at low occupancy it tends to the weight-averaged arrival, at high occupancy to the
    earliest arrival less the spread's order-statistic shift. ``tts = 0`` evaluates it exactly
    over the sorted deposits; ``tts > 0`` integrates the survival function on ``n_nodes`` nodes.
    """
    tts = response.tts
    per_photon_qe = qe * qe_corrections[flat_indices]
    qe_weights = flat_weights * per_photon_qe

    valid_mask = (qe_weights > threshold) & (flat_times > 0) & jnp.isfinite(flat_times)
    w = jnp.where(valid_mask, qe_weights, 0.0)
    t = jnp.where(valid_mask, flat_times, 0.0)
    t_min = jax.ops.segment_min(
        jnp.where(valid_mask, flat_times, jnp.inf), flat_indices, num_segments=num_sensors
    )
    has_photons = jnp.isfinite(t_min)

    total_charge = jax.ops.segment_sum(qe_weights, flat_indices, num_segments=num_sensors)
    mu = jax.ops.segment_sum(w, flat_indices, num_segments=num_sensors)
    norm = jnp.where(has_photons, -jnp.expm1(-mu), 1.0)

    def hard(_):
        return _mean_first_arrival_hard(w, t, flat_indices, num_sensors, norm)

    def smeared(sigma):
        t_max = jax.ops.segment_max(
            jnp.where(valid_mask, flat_times, -jnp.inf), flat_indices, num_segments=num_sensors
        )
        t_lo = jax.lax.stop_gradient(jnp.where(has_photons, t_min - 6.0 * sigma, 0.0))
        t_hi = jax.lax.stop_gradient(jnp.where(has_photons, t_max + 6.0 * sigma, 1.0))
        return _mean_first_arrival_smeared(
            w, t, flat_indices, num_sensors, mu, norm, t_lo, t_hi, sigma, n_nodes
        )

    tts = jnp.asarray(tts, flat_times.dtype)
    t_first = jax.lax.cond(tts > 0, smeared, hard, jnp.where(tts > 0, tts, 1.0))

    nonzero_mask = (total_charge > threshold) & has_photons
    measured_charge = jnp.where(nonzero_mask, total_charge, 0.0)
    measured_time = jnp.where(nonzero_mask, t_first, 0.0)

    return FirstArrival(measured_charge, measured_time)


def first_arrival_sampled(
    flat_weights,
    flat_indices,
    flat_times,
    num_sensors,
    key,
    qe,
    qe_corrections,
    response,
    flat_segment_idx,
    flat_indirect,
    *,
    charge_resolution=None,
    threshold=1e-5,
):
    """Sampled per-sensor hits: Bernoulli QE, segment_min timing, configurable charge resolution.

    ``response.tts`` (ns) is the per-photon transit-time-spread sigma applied to each photon's
    time BEFORE the first-arrival segment_min (so the min carries the correct early
    bias). ``tts=0`` ⇒ no smear (byte-identical). Timing resolution comes solely from this
    per-photon TTS.

    ``charge_resolution`` selects the per-sensor charge-resolution model:
      * ``None``          — raw Poisson photoelectron counts (no charge smearing).
      * ``"Abe_2013"``    — SK charge-dependent fractional Gaussian (Abe 2013, Table 2).
      * ``"Bellamy_94"``  — per-photoelectron SPE spectrum (WCSim SK PMT; Bellamy 1994).
    """
    timing_mask = (flat_weights > threshold) & (flat_times > 0)

    rng_key, smear_time_key = jax.random.split(key)
    qe_key, smear_counts_key = jax.random.split(rng_key)

    # Per-photon QE including per-sensor corrections (consistent with the expected hits)
    per_photon_qe = qe * qe_corrections[flat_indices]

    # Bernoulli QE sampling — when qe >= 1.0, uniform(0,1) < qe
    # is always true so all photons pass.  Avoids Python `if` on traced values.
    detection_probs = jax.random.uniform(qe_key, shape=flat_weights.shape)
    detected_mask = detection_probs < per_photon_qe
    qe_weights = flat_weights * detected_mask.astype(jnp.float32)
    # PER-PHOTON TTS: smear each detected photon's time BEFORE the first-arrival min.
    # Driven by the dp.response.tts field. Applied unconditionally scaled by tts (0 ⇒ no
    # shift, byte-identical) so the key stream is stable and tts stays differentiable.
    eff_tts = jnp.asarray(response.tts)
    photon_times = flat_times + jax.random.normal(smear_time_key, shape=flat_times.shape) * eff_tts
    qe_filtered_times = jnp.where(detected_mask & timing_mask, photon_times, jnp.inf)

    total_charge = jax.ops.segment_sum(qe_weights, flat_indices, num_segments=num_sensors)
    detector_mins = jax.ops.segment_min(qe_filtered_times, flat_indices, num_segments=num_sensors)

    # CHARGE is gated on the sensor holding a detected photon (a finite first arrival). Photons
    # with a true time <= 0 are already out (timing_mask), so, as in production and the expected
    # and truth paths, the TTS may move the first arrival to <= 0 without dropping the sensor.
    nonzero_mask = (total_charge > 1e-10) & jnp.isfinite(detector_mins)

    # TIME: first-arrival of the per-photon-TTS-smeared photons (no post-hoc smear).
    # PER-SENSOR gate: only lit sensors carry a time; empty sensors are exactly 0
    # (their segment_min is inf, which must not reach the output).
    measured_time = jnp.where(nonzero_mask, detector_mins, 0.0)

    # CHARGE: config-driven resolution model (None ⇒ raw Poisson counts).
    smeared_charge = _smear_charge(total_charge, charge_resolution, smear_counts_key)
    measured_charge = jnp.where(nonzero_mask, smeared_charge, 0)

    return FirstArrival(measured_charge, measured_time)


def segment_truth_sampled(
    flat_weights,
    flat_indices,
    flat_times,
    num_sensors,
    key,
    qe,
    qe_corrections,
    response,
    flat_segment_idx,
    flat_indirect,
    *,
    charge_resolution=None,
    threshold=1e-5,
):
    """Per-sensor totals PLUS pass-through per-deposit arrays for host aggregation.

    The production 'hits' file needs a per-(segment, sensor) PE decomposition,
    which is done on the host in NumPy. This returns the per-sensor measured
    charge/time (identical QE + TTS draws to :func:`first_arrival_sampled`) AND the
    surviving per-deposit arrays (QE-weight, true + TTS-smeared times, sensor index,
    segment index) so the caller can group them however it likes.

    ``response.tts`` (ns) is the per-photon transit-time-spread sigma; ``tts=0`` ⇒ no smear.
    Mirrors first_arrival_sampled's RNG/threshold semantics so the per-sensor outputs match it.
    """
    rng_key, smear_time_key = jax.random.split(key)
    qe_key, smear_counts_key = jax.random.split(rng_key)

    timing_mask = (flat_weights > threshold) & (flat_times > 0)
    per_photon_qe = qe * qe_corrections[flat_indices]
    detection_probs = jax.random.uniform(qe_key, shape=flat_weights.shape)
    detected_mask = detection_probs < per_photon_qe
    qe_weights = flat_weights * detected_mask.astype(jnp.float32)

    # First-arrival WITHOUT TTS (true) and WITH per-photon TTS (reco).
    qe_filtered_times = jnp.where(detected_mask & timing_mask, flat_times, jnp.inf)
    eff_tts = jnp.asarray(response.tts)
    smeared_times = flat_times + jax.random.normal(smear_time_key, shape=flat_times.shape) * eff_tts
    qe_filtered_smeared = jnp.where(detected_mask & timing_mask, smeared_times, jnp.inf)

    total_charge = jax.ops.segment_sum(qe_weights, flat_indices, num_segments=num_sensors)
    detector_mins_true = jax.ops.segment_min(
        qe_filtered_times, flat_indices, num_segments=num_sensors
    )
    detector_mins_reco = jax.ops.segment_min(
        qe_filtered_smeared, flat_indices, num_segments=num_sensors
    )

    nonzero_mask = (
        (total_charge > 1e-10) & (detector_mins_true > 0) & jnp.isfinite(detector_mins_true)
    )
    smeared_charge = _smear_charge(total_charge, charge_resolution, smear_counts_key)
    measured_charge = jnp.where(nonzero_mask, smeared_charge, 0.0)
    measured_time_true = jnp.where(nonzero_mask, detector_mins_true, 0.0)
    measured_time_reco = jnp.where(nonzero_mask, detector_mins_reco, 0.0)

    return SegmentTruth(
        measured_charge,
        measured_time_true,
        measured_time_reco,
        qe_weights,
        qe_filtered_times,
        qe_filtered_smeared,
        flat_indices,
        flat_segment_idx,
    )


def photon_list_expected(
    flat_weights,
    flat_indices,
    flat_times,
    num_sensors,
    key,
    qe,
    qe_corrections,
    response,
    flat_segment_idx,
    flat_indirect,
    *,
    threshold=1e-10,
):
    """Per-deposit log-weights and times, and the per-sensor total charge, for the likelihood.

    Instead of aggregating times to per-sensor first-arrival values, this
    returns the raw per-photon arrays so that ``first_arrival_window_nll`` (or
    similar likelihood-based losses) can operate on them directly.

    ``threshold`` is the minimum QE-weight of a valid deposit.
    """
    per_photon_qe = qe * qe_corrections[flat_indices]
    qe_weights = flat_weights * per_photon_qe

    valid_mask = (qe_weights > threshold) & (flat_times > 0) & jnp.isfinite(flat_times)
    safe_weights = jnp.where(valid_mask, qe_weights, 0.0)
    safe_times = jnp.where(valid_mask, flat_times, 0.0)
    log_w = jnp.where(valid_mask, jnp.log(safe_weights + 1e-30), -1e10)

    total_charge = jax.ops.segment_sum(safe_weights, flat_indices, num_segments=num_sensors)

    return PhotonList(log_w, safe_times, flat_indices, total_charge)


# ===================================================================
# Waveform and photon hits
# ===================================================================


def _resolve_first_detection(
    flat_weights,
    flat_indices,
    flat_times,
    n_photons,
    per_photon_qe,
    qe_key,
    threshold,
    flat_indirect=None,
):
    """Compact flat propagation arrays to per-photon first-detection records.

    Returns arrays of length ``n_photons``:
    - detected : bool    — did this photon pass QE Bernoulli at any iteration?
    - sensor_id : int32  — sensor hit (first-detection), or -1 if not detected
    - hit_time : float32 — propagation time at first detection (0 if not detected)
    - indirect : bool    — had it scattered or reflected before that detection?
      All-False when ``flat_indirect`` is not supplied.
    """
    base_valid = (flat_weights > threshold) & (flat_times > 0) & jnp.isfinite(flat_times)
    detection_probs = jax.random.uniform(qe_key, shape=flat_weights.shape)
    detected_flat = base_valid & (detection_probs < per_photon_qe)

    photon_idx = jnp.arange(flat_weights.shape[0]) % n_photons

    safe_time = jnp.where(detected_flat, flat_times, jnp.inf)
    first_time = jax.ops.segment_min(safe_time, photon_idx, num_segments=n_photons)

    matches_first = detected_flat & (flat_times == first_time[photon_idx])
    safe_flat_idx = jnp.where(
        matches_first, jnp.arange(flat_weights.shape[0]), jnp.iinfo(jnp.int32).max
    )
    first_flat_idx = jax.ops.segment_min(safe_flat_idx, photon_idx, num_segments=n_photons)

    detected = jnp.isfinite(first_time)
    sensor_id = jnp.where(detected, flat_indices[first_flat_idx], -1)
    hit_time = jnp.where(detected, first_time, 0.0)
    if flat_indirect is None:
        indirect = jnp.zeros_like(detected)
    else:
        indirect = detected & flat_indirect[first_flat_idx]
    return detected, sensor_id, hit_time, indirect


def waveform_sampled(
    flat_weights,
    flat_indices,
    flat_times,
    num_sensors,
    key,
    qe,
    qe_corrections,
    response,
    flat_segment_idx,
    flat_indirect,
    *,
    n_photons,
    window_ns=500.0,
    bin_width_ns=1.0,
    tts_sigma_ns=1.0,
    t_min_ns=0.0,
    smear_time=True,
    smear_charge=True,
    threshold=1e-10,
):
    """The per-sensor waveform of the detected photons: Bernoulli QE, TTS and gain smearing.

    Pipeline: flat deposits → per-photon first-detection (n_photons) → TTS + gain smearing on
    n_photons entries → bin to (num_sensors, n_time_bins). This keeps the segment_sum input small
    even when K×max_sensors×n_photons is large. Must be used with the sampled transport so the
    weights are binary.

    Parameters
    ----------
    n_photons : int
        Number of photons per case (the simulator's; must match n_rays).
    window_ns : float
        Readout window in ns; default 500.
    bin_width_ns : float
        Waveform bin width in ns; default 1 ns (1 GHz FADC convention).
    tts_sigma_ns : float
        Gaussian σ of per-photon TTS; default 1.0 ns.
    t_min_ns : float
        Start of the window; default 0.
    smear_time, smear_charge : bool
        Toggle Gaussian TTS and SK-like gain smearing.
    threshold : float
        Minimum per-slot weight to treat as a physical candidate.
    """
    n_time_bins = int(round(window_ns / bin_width_ns))
    per_photon_qe = qe * qe_corrections[flat_indices]
    qe_key, tts_key, gain_key = jax.random.split(key, 3)

    detected, sensor_id, hit_time, _ = _resolve_first_detection(
        flat_weights, flat_indices, flat_times, n_photons, per_photon_qe, qe_key, threshold
    )

    if smear_time:
        noise = jax.random.normal(tts_key, shape=hit_time.shape) * tts_sigma_ns
        hit_time_smeared = hit_time + noise
    else:
        hit_time_smeared = hit_time

    bin_idx = jnp.floor((hit_time_smeared - t_min_ns) / bin_width_ns).astype(jnp.int32)
    in_window = (bin_idx >= 0) & (bin_idx < n_time_bins)

    charges = jnp.ones((n_photons,), dtype=jnp.float32)
    if smear_charge:
        charges = smear_charges_SK_like(charges, key=gain_key)

    keep = detected & in_window
    dropped = detected & ~in_window

    safe_sensor = jnp.where(keep, sensor_id, 0)
    safe_bin = jnp.where(keep, bin_idx, 0)
    flat_bin_idx = safe_sensor * n_time_bins + safe_bin
    safe_charge = jnp.where(keep, charges, 0.0)

    waveform_flat = jax.ops.segment_sum(
        safe_charge, flat_bin_idx, num_segments=num_sensors * n_time_bins
    )
    waveform = waveform_flat.reshape(num_sensors, n_time_bins)

    n_dropped = jnp.sum(dropped.astype(jnp.int32))
    n_detected = jnp.sum(detected.astype(jnp.int32))

    return Waveform(waveform, n_dropped, n_detected)


def waveform_expected(
    flat_weights,
    flat_indices,
    flat_times,
    num_sensors,
    key,
    qe,
    qe_corrections,
    response,
    flat_segment_idx,
    flat_indirect,
    *,
    window_ns=500.0,
    bin_width_ns=1.0,
    tts_sigma_ns=1.0,
    t_min_ns=0.0,
    smear_time=True,
    threshold=1e-10,
):
    """The continuous QE-weighted waveform (no Bernoulli, no gain smearing).

    Every deposit contributes its continuous ``flat_weight · QE`` to the ``(sensor, time_bin)``
    cell it lands in. No Bernoulli coin is flipped; the output is the expected waveform given the
    photon trajectories, in :func:`waveform_sampled`'s ``(num_sensors, n_time_bins)`` layout.
    ``n_dropped`` counts valid deposits that landed outside the readout window; ``n_detected`` is
    the total (continuous) integrated charge across all sensors.

    Parameters
    ----------
    window_ns, bin_width_ns, t_min_ns : float
        Readout window / bin grid (as :func:`waveform_sampled`).
    tts_sigma_ns : float
        Per-deposit Gaussian TTS σ. Each deposit (photon × scattering iteration × cell-sensor)
        gets its own draw — slightly over-smooths relative to a per-detection draw but the
        effect is tiny at σ ≲ bin_width.
    smear_time : bool
        Toggle TTS smearing.
    threshold : float
        Minimum per-slot weight to be counted as physical.
    """
    n_time_bins = int(round(window_ns / bin_width_ns))
    per_slot_qe = qe * qe_corrections[flat_indices]
    slot_charge = flat_weights * per_slot_qe

    if smear_time:
        noise = jax.random.normal(key, shape=flat_times.shape) * tts_sigma_ns
        smeared_times = flat_times + noise
    else:
        smeared_times = flat_times

    bin_idx = jnp.floor((smeared_times - t_min_ns) / bin_width_ns).astype(jnp.int32)
    in_window = (bin_idx >= 0) & (bin_idx < n_time_bins)
    base_valid = (flat_weights > threshold) & (flat_times > 0) & jnp.isfinite(flat_times)
    keep = base_valid & in_window
    dropped = base_valid & ~in_window

    safe_sensor = jnp.where(keep, flat_indices, 0)
    safe_bin = jnp.where(keep, bin_idx, 0)
    flat_bin_idx = safe_sensor * n_time_bins + safe_bin
    safe_charge = jnp.where(keep, slot_charge, 0.0)

    waveform_flat = jax.ops.segment_sum(
        safe_charge, flat_bin_idx, num_segments=num_sensors * n_time_bins
    )
    waveform = waveform_flat.reshape(num_sensors, n_time_bins)

    n_dropped = jnp.sum(dropped.astype(jnp.int32))
    n_detected = jnp.sum(waveform)

    return Waveform(waveform, n_dropped, n_detected)


def first_hit_expected(
    flat_weights,
    flat_indices,
    flat_times,
    num_sensors,
    key,
    qe,
    qe_corrections,
    response,
    flat_segment_idx,
    flat_indirect,
    *,
    window_ns=500.0,
    bin_width_ns=1.0,
    tts_sigma_ns=1.0,
    t_min_ns=0.0,
    smear_time=True,
    threshold=1e-10,
):
    """The expected first-hit time distribution of every sensor, which depends on its charge.

    Every deposit's QE-weighted charge goes into the ``(sensor, time_bin)`` cell its arrival time
    falls in (the expected waveform, as :func:`waveform_expected`), the PMT's transit-time spread is
    applied to that waveform as a convolution with the bin-integrated Gaussian (deterministic, no
    noise draw), and :func:`first_hit_density` turns each sensor's smeared waveform into the
    distribution of its first PE. :func:`first_arrival_expected`'s time ignores the charge: it is
    the same for 0.01 PE and for 100 PE.

    ``charge`` is the expected PE count over all times; ``first_hit`` and ``waveform`` are per
    pulse. Deposits outside the window are in ``charge`` but not in the two histograms, so
    ``first_hit.sum(1)`` is ``1 - exp(-waveform.sum(1))``. For N pulses, multiply every output by
    N (the first-hit distribution is per pulse, so N times it counts the pulses with a hit in each
    bin).

    Parameters
    ----------
    window_ns, bin_width_ns, t_min_ns : float
        Readout window / bin grid (as :func:`waveform_expected`).
    tts_sigma_ns : float
        Gaussian transit-time spread of one PE; applied before the first-hit step, as it acts on
        each PE.
    smear_time : bool
        Toggle the smearing.
    threshold : float
        Minimum per-slot charge to be counted as physical.
    """
    n_time_bins = int(round(window_ns / bin_width_ns))
    slot_charge = flat_weights * qe * qe_corrections[flat_indices]
    valid = (slot_charge > threshold) & (flat_times > 0) & jnp.isfinite(flat_times)
    charge = jax.ops.segment_sum(
        jnp.where(valid, slot_charge, 0.0), flat_indices, num_segments=num_sensors
    )

    bin_idx = jnp.floor((flat_times - t_min_ns) / bin_width_ns).astype(jnp.int32)
    keep = valid & (bin_idx >= 0) & (bin_idx < n_time_bins)
    cell = jnp.where(keep, flat_indices * n_time_bins + bin_idx, 0)
    rate = jax.ops.segment_sum(
        jnp.where(keep, slot_charge, 0.0), cell, num_segments=num_sensors * n_time_bins
    ).reshape(num_sensors, n_time_bins)

    if smear_time and tts_sigma_ns > 0:
        rate = apply_time_response(rate, *_gaussian_kernel(tts_sigma_ns, bin_width_ns))

    return FirstHit(charge, first_hit_density(rate), rate)


def _gaussian_kernel(sigma_ns, bin_width_ns):
    """The bin-integrated Gaussian of width ``sigma_ns`` on a grid of ``bin_width_ns``, normalised:
    ``(kernel, centre)`` for :func:`apply_time_response`."""
    from scipy.special import ndtr

    half = int(np.ceil(4.0 * sigma_ns / bin_width_ns))
    offsets = np.arange(-half, half + 1) * bin_width_ns
    kernel = ndtr((offsets + 0.5 * bin_width_ns) / sigma_ns) - ndtr(
        (offsets - 0.5 * bin_width_ns) / sigma_ns
    )
    return (kernel / kernel.sum()).astype(np.float32), half


def photon_hits_sampled(
    flat_weights,
    flat_indices,
    flat_times,
    num_sensors,
    key,
    qe,
    qe_corrections,
    response,
    flat_segment_idx,
    flat_indirect,
    *,
    n_photons,
    tts_sigma_ns=1.0,
    smear_time=True,
    threshold=1e-10,
):
    """Per emitted photon: its first detection, if any, under Bernoulli QE.

    ``indirect`` marks light that scattered or reflected before detection -- the direct/indirect
    split fiTQun's scattering table is built on. Must be used with the sampled transport so the
    weights are binary.

    Parameters
    ----------
    n_photons : int
        Number of photons per case (the simulator's; must match n_rays).
    tts_sigma_ns : float
        Gaussian σ of per-photon TTS; default 1.0 ns.
    smear_time : bool
        If True, apply Gaussian TTS smearing to hit times.
    threshold : float
        Minimum per-slot weight to consider a candidate.
    """
    per_photon_qe = qe * qe_corrections[flat_indices]
    qe_key, tts_key = jax.random.split(key)

    detected, sensor_id, hit_time, indirect = _resolve_first_detection(
        flat_weights,
        flat_indices,
        flat_times,
        n_photons,
        per_photon_qe,
        qe_key,
        threshold,
        flat_indirect,
    )

    if smear_time:
        noise = jax.random.normal(tts_key, shape=hit_time.shape) * tts_sigma_ns
        hit_time = jnp.where(detected, hit_time + noise, hit_time)

    return PhotonHits(detected, sensor_id, hit_time, indirect)


# ===================================================================
# The registry
# ===================================================================

HITS = {
    ("first_arrival", "expected"): first_arrival_expected,
    ("first_arrival", "sampled"): first_arrival_sampled,
    ("photon_list", "expected"): photon_list_expected,
    ("segment_truth", "sampled"): segment_truth_sampled,
    ("waveform", "expected"): waveform_expected,
    ("waveform", "sampled"): waveform_sampled,
    ("first_hit", "expected"): first_hit_expected,
    ("photon_hits", "sampled"): photon_hits_sampled,
}

# The options the simulator supplies itself, not hits_config.
_SIMULATOR_OPTIONS = ("n_photons", "charge_resolution")


def bind_hits(hits, detection, hits_config, n_photons, charge_resolution):
    """The ``HITS`` entry for ``(hits, detection)`` with its setup-time options bound.

    ``hits_config`` sets the entry's keyword options; ``n_photons`` and ``charge_resolution`` reach
    the entries that take them.
    """
    if (hits, detection) not in HITS:
        raise ValueError(
            f"hits={hits!r} with detection={detection!r} is not supported; the supported "
            f"(hits, detection) pairs are {sorted(HITS)}"
        )
    fn = HITS[(hits, detection)]
    options = [
        name for name, p in inspect.signature(fn).parameters.items() if p.kind is p.KEYWORD_ONLY
    ]
    accepted = [name for name in options if name not in _SIMULATOR_OPTIONS]
    hits_config = hits_config or {}
    unknown = sorted(set(hits_config) - set(accepted))
    if unknown:
        raise ValueError(
            f"hits_config keys {unknown} are not options of hits={hits!r} with "
            f"detection={detection!r}; it accepts {accepted}"
        )
    setup = dict(n_photons=n_photons, charge_resolution=charge_resolution)
    return partial(fn, **{k: v for k, v in setup.items() if k in options}, **hits_config)


# ===================================================================
# The first hit and the digitiser, from an expected waveform
# ===================================================================


def first_hit_density(rate):
    """Probability that a sensor's first photoelectron falls in each time bin, from its expected arrival rate.

    ``rate`` is the expected number of PEs per bin, shape ``(..., n_bins)``: the expected waveform, the
    QE-weighted arrival density times the sensor's charge. If each bin's count is an independent Poisson
    variable with that mean, the first PE is in bin b with probability ``exp(-C_{b-1}) * (1 - exp(-r_b))``,
    C the cumulative rate: the discrete form of ``g(t) = lambda(t) * exp(-Lambda(t))``.

    It sums over the bins to ``1 - exp(-sum r)``, the chance of at least one PE in the window, and it depends on
    the charge through ``exp(-C)``: at a low charge it is the rate itself, at a high charge it is pushed to the
    earliest arrivals. Nonlinear in ``rate``, so average ``rate`` over forward draws first and apply this to the average.
    """
    cum = jnp.cumsum(rate, axis=-1)
    cum_before = jnp.concatenate([jnp.zeros_like(cum[..., :1]), cum[..., :-1]], axis=-1)
    return jnp.exp(-cum_before) * (-jnp.expm1(-rate))


def apply_time_response(rate, kernel, centre):
    """A PMT's time response applied to an expected waveform: each row of ``rate`` (``(..., n_bins)``, PEs per bin) convolved with ``kernel`` on the same bin grid.

    ``out[b] = sum_j kernel[j] * rate[b - (j - centre)]``: ``kernel[centre]`` is the zero offset, so a kernel that is not symmetric about it (an exponential late tail) delays the
    waveform as it widens it. The kernel need not sum to one: its sum is the fraction of PEs that survive (a discriminator's efficiency), and the waveform it
    returns is that thinned rate. Build one with ``digitizer.single_pe_time_response`` (the digitiser's own response to one PE) or from a Gaussian.
    The PE count falling off either end of the window is lost.
    """
    kernel = jnp.asarray(kernel, dtype=rate.dtype)
    length, centre, n = int(kernel.shape[0]), int(centre), rate.shape[-1]
    out = jax.lax.conv_general_dilated(
        rate.reshape(-1, 1, n),
        kernel[::-1][None, None, :],
        window_strides=(1,),
        padding=[(length - 1 - centre, centre)],
        dimension_numbers=("NCW", "OIW", "NCW"),
        precision=jax.lax.Precision.HIGHEST,
    )
    return out.reshape(rate.shape)


def _window_weights(rate, n_pe, window_bins, dead_bins):
    """The expected windows by number of PEs, at each bin where one opens: ``(n_sensors, n_pe, n_bins)``, from ``rate`` ``(n_sensors, n_bins)`` (already floored above zero).

    The window openings and the number of other PEs in the window (see :func:`digit_expectation`), which depend on the rate alone: the digitiser enters only afterwards, through its kernels."""

    n_bins = rate.shape[-1]
    reach = window_bins + dead_bins

    # The window openings, in logs: exp(R(a + L) - R(t - 1)) is a ratio of cumulative rates, far too large or small on its own for a bright sensor.
    cum = jnp.cumsum(rate, axis=-1)
    log_open = jnp.log(-jnp.expm1(-rate)) - (cum - rate)  # log g(t)
    log_a = log_open
    for b in range(
        max(0, -(-(n_bins - reach - 1) // reach))
    ):  # blocks of `reach` bins: a window after the first depends on the openings before it
        lo = reach + 1 + b * reach
        hi = min(lo + reach, n_bins)
        past = jax.lax.associative_scan(
            jnp.logaddexp, log_a[:, : hi - reach - 1] + cum[:, reach : hi - 1], axis=-1
        )
        log_a = log_a.at[:, lo:hi].add(jax.nn.softplus(past[:, lo - reach - 1 : hi - reach - 1]))
    openings = jnp.exp(log_a)

    # The other PEs in the window: the opening bin's beyond its first, and the next window_bins bins'.
    cum_ahead = jnp.concatenate([cum, jnp.repeat(cum[:, -1:], window_bins, axis=-1)], axis=-1)[
        :, window_bins : window_bins + n_bins
    ]
    return openings[:, None, :] * _others_in_window(rate, cum_ahead - cum, n_pe)


def _others_in_window(r, lam, n_pe):
    """``(n_sensors, n_pe, n_bins)``: the probability that a window opening at a bin holds n other PEs (row n; the last row ``n_pe - 1`` or more), ``r`` the bin's rate and
    ``lam`` the rate in the window's later bins.

    The opening bin holds ``Z`` PEs given ``Z >= 1``, the later bins ``Y ~ Poisson(lam)``, so the others are ``Z - 1 + Y``:
    ``P(n) = [Pois(n + 1; r + lam) - e^-r Pois(n + 1; lam)] / (1 - e^-r)``, in logs as ``e^-(r + lam) (r + lam)^(n+1) (1 - (1 + r / lam)^-(n+1)) / ((n + 1)! (1 - e^-r))``.
    The last row, ``P(at least N)`` with ``N = n_pe - 1``, as a sum of positive terms (no difference of nearly equal numbers at a dark bin's rate):
    ``sum_{k < N} q_k P(Y >= N - k) + P(Z >= N + 1) / (1 - e^-r)``, ``q_k = P(Z = k + 1) / (1 - e^-r)``; ``P(Y >= j)`` from one incomplete gamma at ``j = N`` and the Poisson probabilities below it."""
    from jax.scipy.special import gammainc, gammaln

    lam = jnp.maximum(lam, 1e-30)[:, None, :]
    r = r[:, None, :]
    tot = r + lam
    log_norm = jnp.log(-jnp.expm1(-r))  # log P(Z >= 1)
    if n_pe == 1:
        return jnp.ones_like(tot)
    k1 = jnp.arange(1, n_pe, dtype=r.dtype).reshape(1, -1, 1)  # n + 1, for n = 0 ... N - 1
    # log(1 - (1 + x)^-k1), x = r / lam: below k1 x = 1e-4 (a dark bin beside bright light, where x reaches 1e-33
    # and the exact form underflows to log 0) its series k1 x (1 - (k1 + 1) x / 2), relative error ~(k1 x)^2 / 6
    log_x = jnp.log(r) - jnp.log(lam)    # not r / lam: its derivative takes lam^2, which underflows at 1e-30
    x = jnp.exp(log_x)
    small = k1 * x < 1e-4
    xs = jnp.where(small, 1.0, x)
    log_frac = jnp.where(
        small,
        jnp.log(k1) + log_x + jnp.log1p(-0.5 * (k1 + 1.0) * jnp.where(small, x, 0.0)),
        jnp.log(-jnp.expm1(-k1 * jnp.log1p(xs))),
    )
    rows = jnp.exp(-tot + k1 * jnp.log(tot) + log_frac - gammaln(k1 + 1.0) - log_norm)
    q = jnp.exp(k1 * jnp.log(r) - r - gammaln(k1 + 1.0) - log_norm)  # P(Z - 1 = k | Z >= 1), k = k1 - 1
    N = n_pe - 1
    # P(Y >= N - k1 + 1) for row k1: one incomplete gamma at the top, P(Y >= N), and below it the Poisson
    # probabilities added one at a time, P(Y >= j) = P(Y >= j + 1) + Pois(j; lam) (positive terms throughout)
    jb = N - k1                                                         # N - 1 ... 0
    pb = jnp.exp(jb * jnp.log(lam) - lam - gammaln(jb + 1.0))           # Pois(N - k1; lam)
    cs = jnp.cumsum(pb, axis=1)
    above = gammainc(float(N), lam) + jnp.concatenate([jnp.zeros_like(cs[:, :1]), cs[:, :-1]], axis=1)
    tail = (q * above).sum(1, keepdims=True) + gammainc(float(N + 1), r) / -jnp.expm1(-r)
    return jnp.concatenate([rows, tail], axis=1)


@partial(jax.jit, static_argnames=("n_pe", "window_bins", "dead_bins"))
def digit_windows(rate, n_pe, window_bins, dead_bins):
    """The expected number of windows holding m = 1 ... n_pe PEs, per sensor and pulse: ``digit_expectation``'s ``windows`` without the digitiser's kernels or their convolution.

    ``rate`` ``(n_sensors, n_bins)`` as in :func:`digit_expectation`. The windows depend on the rate alone, so a digitiser (or a PMT's gain, which acts on the charge of the PEs in a window) enters only as
    the recorded charge of a window of m PEs. Returns ``(n_sensors, n_pe)``, the last column taking all the weight beyond it, as the last kernel does."""
    return _window_weights(jnp.maximum(rate, 1e-30), n_pe, window_bins, dead_bins).sum(axis=-1)


@partial(jax.jit, static_argnames=("centre", "window_bins", "dead_bins"))
def digit_expectation(
    rate, time_kernel, charge_time_kernel, charge_pmf, centre, window_bins, dead_bins
):
    """The expected digits of a PMT from its expected PE rate, differentiable in the rate. Nothing in it is sampled (the kernels are computed, ``digitizer.digit_response_kernels``);
    its approximations: windows of more PEs than the kernels hold given the last kernel, the PEs placed at their bins' centres with the kernels' bin spread removed to second
    order, the PE rate binned (a window spans whole bins from its opening bin).

    ``rate`` ``(n_sensors, n_bins)`` is the expected number of PEs per bin per pulse, dark included, at the times the digitiser's windowing sees them (not smeared by a transit-time spread the
    digitiser's own jitter already is). Each sensor's PEs are independent Poisson counts per bin, as in :func:`first_hit_density`. The digitiser (``digitizer.digitize_event`` and the readout after it) opens a
    window of ``window_bins`` at a PE, sums the charge of the PEs in it into one digit timed at the opening PE, and ignores the PEs of the next ``dead_bins``; the next PE opens the next window.

    A window opens in bin t with probability ``A(t) = g(t) (1 + sum_{a < t - L} A(a) exp(R(a + L)))``, ``g`` the first-hit density, ``R`` the cumulative rate and ``L = window_bins + dead_bins``: the first PE
    ever, or the first PE after the dead time of the window before it. The PEs in the window besides the opening one are the opening bin's beyond its first (Poisson given at least one) and the
    next ``window_bins`` bins' (Poisson), their sum's law in closed form (:func:`_others_in_window`). The digit of a window of m PEs is ``digitizer.digit_response_kernels``, whose
    time, charge-weighted time and charge arrays are mixed over the number of PEs, the last kernel taking all the weight beyond it. The digit's time and charge are correlated through the windows' opening
    times, and dark PEs are in the rate: a dark PE can open the window, join it, or veto what follows.

    Returns, per sensor and pulse: ``digits`` ``(n_sensors, n_bins)``, the expected number of digits at each time; ``charge`` ``(n_sensors, n_bins)``, their expected recorded charge (so the mean charge of the
    digits at a time is ``charge / digits``); ``levels`` ``(n_sensors, n_levels)``, the expected digits by recorded charge (``DigitKernels.charge_levels``); ``windows`` ``(n_sensors, n_pe)``, the expected number
    of windows holding m = 1 ... n_pe PEs, before the discriminator. Digits later than the last bin are lost. The first window starts at the first bin with no earlier history, so dark that opened a window or a dead time
    before the first bin is not in it. Memory is ``n_sensors * n_pe * n_bins`` values: batch the sensors.
    """
    rate = jnp.maximum(rate, 1e-30)
    # The digits: each opening time's weight, by number of PEs, spread over the digit times and charges.
    weights = _window_weights(rate, time_kernel.shape[0], window_bins, dead_bins)
    kernel = jnp.stack([time_kernel, charge_time_kernel]).astype(rate.dtype)
    length = kernel.shape[-1]
    out = jax.lax.conv_general_dilated(
        weights,
        kernel[..., ::-1],
        window_strides=(1,),
        padding=[(length - 1 - centre, centre)],
        dimension_numbers=("NCW", "OIW", "NCW"),
        precision=jax.lax.Precision.HIGHEST,
    )
    windows = weights.sum(axis=-1)
    return out[:, 0], out[:, 1], windows @ jnp.asarray(charge_pmf, dtype=rate.dtype), windows
