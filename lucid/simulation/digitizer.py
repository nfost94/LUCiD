"""Sensor hit-making (digitization) for the LUCiD data pipeline.

The optical simulation produces, per event, a flat list of detected photo-
electrons — each with a sensor index, an arrival time (PMT-TTS smeared), and a
charge. This module turns that per-photon list into **digits** (recorded hits)
by integrating charge in per-sensor time windows, exactly as real front-end
electronics do. A sensor may yield more than one digit when light arrives in
well-separated time clusters (delayed coincidence, pile-up, dark noise).

All digitizer models flow through the SAME code path and produce the SAME
output shape — a digit list. ``basic`` is not special-cased: it is simply the
preset with an infinite integration window, so every sensor collapses to one
digit (first-arrival time, summed charge), reproducing the historical
one-hit-per-sensor behaviour.

Models. Every electronics/PMT number is taken from the WCSim source (the SK/HK
reference simulation); citations are ``WCSim/...`` paths, verifiable in the
checkout. ``basic`` is the idealized passthrough (kept for backward parity);
``ski`` and ``hk`` are physical models differing in their PMT response, and
``ski_wcsim`` / ``hk_wcsim`` are the same with WCSim's discriminator S-curve in
place of the sharp threshold (and, for HK, a closer SPE fit):

    basic      window=inf,  deadtime=0, thr=0                          — legacy first-arrival + summed charge
    ski        window=200ns, deadtime=0, thr=0.25pe,       dark=4.2kHz — SK 20" (WCSim PMT20inch)
    hk         window=200ns, deadtime=0, thr=0.25pe,       dark=4.2kHz — HK 20" Box&Line (R12860)
    ski_wcsim  window=200ns, deadtime=0, WCSim S-curve,    dark=4.2kHz — ski, WCSim's discriminator
    hk_wcsim   window=200ns, deadtime=0, WCSim S-curve,    dark=4.2kHz — hk, WCSim's discriminator

The discriminator is applied after charge smearing (see below), not during
windowing.

Provenance (all in ``WCSim/``, the checkout alongside LUCiD):
  * window 200 ns / deadtime 0 ns — ``include/WCSimWCDigitizer.hh:97-98`` (the
    only digitizer WCSim ships is SKI; there is no separate QBEE model).
  * charge = per-photoelectron SPE spectrum, sampled and summed. We fit each
    PMT's tabulated SPE CDF (``src/WCSimPMTObject.cc`` ``Getqpe``) to a
    Gaussian+exponential (Bellamy et al. 1994, NIM A 339 468); see ``_SPE_*``.
  * time = charge-dependent PMT jitter — ``src/WCSimPMTObject.cc`` HitTimeSmearing
    (SK ``:88-99`` Gaussian; HK ``:2124-2138`` Gaussian+exp tail), evaluated on the
    digitised charge floored at 0.5 p.e. (``src/WCSimWCDigitizer.cc:346``), + 0.4 ns
    TDC truncation (``WCSimWCDigitizer.hh:99``).
  * dark rate 4.2 kHz — ``src/WCSimPMTObject.cc:262`` (SK-I; WCSim uses the same
    value for the HK B&L PMT, ``:2295``).

Discriminator. It acts on the **digitised** charge, after the SPE spectrum has
been sampled — a discriminator fires on the analogue pulse, so a single
photoelectron whose charge fluctuates low is genuinely lost. Ordering it the
other way (cutting on the integrated photoelectron count) makes the cut inert,
since any hit sensor has at least one photoelectron; that yields
``P(hit|mu) = 1 - exp(-mu)`` exactly. The time jitter reads the same digitised
charge, so a pulse that fluctuates low is also timed as one.

``ski`` and ``hk`` keep a single sharp ``threshold_pe`` at the 50% point of
WCSim's S-curve: these are SK-*like* detectors, not SK, and one explicit number
applies on the same terms to SK and HK. The PMT dependence then enters only
where it should — through the SPE spectrum, which is broad for SK and narrow
for HK, so the same cut keeps ~77% of single-photoelectron hits in SK and ~92%
in HK.

``ski_wcsim`` and ``hk_wcsim`` use WCSim's cut instead: a digit fires with
probability ``P(fire | q)``, the S-curve of ``WCSimWCDigitizerSKI::Threshold``
(``include/WCSimWCDigitizer.hh:102-123``, inherited from SKDETSIM), rising from
11% at 0.1 p.e. through 54% at 0.25 p.e. to 1 above 1 p.e. of raw SPE-table
charge (see :func:`discriminator_efficiency`). WCSim also adds 0.03 p.e. of
Gaussian noise to a digit that fires; that is omitted here, beside an SPE width
of ~0.45 p.e. The curve keeps ~73% of single-photoelectron hits in SK and ~90%
in HK, through the SPE spectra.

Charge precision. WCSim stores each digit's charge truncated to a multiple of
``PEPrecision`` (``AddNewDigit``, ``src/WCSimWCDigitizer.cc:132``), after the
discriminator has decided on the full charge, so a digit below one step is
kept with charge 0. ``pe_precision`` is that step: 0 (no truncation, WCSim's
default) in every preset; a detector config sets its macro's value.

The model is chosen from the detector physics config (a ``"digitizer"`` block);
absent ⇒ ``basic``. Dark noise is off by default; when enabled it is generated
here and tagged by the caller so it lands in the ``hits.h5`` decomposition as
``emission_process = DARK`` (``particle_idx = -1``), keeping ``sensor.h5``
a clean ``(sensor_idx, PE, T)`` list.

This module is pure NumPy (no JAX) — digitization is inherently variable-length
per sensor and runs host-side after the simulation kernel.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Optional, Union

import numpy as np

# --- Single-photoelectron (SPE) charge spectra -------------------------------
# Gaussian+exponential (Bellamy 1994) fits to WCSim's tabulated SPE CDF
# (``WCSimPMTObject.cc`` ``Getqpe``): mixture weight ``w`` of the exponential
# low-charge tail (scale ``tau``) vs the Gaussian main peak (``mu``, ``sig``).
# ``fit_mean`` is the raw mean of one SPE draw in p.e.; the sampler divides it
# out so reco charge is unbiased (mean = photoelectron count) while the *shape*
# (resolution) is preserved. KS vs the tabulated LUT quoted per PMT.
_SPE_SK = dict(w=0.2970, mu=1.1288, sig=0.5587, tau=0.1978, fit_mean=0.852)  # KS 5.1%
_SPE_HK = dict(w=0.2026, mu=1.1019, sig=0.3495, tau=0.5857, fit_mean=0.997)  # KS 1.0%
# hk_wcsim: minimum-KS fit to BoxandLine20inchHQE::Getqpe's piecewise-linear CDF (rn1pe draws
# uniformly in bins of 1/22.83 p.e.). Table: mean 1.020, rms 0.441, 6.6% below 0.25 p.e.; fit:
# 1.024, 0.453, 7.0%.
_SPE_HK_WCSIM = dict(w=0.1580, mu=1.1215, sig=0.3690, tau=0.5006, fit_mean=1.0235)  # KS 0.8%

# --- Discriminator -----------------------------------------------------------
# WCSimWCDigitizerSKI::Threshold (include/WCSimWCDigitizer.hh:102-123): P(fire | q) is this
# polynomial in x = q + 0.1 below x = 1.1, capped at 1, and 1 above, where q is the raw
# SPE-table charge. Coefficients lowest order first.
_SKI_THRESHOLD = (
    -0.06374,
    3.748,
    -63.23,
    452.0,
    -1449.0,
    2513.0,
    -2529.0,
    1472.0,
    -452.2,
    51.34,
    2.370,
)

# --- Model presets -----------------------------------------------------------
# window/deadtime in ns; threshold in p.e.; pe_precision in p.e.; dark_rate_khz per PMT.
#   threshold_pe:    sharp discriminator threshold, used when threshold_curve is None.
#   threshold_curve: WCSim's discriminator S-curve coefficients (``_SKI_THRESHOLD``), or None.
#   charge_model: "legacy" (basic → the old sk_like fractional smear, for parity)
#                 or "spe"  (sample+sum the per-pe SPE spectrum in ``spe``).
#   time_model:   "none" | "sk_gauss" | "hk_emg"  (charge-dependent PMT jitter), evaluated
#                 on the digitised charge floored at jitter_floor_pe; tdc_ns is the
#                 electronics timing step applied after: rounded to the nearest step, or
#                 truncated toward zero as WCSim's Truncate does (tdc_truncate, the *_wcsim presets).
MODEL_PRESETS: dict[str, dict] = {
    "basic": dict(
        integration_window_ns=None,
        deadtime_ns=0.0,
        threshold_pe=0.0,
        threshold_curve=None,
        charge_model="legacy",
        charge_res="sk_like",
        pe_precision=0.0,
        time_model="none",
        tdc_ns=0.0,
        dark_rate_khz=0.0,
        provisional=False,
    ),
    "ski": dict(
        integration_window_ns=200.0,
        deadtime_ns=0.0,
        threshold_pe=0.25,
        threshold_curve=None,
        charge_model="spe",
        spe=_SPE_SK,
        pe_precision=0.0,
        time_model="sk_gauss",
        jitter_floor_pe=0.5,
        tdc_ns=0.4,
        dark_rate_khz=4.2,
        provisional=False,
    ),
    "hk": dict(
        integration_window_ns=200.0,
        deadtime_ns=0.0,
        threshold_pe=0.25,
        threshold_curve=None,
        charge_model="spe",
        spe=_SPE_HK,
        pe_precision=0.0,
        time_model="hk_emg",
        jitter_floor_pe=0.5,
        tdc_ns=0.4,
        dark_rate_khz=4.2,
        provisional=False,
    ),
    "ski_wcsim": dict(
        integration_window_ns=200.0,
        deadtime_ns=0.0,
        threshold_pe=0.0,
        threshold_curve=_SKI_THRESHOLD,
        charge_model="spe",
        spe=_SPE_SK,
        pe_precision=0.0,
        time_model="sk_gauss",
        jitter_floor_pe=0.5,
        tdc_ns=0.4,
        tdc_truncate=True,
        dark_rate_khz=4.2,
        provisional=False,
    ),
    "hk_wcsim": dict(
        integration_window_ns=200.0,
        deadtime_ns=0.0,
        threshold_pe=0.0,
        threshold_curve=_SKI_THRESHOLD,
        charge_model="spe",
        spe=_SPE_HK_WCSIM,
        pe_precision=0.0,
        time_model="hk_emg",
        jitter_floor_pe=0.5,
        tdc_ns=0.4,
        tdc_truncate=True,
        dark_rate_khz=4.2,
        provisional=False,
    ),
}

# emission_process encoding for the hits.h5 decomposition: the writer's schema (DARK tags noise).
from lucid.dataset.schema import EMISSION_PROCESS_DARK  # noqa: E402

# Readout time cap (ns): deposits later than this are dropped before windowing.
# Late nuclear-channel light (n-capture, de-excitation) reaches ms–s; no real
# detector records it. Matches the legacy sensor-writer ``t < 1e5`` convention.
_MAX_DIGIT_TIME_NS = 1e5
# Times are float64 throughout hit-making: a supernova interaction sits at an
# absolute t0 of ~1e9-1e10 ns, where float32 (ULP ~64-1024 ns) collapses distinct
# digit/dark times to identical values — spuriously piling dark hits into a
# single window and firing false triggers. Charge stays float32.
_T_DTYPE = np.float64


@dataclass
class DigitizeResult:
    """Output of :func:`digitize_event` — pure windowing, no readout smearing.

    ``digit_*`` are the recorded hits written to ``sensor.h5`` (a sensor index
    may repeat). ``digit_pe_true`` is the summed detected charge and
    ``digit_time`` the first-arrival time in the window; the caller applies the
    model's **charge resolution** (once) and any **electronics time jitter** —
    kept out of here so ``basic``/``ski`` can reuse the exact existing
    ``smear_charges_SK_like`` (byte-parity), never double-smeared.

    ``photon_digit_idx`` maps each *input* photon to its digit's global index
    (``0..n_digits-1``), or ``-1`` if dropped (sub-threshold digit, or vetoed
    during deadtime) — the caller uses it to build the per-(source, sensor,
    digit) decomposition for ``hits.h5``.
    """

    digit_sensor_idx: np.ndarray  # (D,) int32
    digit_pe_true: np.ndarray  # (D,) float32 — summed detected charge
    digit_time: np.ndarray  # (D,) _T_DTYPE (float64) — first-arrival time in window
    photon_digit_idx: np.ndarray  # (P,) int32 — input photon -> digit, -1 if dropped

    @property
    def n_digits(self) -> int:
        return int(self.digit_sensor_idx.shape[0])


def resolve_model_config(cfg: Union[None, str, dict]) -> dict:
    """Resolve a physics-config ``digitizer`` block to a full parameter dict.

    ``cfg`` may be ``None`` (⇒ ``basic``), a model-name string, or a dict with a
    ``"model"`` key plus any parameter overrides. Unknown keys are kept (so a
    config can override e.g. ``dark_rate_khz``); an unknown model raises.
    """
    if cfg is None:
        name, overrides = "basic", {}
    elif isinstance(cfg, str):
        name, overrides = cfg, {}
    elif isinstance(cfg, dict):
        name = cfg.get("model", "basic")
        overrides = {k: v for k, v in cfg.items() if k != "model"}
    else:
        raise TypeError(f"digitizer config must be None/str/dict, got {type(cfg)}")
    if name not in MODEL_PRESETS:
        raise ValueError(f"unknown digitizer model {name!r}; choices: {sorted(MODEL_PRESETS)}")
    model = dict(MODEL_PRESETS[name])
    model.update(overrides)
    model["model"] = name
    return model


def charge_resolution_sigma(pe_true: np.ndarray, charge_res: Union[str, float]) -> np.ndarray:
    """Per-digit charge-resolution sigma (p.e.) for the legacy ``basic`` path only.

    ``ski``/``hk`` now use the physical per-photoelectron SPE spectrum
    (:func:`_sample_spe_charge`); this remains for ``basic``'s ``"sk_like"``
    smear, matching ``lucid.utils.smear_charges_SK_like`` for byte-parity with
    the historical output. (A float ``f`` gives ``f·sqrt(max(Q,1))``, retained
    for config overrides.)
    """
    q = np.asarray(pe_true, dtype=np.float64)
    if charge_res == "sk_like":
        return np.where(q < 20, q * 0.012, np.where(q < 130, q * 0.0075, q * 0.005))
    return float(charge_res) * np.sqrt(np.maximum(q, 1.0))


def digitize_event(
    sensor_idx: np.ndarray,
    times: np.ndarray,
    charges: np.ndarray,
    n_sensors: int,
    model: dict,
) -> DigitizeResult:
    """Digitize one event's per-photon hits into a list of recorded digits.

    Pure, deterministic windowing — no readout smearing (see
    :class:`DigitizeResult`).

    Parameters
    ----------
    sensor_idx, times, charges : (P,) arrays
        Per detected photon: sensor index, arrival time (ns, detector frame,
        already TTS-smeared), and charge (p.e.). Dark-noise photons, if any, are
        just extra entries the caller appended (and tracks separately for
        labelling) — this function is source-agnostic.
    n_sensors : int
        Kept for API symmetry / validation; not otherwise required.
    model : dict
        A resolved model config (see :func:`resolve_model_config`).

    Notes
    -----
    Algorithm per sensor (mirrors WCSim's SKI integrator, generalized):
    sort hits by time; open an integration window at the first hit and sum
    charge over ``[t0, t0+window]``; emit a digit at ``t0`` if the integrated
    charge clears ``threshold``; then veto hits within the following
    ``deadtime``; the next surviving hit opens the next window. ``window=None``
    ⇒ infinite (one digit per sensor = ``basic``).
    """
    sensor_idx = np.asarray(sensor_idx, dtype=np.int64)
    times = np.asarray(times, dtype=np.float64)
    charges = np.asarray(charges, dtype=np.float64)
    n_ph = times.shape[0]

    win_raw = model.get("integration_window_ns")
    window = np.inf if win_raw is None else float(win_raw)
    deadtime = float(model.get("deadtime_ns", 0.0))
    # Windowing only keeps out empty windows; the discriminator is a readout
    # stage and runs on the smeared charge (:func:`apply_discriminator`).
    threshold = 0.0

    photon_digit_idx = np.full(n_ph, -1, dtype=np.int32)
    if n_ph == 0:
        return DigitizeResult(
            digit_sensor_idx=np.empty(0, np.int32),
            digit_pe_true=np.empty(0, np.float32),
            digit_time=np.empty(0, _T_DTYPE),
            photon_digit_idx=photon_digit_idx,
        )

    # Sort by (sensor, time); find per-sensor group boundaries. Vectorized.
    order = np.lexsort((times, sensor_idx))
    s_sorted = sensor_idx[order]
    t_sorted = times[order]
    q_sorted = charges[order]
    change = np.empty(n_ph, dtype=bool)
    change[0] = True
    change[1:] = s_sorted[1:] != s_sorted[:-1]
    gstart = np.flatnonzero(change)
    gend = np.empty(gstart.size, dtype=np.int64)
    gend[:-1] = gstart[1:]
    gend[-1] = n_ph
    gsize = gend - gstart
    first_t = t_sorted[gstart]  # min time (sorted) per group
    span = t_sorted[gend - 1] - first_t
    gcharge = np.add.reduceat(q_sorted, gstart)
    # A group is "simple" if all its light fits in one integration window —
    # then it is exactly one digit (sum charge, first-arrival time). The
    # sequential window loop is only needed for groups that span more than the
    # window (delayed light). `basic` (window=inf) => every group is simple.
    simple = span <= window

    # --- simple groups: fully vectorized ---
    simple_pass = simple & (gcharge >= threshold)
    n_simple = int(simple_pass.sum())
    digit_id_per_group = np.full(gstart.size, -1, dtype=np.int64)
    digit_id_per_group[simple_pass] = np.arange(n_simple)
    pdi_sorted = np.repeat(digit_id_per_group, gsize).astype(np.int32)
    d_sensor = [s_sorted[gstart[simple_pass]].astype(np.int32)]
    d_pe = [gcharge[simple_pass].astype(np.float32)]
    d_t = [first_t[simple_pass].astype(_T_DTYPE)]
    digit_counter = n_simple

    # --- complex groups: the sliding-window loop, only where needed ---
    for g in np.flatnonzero(~simple):
        i0, i1 = int(gstart[g]), int(gend[g])
        gt = t_sorted[i0:i1]
        gq = q_sorted[i0:i1]
        m = i1 - i0
        i = 0
        s_val = int(s_sorted[i0])
        while i < m:
            t0 = gt[i]
            upper = t0 + window
            j = i
            pe = 0.0
            while j < m and gt[j] <= upper:
                pe += gq[j]
                j += 1
            if pe >= threshold:
                pdi_sorted[i0 + i : i0 + j] = digit_counter
                d_sensor.append(np.int32(s_val))
                d_pe.append(np.float32(pe))
                d_t.append(_T_DTYPE(t0))
                digit_counter += 1
            dead_end = upper + deadtime
            while j < m and gt[j] <= dead_end:
                j += 1
            i = j

    photon_digit_idx[order] = pdi_sorted
    return DigitizeResult(
        digit_sensor_idx=np.concatenate([np.atleast_1d(a) for a in d_sensor]).astype(np.int32)
        if digit_counter
        else np.empty(0, np.int32),
        digit_pe_true=np.concatenate([np.atleast_1d(a) for a in d_pe]).astype(np.float32)
        if digit_counter
        else np.empty(0, np.float32),
        digit_time=np.concatenate([np.atleast_1d(a) for a in d_t]).astype(_T_DTYPE)
        if digit_counter
        else np.empty(0, _T_DTYPE),
        photon_digit_idx=photon_digit_idx,
    )


def _sample_spe_charge(pe_true: np.ndarray, spe: dict, rng: np.random.Generator) -> np.ndarray:
    """Reco charge = sum of N per-photoelectron SPE draws, N = round(pe_true).

    Each photoelectron draws from the Gaussian+exponential SPE mixture (``spe``).
    The N-fold sum is sampled **exactly** (not a CLT approximation) and in
    O(n_digits): split the N pes into ``k ~ Binomial(N, 1-w)`` Gaussian-core pes
    and ``N-k`` exponential-tail pes, then

        Σ k Gaussians = Normal(k·mu, √k·sig)      Σ (N-k) Exp(tau) = Gamma(N-k, tau).

    The exact per-pe shape is what makes the low-pe response (dark noise = 1 pe,
    single-photon hits) faithful. Normalized by the SPE ``fit_mean`` so the mean
    reco charge equals the photoelectron count.
    """
    q = np.asarray(pe_true, dtype=np.float64)
    n = np.maximum(1, np.rint(q)).astype(np.int64)  # photoelectron count
    w, mu, sig, tau = spe["w"], spe["mu"], spe["sig"], spe["tau"]
    k = rng.binomial(n, 1.0 - w)  # Gaussian-core pes
    nmk = n - k  # exponential-tail pes
    charge = rng.normal(k * mu, np.sqrt(k) * sig)  # Σ Gaussians (0 if k=0)
    tail = nmk > 0
    if tail.any():
        charge[tail] += rng.gamma(nmk[tail], tau)  # Σ Exp(tau) = Gamma
    return np.clip(charge / spe["fit_mean"], 0.0, None)


def _sample_time_jitter(
    digit_time: np.ndarray, digit_pe: np.ndarray, model: dict, rng: np.random.Generator
) -> np.ndarray:
    """Charge-dependent PMT time jitter + the electronics TDC step.

    ``digit_pe`` is the digitised charge, floored at the model's ``jitter_floor_pe``.

    ``sk_gauss`` — WCSim ``PMT20inch::HitTimeSmearing`` (``WCSimPMTObject.cc:88-99``):
        Gaussian, sigma = max(0.58, 0.33 + sqrt(10/Q)) ns.
    ``hk_emg``   — WCSim ``BoxandLine20inchHQE::HitTimeSmearing`` (``:2124-2138``):
        exponentially-modified Gaussian, Normal(-0.2, sigma(Q)) plus a positive
        exponential late tail of mean 1/lambda(Q). The model may set ``emg_mean_ns`` (the Gaussian's
        mean, -0.2), ``emg_sigma_scale`` (a factor on sigma(Q), 1) and ``emg_tail_scale`` (a factor on
        the tail's mean 1/lambda(Q), 1) to vary it; the defaults are WCSim's.
    Then the TDC step ``tdc_ns`` (SKI timing precision 0.4 ns, HK production 0.1 ns): rounded to
    the nearest step, or, with ``tdc_truncate`` (the ``*_wcsim`` presets), truncated toward zero as
    WCSim's ``Truncate`` (``WCSimWCDigitizer.hh``) does when it stores a digit, so that a recorded
    time is up to one step earlier than the time it was made at, half a step on average (for
    positive times). Either acts on the detector-frame time.
    """
    t = np.asarray(digit_time, dtype=np.float64).copy()
    if t.size == 0:
        return t
    Q = np.maximum(np.asarray(digit_pe, dtype=np.float64), model.get("jitter_floor_pe", 1e-6))
    tm = model.get("time_model", "none")
    if tm == "sk_gauss":
        sig = np.maximum(0.58, 0.33 + np.sqrt(10.0 / Q))
        t = t + rng.normal(0.0, sig)
    elif tm == "hk_emg":
        s = (0.6314, 0.06260, 0.5711, 23.96)  # WCSim sig_param
        sig_low = s[0] * (np.exp(-s[1] * Q) + s[2])
        hc0 = 2 * s[0] * s[1] * s[3] * np.sqrt(s[3]) * np.exp(-s[1] * s[3])
        hc1 = s[0] * ((1 - 2 * s[1] * s[3]) * np.exp(-s[1] * s[3]) + s[2])
        sig = np.where(Q < s[3], sig_low, hc0 / np.sqrt(Q) + hc1)
        lam = 0.4113 + 0.07827 * Q  # WCSim lambda_param
        # Optional model keys, for studying the jitter: the defaults are WCSim's.
        mean = float(model.get("emg_mean_ns", -0.2))
        sig_scale = float(model.get("emg_sigma_scale", 1.0))
        tail_scale = float(model.get("emg_tail_scale", 1.0))
        t = (
            t
            + rng.normal(mean, sig * sig_scale)
            - tail_scale * np.log(1.0 - rng.random(t.shape)) / lam
        )
    tdc = float(model.get("tdc_ns", 0.0))
    if tdc > 0.0:
        t = (np.trunc if model.get("tdc_truncate", False) else np.round)(t / tdc) * tdc
    return t


def discriminator_efficiency(pe_reco: np.ndarray, model: dict) -> np.ndarray:
    """P(fire | digitised charge).

    With a ``threshold_curve`` (``*_wcsim``), WCSim's S-curve: WCSim evaluates it on the raw
    SPE-table charge, whose mean per photoelectron is the SPE spectrum's ``fit_mean``; LUCiD's
    charge is normalised to a mean of 1 p.e. (:func:`_sample_spe_charge`), so it is scaled back
    first. Otherwise the sharp ``threshold_pe``: 1 at or above it, 0 below (``basic``: always 1).
    """
    pe_reco = np.asarray(pe_reco, dtype=np.float64)
    curve = model.get("threshold_curve")
    if curve is None:
        threshold = float(model.get("threshold_pe", 0.0))
        return (
            (pe_reco >= threshold).astype(np.float64) if threshold > 0.0 else np.ones(pe_reco.shape)
        )
    x = pe_reco * model["spe"]["fit_mean"] + 0.1
    p = np.polynomial.polynomial.polyval(x, curve)
    return np.where(x < 1.1, np.clip(p, 0.0, 1.0), 1.0)


def apply_discriminator(
    pe_reco: np.ndarray, model: dict, rng: Optional[np.random.Generator] = None
) -> np.ndarray:
    """Which digits survive the discriminator, given their **digitised** charge.

    A sharp ``threshold_pe`` keeps a digit at or above it; WCSim's S-curve (``threshold_curve``)
    fires each digit with probability :func:`discriminator_efficiency`, drawn from ``rng``. A
    discriminator fires on the analogue pulse, so this runs after the SPE spectrum has been
    sampled -- see the module docstring for why the order matters.
    """
    pe_reco = np.asarray(pe_reco)
    if model.get("threshold_curve") is None:
        threshold = float(model.get("threshold_pe", 0.0))
        if threshold <= 0.0:
            return np.ones(pe_reco.shape, dtype=bool)
        return pe_reco >= threshold
    if rng is None:
        raise ValueError("the WCSim discriminator S-curve (threshold_curve) needs an rng")
    return rng.random(pe_reco.shape) < discriminator_efficiency(pe_reco, model)


def apply_charge_precision(pe_reco: np.ndarray, model: dict) -> np.ndarray:
    """Truncate digit charge toward zero to a multiple of ``pe_precision`` p.e., as
    WCSim's ``AddNewDigit`` does (``src/WCSimWCDigitizer.cc:132``).

    Runs after the discriminator, which decides on the full charge, so a digit
    below one step is kept with charge 0. ``pe_precision`` 0 leaves charge as is.
    """
    pe_reco = np.asarray(pe_reco)
    step = float(model.get("pe_precision", 0.0))
    if step <= 0.0:
        return pe_reco
    return (step * np.floor(pe_reco.astype(np.float64) / step)).astype(pe_reco.dtype)


def apply_readout_resolution(
    digit_pe_true: np.ndarray,
    digit_time: np.ndarray,
    model: dict,
    rng: np.random.Generator,
    gain=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the model's charge response and charge-dependent time jitter.

    ``charge_model="spe"`` (``ski``/``hk``) samples+sums the per-photoelectron
    SPE spectrum; ``"legacy"`` (``basic``) keeps the historical ``sk_like``
    fractional smear for byte-parity. ``gain`` (per digit, optional) multiplies the
    sampled charge: for the SPE model exactly the SPE spectrum with ``mu``, ``sig`` and
    ``tau`` times the gain (Gaussian and exponential are scale families), ``fit_mean``
    kept, so the gain moves the charge against the discriminator. Time gets the PMT's
    charge-dependent jitter (:func:`_sample_time_jitter`) on that charge, the pulse the
    discriminator also sees, on top of the TTS already in ``digit_time``.
    Returns ``(pe_reco float32, t_reco _T_DTYPE=float64)`` — time stays float64 to
    avoid ULP collapse at supernova absolute times; do not narrow it to float32.
    """
    pe_true = np.asarray(digit_pe_true, dtype=np.float64)
    if pe_true.size == 0:
        pe_reco = pe_true
    elif model.get("charge_model", "legacy") == "spe":
        pe_reco = _sample_spe_charge(pe_true, model["spe"], rng)
    else:
        sigma = charge_resolution_sigma(pe_true, model.get("charge_res", "sk_like"))
        pe_reco = np.clip(pe_true + rng.normal(size=pe_true.shape) * sigma, 0.0, None)
    if gain is not None and pe_true.size:
        pe_reco = pe_reco * np.asarray(gain, dtype=np.float64)
    t = _sample_time_jitter(digit_time, pe_reco, model, rng)
    return pe_reco.astype(np.float32), t.astype(_T_DTYPE)


def single_pe_time_response(
    model: dict,
    bin_ns: float,
    t_lo_ns: float = -10.0,
    t_hi_ns: float = 60.0,
    n_draws: int = 10_000_000,
    seed: int = 0,
    chunk: int = 2_000_000,
):
    """The digitiser's response to ONE photoelectron arriving at t = 0, on a time grid: ``(kernel, centre)``.

    ``kernel[j]`` is the probability that the PE becomes a recorded digit whose time lies within half a bin of ``(j - centre) * bin_ns``: the digit's charge is sampled from the SPE
    spectrum, its time gets the charge-dependent jitter and the TDC truncation, and the discriminator fires on that charge, the steps :func:`apply_readout_resolution` and
    :func:`apply_discriminator` take in :func:`digitize_and_decompose`. Sampled with those functions, so the kernel cannot drift from them. Its sum is the discriminator's
    single-PE efficiency. Convolving an expected waveform with it (``sensor_response.apply_time_response``) gives the waveform of the PEs that become digits, at the
    times the digitiser records them: exact for a digit made of one PE, the low-occupancy case (a digit of several PEs has a larger charge, less jitter and a likelier discriminator).
    """
    rng = np.random.default_rng(seed)
    centre = int(round(-t_lo_ns / bin_ns))
    n_bins = centre + int(round(t_hi_ns / bin_ns)) + 1
    edges = (np.arange(n_bins + 1) - centre - 0.5) * bin_ns
    counts = np.zeros(n_bins)
    done = 0
    while done < n_draws:
        m = min(chunk, n_draws - done)
        pe, t = apply_readout_resolution(np.ones(m), np.zeros(m), model, rng)
        keep = apply_discriminator(pe, model, rng)
        counts += np.histogram(t[keep], bins=edges)[0]
        done += m
    return counts / n_draws, centre


class DigitKernels(NamedTuple):
    """The digitiser's response to a window of m photoelectrons, m = 1 ... n_max, on a time grid and a charge grid (:func:`digit_response_kernels`).

    ``time[m - 1, j]``: the probability that the digit is kept and lands ``j - centre`` bins after the window's first PE. ``charge_time[m - 1, j]``: the same weighted by the digit's recorded
    charge (PE). ``charge_pmf[m - 1, k]``: the probability that the digit is kept and records ``charge_levels[k]`` (PE). Each row of ``time`` and of ``charge_pmf`` sums to the probability that a
    window of m PEs gives a digit.
    """

    time: np.ndarray
    charge_time: np.ndarray
    charge_pmf: np.ndarray
    centre: int
    charge_levels: np.ndarray
    charge_step: float


def digit_response_kernels(
    model: dict,
    bin_ns: float,
    n_max: int,
    t_lo_ns: float = -10.0,
    t_hi_ns: float = 60.0,
    n_draws: int = 1_000_000,
    seed: int = 0,
    chunk: int = 1_000_000,
) -> DigitKernels:
    """The digitiser's response to a window holding m photoelectrons, for m = 1 ... ``n_max``: where its digit lands in time and what charge it records.

    The digit of a window of m PEs is the window's first PE, delayed by the charge-dependent jitter of the SPE sum of m draws, kept with the discriminator's probability for that charge, and recorded
    with the charge step applied. The kernels are sampled with the digitiser's own functions (:func:`apply_readout_resolution`, :func:`discriminator_efficiency`,
    :func:`apply_charge_precision`), so they cannot drift from them; the discriminator is taken in expectation rather than drawn. They depend on the digitiser model only, not on any fitted parameter:
    sample them once and hold them as constants (``hits.digit_expectation`` mixes them over the number of PEs in each window).

    The time grid runs from ``t_lo_ns`` to ``t_hi_ns`` after the first PE's bin, in bins of ``bin_ns``; a digit outside it is lost. The first PE sits at the centre of its bin, which starts at a multiple of ``bin_ns`` on the
    absolute time axis, with its phase on the TDC grid uniform over one step. The TDC acts on the absolute grid at positive times, as in the digitiser (truncating, for the *_wcsim presets, as WCSim does), so with ``bin_ns`` a multiple of the TDC step a bin's edges sit on the grid and a
    digit stays in its time's bin but is recorded up to a step early (half a step on average): an effective advance that a PE placed at one phase of the grid misses. The charge grid is the model's charge step (``pe_precision``; 0.1 PE when
    the model has none) up to the largest charge ``n_max`` PEs can reach; any charge above it is put on the last level. ``n_draws`` windows are drawn for each m.

    A binned rate does not say where in its bin a PE arrived, and a PE put at the bin's centre adds a uniform spread of one bin to the continuous arrival times, a variance ``bin_ns ** 2 / 12`` (Sheppard's correction):
    digits computed from the binned rate are too broad by it, which shows as a deficit just before a sharp rise and an excess just after it, of a fraction of a percent of the cells at a 0.5 ns bin. The time kernels (``time``,
    ``charge_time``) are therefore deconvolved by that spread, to second order, by :func:`_remove_bin_spread`; their sums are unchanged. (Spreading the PE uniformly over its bin instead would add a second such variance.)
    """
    rng = np.random.default_rng(seed)
    centre = int(round(-t_lo_ns / bin_ns))
    n_bins = centre + int(round(t_hi_ns / bin_ns)) + 1
    # bin j is [(j - centre) bin_ns, (j - centre + 1) bin_ns): bin `centre` is [0, bin_ns), the bin the first PE is in
    dither = float(
        model.get("tdc_ns", 0.0)
    )  # one step of the TDC: the phase of a continuous PE time on its grid
    step = float(model.get("pe_precision", 0.0))
    if step <= 0.0:
        step = 0.1
    n_levels = int(np.ceil((n_max + 6.0 * np.sqrt(n_max) + 6.0) / step)) + 1
    # The times are drawn at a positive offset, a whole number of bins (so of TDC steps), and taken off after the
    # readout: the TDC then acts on positive times, as in the digitiser. Drawn about 0, an early digit's negative
    # time was truncated toward zero, later, and up a bin when within a step below an edge.
    offset = (n_bins + centre) * bin_ns
    # A digit on the TDC grid sits exactly on a bin edge whenever its step is a multiple of the bin's steps (every
    # digit when the bin is one step), so float edges put it in either bin by rounding: with the bin a whole number of
    # TDC steps the bin is taken from the digit's integer step instead, exactly as the digitiser's time falls in it.
    per = round(bin_ns / dither) if dither > 0.0 else 0
    on_grid = per > 0 and abs(bin_ns / dither - per) < 1e-9

    def bin_of(t):
        if on_grid:
            return np.floor_divide(np.rint(t / dither).astype(np.int64), per) + centre
        return np.floor(t / bin_ns).astype(np.int64) + centre

    time_k = np.zeros((n_max, n_bins))
    charge_time_k = np.zeros((n_max, n_bins))
    charge_pmf = np.zeros((n_max, n_levels))
    for m in range(1, n_max + 1):
        done = 0
        while done < n_draws:
            k = min(chunk, n_draws - done)
            pe, t = apply_readout_resolution(
                np.full(k, float(m)), offset + 0.5 * bin_ns + dither * rng.uniform(-0.5, 0.5, k), model, rng
            )  # the first PE at its bin's centre, its phase on the TDC grid uniform
            t = t - offset
            keep = discriminator_efficiency(pe, model)
            q = np.asarray(apply_charge_precision(pe, model), dtype=np.float64)
            j = bin_of(t)
            inside = (j >= 0) & (j < n_bins)
            time_k[m - 1] += np.bincount(j[inside], weights=keep[inside], minlength=n_bins)
            charge_time_k[m - 1] += np.bincount(j[inside], weights=(keep * q)[inside], minlength=n_bins)
            level = np.minimum(np.rint(q / step).astype(np.int64), n_levels - 1)
            charge_pmf[m - 1] += np.bincount(level, weights=keep, minlength=n_levels)
            done += k
    return DigitKernels(
        _remove_bin_spread(time_k / n_draws),
        _remove_bin_spread(charge_time_k / n_draws),
        charge_pmf / n_draws,
        centre,
        np.arange(n_levels) * step,
        step,
    )


def _remove_bin_spread(kernel: np.ndarray) -> np.ndarray:
    """Deconvolve rows of time kernels (m, bins) by the spread of one bin, to second order: K(j) - (K(j + 1) - 2 K(j) + K(j - 1)) / 24, since a uniform spread of one bin adds the variance bin_ns ** 2 / 12,
    that is ``(bin_ns ** 2 / 24) f''`` to a density f, and a second difference over bin_ns ** 2 is ``f''``. Each row's sum is unchanged apart from the grid's two ends (empty tails); the few entries
    this makes negative, a twenty-fourth of a neighbour in an empty tail, are set to zero."""
    p = np.pad(kernel, ((0, 0), (1, 1)))
    return np.maximum(kernel - (p[:, 2:] - 2.0 * kernel + p[:, :-2]) / 24.0, 0.0)


def _encode_keys(key_cols):
    """Pack integer key columns into one int64 composite (mixed radix).

    A single ``argsort`` on the composite is much faster than an N-array
    ``lexsort`` (one pass vs one per key). Returns ``(composite, ok)``; ``ok``
    is False if the radix product would overflow int64 (caller falls back to
    lexsort). ``key_cols[0]`` is the most-significant key.
    """
    shifted, radices = [], []
    for c in key_cols:
        c = np.asarray(c, dtype=np.int64)
        mn = int(c.min()) if c.size else 0
        s = c - mn  # -> non-negative (handles -1)
        shifted.append(s)
        radices.append((int(s.max()) + 1) if s.size else 1)
    prod = 1
    for r in radices:
        prod *= r
        if prod >= (1 << 62):
            return None, False
    key = shifted[0].copy()
    for s, r in zip(shifted[1:], radices[1:]):
        key = key * r + s
    return key, True


def _group_reduce(key_cols: tuple, pe: np.ndarray, t: np.ndarray, t_reco: np.ndarray):
    """Group rows by the tuple of integer key columns; PE=sum, T/T_reco=min.

    Returns ``(key_cols_out, PE, T, T_reco)`` where ``key_cols_out`` are the
    per-group key values (same tuple arity as ``key_cols``). ``key_cols[0]`` is
    the primary sort key. Sorts on a single int64 composite key (falls back to
    lexsort only if the composite would overflow).
    """
    n = pe.shape[0]
    if n == 0:
        empty = np.empty(0, dtype=np.int64)
        return (
            tuple(empty for _ in key_cols),
            np.empty(0, np.float64),
            np.empty(0, np.float64),
            np.empty(0, np.float64),
        )
    composite, ok = _encode_keys(key_cols)
    if ok:
        order = np.argsort(composite, kind="stable")
        comp_s = composite[order]
        change = np.empty(n, dtype=bool)
        change[0] = True
        change[1:] = comp_s[1:] != comp_s[:-1]
    else:
        order = np.lexsort(tuple(reversed(key_cols)))
        cols_tmp = [np.asarray(c)[order] for c in key_cols]
        change = np.zeros(n, dtype=bool)
        change[0] = True
        for c in cols_tmp:
            change[1:] |= c[1:] != c[:-1]
    cols_s = [np.asarray(c)[order] for c in key_cols]
    pe_s, t_s, tr_s = pe[order], t[order], t_reco[order]
    starts = np.flatnonzero(change)
    return (
        [c[starts] for c in cols_s],
        np.add.reduceat(pe_s, starts),
        np.minimum.reduceat(t_s, starts),
        np.minimum.reduceat(tr_s, starts),
    )


def digitize_and_decompose(
    *,
    sensor_idx,
    charge,
    t_true,
    t_reco,
    particle_idx,
    segment_idx,
    emission_process,
    n_sensors: int,
    model: dict,
    rng: np.random.Generator,
    dark_rate_khz: float = 0.0,
    readout_pad_ns: float = 100.0,
    apply_resolution: bool = True,
    t_ref=None,
    sensor_gain=None,
):
    """Full host-side hit-making: per-photon deposits -> digits + decomposition.

    Windows the per-deposit ``(sensor, t_reco, charge)`` list into digits, adds
    optional dark noise (tagged ``emission_process=DARK``, ``particle_idx=-1``,
    ``segment_idx=-1``), applies the model's readout resolution, and aggregates
    the per-deposit charge into the ``digit_idx``-aware decompositions.

    ``sensor_gain`` ``(n_sensors,)``, optional: each sensor's gain, multiplying its digits'
    sampled charge before the jitter, the discriminator and the charge step
    (:func:`apply_readout_resolution`); None is gain 1 everywhere, the same draws.

    All input arrays are per detected deposit (QE already applied upstream),
    in the detector time frame: the caller adds each interaction's t0 first, so
    the TDC step rounds absolute times.

    Returns ``(sensor_digits, hits_sparse, seg_hits)``:
      * ``sensor_digits``: ``{sensor_idx, PE, T}`` — the recorded digits (a
        sensor index may repeat). ``sensor.h5``.
      * ``hits_sparse``: ``{particle_idx, sensor_idx, digit_idx, PE, T, T_reco,
        emission_process}`` — per-(source, sensor, digit) rows; dark rows carry
        ``particle_idx=-1`` / ``emission_process=DARK``. ``hits.h5``.
      * ``seg_hits``: ``{segment_idx, sensor_idx, digit_idx, PE, T, T_reco,
        emission_process}`` — real deposits only (dark has no segment).
    """
    sensor_idx = np.asarray(sensor_idx, dtype=np.int64)
    charge = np.asarray(charge, dtype=np.float64)
    t_true = np.asarray(t_true, dtype=np.float64)
    t_reco = np.asarray(t_reco, dtype=np.float64)
    particle_idx = np.asarray(particle_idx, dtype=np.int64)
    segment_idx = np.asarray(segment_idx, dtype=np.int64)
    emission_process = np.asarray(emission_process, dtype=np.int64)

    # Drop non-finite/undetected deposits and cap the readout time at
    # _MAX_DIGIT_TIME_NS *relative to each deposit's own interaction*. Late
    # nuclear-channel photons (neutron capture, nuclear de-excitation) legitimately
    # arrive at ms–s scales after their interaction, far outside any real readout
    # window; capping the late tail keeps digits, the decomposition, and the dark
    # window bounded. The reference must be per-interaction: ``t_ref`` (per-deposit
    # interaction t0) is passed by the pooled pile-up/supernova path so a later
    # interaction in a dense chunk is not measured against the chunk's earliest
    # deposit; a single-vertex event (t_ref=None) uses the earliest deposit, which
    # is its own interaction. No lower bound.
    valid = np.isfinite(t_reco) & np.isfinite(t_true) & (charge > 0)
    if t_ref is None:
        ref = np.min(t_reco[valid]) if valid.any() else 0.0
    else:
        ref = np.asarray(t_ref, dtype=np.float64)
    finite = valid & ((t_reco - ref) < _MAX_DIGIT_TIME_NS)
    if not finite.all():
        sensor_idx, charge, t_true, t_reco, particle_idx, segment_idx, emission_process = (
            a[finite]
            for a in (
                sensor_idx,
                charge,
                t_true,
                t_reco,
                particle_idx,
                segment_idx,
                emission_process,
            )
        )

    # Dark noise, over the event's readout span (± pad), tagged as DARK.
    if dark_rate_khz > 0.0 and t_reco.size:
        t_lo = float(t_reco.min()) - readout_pad_ns
        t_hi = float(t_reco.max()) + readout_pad_ns
        d_s, d_t, d_q = generate_dark_noise(n_sensors, dark_rate_khz, t_lo, t_hi, rng)
        if d_s.size:
            sensor_idx = np.concatenate([sensor_idx, d_s])
            charge = np.concatenate([charge, d_q])
            t_true = np.concatenate([t_true, d_t])
            t_reco = np.concatenate([t_reco, d_t])
            particle_idx = np.concatenate([particle_idx, np.full(d_s.size, -1, np.int64)])
            segment_idx = np.concatenate([segment_idx, np.full(d_s.size, -1, np.int64)])
            emission_process = np.concatenate(
                [emission_process, np.full(d_s.size, EMISSION_PROCESS_DARK, np.int64)]
            )

    res = digitize_event(sensor_idx, t_reco, charge, n_sensors, model)
    if apply_resolution:
        gain = None
        if sensor_gain is not None:
            sensor_gain = np.asarray(sensor_gain, dtype=np.float64)
            if sensor_gain.shape != (n_sensors,):
                raise ValueError(f"sensor_gain has shape {sensor_gain.shape}, not ({n_sensors},)")
            gain = sensor_gain[res.digit_sensor_idx]
        pe_reco, t_reco_digit = apply_readout_resolution(
            res.digit_pe_true, res.digit_time, model, rng, gain=gain
        )
    else:
        # No readout smearing (mirrors the legacy apply_smearing=False path):
        # digits carry true integrated charge and first-arrival time.
        pe_reco = res.digit_pe_true.astype(np.float32)
        t_reco_digit = res.digit_time.astype(_T_DTYPE)

    # Discriminator: on the smeared charge, so a single photoelectron that
    # fluctuates low is lost as it would be in hardware. Surviving digits are
    # renumbered and every deposit's digit_idx remapped, so the decompositions
    # below stay consistent foreign keys into sensor.h5.
    keep = apply_discriminator(pe_reco, model, rng)
    digit_sensor = res.digit_sensor_idx
    didx = res.photon_digit_idx
    if not keep.all():
        remap = np.full(keep.size, -1, dtype=np.int64)
        remap[keep] = np.arange(int(keep.sum()), dtype=np.int64)
        didx = didx.astype(np.int64).copy()
        assigned = didx >= 0
        didx[assigned] = remap[didx[assigned]]
        didx = didx.astype(np.int32)
        digit_sensor = digit_sensor[keep]
        pe_reco = pe_reco[keep]
        t_reco_digit = t_reco_digit[keep]
    pe_reco = apply_charge_precision(pe_reco, model)

    sensor_digits = {
        "sensor_idx": digit_sensor.astype(np.uint16),
        "PE": pe_reco,
        "T": t_reco_digit,
    }

    is_dark = emission_process == EMISSION_PROCESS_DARK

    # hits.h5: keep digit-assigned deposits with a real particle OR dark.
    hmask = (didx >= 0) & ((particle_idx >= 0) | is_dark)
    hk, hPE, hT, hTR = _group_reduce(
        (particle_idx[hmask], sensor_idx[hmask], didx[hmask], emission_process[hmask]),
        charge[hmask],
        t_true[hmask],
        t_reco[hmask],
    )
    hits_sparse = {
        "particle_idx": hk[0].astype(np.int32),
        "sensor_idx": hk[1].astype(np.uint16),
        "digit_idx": hk[2].astype(np.int32),
        "emission_process": hk[3].astype(np.int8),
        "PE": hPE.astype(np.float32),
        "T": hT.astype(_T_DTYPE),
        "T_reco": hTR.astype(_T_DTYPE),
    }

    # step/sensor_hits: real deposits only (dark has no segment).
    smask = (didx >= 0) & (segment_idx >= 0)
    sk, sPE, sT, sTR = _group_reduce(
        (segment_idx[smask], sensor_idx[smask], didx[smask], emission_process[smask]),
        charge[smask],
        t_true[smask],
        t_reco[smask],
    )
    seg_hits = {
        "segment_idx": sk[0].astype(np.int32),
        "sensor_idx": sk[1].astype(np.uint16),
        "digit_idx": sk[2].astype(np.int32),
        "emission_process": sk[3].astype(np.int8),
        "PE": sPE.astype(np.float32),
        "T": sT.astype(_T_DTYPE),
        "T_reco": sTR.astype(_T_DTYPE),
    }
    return sensor_digits, hits_sparse, seg_hits


def generate_dark_noise(
    n_sensors: int,
    rate_khz: float,
    t_start_ns: float,
    t_end_ns: float,
    rng: np.random.Generator,
    charge_pe: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate dark-noise photo-electrons over a readout window.

    Poisson(``rate·Δt``) hits per sensor, uniform in ``[t_start, t_end]``, each
    ``charge_pe`` p.e. Returns ``(sensor_idx, times, charges)`` for the caller to
    concatenate with the real per-photon list before :func:`digitize_event`,
    tracking which rows are dark so they can be tagged ``emission_process=DARK``
    in the decomposition. Returns empty arrays when ``rate_khz <= 0``.
    """
    if rate_khz <= 0.0 or t_end_ns <= t_start_ns:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_f, empty_f
    mu = rate_khz * (t_end_ns - t_start_ns) * 1e-6  # kHz·ns → count
    counts = rng.poisson(mu, size=n_sensors)
    total = int(counts.sum())
    sensor_idx = np.repeat(np.arange(n_sensors, dtype=np.int64), counts)
    times = rng.uniform(t_start_ns, t_end_ns, size=total)
    charges = np.full(total, float(charge_pe), dtype=np.float64)
    return sensor_idx, times, charges


# --- Pulsed sources (calibration) --------------------------------------------
# A calibration pulse puts a sensor's photoelectrons into one integration window, so its prompt
# light is one digit; dark pulses spread over a readout far longer than the window are digits of
# their own. Neither function below models the dead time (a dark pulse vetoing later light, ~rate
# x deadtime ~0.3% for HK) or light arriving later than the window after the first photoelectron.


def digit_charge_moments(
    model: dict, n_max: int, n_draws: int = 50_000, rng: Optional[np.random.Generator] = None
):
    """Moments of one digit's recorded charge given ``n`` photoelectrons, ``n = 0..n_max``.

    The digit goes through this model's readout: the SPE charge sum (:func:`_sample_spe_charge`),
    the discriminator (fires with :func:`discriminator_efficiency`, taken in expectation rather than
    drawn) and the charge precision (:func:`apply_charge_precision`); a digit that does not fire
    records 0. Returns ``(p_fire, mean, second_moment)``, each ``(n_max + 1,)``.
    """
    if model.get("charge_model") != "spe":
        raise ValueError(f"digitizer model {model.get('model')!r} has no SPE charge response")
    rng = np.random.default_rng(0) if rng is None else rng
    p_fire = np.zeros(n_max + 1)
    mean = np.zeros(n_max + 1)
    second = np.zeros(n_max + 1)
    for n in range(1, n_max + 1):
        q = _sample_spe_charge(np.full(n_draws, float(n)), model["spe"], rng)
        eff = discriminator_efficiency(q, model)
        qr = np.asarray(apply_charge_precision(q, model), dtype=np.float64)
        p_fire[n], mean[n], second[n] = eff.mean(), (eff * qr).mean(), (eff * qr**2).mean()
    return p_fire, mean, second


def pulse_charge_response(
    model: dict,
    mu,
    dark_mu: float = 0.0,
    n_draws: int = 50_000,
    rng: Optional[np.random.Generator] = None,
):
    """Mean and variance of a sensor's recorded charge in one pulse, and its prompt-digit
    probability, at ``mu`` expected photoelectrons per pulse plus ``dark_mu`` dark pulses.

    Prompt light: Poisson(``mu``) photoelectrons in one digit (:func:`digit_charge_moments`).
    Dark: Poisson(``dark_mu``) single-photoelectron digits, independent of it. Returns
    ``(mean, var, p_hit)`` on ``mu``'s shape; smooth in ``mu`` though every stage is a hard cut.
    """
    from scipy.stats import poisson

    mu = np.asarray(mu, dtype=np.float64)
    top = float(mu.max(initial=0.0))
    n_max = int(np.ceil(top + 10.0 * np.sqrt(top) + 10.0))
    p1, m1, m2 = digit_charge_moments(model, n_max, n_draws, rng)
    w = poisson.pmf(np.arange(n_max + 1), mu.reshape(-1, 1))
    mean, second, p_hit = w @ m1, w @ m2, w @ p1
    var = second - mean**2 + dark_mu * m2[1]
    mean = mean + dark_mu * m1[1]
    return mean.reshape(mu.shape), var.reshape(mu.shape), p_hit.reshape(mu.shape)


def sample_pulse_charge_sums(
    mu,
    n_pulses: int,
    model: dict,
    rng: np.random.Generator,
    dark_mu: float = 0.0,
    max_draws: int = 20_000_000,
):
    """Per-sensor sum and sum of squares of recorded charge over ``n_pulses`` pulses.

    Each pulse gives sensor ``i`` Poisson(``mu[i]``) photoelectrons in one digit, through this
    model's readout as :func:`digit_charge_moments` describes (the discriminator drawn), and
    Poisson(``dark_mu``) single-photoelectron dark digits. Only pulses that put light on a sensor
    are drawn. The sum of squares treats a pulse's prompt and dark digits as separate pulses,
    leaving out their cross term: the per-pulse variance it implies is low by
    ``2 x prompt mean x dark mean``, ~1% at 10 p.e. per pulse for HK and negligible below 1.
    """
    from scipy.stats import poisson

    mu = np.asarray(mu, dtype=np.float64)
    ns = mu.shape[0]
    total = np.zeros(ns)
    total_sq = np.zeros(ns)

    def digits(sensor, n):
        q = _sample_spe_charge(n, model["spe"], rng)
        fire = rng.random(q.shape) < discriminator_efficiency(q, model)
        q = np.where(fire, np.asarray(apply_charge_precision(q, model), dtype=np.float64), 0.0)
        total[:] += np.bincount(sensor, weights=q, minlength=ns)
        total_sq[:] += np.bincount(sensor, weights=q**2, minlength=ns)

    p0 = np.exp(-mu)
    lit = rng.binomial(n_pulses, 1.0 - p0)  # pulses with prompt light, per sensor
    dark = rng.poisson(n_pulses * dark_mu, size=ns)  # dark digits, per sensor
    for counts, prompt in ((lit, True), (dark, False)):
        bounds = np.concatenate([[0], np.cumsum(counts)])
        start = 0
        while start < ns:  # sensor chunks of <= max_draws digits
            stop = int(np.searchsorted(bounds, bounds[start] + max_draws, side="right")) - 1
            stop = max(stop, start + 1)
            sensor = np.repeat(np.arange(start, stop), counts[start:stop])
            if sensor.size:
                if prompt:  # n | n >= 1, by inverse CDF
                    u = rng.uniform(p0[sensor], 1.0)
                    n = np.maximum(poisson.ppf(u, mu[sensor]), 1.0)
                else:
                    n = np.ones(sensor.size)
                digits(sensor, n)
            start = stop
    return total, total_sq
