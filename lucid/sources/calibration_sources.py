"""Calibration source ray generators: the isotropic (Fibonacci-lattice and random) and laser-fibre sources."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import random

from lucid.sources.load_HKLI_profile import N_FINE_U, build_profile_cdf
from lucid.utils import create_local_frame, normalize


@partial(jax.jit, static_argnums=(2,))
def get_isotropic_rays(source_position, source_intensity, Nphot, key):
    """
    Fibonacci spiral using scan-based recurrence to avoid float32 precision issues.
    """
    # Block configuration
    block_size = 1000
    n_full_blocks = Nphot // block_size
    remainder = Nphot % block_size

    golden_ratio_inverse = jnp.float32(0.6180339887498949)
    block_increment = (block_size * golden_ratio_inverse) % 1.0

    # Compute block offsets using scan
    def scan_fn(carry, x):
        next_offset = (carry + block_increment) % 1.0
        return next_offset, carry

    _, block_offsets = jax.lax.scan(
        scan_fn, 0.0, None, length=n_full_blocks + (1 if remainder else 0)
    )

    # Generate all points
    all_indices = jnp.arange(Nphot, dtype=jnp.float32)
    block_idx = all_indices // block_size
    local_idx = all_indices % block_size

    # Compute theta using block offsets
    local_t = (local_idx * golden_ratio_inverse) % 1.0
    block_offset = block_offsets[block_idx.astype(jnp.int32)]
    t = (local_t + block_offset) % 1.0
    theta = 2.0 * jnp.pi * t

    # Compute z and r
    z = 1.0 - 2.0 * (all_indices + 0.5) / Nphot
    r = jnp.sqrt(jnp.maximum(0.0, 1.0 - z * z))

    # Convert to Cartesian
    x = jnp.cos(theta) * r
    y = jnp.sin(theta) * r

    ray_vectors = jnp.stack([x, y, z], axis=1)
    ray_origins = jnp.tile(source_position, (Nphot, 1))
    photon_weights = jnp.ones(Nphot) * (source_intensity / Nphot)

    return ray_vectors, ray_origins, photon_weights


@partial(jax.jit, static_argnums=(2,))
def get_isotropic_rays_random(source_position, source_intensity, Nphot, key):
    """
    Generate photons isotropically from a point source using random sampling.
    Uses 3 normal samples + normalization for uniform sphere distribution.
    """
    v = random.normal(key, (Nphot, 3))
    ray_vectors = v / jnp.linalg.norm(v, axis=1, keepdims=True)
    ray_origins = jnp.tile(source_position, (Nphot, 1))
    photon_weights = jnp.ones(Nphot) * (source_intensity / Nphot)

    return ray_vectors, ray_origins, photon_weights


@partial(jax.jit, static_argnums=(3,))
def generate_laser_photons(
    fiber_position, fiber_direction, source_intensity, n_photons, key, n_medium, fiber_NA=0.22
):
    """
    Generate laser photons from a fiber tip with realistic angular distribution.
    Photons are distributed WITHIN the cone, not just on its surface.

    Parameters
    ----------
    fiber_position : jnp.ndarray
        3D position of fiber tip (where photons originate)
    fiber_direction : jnp.ndarray
        3D unit vector of fiber pointing direction
    source_intensity : float
        Total intensity of the laser source
    n_photons : int
        Number of photons to generate
    key : jax.random.PRNGKey
        Random key for JAX
    n_medium : float
        Refractive index of the detector medium (the fibre's NA is quoted in air)
    fiber_NA : float
        Numerical aperture of the fiber, default 0.22

    Returns
    -------
    ray_vectors : jnp.ndarray
        Array of shape (n_photons, 3) containing photon direction vectors
    ray_origins : jnp.ndarray
        Array of shape (n_photons, 3) containing photon origins (all at fiber tip)
    photon_weights : jnp.ndarray
        Array of shape (n_photons,) containing photon weights (uniform)
    """
    # Normalize fiber direction
    fiber_direction = normalize(fiber_direction)

    # Maximum emission angle in the medium from the numerical aperture
    theta_max = jnp.arcsin(fiber_NA / n_medium)

    # Split keys for different random samples
    key1, key2 = jax.random.split(key)

    # Sample angles uniformly in solid angle (not uniform in theta!)
    # This gives the correct sin(theta) weighting for angles WITHIN the cone
    u = jax.random.uniform(key1, (n_photons,))
    theta = jnp.arcsin(jnp.sqrt(u) * jnp.sin(theta_max))

    # Sample azimuthal angles uniformly around fiber axis
    phi = jax.random.uniform(key2, (n_photons,)) * 2 * jnp.pi

    # Generate directions in local fiber coordinate system
    sin_theta = jnp.sin(theta)
    cos_theta = jnp.cos(theta)

    local_x = sin_theta * jnp.cos(phi)
    local_y = sin_theta * jnp.sin(phi)
    local_z = cos_theta  # Along fiber axis

    # Local (fiber-axis frame) directions to global coordinates
    local_directions = jnp.stack([local_x, local_y, local_z], axis=1)
    ray_vectors = local_directions @ create_local_frame(fiber_direction)

    # All photons originate from the fiber tip position
    ray_origins = jnp.tile(fiber_position[None, :], (n_photons, 1))

    # Uniform weights
    photon_weights = source_intensity * jnp.ones(n_photons) / n_photons

    return ray_vectors, ray_origins, photon_weights


def _rotate_vector(vector, axis, angle):
    """Rotate vector about axis (normalised here) by angle: Rodrigues' formula."""
    norm = jnp.linalg.norm(axis)
    axis = jnp.where(norm > 1e-8, axis / norm, axis)
    cos_angle, sin_angle = jnp.cos(angle), jnp.sin(angle)
    return (
        cos_angle * vector
        + sin_angle * jnp.cross(axis, vector)
        + jnp.dot(axis, vector) * (1 - cos_angle) * axis
    )


def gaussian_beam_theta(key, beam_width_deg, shape=()):
    """Sample polar angles from an empirical Gaussian calibration beam.

    Twelve uniform variates provide the Gaussian approximation before the
    empirical angular transform::

        beam_width_rad = beam_width_deg * pi / 180
        rnd = (sum(12 uniforms) - 6) * beam_width_rad
        ang = sqrt(rnd**2 / 3610**2)
        ang = sqrt(ang)
        theta = atan(ang)

    Parameters
    ----------
    key : jax.random.PRNGKey
        Random key for JAX.
    beam_width_deg : float or jnp.ndarray
        Empirical beam-width input in degrees.
    shape : tuple, optional
        Shape of the returned angle array.
    """
    beam_width_rad = jnp.asarray(beam_width_deg, dtype=jnp.float32) * jnp.pi / 180.0
    uniforms = random.uniform(key, shape=shape + (12,))
    rnd = (jnp.sum(uniforms, axis=-1) - 6.0) * beam_width_rad
    ang = jnp.sqrt((rnd * rnd) / (3610.0**2))
    ang = jnp.sqrt(ang)
    return jnp.arctan(ang)


@partial(jax.jit, static_argnums=(3,))
def generate_gaussian_laser_photons(
    fiber_position, fiber_direction, source_intensity, n_photons, key, beam_width_deg=0.5
):
    """Generate laser photons with an empirical Gaussian angular profile.

    The return value follows LUCiD's calibration-source contract:
    ``(directions, origins, weights)``. Photon wavelength remains metadata on
    :class:`GaussianLaserSource`, as it is for the existing laser source.
    """
    fiber_direction = normalize(fiber_direction)
    theta_key, phi_key = random.split(key)

    theta = gaussian_beam_theta(theta_key, beam_width_deg, shape=(n_photons,))
    phi = random.uniform(phi_key, (n_photons,)) * 2.0 * jnp.pi

    sin_theta = jnp.sin(theta)
    local_directions = jnp.stack(
        [
            sin_theta * jnp.cos(phi),
            sin_theta * jnp.sin(phi),
            jnp.cos(theta),
        ],
        axis=1,
    )

    ray_vectors = local_directions @ create_local_frame(fiber_direction)
    ray_origins = jnp.tile(fiber_position[None, :], (n_photons, 1))
    photon_weights = source_intensity * jnp.ones(n_photons) / n_photons
    return ray_vectors, ray_origins, photon_weights


# ---------------------------------------------------------------------------
# Calibration source types (callable NamedTuples)
# Moved from lucid/detector_params.py during Phase 2.2 refactor.
# ---------------------------------------------------------------------------


class IsotropicSource(NamedTuple):
    """Isotropic point source -- callable JAX pytree.

    Usage: ``source(n_photons, key, n_medium)``; the simulator passes the medium's index.

    The optional ``wavelength`` field (nm) is used by the simulator in
    wavelength mode to look up per-photon scatter/absorption from the medium.
    """

    position: jnp.ndarray  # (3,)
    intensity: jnp.ndarray  # scalar
    wavelength: object = None  # scalar nm, or None for broadband

    def __call__(self, n_photons, key, n_medium):
        return get_isotropic_rays(self.position, self.intensity, n_photons, key)


class IsotropicSourceRandom(NamedTuple):
    """Isotropic point source with random (key-dependent) emission.

    Same fields and call signature as :class:`IsotropicSource`, but emits via
    :func:`get_isotropic_rays_random`, so different PRNG keys give different photon sets.

    ``IsotropicSource`` emits on a Fibonacci lattice that ignores its key (directions depend
    on ``n_photons`` alone). That suits a low-variance forward model but not truth data meant
    to be an independent realisation: the direct-light component of the residual would be
    zero by construction rather than by fit quality. Use this for truth generation; keep the
    lattice for the forward model.
    """

    position: jnp.ndarray  # (3,)
    intensity: jnp.ndarray  # scalar
    wavelength: object = None  # scalar nm, or None for broadband

    def __call__(self, n_photons, key, n_medium):
        return get_isotropic_rays_random(self.position, self.intensity, n_photons, key)


class LaserSource(NamedTuple):
    """Laser fibre source -- callable JAX pytree.

    Usage: ``source(n_photons, key, n_medium)``; the simulator passes the medium's index.

    The optional ``wavelength`` field (nm) is used by the simulator in
    wavelength mode to look up per-photon scatter/absorption from the medium.
    """

    position: jnp.ndarray  # (3,)
    intensity: jnp.ndarray  # scalar
    direction: jnp.ndarray  # (3,), default [0, 0, -1]
    fiber_NA: jnp.ndarray  # scalar, default 0.22
    wavelength: object = None  # scalar nm, or None for broadband

    def __call__(self, n_photons, key, n_medium):
        return generate_laser_photons(
            self.position,
            self.direction,
            self.intensity,
            n_photons,
            key,
            n_medium,
            self.fiber_NA,
        )


class GaussianLaserSource(NamedTuple):
    """Laser source using an empirical Gaussian angular profile."""

    position: jnp.ndarray
    intensity: jnp.ndarray
    direction: jnp.ndarray
    beam_width_deg: jnp.ndarray
    wavelength: object = None

    def __call__(self, n_photons, key, n_medium=None):
        del n_medium  # the calibration-source call signature; the profile is measured in water
        return generate_gaussian_laser_photons(
            self.position,
            self.direction,
            self.intensity,
            n_photons,
            key,
            self.beam_width_deg,
        )


# --- Factory helpers with sensible defaults ---


def isotropic_source(position, intensity=1_000_000, wavelength=None):
    """Create an IsotropicSource with default intensity.

    Parameters
    ----------
    wavelength : float or None
        Source wavelength in nm. When set and wavelength_mode=True in the
        simulator, per-photon scatter/absorption are looked up from the
        medium at this wavelength.
    """
    wl = jnp.asarray(float(wavelength), dtype=jnp.float32) if wavelength is not None else None
    return IsotropicSource(
        position=jnp.asarray(position, dtype=jnp.float32),
        intensity=jnp.asarray(float(intensity), dtype=jnp.float32),
        wavelength=wl,
    )


def isotropic_source_random(position, intensity=1_000_000, wavelength=None):
    """Create an :class:`IsotropicSourceRandom` (isotropic, key-dependent emission).

    Same arguments as :func:`isotropic_source`. Use it for truth data that must be an
    independent realisation; :func:`isotropic_source` emits on a deterministic lattice and
    ignores its key (see :class:`IsotropicSourceRandom`).
    """
    wl = jnp.asarray(float(wavelength), dtype=jnp.float32) if wavelength is not None else None
    return IsotropicSourceRandom(
        position=jnp.asarray(position, dtype=jnp.float32),
        intensity=jnp.asarray(float(intensity), dtype=jnp.float32),
        wavelength=wl,
    )


def laser_source(position, intensity=1_000_000, direction=None, fiber_NA=0.22, wavelength=None):
    """Create a LaserSource with default direction (downward) and NA.

    Parameters
    ----------
    wavelength : float or None
        Laser wavelength in nm (e.g. 405.0). When set and wavelength_mode=True
        in the simulator, per-photon scatter/absorption are looked up from the
        medium at this wavelength.
    """
    if direction is None:
        direction = [0.0, 0.0, -1.0]
    wl = jnp.asarray(float(wavelength), dtype=jnp.float32) if wavelength is not None else None
    return LaserSource(
        position=jnp.asarray(position, dtype=jnp.float32),
        intensity=jnp.asarray(float(intensity), dtype=jnp.float32),
        direction=jnp.asarray(direction, dtype=jnp.float32),
        fiber_NA=jnp.asarray(float(fiber_NA), dtype=jnp.float32),
        wavelength=wl,
    )


# ---------------------------------------------------------------------------
# Measured-profile sources: a goniometer scan, or a fitted composite, as inverse-CDF tables.
# ---------------------------------------------------------------------------


def _axis_angle_from_x_axis(direction):
    direction = normalize(direction)
    u_ref = jnp.array([1.0, 0.0, 0.0])
    angle = jnp.arccos(jnp.clip(jnp.dot(u_ref, direction), -1.0, 1.0))
    axis = jnp.cross(u_ref, direction)
    axis_norm = jnp.linalg.norm(axis)
    axis = jnp.where(
        axis_norm > 1e-8,
        axis / jnp.where(axis_norm > 1e-8, axis_norm, 1.0),
        jnp.array([0.0, 1.0, 0.0]),
    )
    return axis, angle


def _sample_u_phi(key, fine_u, marginal_cdf, fine_phi, cond, n_photons, stratified=False):
    """The polar angle (u = cos alpha) by inverting the marginal CDF, the azimuth from its conditional CDF.

    ``stratified`` False: every draw independent, so each ray is an independent photon (what a stochastic, photon-by-
    photon simulation needs: the number emitted into any range of angles fluctuates as it does for real photons).
    True: one polar draw in each of the n_photons equal slices of the CDF (the azimuth still independent), as the
    differentiable profile source draws from its proposal: every ray still has its equal weight and lands where the
    profile puts light, without the binomial scatter of how many rays fall in each range of angles from one draw to the
    next. Only for an expectation, where the rays are Monte Carlo samples, not photons. The rays then come out
    ordered in u."""
    key_u, key_phi = random.split(key)
    r = random.uniform(key_u, (n_photons,))
    q1 = jnp.where(stratified, (jnp.arange(n_photons) + r) / n_photons, r)
    q2 = random.uniform(key_phi, (n_photons,))
    u_s = jnp.interp(q1, marginal_cdf, fine_u)
    row_idx = jnp.clip(jnp.searchsorted(fine_u, u_s), 0, fine_u.shape[0] - 1)
    cond_rows = cond[row_idx]
    phi_s = jax.vmap(lambda row, q: jnp.interp(q, row, fine_phi))(cond_rows, q2)
    return u_s, phi_s


@partial(jax.jit, static_argnums=(9,))
def sample_measured_profile_rays(
    position,
    rotation_axis,
    rotation_angle,
    fine_u,
    marginal_cdf,
    fine_phi,
    cond,
    is_collimator,
    intensity,
    n_photons,
    key,
    stratified=False,
):
    u_s, phi_s = _sample_u_phi(key, fine_u, marginal_cdf, fine_phi, cond, n_photons, stratified)
    polar_s = jnp.arccos(jnp.clip(u_s, -1.0, 1.0))
    phi_rad = jnp.radians(phi_s)

    d_collimator = jnp.stack(
        [
            jnp.sin(polar_s) * jnp.cos(phi_rad),
            jnp.sin(polar_s) * jnp.sin(phi_rad),
            jnp.cos(polar_s),
        ],
        axis=-1,
    )
    d_diffuser = jnp.stack(
        [
            jnp.cos(polar_s),
            jnp.sin(polar_s) * jnp.cos(phi_rad),
            jnp.sin(polar_s) * jnp.sin(phi_rad),
        ],
        axis=-1,
    )
    d_native = jnp.where(is_collimator, d_collimator, d_diffuser)

    ray_vectors = jax.vmap(lambda v: _rotate_vector(v, rotation_axis, rotation_angle))(d_native)
    ray_origins = jnp.tile(position[None, :], (n_photons, 1))
    photon_weights = jnp.full((n_photons,), intensity / n_photons)
    return ray_vectors, ray_origins, photon_weights


class MeasuredProfileSource(NamedTuple):
    """Calibration source drawn from a real goniometer profile scan -- callable JAX pytree.

    Usage: ``source(n_photons, key, n_medium)``; the simulator passes the medium's index.
    Built via `measured_profile_source` (a scan) or `fitted_profile_source` (a profile function). Every ray has the
    same weight. ``stratified``: the polar draws (see `_sample_u_phi`), independent photons by default.
    """

    position: jnp.ndarray
    rotation_axis: jnp.ndarray
    rotation_angle: jnp.ndarray
    fine_u: jnp.ndarray
    marginal_cdf: jnp.ndarray
    fine_phi: jnp.ndarray
    cond: jnp.ndarray
    is_collimator: jnp.ndarray
    intensity: jnp.ndarray = 1.0
    wavelength: object = None
    stratified: jnp.ndarray = False

    def __call__(self, n_photons, key, n_medium=None):
        return sample_measured_profile_rays(
            self.position,
            self.rotation_axis,
            self.rotation_angle,
            self.fine_u,
            self.marginal_cdf,
            self.fine_phi,
            self.cond,
            self.is_collimator,
            self.intensity,
            n_photons,
            key,
            self.stratified,
        )


def measured_profile_source(
    position,
    direction,
    sample_id,
    common_profiles_dir,
    intensity=1_000_000,
    wavelength=None,
    roll_symmetric=False,
    stratified=False,
):
    """Build a MeasuredProfileSource from a common_profiles/<sample_id>.npz scan.

    stratified : the polar draws stratified (an expectation only) instead of independent photons; see `_sample_u_phi`.
    roll_symmetric : diffusers only. Draw the azimuth uniformly instead of from the scan's roll sweeps. The polar angle is still drawn from
        the scan's marginal CDF, the mean over the sweeps, so the diffuser is one axisymmetric profile. Use it when the roll structure of
        a scan is taken to belong to the scan (a tilt of the axis, noise) and not to the device.
    """
    fine_u, marginal_cdf, fine_phi, cond, device_type = build_profile_cdf(
        common_profiles_dir, sample_id
    )
    if roll_symmetric:
        if device_type != "diffuser":
            raise ValueError(
                f"roll_symmetric is for diffusers; {sample_id} is a {device_type} (its scan is a map in azimuth)"
            )
        cond = np.tile(
            np.linspace(0.0, 1.0, np.shape(cond)[1]), (np.shape(cond)[0], 1)
        )  # one flat conditional CDF in phi: uniform azimuth

    rotation_axis, rotation_angle = _axis_angle_from_x_axis(
        jnp.asarray(direction, dtype=jnp.float32)
    )
    wl = jnp.asarray(float(wavelength), dtype=jnp.float32) if wavelength is not None else None

    return MeasuredProfileSource(
        position=jnp.asarray(position, dtype=jnp.float32),
        rotation_axis=rotation_axis,
        rotation_angle=rotation_angle,
        fine_u=jnp.asarray(fine_u, dtype=jnp.float32),
        marginal_cdf=jnp.asarray(marginal_cdf, dtype=jnp.float32),
        fine_phi=jnp.asarray(fine_phi, dtype=jnp.float32),
        cond=jnp.asarray(cond, dtype=jnp.float32),
        is_collimator=jnp.asarray(device_type != "diffuser"),
        intensity=jnp.asarray(float(intensity), dtype=jnp.float32),
        wavelength=wl,
        stratified=jnp.asarray(bool(stratified)),
    )


def fitted_profile_source(
    position,
    direction,
    params,
    alpha_max,
    intensity=1_000_000,
    wavelength=None,
    profile="composite",
    nodes_deg=None,
    stratified=False,
):
    """Build a MeasuredProfileSource from a profile function instead of a measured grid: drawn from the profile itself,
    every ray with the same weight, so a photon source (with ``stratified`` False) as well as an expectation's.

    ``profile``, ``params`` and ``nodes_deg`` as :func:`differentiable_profile_source` takes them, evaluated with the
    same :func:`profile_intensity` (``composite`` with its halo, the table forms, ...), out to ``alpha_max`` (deg).
    Azimuth uniform (is_collimator=False: the device's axis is the local +x, as the differentiable source's). The
    inverse-CDF table has the scans' shape (N_FINE_U polar points, so the sources stack) on a grid in alpha,
    ``alpha_max t^2`` for t uniform, fine near the axis where a collimator's beam and edge are (about 0.008 deg at
    3 deg, 0.045 deg at 90 deg); the density is constant per solid angle between its points.
    """
    if profile not in PROFILE_FORMS:
        raise ValueError(f"profile must be one of {PROFILE_FORMS}, got {profile!r}")
    if profile == "table_halo" and nodes_deg is None:
        raise ValueError("table_halo needs its core's nodes (nodes_deg)")
    if nodes_deg is not None and profile not in ("table", "table_cubic", "table_halo"):
        raise ValueError(f"nodes_deg is for the table forms, not {profile!r}")
    p = jnp.zeros(N_PROFILE_PARAMS, dtype=jnp.float32).at[: len(params)].set(jnp.asarray(params, dtype=jnp.float32))
    table_u = None if nodes_deg is None else jnp.asarray(
        (_core_u if profile == "table_halo" else _table_u)(nodes_deg))
    alpha = float(alpha_max) * np.linspace(1.0, 0.0, N_FINE_U) ** 2     # decreasing alpha: increasing u
    fine_u = np.cos(np.radians(alpha))
    density = np.clip(np.asarray(profile_intensity(jnp.asarray(alpha, dtype=jnp.float32), p,
                                                   PROFILE_FORMS.index(profile), table_u), dtype=np.float64), 0.0, None)
    marginal_cdf = np.concatenate([[0.0], np.cumsum(0.5 * (density[1:] + density[:-1]) * np.diff(fine_u))])
    if not marginal_cdf[-1] > 0:
        raise ValueError(f"the {profile} profile at {list(params)} has no light inside {alpha_max} deg")
    marginal_cdf = marginal_cdf / marginal_cdf[-1]
    n_phi = 200                                                          # the scans' azimuth grid, so the sources stack
    fine_phi = np.linspace(0.0, 360.0, n_phi)
    cond = np.tile(np.linspace(0.0, 1.0, n_phi), (N_FINE_U, 1))

    rotation_axis, rotation_angle = _axis_angle_from_x_axis(
        jnp.asarray(direction, dtype=jnp.float32)
    )
    wl = jnp.asarray(float(wavelength), dtype=jnp.float32) if wavelength is not None else None

    return MeasuredProfileSource(
        position=jnp.asarray(position, dtype=jnp.float32),
        rotation_axis=rotation_axis,
        rotation_angle=rotation_angle,
        fine_u=jnp.asarray(fine_u, dtype=jnp.float32),
        marginal_cdf=jnp.asarray(marginal_cdf, dtype=jnp.float32),
        fine_phi=jnp.asarray(fine_phi, dtype=jnp.float32),
        cond=jnp.asarray(cond, dtype=jnp.float32),
        is_collimator=jnp.asarray(False),
        intensity=jnp.asarray(float(intensity), dtype=jnp.float32),
        wavelength=wl,
        stratified=jnp.asarray(bool(stratified)),
    )


# ---------------------------------------------------------------------------
# Differentiable profile source: the profile lives in the ray weights, not the directions.
# ---------------------------------------------------------------------------
# Deposits are linear in the ray weights, so d(charge)/d(profile params) needs no gradient through
# the ray geometry. The directions are drawn from a proposal: the profile at the parameters the source
# was built with, frozen. The weights carry the ratio of the current profile to that proposal, so near
# the proposal every ray counts about equally, and fitting the parameters never moves a ray. The cap must
# contain all the emitted light: anything beyond alpha_cut is dropped.

PROFILE_FORMS = (
    "composite",
    "super_gaussian",
    "sk_beam",
    "table",
    "table_cubic",
    "table_halo",
)  # index = DifferentiableProfileSource.profile_id

# The default nodes (deg) of the profile table: the best 36 of the scans' whole degrees, found by dynamic programming with
# every slice of cos(alpha) between neighbouring nodes at least 0.006, so that every node has PMTs under it. Sparse in the core, every degree across the edge
# (44-52) and the cutoff (80-85), where the profile changes fastest. Nodes on the scans' own degrees reproduce the measured source's interpolation exactly.
# Other node sets are registered with set_table_nodes (the tables carry their nodes).
_TABLE_NODES_DEG = [
    0.0,
    7.0,
    13.0,
    20.0,
    24.0,
    27.0,
    29.0,
    32.0,
    35.0,
    37.0,
    39.0,
    42.0,
    44.0,
    45.0,
    46.0,
    47.0,
    48.0,
    49.0,
    50.0,
    51.0,
    52.0,
    55.0,
    59.0,
    63.0,
    69.0,
    71.0,
    75.0,
    78.0,
    80.0,
    81.0,
    82.0,
    83.0,
    84.0,
    85.0,
    88.0,
    90.0,
]
TABLE_ANGLES_DEG = np.array(_TABLE_NODES_DEG, dtype=np.float32)
N_PROFILE_PARAMS = 90  # params is padded to this length for the shorter forms; the table forms take one log-drop per gap, so at most 91 nodes
_HALO_REF = 4.0  # deg: where the composite's halo level hp is quoted


def _power(x, k):
    """x**k for x >= 0 with a finite derivative in k at x = 0 (0**k with k traced is NaN-prone)."""
    return jnp.exp(k * jnp.log(jnp.maximum(x, 1e-30)))


def _profile_composite(alpha_deg, params):
    # Super-Gaussian core x Fermi edge, exp(-(a/w)^(2p)) / (1 + exp((a - a0)/s)), plus a halo: params (w, p, a0, s, hp, n, h1, lam), the last four optional (the
    # zero padding gives none). The halo is hp (max(a, a0) / 4 deg)^-n, a power-law tail from the edge outwards (n = 0 a constant floor), plus h1 exp(-max(a - a0, 0) / lam),
    # a skirt of amplitude h1 at the edge. Under the disc it is constant, where it can't be seen. This is the collimators' profile (their scans in water end at 4.25 deg).
    w, p, a0, s, hp, n, h1, lam = (params[i] for i in range(8))
    core = jnp.exp(-_power(alpha_deg / w, 2 * p)) * jax.nn.sigmoid((a0 - alpha_deg) / s)
    halo = hp * _power(jnp.maximum(alpha_deg, a0) / _HALO_REF, -n) + h1 * jnp.exp(
        -jnp.maximum(alpha_deg - a0, 0.0) / jnp.maximum(lam, 1e-6)
    )
    return core + halo


def _profile_super_gaussian(alpha_deg, params):
    # exp(-(a/w)^(2p)); params (w, p, -, -).
    w, p = params[0], params[1]
    return jnp.exp(-_power(alpha_deg / w, 2 * p))


def _profile_sk_beam(alpha_deg, params):
    # SKDetSim RNGAUSYOO beam (gaussian_beam_theta): tan^2(alpha) = |sigma Z| / 3610 with
    # sigma = sigbm * pi/180, giving I ~ sec^3(alpha) exp(-tan^4(alpha) / (2 (sigma/3610)^2));
    # params (sigbm, -, -, -). SK-IV injector 1 uses sigbm = 3300.
    t = jnp.radians(alpha_deg)
    s = jnp.radians(params[0]) / 3610.0
    return jnp.exp(-(jnp.tan(t) ** 4) / (2 * s * s)) / jnp.cos(t) ** 3


# The 'table' profile: the intensity per solid angle at the registered nodes (TABLE_ANGLES_DEG by default), as a cumulative sum of log-drops: ln v_0 = 0 (1 on axis, which
# also fixes the overall scale the sources cannot see) and ln v_{i+1} = ln v_i - exp(l_i), the l_i (one per gap) being the source's parameters. So any
# parameters give a strictly decreasing, positive profile, and a parameter is a relative drop, comparable from the core to the tail. Linear in cos(alpha)
# between the nodes, which is how the measured source interpolates a scan. Build a source at the starting table (a measured mean profile, say): its
# directions are drawn from it, and fitting the l_i then moves only the ray weights.
#
# The nodes: a source built with its own (differentiable_profile_source's nodes_deg) carries them, so sources with different nodes, and different numbers of nodes,
# work side by side (a collimator's table, dense in the core, next to a diffuser's). A source without its own uses the nodes registered with set_table_nodes when it
# is traced. Either way the profile functions see cos(node) at _TABLE_LEN nodes, from the axis outwards: the real nodes (0 to 90 deg, cos >= 0), then padding nodes
# beyond 90 deg (cos < 0), so that every source's nodes have one shape (sources of one kind stack, as CalibrationForward maps them). The gaps into padding nodes have a
# fixed drop and no parameter; the profile is only evaluated inside the cap (alpha <= 90 deg), on the real nodes, where it is the profile on the real nodes alone.
_TABLE_LEN = (
    N_PROFILE_PARAMS + 1
)  # nodes carried, padding included: one log-drop per gap, so at most this many real nodes
_TABLE_STATE = {}  # the registered nodes: set_table_nodes fills it (at import, with the defaults)
_TABLE_MAX_LOGDROP = 10.0  # exp(l) is capped here, far beyond any drop the data can see
_TABLE_FLAT_SLOPE = 1e-12  # d ln v / d cos(alpha) below this is flat for the cubic form (and 1/slope^2 stays finite in float32)


def _check_table_nodes(nodes_deg):
    nodes = np.asarray(nodes_deg, dtype=np.float64)
    if nodes.ndim != 1 or len(nodes) < 3 or len(nodes) > _TABLE_LEN:
        raise ValueError(f"the table needs 3 to {_TABLE_LEN} nodes, got {nodes.shape}")
    if nodes[0] != 0.0 or nodes[-1] != 90.0 or np.any(np.diff(nodes) <= 0):
        raise ValueError("the table nodes must increase strictly from 0 to 90 deg")
    return nodes


def _table_u(nodes_deg):
    """-> (_TABLE_LEN,) float32: cos of the nodes from the axis outwards, the real ones then padding nodes evenly beyond 90 deg (cos < 0)."""
    nodes = _check_table_nodes(nodes_deg)
    pad = np.linspace(90.0, 179.0, _TABLE_LEN - len(nodes) + 1)[1:]
    return np.cos(np.radians(np.concatenate([nodes, pad]))).astype(np.float32)


def set_table_nodes(nodes_deg):
    """Register the nodes (deg) of the profile table: strictly increasing from 0 to 90, at most N_PROFILE_PARAMS + 1 of them (a log-drop per gap).

    These are the nodes of every table source built without its own (differentiable_profile_source's ``nodes_deg``), and of
    :func:`profile_intensity` called without ``table_u``. They are constants of the traced profile functions, so register them before such a
    source is used or anything is traced; registering different nodes later clears JAX's compilation caches."""
    nodes = _check_table_nodes(nodes_deg)
    new = dict(
        nodes=nodes.astype(np.float32),
        table_u=_table_u(nodes),
        n_gaps=len(nodes) - 1,
    )
    changed = bool(_TABLE_STATE) and not np.array_equal(_TABLE_STATE["nodes"], new["nodes"])
    _TABLE_STATE.clear()
    _TABLE_STATE.update(new)
    if changed and hasattr(jax, "clear_caches"):
        jax.clear_caches()


def get_table_nodes():
    """The nodes (deg) of the profile table that are registered now."""
    return _TABLE_STATE["nodes"].copy()


set_table_nodes(TABLE_ANGLES_DEG)


def _table_log_v(params, table_u):
    """ln v at the nodes from the axis outwards (_TABLE_LEN,), and which nodes are real. params (l_0, ..., l_{n_gaps-1}): the log-drops between
    the real nodes, the rest padding (ignored); a gap into a padding node drops by a fixed 1."""
    real = table_u >= 0.0
    l = params[: _TABLE_LEN - 1]
    l = jnp.pad(l, (0, _TABLE_LEN - 1 - l.shape[0]))
    drops = jnp.where(real[1:], jnp.exp(jnp.minimum(l, _TABLE_MAX_LOGDROP)), 1.0)
    return jnp.concatenate([jnp.zeros(1), -jnp.cumsum(drops)]), real


def _profile_table(alpha_deg, params, table_u):
    # Linear in cos(alpha) between the nodes; 1 on axis.
    ln_v, _ = _table_log_v(params, table_u)
    return jnp.interp(jnp.cos(jnp.radians(alpha_deg)), table_u[::-1], jnp.exp(ln_v)[::-1])


# The 'table_cubic' profile: the parameters and nodes of 'table', but ln v is carried between the nodes by a monotone cubic in cos(alpha) (Fritsch-Carlson, the slopes of
# scipy's PchipInterpolator, the end slopes the adjacent secants) instead of v by a straight line, so the curvature between nodes is followed. ln v rises strictly with
# cos(alpha) at the nodes for any parameters and this cubic never overshoots them, so the profile stays positive, 1 on axis and non-increasing. Where a neighbouring secant is
# flat (below _TABLE_FLAT_SLOPE, which takes in drops that underflow) the slope at the node is 0: the divisions are guarded by a where whose unused branch is kept finite, and
# no secant that is divided by is smaller than the threshold, so the gradient has no NaN there either. 'table' (the straight lines) is unchanged and stays as the backup form.
def _profile_table_cubic(alpha_deg, params, table_u):
    ln_v, real = _table_log_v(params, table_u)
    y = ln_v[
        ::-1
    ]  # ln v at the nodes, by increasing cos(alpha): non-decreasing (the padding nodes first)
    u = table_u[::-1]
    p = jnp.sum(~real)  # the first real node by increasing cos(alpha): 90 deg
    h = jnp.diff(u)
    s = jnp.diff(y) / h  # the secant slopes (>= 0)
    sa, sb, ha, hb = s[:-1], s[1:], h[:-1], h[1:]
    w1, w2 = 2 * hb + ha, hb + 2 * ha
    both = (sa > _TABLE_FLAT_SLOPE) & (
        sb > _TABLE_FLAT_SLOPE
    )  # a node next to a flat secant is flat
    sa_safe, sb_safe = jnp.where(both, sa, 1.0), jnp.where(both, sb, 1.0)
    d = jnp.concatenate(
        [s[:1], jnp.where(both, (w1 + w2) / (w1 / sa_safe + w2 / sb_safe), 0.0), s[-1:]]
    )
    # The 90 deg node is an end, whatever padding is below it: its slope is the adjacent real secant, as with no padding.
    d = jnp.where(jnp.arange(d.shape[0]) == p, s[jnp.minimum(p, s.shape[0] - 1)], d)
    x = jnp.clip(jnp.cos(jnp.radians(alpha_deg)), u[p], u[-1])
    k = jnp.clip(jnp.searchsorted(u, x, side="right") - 1, 0, u.shape[0] - 2)
    t = (x - u[k]) / h[k]
    t2, t3 = t * t, t * t * t
    ln_v = (
        (2 * t3 - 3 * t2 + 1) * y[k]
        + (t3 - 2 * t2 + t) * h[k] * d[k]
        + (3 * t2 - 2 * t3) * y[k + 1]
        + (t3 - t2) * h[k] * d[k + 1]
    )
    return jnp.exp(ln_v)


# The 'table_halo' profile: a core carried by nodes plus a halo that is a function, added, so the core's nodes cannot switch the halo off. A collimator's
# beam is a flat top, an edge and the edge's skirt, measured out to the scan's corner (4.25 deg in water), and beyond them a slowly falling halo that is not
# measured past the corner. The nodes take what is measured and sharp; the power law takes the rest out to the cap.
#   v(alpha) = core(alpha) + hp (max(alpha, alpha_end) / 4 deg)^-n
# params (ln hp, n, u_1, ..., u_K): the halo's level at _HALO_REF (in ln) and its index, then the core's ln v at its nodes 1..K (node 0, the axis, is 0:
# the overall scale, which the sources cannot see). The core runs from the axis to its last node alpha_end and is zero beyond it; between its nodes ln v
# is a piecewise cubic in cos(alpha) through the node values (Fritsch-Carlson slopes, scipy's PchipInterpolator, the end slopes the adjacent secants),
# which never overshoots the nodes, so the core is positive wherever it is defined, and is not held monotone: any node values are a profile. Under the core
# the halo is held at its level at alpha_end, the composite form's halo below its edge, so beyond alpha_end the halo is the composite's exactly and the core
# carries whatever the profile has above it inside. Every parameter is a ln of an intensity at one place, so none of them can take the light behind it away
# (as a log-drop of the 'table' forms does once it is large), and the derivative in ln hp is the halo itself, never zero.
# The nodes are the source's own (differentiable_profile_source's nodes_deg, from 0 to alpha_end): cos(node) from the axis outwards, then padding entries
# below -1 that are no angle, so a source's nodes have one shape (_TABLE_LEN) as the other table forms'.
_CORE_PAD = -2.0  # cos(node) of the first padding entry of a 'table_halo' source's nodes; the next are -3, -4, ...
_CORE_MAX_NODES = N_PROFILE_PARAMS - 1  # the axis and up to this many minus one u's after (ln hp, n)


def _check_core_nodes(nodes_deg):
    nodes = np.asarray(nodes_deg, dtype=np.float64)
    if nodes.ndim != 1 or len(nodes) < 2 or len(nodes) > _CORE_MAX_NODES:
        raise ValueError(f"the core needs 2 to {_CORE_MAX_NODES} nodes, got {nodes.shape}")
    if nodes[0] != 0.0 or nodes[-1] > 90.0 or np.any(np.diff(nodes) <= 0):
        raise ValueError("the core's nodes must increase strictly from 0 to at most 90 deg")
    return nodes


def _core_u(nodes_deg):
    """-> (_TABLE_LEN,) float32: cos of the core's nodes from the axis outwards, then padding entries _CORE_PAD, _CORE_PAD - 1, ..."""
    nodes = _check_core_nodes(nodes_deg)
    pad = _CORE_PAD - np.arange(_TABLE_LEN - len(nodes))
    return np.concatenate([np.cos(np.radians(nodes)), pad]).astype(np.float32)


def _profile_table_halo(alpha_deg, params, table_u):
    real = table_u > _CORE_PAD + 0.5
    n_real = jnp.sum(real)
    y = jnp.concatenate([jnp.zeros(1), params[2:], jnp.zeros(_TABLE_LEN - 1 - (params.shape[0] - 2))])
    y = jnp.where(real, y, y[n_real - 1])  # the padding level with the last node: flat secants, and no part in the cubic
    u, y = table_u[::-1], y[::-1]  # by increasing cos(alpha): the padding first
    p = _TABLE_LEN - n_real  # alpha_end, the first real node by increasing cos(alpha)
    h = jnp.diff(u)
    s = jnp.diff(y) / h
    sa, sb, ha, hb = s[:-1], s[1:], h[:-1], h[1:]
    w1, w2 = 2 * hb + ha, hb + 2 * ha
    both = (sa * sb > 0) & (jnp.abs(sa) > _TABLE_FLAT_SLOPE) & (jnp.abs(sb) > _TABLE_FLAT_SLOPE)  # an extremum or a flat secant: slope 0
    sa_safe, sb_safe = jnp.where(both, sa, 1.0), jnp.where(both, sb, 1.0)
    d = jnp.concatenate([s[:1], jnp.where(both, (w1 + w2) / (w1 / sa_safe + w2 / sb_safe), 0.0), s[-1:]])
    d = jnp.where(jnp.arange(d.shape[0]) == p, s[jnp.minimum(p, s.shape[0] - 1)], d)  # alpha_end is an end
    cos_a = jnp.cos(jnp.radians(alpha_deg))
    x = jnp.clip(cos_a, u[p], u[-1])
    k = jnp.clip(jnp.searchsorted(u, x, side="right") - 1, p, u.shape[0] - 2)
    t = (x - u[k]) / h[k]
    t2, t3 = t * t, t * t * t
    ln_core = (
        (2 * t3 - 3 * t2 + 1) * y[k]
        + (t3 - 2 * t2 + t) * h[k] * d[k]
        + (3 * t2 - 2 * t3) * y[k + 1]
        + (t3 - t2) * h[k] * d[k + 1]
    )
    alpha_end = jnp.degrees(jnp.arccos(u[p]))
    core = jnp.where(cos_a >= u[p], jnp.exp(ln_core), 0.0)
    halo = jnp.exp(params[0]) * _power(jnp.maximum(alpha_deg, alpha_end) / _HALO_REF, -params[1])
    return core + halo


def profile_intensity(alpha_deg, params, profile_id, table_u=None):
    """Relative intensity per solid angle at off-axis angle ``alpha_deg`` for profile ``profile_id``
    (an index into PROFILE_FORMS). ``params`` is a length-N_PROFILE_PARAMS array, padded for the
    shorter forms. ``table_u``: the table forms' nodes, a source's own (its ``table_u``); None, the
    nodes registered with :func:`set_table_nodes` ('table_halo' always needs its own). The other forms ignore it."""
    if table_u is None:
        table_u = jnp.asarray(_TABLE_STATE["table_u"])
    return jax.lax.switch(
        profile_id,
        (
            lambda a, p, t: _profile_composite(a, p),
            lambda a, p, t: _profile_super_gaussian(a, p),
            lambda a, p, t: _profile_sk_beam(a, p),
            _profile_table,
            _profile_table_cubic,
            _profile_table_halo,
        ),
        alpha_deg,
        params,
        table_u,
    )


_PROPOSAL_BINS = 2048  # equal-angle bins over the cap for the proposal's CDF
_PROPOSAL_UNIFORM = (
    0.02  # share of the proposal spread uniformly over the cap, so every angle stays reachable
)


@partial(jax.jit, static_argnums=(8,))
def sample_differentiable_profile_rays(
    position,
    rotation_axis,
    rotation_angle,
    params,
    proposal,
    profile_id,
    alpha_cut_deg,
    intensity,
    n_photons,
    key,
    table_u=None,
):
    key_u, key_phi = random.split(key)
    # The proposal: the profile at `proposal` per solid angle, binned in alpha, mixed with a uniform share.
    # Each bin is uniform in u = cos(alpha) inside, so its density per solid angle is mass / du.
    proposal = jax.lax.stop_gradient(proposal)
    edges = jnp.linspace(0.0, alpha_cut_deg, _PROPOSAL_BINS + 1)
    u_edges = jnp.cos(jnp.radians(edges))
    du = u_edges[:-1] - u_edges[1:]
    p_mid = profile_intensity(0.5 * (edges[1:] + edges[:-1]), proposal, profile_id, table_u) * du
    mass = (1 - _PROPOSAL_UNIFORM) * p_mid / jnp.sum(p_mid) + _PROPOSAL_UNIFORM * du / jnp.sum(du)
    cdf = jnp.concatenate([jnp.zeros(1), jnp.cumsum(mass)])

    # Stratified: one draw per equal slice of the proposal's CDF.
    q = (jnp.arange(n_photons) + random.uniform(key_u, (n_photons,))) / n_photons * cdf[-1]
    b = jnp.clip(jnp.searchsorted(cdf, q, side="right") - 1, 0, _PROPOSAL_BINS - 1)
    u = u_edges[b] - (q - cdf[b]) / mass[b] * du[b]
    phi = random.uniform(key_phi, (n_photons,)) * 2.0 * jnp.pi
    polar = jnp.arccos(jnp.clip(u, -1.0, 1.0))

    # Injector axis along local +x, rotated onto the direction (as the measured diffuser source).
    d_native = jnp.stack(
        [jnp.cos(polar), jnp.sin(polar) * jnp.cos(phi), jnp.sin(polar) * jnp.sin(phi)], axis=-1
    )
    ray_vectors = jax.vmap(lambda v: _rotate_vector(v, rotation_axis, rotation_angle))(d_native)
    ray_origins = jnp.tile(position[None, :], (n_photons, 1))

    # Each ray weighted by the profile over the density it was drawn from reproduces the profile;
    # normalising over the batch makes the weights sum to `intensity` exactly.
    rel = profile_intensity(jnp.degrees(polar), params, profile_id, table_u) / (mass[b] / du[b])
    photon_weights = intensity * rel / jnp.sum(rel)
    return ray_vectors, ray_origins, photon_weights


class DifferentiableProfileSource(NamedTuple):
    """Calibration source whose angular profile is differentiable in its parameters.

    Usage: ``source(n_photons, key)``. Directions are drawn over the cap ``alpha <= alpha_cut`` from
    the profile at ``proposal`` (the parameters the source was built with); the profile
    (``PROFILE_FORMS[profile_id]`` at ``params``) lives in the ray weights, as its ratio to the
    proposal. Gradients flow to ``params`` (and ``intensity``), not to the directions, so replacing
    ``params`` never moves a ray. Built via :func:`differentiable_profile_source`.
    """

    position: jnp.ndarray
    rotation_axis: jnp.ndarray
    rotation_angle: jnp.ndarray
    params: jnp.ndarray  # (N_PROFILE_PARAMS,), padded for the shorter forms
    proposal: jnp.ndarray  # (N_PROFILE_PARAMS,), the parameters the directions are drawn at
    profile_id: jnp.ndarray  # int, index into PROFILE_FORMS
    alpha_cut: jnp.ndarray  # deg, half-angle of the sampled cap
    intensity: jnp.ndarray = 1.0
    wavelength: object = None
    table_u: object = None  # the table forms' own nodes, (N_PROFILE_PARAMS + 1,) cos(node) padded; None: the nodes registered with set_table_nodes

    def __call__(self, n_photons, key, n_medium=None):
        return sample_differentiable_profile_rays(
            self.position,
            self.rotation_axis,
            self.rotation_angle,
            self.params,
            self.proposal,
            self.profile_id,
            self.alpha_cut,
            self.intensity,
            n_photons,
            key,
            self.table_u,
        )


def differentiable_profile_source(
    position,
    direction,
    params,
    alpha_cut,
    profile="table",
    intensity=1_000_000,
    wavelength=None,
    nodes_deg=None,
):
    """Build a :class:`DifferentiableProfileSource`.

    Parameters
    ----------
    params : sequence
        Profile parameters, angles in degrees: ``table`` (l_0, ..., l_{n-1}), the log-drops between the nodes registered with :func:`set_table_nodes`, the
        form a fit takes; ``table_cubic``, the same parameters with a monotone cubic through the nodes in place of straight lines; ``composite`` (w, p, a0, s[, hp, n, h1, lam]), a super-Gaussian core with a Fermi edge and an optional halo, the form of a truth
        source (a collimator's profile, where the water scans end at 4.25 deg); ``super_gaussian`` (w, p); ``sk_beam`` (sigbm,);
        ``table_halo`` (ln hp, n, u_1, ..., u_K), a core on its own nodes plus a power-law halo (``nodes_deg``). Also the
        proposal the directions are drawn from: build the source at the profile a fit will stay near.
    alpha_cut : float
        Half-angle (deg) of the sampled cap; must contain all the emitted light.
    profile : str
        One of PROFILE_FORMS.
    nodes_deg : sequence or None
        The table forms' nodes (deg, strictly increasing from 0 to 90, at most N_PROFILE_PARAMS + 1), carried by this
        source, so that sources with different nodes can be used together; ``params`` are then the log-drops between them.
        None: the nodes registered with :func:`set_table_nodes` when the source is traced. Only for the table forms.
        ``table_halo`` needs its own: the core's nodes, strictly increasing from 0 to its last node alpha_end (at most 90
        deg, at most N_PROFILE_PARAMS - 1 of them), and ``params`` (ln hp, n, u_1, ..., u_K), one u for every node but the
        axis's (see the comment above :func:`_profile_table_halo`).
    """
    if profile not in PROFILE_FORMS:
        raise ValueError(f"profile must be one of {PROFILE_FORMS}, got {profile!r}")
    if nodes_deg is not None and profile not in ("table", "table_cubic", "table_halo"):
        raise ValueError(f"nodes_deg is for the table forms, not {profile!r}")
    if profile == "table_halo":
        if nodes_deg is None:
            raise ValueError("table_halo needs its core's nodes (nodes_deg)")
        _check_core_nodes(nodes_deg)
        if len(params) != len(nodes_deg) + 1:
            raise ValueError(f"table_halo takes (ln hp, n) and a u for each of the {len(nodes_deg) - 1} core nodes past the axis: "
                             f"{len(nodes_deg) + 1} parameters, got {len(params)}")
    elif nodes_deg is not None and len(params) > len(nodes_deg) - 1:
        raise ValueError(f"{len(params)} log-drops for {len(nodes_deg) - 1} gaps between the nodes")
    p = (
        jnp.zeros(N_PROFILE_PARAMS, dtype=jnp.float32)
        .at[: len(params)]
        .set(jnp.asarray(params, dtype=jnp.float32))
    )
    rotation_axis, rotation_angle = _axis_angle_from_x_axis(
        jnp.asarray(direction, dtype=jnp.float32)
    )
    wl = jnp.asarray(float(wavelength), dtype=jnp.float32) if wavelength is not None else None
    return DifferentiableProfileSource(
        position=jnp.asarray(position, dtype=jnp.float32),
        rotation_axis=rotation_axis,
        rotation_angle=rotation_angle,
        params=p,
        proposal=p,
        profile_id=jnp.asarray(PROFILE_FORMS.index(profile), dtype=jnp.int32),
        alpha_cut=jnp.asarray(float(alpha_cut), dtype=jnp.float32),
        intensity=jnp.asarray(float(intensity), dtype=jnp.float32),
        wavelength=wl,
        table_u=None if nodes_deg is None else jnp.asarray((_core_u if profile == "table_halo" else _table_u)(nodes_deg)),
    )


def gaussian_laser_source(
    position, intensity=1_000_000, direction=None, beam_width_deg=0.5, wavelength=None
):
    """Create a laser source with an empirical Gaussian angular profile.

    Parameters
    ----------
    beam_width_deg : float
        Empirical angular-profile width in degrees.
    wavelength : float or None
        Laser wavelength in nm.
    """
    if direction is None:
        direction = [0.0, 0.0, -1.0]
    wl = jnp.asarray(float(wavelength), dtype=jnp.float32) if wavelength is not None else None
    return GaussianLaserSource(
        position=jnp.asarray(position, dtype=jnp.float32),
        intensity=jnp.asarray(float(intensity), dtype=jnp.float32),
        direction=jnp.asarray(direction, dtype=jnp.float32),
        beam_width_deg=jnp.asarray(float(beam_width_deg), dtype=jnp.float32),
        wavelength=wl,
    )
