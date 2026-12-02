"""make_hk_wcsim_geometry — the HK detector with WCSim's PMT placement, for sensor_shape 'hk50cm' (HK_WCSIM_geom_config).

    python scripts/make_hk_wcsim_geometry.py [config/hk_geometry.npz] [config/hk_wcsim_geometry.npz]

config/hk_geometry.npz holds the PMT positions of WCSim's geofile. WCSim writes there the placement of each PMT's
glass face (WCSimConstructGeometryTables records the volume named after the PMT collection, physiGlassFaceWCPMT,
WCSimConstructPMT.cc), which sits PMTOffset = R - expose behind the PMT's own origin: the position is the centre of
the glass sphere, not the centre of the aperture. For the BoxandLine20inchHQE (aperture 0.254 m, expose 0.18 m,
R = 0.269211 m) that is 0.089211 m. The true hits of the fixed WCSim light-injection production enter the glass on a
sphere of R = 0.2692 m centred on the written position (fit residual 0.08 mm), between 8.92 and 26.92 cm above it.

LUCiD's 'hk50cm' sensor is a cap standing on the wall with the sensor position at the aperture centre (the sphere's
centre SPHERE_CENTRE_DEPTH behind it, lucid.propagation.shared). So here every active PMT is moved
SPHERE_CENTRE_DEPTH along its axis (`directions`, into the tank) onto its aperture centre, and the cylinder's radius
and half-height are reduced by the same amount: the wall is the aperture plane, where hk50cm needs it. (In WCSim the
blacksheet is 5.96 cm behind the apertures: the realistic placement puts the PMT origin 59.62 mm in front of the ID
radius. LUCiD's wall cannot sit behind the aperture plane without the hk50cm sphere below the aperture becoming
sensitive.) The PMT order, ids, types, surfaces and sensor_radius are kept; the inactive (mPMT, OD) arrays are copied
unchanged (not used by the propagation).

config/hk_geometry.npz itself is left as it is: HK_geom_config and HK_WAND_geom_config use it with the default
'sphere' sensor, a hemisphere centred on the written position.
"""

import argparse
import os

import numpy as np

from lucid.propagation.hk_pmt_geometry import SPHERE_CENTRE_DEPTH

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.normpath(os.path.join(HERE, "..", "config"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="?", default=os.path.join(CONFIG, "hk_geometry.npz"))
    ap.add_argument("out", nargs="?", default=os.path.join(CONFIG, "hk_wcsim_geometry.npz"))
    args = ap.parse_args()

    g = np.load(args.src, allow_pickle=True)
    out = {k: g[k] for k in g.files}
    depth_mm = 1000.0 * SPHERE_CENTRE_DEPTH
    pos, axis, surf = np.asarray(g["positions_mm"], np.float64), np.asarray(g["directions"], np.float64), g["surfaces"]
    radius, half = float(g["radius"]), 0.5 * float(g["height"])

    # the written positions: every barrel PMT on the cylinder, every cap PMT on its cap, axes into the tank
    barrel = surf == "barrel"
    r_xy = np.hypot(pos[:, 0], pos[:, 1])
    inward = np.where(barrel[:, None], -np.c_[pos[:, :2] / np.maximum(r_xy, 1e-9)[:, None], np.zeros(len(pos))],
                      np.c_[np.zeros((len(pos), 2)), -np.sign(pos[:, 2])])
    if np.abs(r_xy[barrel] - radius * 1000).max() > 1e-3 or np.abs(np.abs(pos[~barrel, 2]) - half * 1000).max() > 1e-3:
        raise ValueError("the source PMTs are not all on the cylinder's wall")
    if np.einsum("ij,ij->i", axis, inward).min() < 1.0 - 1e-6:
        raise ValueError("the source directions are not the inward wall normals")

    out["positions_mm"] = pos + depth_mm * axis
    out["radius"] = np.float64(radius - SPHERE_CENTRE_DEPTH)
    out["height"] = np.float64(2.0 * (half - SPHERE_CENTRE_DEPTH))
    np.savez(args.out, **out)

    p = out["positions_mm"] / 1000.0
    print(f"{args.src} -> {args.out}: {len(p)} PMTs moved {depth_mm:.3f} mm along their axes; radius "
          f"{radius:.6f} -> {float(out['radius']):.6f} m, half-height {half:.6f} -> {0.5 * float(out['height']):.6f} m; "
          f"barrel r {np.hypot(p[barrel, 0], p[barrel, 1]).min():.6f}-{np.hypot(p[barrel, 0], p[barrel, 1]).max():.6f} m, "
          f"cap |z| {np.abs(p[~barrel, 2]).min():.6f}-{np.abs(p[~barrel, 2]).max():.6f} m")


if __name__ == "__main__":
    main()
