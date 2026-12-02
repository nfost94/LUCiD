"""Write config/surfaces/blacksheet_wcsim.json: WCSim's blacksheet reflectance against wavelength.

    python scripts/make_blacksheet_wcsim.py [--wcsim-src .../WCSim/src/WCSimConstructMaterials.cc] [--bsrff 2.5]

WCSim (WCSimConstructMaterials.cc) gives the water/blacksheet surface (OpWaterBSSurface, groundfrontpainted,
so Lambertian) a REFLECTIVITY table on its ENERGY_water grid: the active (uncommented) REFLECTIVITY_blacksheet
array, each entry a base value times BSRFF, the tuning parameter (2.5 in the HK production's
tuning_parameters.mac). This reads both arrays from the source and writes, on an ascending wavelength grid:

  reflectance_base   WCSim's values without BSRFF
  reflectance        base x bsrff, the probability WCSim uses
  shape              reflectance / the table's value at its grid point nearest REFERENCE_NM (399.95 nm, on
                     the short-wavelength plateau), which LUCiD's tabulated_lambertian wall multiplies its
                     wall_reflection_rate by: the rate keeps its meaning, the plateau value (0.1125 for HK_WCSIM)
  energies_ev        the grid in photon energy, ascending: LUCiD interpolates linearly in energy, as Geant4 does

Plain Python and numpy; any environment.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

HC_EV_NM = 1239.8419843320026          # h c in eV nm (CODATA 2018)
REFERENCE_NM = 400.0
DEFAULT_SRC = Path("/user/nfost94/HKSim/WCSim_alma9/WCSim/src/WCSimConstructMaterials.cc")
OUT = Path(__file__).resolve().parent.parent / "config" / "surfaces" / "blacksheet_wcsim.json"


def strip_comments(text):
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def array_body(text, declaration):
    """The text between the braces of the first `declaration = { ... };` in (comment-stripped) text."""
    m = re.search(re.escape(declaration) + r"\s*=\s*\{(.*?)\}\s*;", text, flags=re.S)
    if m is None:
        raise ValueError(f"{declaration} not found")
    return m.group(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--wcsim-src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--bsrff", type=float, default=2.5, help="WCSim's BSRFF (HK production: 2.5)")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    text = strip_comments(args.wcsim_src.read_text())
    energies_ev = np.array([float(v) * 1e9 for v in re.findall(
        r"([0-9.eE+-]+)\s*\*\s*GeV", array_body(text, "G4double ENERGY_water[NUMENTRIES_water]"))])
    base = np.array([float(v) for v in re.findall(
        r"([0-9.eE+-]+)\s*\*\s*BSRFF", array_body(text, "G4double REFLECTIVITY_blacksheet[NUMENTRIES_water]"))])
    if len(energies_ev) != len(base):
        raise ValueError(f"{len(energies_ev)} energies but {len(base)} reflectivities")

    order = np.argsort(HC_EV_NM / energies_ev)
    wavelengths = (HC_EV_NM / energies_ev)[order]
    base = base[order]
    reflectance = base * args.bsrff
    i_ref = int(np.argmin(np.abs(wavelengths - REFERENCE_NM)))
    ref = float(reflectance[i_ref])
    out = {
        "_comment": (f"WCSim's blacksheet REFLECTIVITY (OpWaterBSSurface, Lambertian) from {args.wcsim_src} "
                     f"(active REFLECTIVITY_blacksheet on ENERGY_water, lambda = hc/E), x BSRFF {args.bsrff}. "
                     f"shape = reflectance / its value at the grid point nearest {REFERENCE_NM:g} nm "
                     f"({wavelengths[i_ref]:.2f} nm), the factor LUCiD's tabulated_lambertian wall "
                     "multiplies wall_reflection_rate by; interpolate linearly in energy (energies_ev, "
                     "ascending), as Geant4 does. Written by scripts/make_blacksheet_wcsim.py."),
        "bsrff": args.bsrff,
        "reference_nm": round(float(wavelengths[i_ref]), 4),
        "wavelengths_nm": [round(float(w), 4) for w in wavelengths],
        "reflectance_base": [float(b) for b in base],
        "reflectance": [round(float(r), 6) for r in reflectance],
        "shape": [round(float(r) / ref, 6) for r in reflectance],
        "energies_ev": [float(e) for e in energies_ev[order][::-1]],
        "shape_by_energy": [round(float(r) / ref, 6) for r in reflectance[::-1]],
    }
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {args.out}: {len(wavelengths)} points, {wavelengths[0]:.1f}-{wavelengths[-1]:.1f} nm, "
          f"reflectance {reflectance.min():.4f}-{reflectance.max():.4f} ({ref:.4f} at {wavelengths[i_ref]:.2f} nm)")


if __name__ == "__main__":
    main()
