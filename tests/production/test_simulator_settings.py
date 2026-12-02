"""The physics config's "simulator" block: how a production run builds the detector.

- HK_WCSIM's block gives WCSim's tabulated PMT (tabulated_lambertian_wcsim, its 400 nm detection
  table, which exists), each photon's own wavelength in the reflection, the calibration fit's grid,
  and the PMT table unscaled (sensor_reflection_rate 1);
- a physics config without the block gives no settings (the setup's defaults);
- an unknown entry is refused;
- replace_flat replaces one leaf and keeps the rest.
"""

import json
import os

import numpy as np
import pytest

from lucid.production.dataprod.run_job import simulator_settings
from tests.helpers.paths import REPO

HK_WCSIM = os.path.join(REPO, "config", "HK_WCSIM_physics_config.json")
SK_LIKE = os.path.join(REPO, "config", "SK_like_physics_config.json")


def test_hk_wcsim_block():
    kwargs, overrides = simulator_settings(HK_WCSIM)
    assert kwargs["reflection_model"] == "tabulated_lambertian_wcsim"
    assert kwargs["reflection_wavelength"] == "photon"
    assert os.path.isfile(kwargs["pmt_detection_model"])
    assert (kwargs["n_cap"], kwargs["n_angular"], kwargs["n_height"]) == (200, 300, 200)
    assert overrides == {"sensor_reflection_rate": 1.0}


def test_no_block_no_settings():
    assert simulator_settings(SK_LIKE) == ({}, {})


def test_unknown_entry_refused(tmp_path):
    data = json.loads(open(SK_LIKE).read())
    data["simulator"] = {"reflection_modle": "scalar"}
    path = tmp_path / "physics.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="reflection_modle"):
        simulator_settings(str(path))


def test_physics_config_with_block_loads():
    from lucid.detector_params import load_physics_config

    dp, _, _ = load_physics_config(HK_WCSIM, reflection_model="tabulated_lambertian_wcsim")
    assert float(dp.reflection.sensor_reflection_rate) == pytest.approx(0.32)


def test_replace_flat():
    from lucid.detector_params import load_physics_config, replace_flat

    dp, _, _ = load_physics_config(HK_WCSIM)
    new = replace_flat(dp, sensor_reflection_rate=1.0)
    assert float(new.reflection.sensor_reflection_rate) == 1.0
    assert float(new.reflection.wall_reflection_rate) == float(dp.reflection.wall_reflection_rate)
    np.testing.assert_array_equal(new.per_pmt.qe_corrections, dp.per_pmt.qe_corrections)
    with pytest.raises(KeyError):
        replace_flat(dp, sensor_reflectivity=1.0)
