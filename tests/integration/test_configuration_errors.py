"""Reject malformed files with errors that name the input."""

import numpy as np
import pytest
import yaml

from liver_tracking.configuration import load_yaml_mapping
from liver_tracking.geometry.calibration import StereoCalibration
from liver_tracking.reference.organized import load_reference_geometry
from liver_tracking.recordings.synthetic import fixture_runtime


def test_invalid_calibration_focal_length_names_camera_and_file(tmp_path):
    path = tmp_path / "calibration.yaml"
    payload = fixture_runtime().calib.to_dict()
    payload["left"]["K"][0][0] = -1
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError, match=r"calibration.yaml: left.K focal lengths"):
        StereoCalibration.load(path)


def test_nonmapping_yaml_has_actionable_error(tmp_path):
    path = tmp_path / "tracking.yaml"
    path.write_text("[stereo, mask]")
    with pytest.raises(ValueError, match=r"tracking.yaml: expected a YAML mapping"):
        load_yaml_mapping(path)


def test_organized_geometry_rejects_broadcastable_invalid_mask(tmp_path):
    path = tmp_path / "reference.npz"
    image = np.zeros((3, 4, 3), dtype=np.uint8)
    np.savez(path, image=image, xyz=np.full((3, 4, 3), 0.2), xyz_units="m",
             frame="camera_optical", valid=np.ones((3, 1), bool))
    with pytest.raises(ValueError, match=r"reference.npz: valid mask .* must match image grid"):
        load_reference_geometry(path, fixture_runtime().calib)
