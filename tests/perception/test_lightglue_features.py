"""Check the ALIKED tensor contract without loading learned weights."""

import numpy as np
import pytest

from liver_tracking.tracking.lightglue import AlikedLightGlue


@pytest.mark.parametrize("keep_second", [False, True])
def test_two_keypoints_are_masked_without_slicing_image_dimensions(keep_second):
    torch = pytest.importorskip("torch", reason="PyTorch is an optional learned dependency")
    gray = np.zeros((24, 32), np.uint8)
    mask = np.zeros_like(gray)
    mask[6, 4] = 1
    mask[9, 12] = keep_second

    class Extractor:
        def extract(self, _image):
            return {
                "keypoints": torch.tensor([[[4., 6.], [12., 9.]]]),
                "descriptors": torch.arange(8).reshape(1, 2, 4),
                "keypoint_scores": torch.tensor([[.9, .8]]),
                "image_size": torch.tensor([[32., 24.]]),
            }

    adapter = AlikedLightGlue.__new__(AlikedLightGlue)
    adapter.torch, adapter.dev, adapter.ex = torch, "cpu", Extractor()
    view = adapter.view(gray, mask)

    count = 2 if keep_second else 1
    assert view.tensors["image_size"].tolist() == [[32., 24.]]
    assert view.tensors["descriptors"].shape == (1, count, 4)
    assert view.tensors["keypoint_scores"].shape == (1, count)
    np.testing.assert_array_equal(adapter.view_keypoints(view), view.tensors["keypoints"][0].numpy())
