from types import SimpleNamespace

import numpy as np
import pytest

from src.data_pipeline.features import FEATURE_COUNT, normalize_landmarks, read_rgb


def points():
    return [SimpleNamespace(x=float(i), y=float(i % 4), z=float(i % 3)) for i in range(21)]


def test_normalization_shape_and_wrist_origin():
    result = normalize_landmarks(points())
    assert result.shape == (FEATURE_COUNT,)
    assert result.dtype == np.float32
    assert np.isfinite(result).all()
    assert np.array_equal(result[:3], np.zeros(3, dtype=np.float32))
    assert np.max(np.abs(result)) == pytest.approx(1.0)


def test_normalization_rejects_wrong_count_and_zero_scale():
    with pytest.raises(ValueError):
        normalize_landmarks(points()[:20])
    same = [SimpleNamespace(x=0., y=0., z=0.) for _ in range(21)]
    with pytest.raises(ValueError):
        normalize_landmarks(same)


def test_read_rgb_and_invalid_image(tmp_path):
    path = tmp_path / "color.png"
    import cv2

    bgr = np.zeros((3, 4, 3), dtype=np.uint8)
    bgr[:] = (5, 30, 200)
    assert cv2.imwrite(str(path), bgr)
    rgb = read_rgb(path)
    assert tuple(rgb[0, 0]) == (200, 30, 5)
    with pytest.raises(ValueError):
        read_rgb(tmp_path / "missing.png")
