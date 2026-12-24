import numpy as np
import pytest

from vo.cli import main
from vo.datatypes import Features
from vo.features.base import extractors, matchers


def test_orb_textured_and_blank_images():
    orb = extractors.create("orb", top_k=100, device="cpu")
    matcher = matchers.create("hamming", device="cpu")
    image = np.random.default_rng(42).integers(256, size=(240, 320), dtype=np.uint8)
    features = orb.extract(image)
    n = len(features.keypoints)
    assert 0 < n <= 100
    assert features.image_size == (320, 240)
    assert features.keypoints.shape == (n, 2)
    assert features.descriptors.shape == (n, 32)
    assert features.descriptors.dtype == np.uint8

    blank = orb.extract(np.zeros_like(image))
    assert blank.keypoints.shape == (0, 2)
    assert blank.descriptors.shape == (0, 32)
    assert matcher.match(features, blank).shape == matcher.match(blank, features).shape == (0, 2)


def test_orb_limits_tied_keypoints():
    y, x = np.indices((240, 320))
    circles = (x % 24 - 12)**2 + (y % 24 - 12)**2 <= 36
    features = extractors.create("orb", top_k=10).extract(circles.astype(np.uint8) * 255)
    assert 0 < len(features.keypoints) == len(features.descriptors) <= 10


def test_hamming_counts_bits_and_requires_mutual_matches():
    def features(values):
        return Features(np.zeros((len(values), 2)), np.array(values, dtype=np.uint8)[:, None], (1, 1))

    # 0 is one bit from 128 and two from 3. The pair 1 -> 3 loses the reverse check.
    pairs = matchers.create("hamming").match(features([0, 1, 3]), features([3, 128]))
    np.testing.assert_array_equal(pairs, [[0, 1], [2, 0]])


def test_xfeat_rejects_binary_descriptors_in_python():
    binary = Features(np.zeros((1, 2)), np.zeros((1, 32), dtype=np.uint8), (5, 5))
    with pytest.raises(ValueError, match="Hamming"):
        matchers.create("xfeat").match(binary, binary)


@pytest.mark.parametrize("option", [["--extractor", "orb"], ["--matcher", "hamming"]])
def test_cli_rejects_mixed_descriptor_types(option, capsys):
    with pytest.raises(SystemExit) as error:
        main(["estimate", "--sequence", "example", *option])
    assert error.value.code == 2
    assert "--extractor orb and --matcher hamming" in capsys.readouterr().err
