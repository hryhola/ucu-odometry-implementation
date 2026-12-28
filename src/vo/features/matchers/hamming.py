"""Match binary descriptors by the number of differing bits."""

import cv2
import numpy as np

from vo.features.base import FeatureMatcher, matchers


@matchers.register("hamming")
class HammingMatcher(FeatureMatcher):
    def __init__(self, device=None):
        # Keep a match only when each descriptor is the other's nearest neighbour.
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    def match(self, f1, f2):
        a, b = f1.descriptors, f2.descriptors
        if a is None or b is None or not len(a) or not len(b):
            return np.empty((0, 2), dtype=np.int64)
        if a.dtype != np.uint8 or b.dtype != np.uint8:
            raise ValueError("Hamming matching needs packed uint8 descriptors")
        matches = self.matcher.match(a, b)
        return np.array([(m.queryIdx, m.trainIdx) for m in matches], dtype=np.int64).reshape(-1, 2)
