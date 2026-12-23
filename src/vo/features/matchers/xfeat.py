"""XFeat mutual nearest neighbour matcher (same rule as XFeat.match_xfeat)."""

import numpy as np

from vo.datatypes import Features
from vo.features.base import FeatureMatcher, matchers


@matchers.register("xfeat")
class XFeatMatcher(FeatureMatcher):

    def __init__(self, min_cossim=-1, device=None):
        self.min_cossim = min_cossim

    def match(self, f1: Features, f2: Features) -> np.ndarray:
        if len(f1.keypoints) == 0 or len(f2.keypoints) == 0:
            return np.empty((0, 2), dtype=np.int64)
        if any(f.descriptors is None or f.descriptors.dtype.kind != "f" for f in (f1, f2)):
            raise ValueError("XFeat matching needs floating-point descriptors. Use Hamming for ORB.")
        cossim = f1.descriptors @ f2.descriptors.T  # descriptors are L2-normalized
        match12, match21 = cossim.argmax(axis=1), cossim.argmax(axis=0)
        idx1 = np.arange(len(match12))
        keep = match21[match12] == idx1
        if self.min_cossim > 0:
            keep &= cossim.max(axis=1) > self.min_cossim
        return np.stack([idx1[keep], match12[keep]], axis=1)
