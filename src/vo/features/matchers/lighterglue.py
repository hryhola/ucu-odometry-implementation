"""LighterGlue matcher for XFeat features, pulled with torch.hub."""

import numpy as np
import torch

from vo.datatypes import Features
from vo.features.base import FeatureMatcher, matchers


@matchers.register("lighterglue")
class LighterGlueMatcher(FeatureMatcher):

    def __init__(self, min_conf=0.1):
        self.min_conf = min_conf
        # LighterGlue is exposed through the XFeat model; its weights are loaded on the first match
        self.model = torch.hub.load("verlab/accelerated_features", "XFeat", pretrained=True, trust_repo=True)

    def match(self, f1: Features, f2: Features) -> np.ndarray:
        if len(f1.keypoints) == 0 or len(f2.keypoints) == 0:
            return np.empty((0, 2), dtype=np.int64)
        d1, d2 = (
            {
                "keypoints": torch.from_numpy(f.keypoints).to(self.model.dev),
                "descriptors": torch.from_numpy(f.descriptors).to(self.model.dev),
                "image_size": f.image_size,
            }
            for f in (f1, f2)
        )
        return self.model.match_lighterglue(d1, d2, min_conf=self.min_conf)[2]
