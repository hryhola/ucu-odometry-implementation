"""XFeat extractor, pulled with torch.hub."""

import numpy as np
import torch

from vo.datatypes import Features
from vo.features.base import FeatureExtractor, extractors


@extractors.register("xfeat")
class XFeatExtractor(FeatureExtractor):

    def __init__(self, top_k=4096):
        self.model = torch.hub.load(
            "verlab/accelerated_features", "XFeat", pretrained=True, top_k=top_k, trust_repo=True
        )

    def extract(self, image):
        tensor = torch.from_numpy(np.ascontiguousarray(image))[None, None].float() / 255
        out = self.model.detectAndCompute(tensor)[0]
        return Features(
            keypoints=out["keypoints"].cpu().numpy(),
            descriptors=out["descriptors"].cpu().numpy(),
            image_size=(image.shape[1], image.shape[0]),
        )
