"""OpenCV ORB keypoints and packed binary descriptors."""

import cv2
import numpy as np

from vo.datatypes import Features
from vo.features.base import FeatureExtractor, extractors


@extractors.register("orb")
class ORBExtractor(FeatureExtractor):
    def __init__(self, top_k=4096, device=None):
        if top_k < 1:
            raise ValueError("ORB needs a positive top_k")
        self.top_k = top_k
        self.orb = cv2.ORB_create(nfeatures=top_k)

    def extract(self, image):
        points, descriptors = self.orb.detectAndCompute(image, None)
        keypoints = np.array([point.pt for point in points], dtype=np.float32).reshape(-1, 2)
        if descriptors is None:
            descriptors = np.empty((0, self.orb.descriptorSize()), dtype=np.uint8)
        elif len(points) > self.top_k:
            # OpenCV keeps ties at the cutoff. Apply the same limit to points and descriptors.
            keep = np.argsort([-point.response for point in points], stable=True)[:self.top_k]
            keypoints, descriptors = keypoints[keep], descriptors[keep]
        return Features(keypoints, descriptors, image_size=(image.shape[1], image.shape[0]))
