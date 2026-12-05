"""Base classes for feature extraction and matching."""

from abc import ABC, abstractmethod

import numpy as np

from vo.datatypes import Features
from vo.registry import Registry

extractors = Registry("extractor")
matchers = Registry("matcher")


class FeatureExtractor(ABC):

    @abstractmethod
    def extract(self, image: np.ndarray) -> Features:
        """image: (H,W) grayscale uint8."""


class FeatureMatcher(ABC):

    @abstractmethod
    def match(self, f1: Features, f2: Features) -> np.ndarray:
        """(K,2) index pairs into f1.keypoints and f2.keypoints."""


# TODO: match_stereo_pair(...) -> StereoMatches: match L_i-R_i, L_j-R_j, L_i-L_j and keep points found in all four images
# TODO:   left-right matches can be filtered with the known epipolar geometry (after undistortion, in `estimate`)
