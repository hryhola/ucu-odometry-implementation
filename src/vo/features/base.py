"""Base classes for feature extraction and matching."""

# TODO: import Features from vo.datatypes
# TODO: FeatureExtractor ABC: extract(image) -> Features
# TODO: FeatureMatcher ABC: match(f1, f2) -> (K,2) index pairs
# TODO: match_stereo_pair(...) -> StereoMatches: match L_i-R_i, L_j-R_j, L_i-L_j and keep points found in all four images
# TODO:   left-right matches can be filtered with the known epipolar geometry (after undistortion, in `estimate`)
# TODO: EXTRACTORS and MATCHERS registries
