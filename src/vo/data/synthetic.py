"""Synthetic stereo scenes with known (R, t)."""

# TODO: return SyntheticScene from vo.datatypes; rng from config.make_rng
# TODO: generate_scene(n_points, noise, noise_model, depth_range, baseline, geometry, outlier_ratio, rng)
# TODO: geometry: 'volume' | 'plane' | 'line' (nearly collinear, with adjustable thickness)
# TODO: noise_model 'pixel': independent pixel noise in all four images, then triangulate (realistic stereo experiments)
# TODO: noise_model 'iso3d': equal isotropic noise added to both 3D point sets, ONLY to verify the sensitivity formula
# TODO: outliers: replace observations in one randomly chosen image with random pixels, then triangulate
