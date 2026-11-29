"""Chain relative poses into a trajectory."""

# TODO: chain(relative_poses) -> list of 4x4; T maps frame i -> j, so camera pose T_wj = T_wi inv(T)
# TODO: input pairs must be consecutive (pair end = next pair start); on a gap or failed pair, report it, never chain across silently
# TODO: (optional) rigid alignment to GT without rescaling; the scale is metric, so report scale error instead of hiding it
