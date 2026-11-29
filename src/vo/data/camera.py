"""Fisheye stereo cameras: loads the dataset calibration and undistorts points."""

# TODO: FisheyeCamera: holds K (from [fx, fy, cx, cy]), equidistant distortion coeffs (4), resolution
# TODO: from_yaml(path, cam) using pyyaml, cam = 'cam0' (left) or 'cam1' (right)
# TODO: stereo_from_sequence(data_root, sequence_name) -> StereoCalibration; R_s, t_s from cam1.T_cn_cnm1 (cam0 -> cam1)
#       pick the calibration folder by name, e.g. indoor_forward_5 -> indoor_forward_calib_snapdragon/.../camchain-..*_cam.yaml
#       (camera-only file); calibration differs between folders, so never share one set across all sequences
# TODO: undistort_points(pts_px (N,2)) -> (N,2) calibrated coords (cv2.fisheye.undistortPoints)
