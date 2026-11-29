"""UZH-FPV sequence loader."""

# TODO: UZHSequence(root, name): parse left_images.txt, right_images.txt and groundtruth.txt, build StereoCalibration via data.camera
# TODO: __len__, stereo_pair(i) -> (left, right) grayscale; pair left/right by timestamp
# TODO: gt_pose_cam(timestamp): interpolate GT (lerp t, slerp quaternion) at the frame timestamp
# TODO: decide how the GT frame relates to the camera frame (check camchain-imucam T_cam_imu) before comparing R*, t* with estimates
# TODO: relative_gt(i, j) -> (R*, t* in meters), same convention as estimates: X_j = R X_i + t
