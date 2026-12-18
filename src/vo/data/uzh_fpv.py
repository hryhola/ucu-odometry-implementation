"""UZH-FPV sequence loader."""

from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from vo.data.camera import left_camera_from_imu, stereo_from_sequence


def _read_images(path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rows = [line.split() for line in path.read_text().splitlines() if line and not line.startswith("#")]
    return np.array([int(r[0]) for r in rows]), np.array([float(r[1]) for r in rows]), [r[2] for r in rows]


class UZHSequence:

    def __init__(self, root, name):
        self.name = name
        self.dir = Path(root) / f"{name}_snapdragon_with_gt"
        self.ids, self.times, self.left_files = _read_images(self.dir / "left_images.txt")
        _, right_times, self.right_files = _read_images(self.dir / "right_images.txt")

        gt = np.loadtxt(self.dir / "groundtruth.txt")
        self.gt_times, self.gt_t, self.gt_q = gt[:, 0], gt[:, 1:4], gt[:, 4:8]

        dt = np.abs(self.times[:, None] - right_times[None, :])
        right = dt.argmin(axis=1)
        left = np.flatnonzero(dt[np.arange(len(right)), right] < 0.02)
        right = right[left]
        if len(left) == 0:
            raise ValueError(f"{name}: no left and right frames with matching timestamps")

        has_gt = (right_times[right] >= self.gt_times[0]) & (right_times[right] <= self.gt_times[-1])
        left, right = left[has_gt], right[has_gt]
        if len(left) == 0:
            raise ValueError(f"{name}: no frames inside the ground truth time range")
        self.ids, self.times = self.ids[left], right_times[right]
        self.left_files = [self.left_files[k] for k in left]
        self.right_files = [self.right_files[k] for k in right]
        self.calib = stereo_from_sequence(root, name)
        self.T_cam_imu = left_camera_from_imu(root, name)

    def __len__(self):
        return len(self.ids)

    def gt(self, i):
        """IMU pose (R, t) of frame i from the ground truth (interpolated), or None outside its time range."""
        time = self.times[i]
        if not self.gt_times[0] <= time <= self.gt_times[-1]:
            return None
        k = min(np.searchsorted(self.gt_times, time, side="right"), len(self.gt_times) - 1)
        w = (time - self.gt_times[k - 1]) / (self.gt_times[k] - self.gt_times[k - 1])
        t = (1 - w) * self.gt_t[k - 1] + w * self.gt_t[k]
        R = Slerp([0, 1], Rotation.from_quat(self.gt_q[k - 1 : k + 1]))(w).as_matrix()
        return R, t

    def _camera_pose(self, gt):
        """4x4 pose of the left camera in the world from the IMU pose (R, t)."""
        T_w_imu = np.eye(4)
        T_w_imu[:3, :3], T_w_imu[:3, 3] = gt
        return T_w_imu @ np.linalg.inv(self.T_cam_imu)

    def camera_pose(self, i):
        """4x4 pose of the left camera of frame i in the world, or None without ground truth."""
        gt = self.gt(i)
        return None if gt is None else self._camera_pose(gt)

    def camera_motion(self, gt_i, gt_j):
        """Ground-truth motion of the left camera between two frames: R, t with X_j = R X_i + t (gt is the IMU pose)."""
        T = np.linalg.inv(self._camera_pose(gt_j)) @ self._camera_pose(gt_i)
        return T[:3, :3], T[:3, 3]

    def frame(self, i, undistort=False):
        """(i, left, right, gt) of frame i; keypoints should be detected on raw images and undistorted with calib.*.undistort_points."""
        time = self.times[i]
        left = cv2.imread(str(self.dir / self.left_files[i]), cv2.IMREAD_GRAYSCALE)
        right = cv2.imread(str(self.dir / self.right_files[i]), cv2.IMREAD_GRAYSCALE)
        if left is None or right is None:
            raise FileNotFoundError(f"{self.name}: missing image for frame {i}")
        if undistort:
            left = self.calib.left.undistort_image(left)
            right = self.calib.right.undistort_image(right)
        gt = self.gt(i)
        return i, left, right, gt

    def frames(self, undistort=False):
        """Yield (i, left, right, gt) of every frame."""
        for i in range(len(self)):
            yield self.frame(i, undistort)
