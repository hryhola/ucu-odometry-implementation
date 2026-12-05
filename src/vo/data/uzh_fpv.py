"""UZH-FPV sequence loader."""

from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from vo.data.camera import stereo_from_sequence


def _read_images(path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rows = [line.split() for line in path.read_text().splitlines() if line and not line.startswith("#")]
    return np.array([int(r[0]) for r in rows]), np.array([float(r[1]) for r in rows]), [r[2] for r in rows]


class UZHSequence:

    def __init__(self, root, name):
        self.name = name
        self.dir = Path(root) / f"{name}_snapdragon_with_gt"
        self.ids, self.times, self.left_files = _read_images(self.dir / "left_images.txt")
        right_ids, right_times, self.right_files = _read_images(self.dir / "right_images.txt")

        if not (np.array_equal(self.ids, right_ids) and np.array_equal(self.times, right_times)):
            raise ValueError(f"{name}: left and right frames differ")
        
        gt = np.loadtxt(self.dir / "groundtruth.txt")

        self.gt_times, self.gt_t, self.gt_q = gt[:, 0], gt[:, 1:4], gt[:, 4:8]
        self.calib = stereo_from_sequence(root, name)

    def __len__(self):
        return len(self.ids)

    def frames(self, undistort=False):
        """Yield (i, left, right, gt). undistort=True is for visual checks of the calibration;
        keypoints should be detected on raw images and passed to calib.*.undistort_points."""
        for i, time in enumerate(self.times):
            left = cv2.imread(str(self.dir / self.left_files[i]), cv2.IMREAD_GRAYSCALE)
            right = cv2.imread(str(self.dir / self.right_files[i]), cv2.IMREAD_GRAYSCALE)
            if left is None or right is None:
                raise FileNotFoundError(f"{self.name}: missing image for frame {i}")
            if undistort:
                left = self.calib.left.undistort_image(left)
                right = self.calib.right.undistort_image(right)
            gt = None
            if self.gt_times[0] <= time <= self.gt_times[-1]:
                k = min(np.searchsorted(self.gt_times, time, side="right"), len(self.gt_times) - 1)
                w = (time - self.gt_times[k - 1]) / (self.gt_times[k] - self.gt_times[k - 1])
                t = (1 - w) * self.gt_t[k - 1] + w * self.gt_t[k]
                R = Slerp([0, 1], Rotation.from_quat(self.gt_q[k - 1 : k + 1]))(w).as_matrix()
                gt = R, t
            yield i, left, right, gt
