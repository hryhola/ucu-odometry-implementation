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

        # pair by time, not by row: some sequences have a shifted file or a wrong timestamp
        dt = np.abs(self.times[:, None] - right_times[None, :])
        right = dt.argmin(axis=1)
        left = np.flatnonzero(dt[np.arange(len(right)), right] < 0.02)  # frames come every ~33 ms
        right = right[left]
        if len(left) == 0:
            raise ValueError(f"{name}: no left and right frames with matching timestamps")
        # the right timestamp is the correct one in indoor_45_2, frame 1960
        self.ids, self.times = self.ids[left], right_times[right]
        self.left_files = [self.left_files[k] for k in left]
        self.right_files = [self.right_files[k] for k in right]
        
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
