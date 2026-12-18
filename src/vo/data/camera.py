"""Fisheye stereo cameras: loads the dataset calibration and undistorts points."""

import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np
import yaml

from vo.datatypes import StereoCalibration


@dataclass(frozen=True)
class FisheyeCamera:
    """Pinhole camera with equidistant (fisheye) distortion."""

    K: np.ndarray  # (3,3)
    D: np.ndarray  # (4,)
    resolution: tuple[int, int]  # (width, height)

    @classmethod
    def from_yaml(cls, path, cam):
        """cam = 'cam0' (left) or 'cam1' (right)."""
        data = yaml.safe_load(Path(path).read_text())[cam]
        if (data["camera_model"], data["distortion_model"]) != ("pinhole", "equidistant"):
            raise ValueError(f"{path}: {cam} is not a pinhole-equidistant camera")
        fx, fy, cx, cy = data["intrinsics"]
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)
        return cls(K, np.array(data["distortion_coeffs"], dtype=float), tuple(data["resolution"]))

    def undistort_points(self, pts_px):
        """(N,2) distorted pixels -> (N,2) calibrated (normalized) coordinates."""
        pts = np.asarray(pts_px, dtype=float).reshape(-1, 1, 2)
        if len(pts) == 0:
            return np.empty((0, 2))
        return cv2.fisheye.undistortPoints(pts, self.K, self.D).reshape(-1, 2)

    @cached_property
    def _undistort_maps(self):
        return cv2.fisheye.initUndistortRectifyMap(
            self.K, self.D, np.eye(3), self.K, self.resolution, cv2.CV_16SC2
        )

    def undistort_image(self, image):
        """Undistorted image with the same K and size (for visual checks; not stereo-rectified)."""
        return cv2.remap(image, *self._undistort_maps, interpolation=cv2.INTER_LINEAR)


def calibration_file(data_root, sequence_name):
    """Camera-only camchain file, e.g. indoor_forward_5 -> indoor_forward_calib_snapdragon."""
    base = re.sub(r"_\d+$", "", sequence_name)  # drop the sequence number
    folder = Path(data_root) / f"{base}_calib_snapdragon"
    # the folder is nested twice in some downloads and once in others
    found = list(folder.rglob(f"camchain-..{folder.name}_cam.yaml"))
    if len(found) != 1:
        raise FileNotFoundError(f"{sequence_name}: expected one camera calibration in {folder}, found {len(found)}")
    return found[0]


def stereo_from_sequence(data_root, sequence_name):
    path = calibration_file(data_root, sequence_name)
    T = np.array(yaml.safe_load(path.read_text())["cam1"]["T_cn_cnm1"], dtype=float)  # cam0 -> cam1
    return StereoCalibration(
        left=FisheyeCamera.from_yaml(path, "cam0"),
        right=FisheyeCamera.from_yaml(path, "cam1"),
        R_s=T[:3, :3],
        t_s=T[:3, 3],
    )


def left_camera_from_imu(data_root, sequence_name):
    """T_cam_imu (4,4) of the left camera: maps points from the IMU frame to the left camera frame."""
    folder = calibration_file(data_root, sequence_name).parent
    found = list(folder.glob(f"camchain-imucam-..{folder.name}_imu.yaml"))
    if len(found) != 1:
        raise FileNotFoundError(f"{sequence_name}: expected one camera-IMU calibration in {folder}, found {len(found)}")
    return np.array(yaml.safe_load(found[0].read_text())["cam0"]["T_cam_imu"], dtype=float)
