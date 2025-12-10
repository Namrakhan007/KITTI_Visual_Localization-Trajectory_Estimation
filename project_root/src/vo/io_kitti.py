"""
I/O helpers for KITTI RAW dataset (calibration + synced+rectified).
"""

import os
from typing import List, Dict
import numpy as np
import cv2


# ------------------------------------------------------------
# CALIBRATION HELPERS
# ------------------------------------------------------------

def read_calib_cam_to_cam(calib_file: str) -> Dict[str, np.ndarray]:
    """Parse KITTI `calib_cam_to_cam.txt` and return P0–P3 projection matrices."""
    if not os.path.exists(calib_file):
        raise FileNotFoundError(f"Calibration file not found: {calib_file}")

    mats = {}
    with open(calib_file, 'r') as f:
        for line in f:
            if ":" not in line:
                continue
            key, vals = line.split(":", 1)
            vals = vals.strip().split()
            if len(vals) == 12:
                mats[key.strip()] = np.array(vals, dtype=np.float64).reshape(3, 4)

    return mats


def get_stereo_calibration(calib_file: str):
    """Extract stereo intrinsics & baseline from KITTI Raw."""
    cams = read_calib_cam_to_cam(calib_file)

    P2 = cams['P_rect_02']     # left camera
    P3 = cams['P_rect_03']     # right camera

    K_left = P2[:, :3]
    K_right = P3[:, :3]

    # baseline = (Tx_left - Tx_right) / fx
    baseline = (P2[0, 3] - P3[0, 3]) / P2[0, 0]

    return {
        "P2": P2,
        "P3": P3,
        "K_left": K_left,
        "K_right": K_right,
        "baseline": baseline,
    }


# ------------------------------------------------------------
# SEQUENCE HANDLER
# ------------------------------------------------------------

class KittiSequence:
    """Stereo-friendly KITTI RAW loader."""

    def __init__(self, seq_root: str, calib_file: str,
                 left_cam="image_02/data", right_cam="image_03/data",
                 start=0, end=-1):

        self.root = seq_root

        # Construct full paths
        self.left_dir = self._find_data_folder(left_cam)
        self.right_dir = self._find_data_folder(right_cam)

        self.left_imgs = self._load_image_paths(self.left_dir)
        self.right_imgs = self._load_image_paths(self.right_dir)

        assert len(self.left_imgs) == len(self.right_imgs), \
            "Left/right image count mismatch!"

        self.num_frames = len(self.left_imgs)

        if end == -1 or end > self.num_frames:
            end = self.num_frames

        self.start = start
        self.end = end

        self.calib = get_stereo_calibration(calib_file)

    # ------------------------------------------------------------
    def _find_data_folder(self, subfolder: str):
        """Find the subfolder like 'image_02/data' inside sync structure."""
        # 1. Check direct path
        path = os.path.join(self.root, subfolder)
        if os.path.isdir(path):
            return path

        # 2. Check one level deeper (e.g. root/2011_09_26/image_02/data)
        for entry in os.listdir(self.root):
            l1 = os.path.join(self.root, entry)
            if not os.path.isdir(l1): continue
            
            nested = os.path.join(l1, subfolder)
            if os.path.isdir(nested):
                return nested
                
            # 3. Check two levels deeper (e.g. root/2011_09_26/2011_09_26_drive_0015_sync/image_02/data)
            for entry2 in os.listdir(l1):
                l2 = os.path.join(l1, entry2)
                if not os.path.isdir(l2): continue
                
                nested2 = os.path.join(l2, subfolder)
                if os.path.isdir(nested2):
                    return nested2

        raise FileNotFoundError(f"Could not find folder {subfolder} in {self.root} (checked 2 levels deep)")

    # ------------------------------------------------------------
    def _load_image_paths(self, path):
        imgs = sorted([
            os.path.join(path, f) for f in os.listdir(path)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ])
        return imgs

    # ------------------------------------------------------------
    def get_stereo(self, idx):
        """Return (left_img, right_img) for frame idx."""
        if not (self.start <= idx < self.end):
            raise IndexError("Frame index out of range")

        left = cv2.imread(self.left_imgs[idx])
        right = cv2.imread(self.right_imgs[idx])

        return left, right

    # ------------------------------------------------------------
    def __len__(self):
        return self.end - self.start
