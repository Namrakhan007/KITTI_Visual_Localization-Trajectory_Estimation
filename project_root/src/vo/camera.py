"""Camera model and calibration utilities (KITTI)"""

class Camera:
    """Simple pinhole camera wrapper storing intrinsics."""
    def __init__(self, K):
        self.K = K

    def project(self, pts3):
        """Project Nx3 points to 2D using K (no distortion)."""
        import numpy as np
        pts = pts3 @ self.K[:3,:3].T
        return (pts[:, :2] / pts[:, 2:3])
