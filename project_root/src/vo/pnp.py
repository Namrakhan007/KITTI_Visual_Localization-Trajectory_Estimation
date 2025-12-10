"""PnP solver wrapper using OpenCV"""
import numpy as np

def solve_pnp(object_points, image_points, K):
    import cv2
    success, rvec, tvec = cv2.solvePnP(np.asarray(object_points, dtype=float),
                                       np.asarray(image_points, dtype=float),
                                       K, None, flags=cv2.SOLVEPNP_ITERATIVE)
    return success, rvec, tvec
