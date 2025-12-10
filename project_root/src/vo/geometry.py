"""Geometry helpers: essential math operations"""
import numpy as np

def skew(v):
    x, y, z = v
    return np.array([[0, -z, y],[z, 0, -x],[-y, x, 0]])

def rodrigues(r):
    from scipy.linalg import expm
    return expm(skew(r))

def triangulate_points(P1, P2, pts1, pts2):
    """
    Triangulate 3D points from two projection matrices and corresponding 2D points.
    pts1, pts2: (N, 2) arrays
    Returns: (N, 3) array of 3D points in homogeneous coordinates (or Euclidean if normalized)
    """
    import cv2
    # cv2.triangulatePoints returns 4xN array of homogeneous coords
    pts4d = cv2.triangulatePoints(P1, P2, pts1.T, pts2.T)
    # Convert to Euclidean (x,y,z) by dividing by w
    pts3d = pts4d[:3, :] / pts4d[3, :]
    return pts3d.T
