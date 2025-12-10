"""Feature detection and matching utilities"""
import cv2
import numpy as np

class FeatureTracker:
    def __init__(self, num_features=2000):
        self.orb = cv2.ORB_create(num_features)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    def detect(self, img):
        """Detect keypoints and descriptors in a single image."""
        kps, desc = self.orb.detectAndCompute(img, None)
        if kps is None:
            return [], None
        return kps, desc

    def match(self, desc1, desc2):
        """Match descriptors between two images."""
        if desc1 is None or desc2 is None:
            return []
        matches = self.bf.match(desc1, desc2)
        matches = sorted(matches, key=lambda m: m.distance)
        return matches

    def track_stereo(self, img_left, img_right):
        """
        Detect features in left image and match to right image.
        Returns:
            kps_l: list of keypoints in left image
            kps_r: list of keypoints in right image
            matches: list of DMatch objects
        """
        kp_l, desc_l = self.detect(img_left)
        kp_r, desc_r = self.detect(img_right)
        
        matches = self.match(desc_l, desc_r)
        
        # Filter matches (optional, e.g. by distance or ratio if using knnMatch)
        # For ORB crossCheck=True, matches are already mutual best matches.
        
        return kp_l, desc_l, kp_r, desc_r, matches

def detect_and_compute(img):
    # Legacy wrapper
    tracker = FeatureTracker()
    return tracker.detect(img)

def match_desc(d1, d2):
    # Legacy wrapper
    tracker = FeatureTracker()
    return tracker.match(d1, d2)
