"""
Stereo Visual Odometry Estimator
"""
import numpy as np
import cv2
from vo.feature import FeatureTracker
from vo.geometry import triangulate_points

class StereoEstimator:
    def __init__(self, P_left, P_right):
        self.P_left = P_left
        self.P_right = P_right
        self.tracker = FeatureTracker(num_features=2000)
        
        # State
        self.prev_img = None
        self.prev_kps = None
        self.prev_desc = None
        self.prev_pts3d = None  # 3D points in prev camera frame
        
        # Current pose (world to camera)
        self.cur_R = np.eye(3)
        self.cur_t = np.zeros((3, 1))

    def estimate(self, img_left, img_right):
        """
        Process a new stereo pair.
        Returns: R, t (pose of current frame relative to the FIRST frame, i.e. global pose)
        """
        # 1. Feature Detection & Stereo Matching for Current Frame
        kp_l, desc_l, kp_r, desc_r, matches_stereo = self.tracker.track_stereo(img_left, img_right)
        
        # Extract matched points for triangulation
        pts_l = np.float32([kp_l[m.queryIdx].pt for m in matches_stereo])
        pts_r = np.float32([kp_r[m.trainIdx].pt for m in matches_stereo])
        
        # Triangulate to get 3D points in current camera frame
        # Note: These are X_curr
        pts3d_curr = triangulate_points(self.P_left, self.P_right, pts_l, pts_r)
        
        # If this is the first frame, initialize
        if self.prev_img is None:
            self.prev_img = img_left
            self.prev_kps = kp_l
            self.prev_desc = desc_l
            self.prev_pts3d = pts3d_curr
            # Keep track of which descriptor corresponds to which 3D point
            # We need a way to associate prev_desc with prev_pts3d.
            # The matches_stereo list maps queryIdx (left desc index) to 3D point index.
            
            # Let's build a clean list of (desc, point3d) for the previous frame
            # We only keep features that were successfully stereo-matched
            self.ref_desc = []
            self.ref_pts3d = []
            for i, m in enumerate(matches_stereo):
                self.ref_desc.append(desc_l[m.queryIdx])
                self.ref_pts3d.append(pts3d_curr[i])
            self.ref_desc = np.array(self.ref_desc)
            self.ref_pts3d = np.array(self.ref_pts3d)
            
            return self.cur_R, self.cur_t

        # 2. Temporal Matching (Prev Left -> Curr Left)
        # We match the descriptors we saved from the previous frame (which have known 3D positions)
        # to the descriptors we just found in the current left image.
        matches_temporal = self.tracker.match(self.ref_desc, desc_l)
        
        # 3. PnP (Solve for Pose)
        object_points = []
        image_points = []
        
        for m in matches_temporal:
            # queryIdx is index in self.ref_desc (which corresponds to self.ref_pts3d)
            # trainIdx is index in desc_l (current frame keypoints)
            p3d = self.ref_pts3d[m.queryIdx]
            p2d = kp_l[m.trainIdx].pt
            
            object_points.append(p3d)
            image_points.append(p2d)
            
        object_points = np.array(object_points)
        image_points = np.array(image_points)
        
        if len(object_points) < 5:
            print("Not enough matches for PnP!")
            return self.cur_R, self.cur_t
            
        # Solve PnP
        # K is the left camera intrinsics (P_left = K[I|0])
        K = self.P_left[:, :3]
        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            object_points, image_points, K, None,
            iterationsCount=100, reprojectionError=2.0, confidence=0.99
        )
        
        if success and len(inliers) > 10:
            R, _ = cv2.Rodrigues(rvec)
            t = tvec.reshape(3, 1)
            
            # PnP gives us T_cam_world: the pose of the world frame in camera coordinates
            # X_cam = R * X_world + t
            # We want to find the camera pose in world frame: T_world_cam
            
            # The camera moved from previous position to current position
            # Current camera sees world points, so we invert to get camera motion
            R_cam_world = R
            t_cam_world = t
            
            # Invert: world_to_cam -> cam_to_world
            R_world_cam = R_cam_world.T
            t_world_cam = -R_cam_world.T @ t_cam_world
            
            # This is the current camera pose in the reference (previous) frame
            # Now accumulate with the global trajectory
            self.cur_R = R_world_cam @ self.cur_R
            self.cur_t = R_world_cam @ self.cur_t + t_world_cam
            
        # 4. Update Reference for Next Frame
        # Keep 3D points in the current camera frame (not world frame)
        # This prevents error accumulation from coordinate transformations
        new_ref_desc = []
        new_ref_pts3d = []
        
        # We only keep features that were stereo-matched in the current frame
        # matches_stereo maps queryIdx (desc_l index) to 3D point index in pts3d_curr
        for i, m in enumerate(matches_stereo):
            # Only keep points that are reasonable (not too far)
            pt = pts3d_curr[i]
            if np.linalg.norm(pt) < 100:  # Filter outliers (points > 100m)
                new_ref_desc.append(desc_l[m.queryIdx])
                new_ref_pts3d.append(pt)
            
        self.ref_desc = np.array(new_ref_desc) if new_ref_desc else np.array([])
        self.ref_pts3d = np.array(new_ref_pts3d) if new_ref_pts3d else np.array([])
        
        self.prev_img = img_left
        
        return self.cur_R, self.cur_t
