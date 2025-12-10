"""
Pose Graph Optimization using scipy.optimize
Minimizes relative pose constraints across the entire trajectory.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

class PoseGraphOptimizer:
    def __init__(self):
        self.poses = []  # List of (R, t) tuples
        self.edges = []  # List of relative pose constraints (i, j, T_ij, info_matrix)
        
    def add_pose(self, R, t):
        """Add a pose node to the graph."""
        self.poses.append((R.copy(), t.copy()))
        
    def add_edge(self, i, j, T_rel, information=None):
        """
        Add an edge constraint between pose i and pose j.
        T_rel: (R_rel, t_rel) - relative transformation from i to j
        information: 6x6 information matrix (inverse covariance), defaults to identity
        """
        if information is None:
            information = np.eye(6)
        self.edges.append((i, j, T_rel, information))
        
    def build_sequential_edges(self):
        """
        Build edges from sequential odometry (each frame to next frame).
        This creates a chain of relative transformations.
        """
        for i in range(len(self.poses) - 1):
            R_i, t_i = self.poses[i]
            R_j, t_j = self.poses[i+1]
            
            # Compute relative transformation T_i^{-1} * T_j
            R_rel = R_i.T @ R_j
            t_rel = R_i.T @ (t_j - t_i)
            
            # Information matrix (higher weight for rotation)
            info = np.eye(6)
            info[:3, :3] *= 10.0  # Rotation weight
            info[3:, 3:] *= 1.0   # Translation weight
            
            self.add_edge(i, i+1, (R_rel, t_rel), info)
            
    def optimize(self, max_iterations=100):
        """
        Run pose graph optimization using Levenberg-Marquardt.
        Returns optimized list of (R, t) poses.
        """
        if len(self.poses) < 2:
            return self.poses
            
        # Build sequential edges if none exist
        if len(self.edges) == 0:
            self.build_sequential_edges()
            
        # Parameterize poses: [axis_angle (3), translation (3)] for each pose
        # Pose 0 is fixed (anchor), so we optimize poses 1..N
        x0 = self._poses_to_vector()
        
        def residual_fn(x):
            return self._compute_residuals(x)
            
        result = least_squares(
            residual_fn, 
            x0, 
            method='trf',
            max_nfev=max_iterations,
            verbose=0
        )
        
        optimized_poses = self._vector_to_poses(result.x)
        return optimized_poses
        
    def _poses_to_vector(self):
        """Convert poses to optimization vector (6*N parameters, excluding fixed pose 0)."""
        params = []
        for i in range(1, len(self.poses)):  # Skip first pose (anchor)
            R_mat, t = self.poses[i]
            # Convert rotation matrix to axis-angle
            r_vec = R.from_matrix(R_mat).as_rotvec()
            params.extend(r_vec)
            params.extend(t.flatten())
        return np.array(params)
        
    def _vector_to_poses(self, x):
        """Convert optimization vector back to poses."""
        poses = [self.poses[0]]  # Keep first pose fixed
        for i in range(len(self.poses) - 1):
            idx = i * 6
            r_vec = x[idx:idx+3]
            t_vec = x[idx+3:idx+6].reshape(3, 1)
            R_mat = R.from_rotvec(r_vec).as_matrix()
            poses.append((R_mat, t_vec))
        return poses
        
    def _compute_residuals(self, x):
        """
        Compute residuals for all edges in the pose graph.
        Residual for edge (i,j) with measurement T_ij:
            r = log(T_ij^{-1} * T_i^{-1} * T_j)
        Returns a flat array of residuals (6 per edge).
        """
        current_poses = self._vector_to_poses(x)
        residuals = []
        
        for i, j, T_rel_meas, info in self.edges:
            R_i, t_i = current_poses[i]
            R_j, t_j = current_poses[j]
            R_rel_meas, t_rel_meas = T_rel_meas
            
            # Predicted relative transform: T_i^{-1} * T_j
            R_rel_pred = R_i.T @ R_j
            t_rel_pred = R_i.T @ (t_j - t_i)
            
            # Error: T_rel_meas^{-1} * T_rel_pred
            R_err = R_rel_meas.T @ R_rel_pred
            t_err = R_rel_meas.T @ (t_rel_pred - t_rel_meas)
            
            # Convert rotation error to axis-angle (small angle approximation)
            r_err = R.from_matrix(R_err).as_rotvec()
            
            # Combine rotation and translation errors
            err_vec = np.concatenate([r_err, t_err.flatten()])
            
            # Weight by information matrix (sqrt for least squares)
            weighted_err = np.sqrt(info) @ err_vec
            residuals.extend(weighted_err)
            
        return np.array(residuals)
