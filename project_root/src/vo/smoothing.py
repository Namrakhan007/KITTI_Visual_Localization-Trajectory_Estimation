"""Trajectory smoothing utilities with adaptive smoothing."""
import numpy as np
from scipy.optimize import least_squares

class SlidingWindowSmoother:
    def __init__(self, window_size=10, accel_threshold=0.5, jitter_threshold=0.1):
        self.window_size = window_size
        self.poses = [] # List of (R, t) tuples
        self.accel_threshold = accel_threshold  # Threshold to trigger smoothing
        self.jitter_threshold = jitter_threshold  # High-frequency noise threshold
        
    def add_pose(self, R, t):
        self.poses.append((R, t))

    def _compute_acceleration(self, traj):
        """Compute acceleration magnitude across the trajectory."""
        if len(traj) < 3:
            return 0.0
        vel = traj[1:] - traj[:-1]
        acc = vel[1:] - vel[:-1]
        return np.mean(np.linalg.norm(acc, axis=1))
        
    def _compute_jitter(self, traj):
        """Compute high-frequency jitter using velocity changes."""
        if len(traj) < 3:
            return 0.0
        vel = traj[1:] - traj[:-1]
        vel_changes = np.abs(vel[1:] - vel[:-1])
        return np.mean(np.linalg.norm(vel_changes, axis=1))

    def smooth(self):
        """
        Adaptive smoothing: Only smooth when significant jitter or acceleration detected.
        This avoids over-smoothing in stable trajectory segments.
        """
        if len(self.poses) < 3:
            return self.poses

        # Extract trajectory positions
        traj = np.array([p[1].flatten() for p in self.poses])
        
        # Analyze the last window for dynamic decision
        start_idx = max(0, len(traj) - self.window_size)
        window_traj = traj[start_idx:].copy()
        
        if len(window_traj) < 3:
            return self.poses
            
        # Compute motion characteristics
        accel = self._compute_acceleration(window_traj)
        jitter = self._compute_jitter(window_traj)
        
        # Adaptive decision: only smooth if motion is jerky or noisy
        needs_smoothing = (accel > self.accel_threshold) or (jitter > self.jitter_threshold)
        
        # Debug output
        if len(self.poses) % 50 == 0 or needs_smoothing:
            status = "ACTIVE" if needs_smoothing else "Skipping"
            print(f"  [Smoothing] {status} at frame {len(self.poses)} - accel={accel:.4f} vs {self.accel_threshold:.2f}, jitter={jitter:.4f} vs {self.jitter_threshold:.2f}")
        
        if not needs_smoothing:
            # Trajectory is already smooth, skip optimization
            return self.poses
        
        # Apply smoothing with adaptive weight
        # Higher acceleration → stronger smoothing
        smooth_weight = min(20.0, 10.0 * (1 + accel / self.accel_threshold))

        def objective(x):
            x = x.reshape(-1, 3)
            # Data term: stay close to original estimates
            err_data = x - window_traj
            # Smoothness term: minimize 2nd derivative (acceleration)
            if len(x) > 2:
                vel = x[1:] - x[:-1]
                acc_vec = vel[1:] - vel[:-1]
                err_smooth = acc_vec * smooth_weight
                return np.hstack((err_data.flatten(), err_smooth.flatten()))
            return err_data.flatten()

        x0 = window_traj.flatten()
        res = least_squares(objective, x0, max_nfev=50)
        optimized_window = res.x.reshape(-1, 3)
        
        # Update stored poses with smoothed positions
        for i, idx in enumerate(range(start_idx, len(self.poses))):
            self.poses[idx] = (self.poses[idx][0], optimized_window[i].reshape(3,1))
            
        return self.poses
