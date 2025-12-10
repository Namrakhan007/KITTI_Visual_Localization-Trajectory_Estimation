"""Entry point to run visual localization on KITTI sequences."""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

# Add project src to PYTHONPATH
proj_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(proj_root / "src"))

from vo.io_kitti import KittiSequence
from vo.estimator import StereoEstimator
from vo.smoothing import SlidingWindowSmoother
from vo.pose_graph import PoseGraphOptimizer
from vo.viz import plot_trajectory_comparison, plot_trajectory_3d


def _resolve_calib_path(calib_arg):
    """Resolve calibration file path from argument."""
    if calib_arg is None:
        raise ValueError("Please provide --calib (file or folder containing calib_cam_to_cam.txt)")
    if os.path.isdir(calib_arg):
        candidate = os.path.join(calib_arg, "calib_cam_to_cam.txt")
        if os.path.exists(candidate):
            return candidate
        raise FileNotFoundError(f"Calibration file not found in folder: {calib_arg}")
    if os.path.isfile(calib_arg):
        return calib_arg
    raise FileNotFoundError(f"Calibration path does not exist: {calib_arg}")


def main():
    parser = argparse.ArgumentParser(description="Run stereo visual odometry on KITTI sequences")
    parser.add_argument('--kitti_dir', required=True, help="Path to synced KITTI sequence")
    parser.add_argument('--calib', required=True, help="Path to calibration folder or file")
    parser.add_argument('--start', type=int, default=0, help="Start frame index")
    parser.add_argument('--end', type=int, default=-1, help="End frame index")
    args = parser.parse_args()

    # Load dataset
    calib_file = _resolve_calib_path(args.calib)
    print(f'Loading KITTI sequence from: {args.kitti_dir}')
    print(f'Using calibration file: {calib_file}')
    
    seq = KittiSequence(args.kitti_dir, calib_file, start=args.start, end=args.end)
    calib = seq.calib
    
    print(f"Found {len(seq)} stereo frames")
    print(f"Baseline: {calib['baseline']:.4f}m")

    # Initialize pipeline components
    estimator = StereoEstimator(calib["P2"], calib["P3"])
    smoother = SlidingWindowSmoother(window_size=20, accel_threshold=0.05, jitter_threshold=0.01)
    pgo = PoseGraphOptimizer()
    
    poses_est = []
    
    print("\nStarting VO Pipeline...")
    t_start = time.time()
    
    # Main VO loop
    for i in range(len(seq)):
        idx = seq.start + i
        img_l, img_r = seq.get_stereo(idx)
        
        # Estimate pose
        R, t = estimator.estimate(img_l, img_r)
        
        # Add to smoother and PGO
        smoother.add_pose(R, t)
        pgo.add_pose(R, t)
        poses_est.append((R, t))
        
        if i % 20 == 0:
            print(f"Processed frame {i}/{len(seq)} | Pos: {t.flatten()}")
    
    print(f"\nFinished VO in {time.time() - t_start:.2f}s")
    
    # Smoothing and optimization
    print("Running sliding window smoothing...")
    poses_smooth = smoother.smooth()
    
    print("Running pose graph optimization (PGO)...")
    t_pgo = time.time()
    poses_pgo = pgo.optimize(max_iterations=100)
    print(f"PGO completed in {time.time() - t_pgo:.2f}s")
    
    # Save trajectories
    out_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    os.makedirs(out_dir, exist_ok=True)
    
    for name, poses in [("traj_est.txt", poses_est), 
                         ("traj_smooth.txt", poses_smooth), 
                         ("traj_pgo.txt", poses_pgo)]:
        path = os.path.join(out_dir, name)
        with open(path, 'w') as f:
            for R, t in poses:
                T = np.hstack((R, t))
                f.write(" ".join(map(str, T.flatten())) + "\n")
    
    print(f"Saved trajectories to {out_dir}")
    
    # Generate plots
    plot_file_2d = os.path.join(out_dir, "figs", "trajectory_2d.png")
    plot_file_3d = os.path.join(out_dir, "figs", "trajectory_3d.png")
    
    plot_trajectory_comparison(poses_est, poses_smooth, poses_pgo, plot_file_2d)
    plot_trajectory_3d(poses_est, poses_smooth, poses_pgo, plot_file_3d)


if __name__ == '__main__':
    main()


