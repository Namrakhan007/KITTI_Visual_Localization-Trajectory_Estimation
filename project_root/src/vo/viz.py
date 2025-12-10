"""Visualization utilities for trajectory plotting."""
import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def plot_trajectory_comparison(poses_est, poses_smooth, poses_pgo, out_file=None):
    """
    Plot 2D trajectory comparison (X-Z top view) for raw VO, sliding window, and PGO.
    
    Args:
        poses_est: List of (R, t) tuples from raw visual odometry
        poses_smooth: List of (R, t) tuples from sliding window smoothing
        poses_pgo: List of (R, t) tuples from pose graph optimization
        out_file: Output file path to save the plot
    """
    # Extract positions
    pos_est = np.array([p[1].flatten() for p in poses_est])
    pos_smooth = np.array([p[1].flatten() for p in poses_smooth])
    pos_pgo = np.array([p[1].flatten() for p in poses_pgo])
    
    # Print statistics
    print("\n=== Trajectory Statistics ===")
    print(f"Raw VO:  End={pos_est[-1]}")
    print(f"Smooth:  End={pos_smooth[-1]}")
    print(f"PGO:     End={pos_pgo[-1]}")
    if len(pos_est) > 1:
        print(f"Diff (Raw vs Smooth): {np.linalg.norm(pos_est[-1] - pos_smooth[-1]):.3f}m")
        print(f"Diff (Raw vs PGO):    {np.linalg.norm(pos_est[-1] - pos_pgo[-1]):.3f}m")
    
    plt.figure(figsize=(14, 10))
    
    # Plot trajectories with distinct styles
    plt.plot(pos_pgo[:, 0], pos_pgo[:, 2], 'b-', linewidth=1, alpha=0.6, 
             label='Pose Graph Optimization', zorder=1)
    plt.plot(pos_smooth[:, 0], pos_smooth[:, 2], 'g--', linewidth=1, alpha=0.6, 
             label='Sliding Window', zorder=2)
    plt.plot(pos_est[:, 0], pos_est[:, 2], 'r--', linewidth=1, alpha=0.6, 
             label='Raw VO', marker='o', markersize=3, 
             markevery=max(1, len(pos_est)//20), zorder=3)
    
    # Mark start/end
    plt.plot(pos_est[0, 0], pos_est[0, 2], 'ko', markersize=12, label='Start', zorder=4)
    plt.plot(pos_est[-1, 0], pos_est[-1, 2], 'ks', markersize=12, label='End', zorder=4)
    
    plt.xlabel('X (m)', fontsize=13, fontweight='bold')
    plt.ylabel('Z (m)', fontsize=13, fontweight='bold')
    plt.title('Vehicle Trajectory Comparison (Top View)', fontsize=15, fontweight='bold')
    plt.legend(fontsize=11, loc='best')
    plt.axis('equal')
    plt.grid(True, alpha=0.3, linestyle=':')
    
    if out_file:
        os.makedirs(os.path.dirname(out_file), exist_ok=True)
        plt.savefig(out_file, dpi=150, bbox_inches='tight')
        print(f"2D trajectory plot saved to {out_file}")
    plt.close()


def plot_trajectory_3d(poses_est, poses_smooth, poses_pgo, out_file=None):
    """
    Plot 3D trajectory comparison for raw VO, sliding window, and PGO.
    
    Args:
        poses_est: List of (R, t) tuples from raw visual odometry
        poses_smooth: List of (R, t) tuples from sliding window smoothing
        poses_pgo: List of (R, t) tuples from pose graph optimization
        out_file: Output file path to save the plot
    """
    # Extract positions
    pos_est = np.array([p[1].flatten() for p in poses_est])
    pos_smooth = np.array([p[1].flatten() for p in poses_smooth])
    pos_pgo = np.array([p[1].flatten() for p in poses_pgo])
    
    fig = plt.figure(figsize=(15, 11))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot trajectories with distinct styles
    ax.plot(pos_pgo[:, 0], pos_pgo[:, 2], pos_pgo[:, 1], 
            'b-', linewidth=1, alpha=0.6, label='Pose Graph Optimization')
    ax.plot(pos_smooth[:, 0], pos_smooth[:, 2], pos_smooth[:, 1], 
            'g--', linewidth=1, alpha=0.6, label='Sliding Window')
    ax.plot(pos_est[:, 0], pos_est[:, 2], pos_est[:, 1], 
            'r--', linewidth=1, alpha=0.6, label='Raw VO', 
            marker='o', markersize=3, markevery=max(1, len(pos_est)//20))
    
    # Mark start/end
    ax.scatter(pos_est[0, 0], pos_est[0, 2], pos_est[0, 1], 
               c='black', s=150, marker='o', label='Start', edgecolors='white', linewidths=2)
    ax.scatter(pos_est[-1, 0], pos_est[-1, 2], pos_est[-1, 1], 
               c='black', s=150, marker='s', label='End', edgecolors='white', linewidths=2)
    
    ax.set_xlabel('X (m)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Z (m)', fontsize=12, fontweight='bold')
    ax.set_zlabel('Y (m) - Height', fontsize=12, fontweight='bold')
    ax.set_title('3D Vehicle Trajectory Comparison', fontsize=15, fontweight='bold')
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3)
    
    # Equal aspect ratio
    ranges = [pos_pgo[:, 0].ptp(), pos_pgo[:, 2].ptp(), pos_pgo[:, 1].ptp()]
    max_range = max(ranges) / 2.0
    mid = [pos_pgo[:, 0].mean(), pos_pgo[:, 2].mean(), pos_pgo[:, 1].mean()]
    
    ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
    ax.set_zlim(mid[2] - max_range, mid[2] + max_range)
    
    if out_file:
        os.makedirs(os.path.dirname(out_file), exist_ok=True)
        plt.savefig(out_file, dpi=150, bbox_inches='tight')
        print(f"3D trajectory plot saved to {out_file}")
    plt.close()
