# Stereo Visual Odometry for Autonomous Driving

## Overview
This project implements a robust stereo visual odometry system designed for autonomous driving applications. Tested on the KITTI Vision Benchmark Suite, the system estimates vehicle trajectory by tracking visual features across synchronized stereo image pairs. It incorporates a multi-stage pipeline including robust pose estimation, local trajectory smoothing, and global pose graph optimization to achieve accurate and consistent localization.

## Features
- **Stereo Feature Tracking**: Robust detection and matching of ORB features across stereo pairs and consecutive frames.
- **Geometric Pose Estimation**: Perspective-n-Point (PnP) solver with RANSAC outlier rejection for reliable frame-to-frame motion estimation.
- **Trajectory Smoothing**: Sliding window optimization that enforces motion continuity constraints to reduce high-frequency noise and jitter.
- **Global Optimization**: Pose Graph Optimization (PGO) backend using SciPy nonlinear least-squares to correct accumulated drift and ensure global trajectory consistency.
- **Visualization & Analysis**: Comprehensive tools for generating 2D/3D trajectory plots and statistical comparisons.

## Prerequisites
- Python 3.8 or higher
- KITTI Dataset (Raw Data)
  - Synced+Rectified data (`2011_09_26_drive_0051_sync`)
  - Calibration files (`2011_09_26_calib`)

## Installation

1. **Navigate to the project root directory:**
   ```bash
   cd project_root
   ```

2. **Install the required Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

The system is executed via the `run_kitti.py` script. You must provide the paths to the specific KITTI sequence and the corresponding calibration data.

### Basic Command
```bash
python scripts/run_kitti.py --kitti_dir <path_to_sequence_folder> --calib <path_to_calibration>
```

### Arguments
- `--kitti_dir`: **(Required)** Absolute path to the synchronized KITTI sequence folder (must contain `image_00`, `image_01` subfolders).
- `--calib`: **(Required)** Path to the calibration folder containing `calib_cam_to_cam.txt` or the full path to the file itself.
- `--start`: (Optional) Frame index to start processing from (default: 0).
- `--end`: (Optional) Frame index to stop processing at (default: -1, processes all frames).

### Example Run
Assuming your data is located at `C:\SEM_3\AutonomousDriving\Project\`:

```powershell
# Windows PowerShell
$env:PYTHONPATH = "$PWD\src"
python scripts/run_kitti.py --kitti_dir "C:\SEM_3\AutonomousDriving\Project\2011_09_26_drive_0051_sync" --calib "C:\SEM_3\AutonomousDriving\Project\2011_09_26_calib"
```

## Output

Upon successful execution, the system generates the following outputs in the `results/` directory:

- **Trajectory Files** (KITTI format: 3×4 pose matrix per line):
  - `traj_est.txt`: Raw visual odometry trajectory.
  - `traj_smooth.txt`: Locally smoothed trajectory.
  - `traj_pgo.txt`: Globally optimized trajectory (PGO).

- **Visualizations** (`results/figs/`):
  - `trajectory_2d.png`: Top-down comparison of raw, smoothed, and optimized paths.
  - `trajectory_3d.png`: 3D visualization of the vehicle's path.

## Project Structure

```
project_root/
├── pyproject.toml         # Project configuration
├── requirements.txt       # Python dependencies
├── src/
│   └── vo/                # Visual Odometry package
│       ├── __init__.py
│       ├── camera.py      # Camera model
│       ├── estimator.py   # Main VO pipeline
│       ├── feature.py     # Feature tracking
│       ├── frame.py       # Frame data structure
│       ├── geometry.py    # Geometric utils
│       ├── io_kitti.py    # Dataset loader
│       ├── optimizer.py   # Optimization interfaces
│       ├── pnp.py         # PnP solver
│       ├── pose_graph.py  # PGO implementation
│       ├── smoothing.py   # Trajectory smoother
│       └── viz.py         # Visualization
├── scripts/
│   └── run_kitti.py       # Execution script
├── configs/
│   └── kitti_XX.yaml      # Configuration files
├── results/
│   ├── traj_est.txt       # Raw trajectory
│   ├── traj_smooth.txt    # Smoothed trajectory
│   ├── traj_pgo.txt       # Optimized trajectory
│   └── figs/
│       ├── trajectory_2d.png
│       └── trajectory_3d.png
├── tests/
│   └── test_geometry.py   # Unit tests
└── docs/
    └── README.md          # Documentation
```

## Troubleshooting

- **FileNotFoundError**: Ensure the paths provided to `--kitti_dir` and `--calib` are absolute paths and exist. The `kitti_dir` should be the folder ending in `_sync`.
- **ModuleNotFoundError**: Make sure you are running the script from `project_root` and that the `src` directory is in your `PYTHONPATH`.
