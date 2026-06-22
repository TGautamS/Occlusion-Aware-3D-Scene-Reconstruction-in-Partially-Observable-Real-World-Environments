#!/usr/bin/env bash
# Helper for running the OCC3D ROS2 publisher with ROS Humble's system Python.
# The main OCC3D venv may use Python 3.11, while ROS Humble rclpy is usually
# built for system Python 3.10. This wrapper avoids the Python ABI mismatch.

set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ROS_DISTRO_NAME="${ROS_DISTRO:-humble}"
ROS_SETUP="/opt/ros/${ROS_DISTRO_NAME}/setup.bash"
PYTHON_BIN="${OCC3D_ROS_PYTHON:-/usr/bin/python3}"

if [[ ! -f "${ROS_SETUP}" ]]; then
  echo "ERROR: ROS setup file not found: ${ROS_SETUP}" >&2
  exit 2
fi

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "ERROR: Python executable not found: ${PYTHON_BIN}" >&2
  exit 2
fi

# ROS setup scripts may read unset AMENT_* variables, so this helper intentionally
# avoids `set -u` while sourcing ROS.
source "${ROS_SETUP}"

echo "[OCC3D ROS2] ROS distro : ${ROS_DISTRO_NAME}"
echo "[OCC3D ROS2] Python    : ${PYTHON_BIN}"
"${PYTHON_BIN}" -c 'import sys; print("[OCC3D ROS2] Version   :", sys.version.split()[0])'

"${PYTHON_BIN}" -c 'import numpy, rclpy; from nav_msgs.msg import OccupancyGrid, Path; from geometry_msgs.msg import PoseStamped; print("[OCC3D ROS2] Import check passed")'

exec "${PYTHON_BIN}" "${REPO_ROOT}/ros2_nav2/publish_occ3d_costmap.py" "$@"
