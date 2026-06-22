#!/usr/bin/env python3
"""
ROS 2 / Nav2 bridge for OCC3D 2.5D occupancy grids.

This script does not change the OCC3D reconstruction pipeline. It reads an
existing grid produced by:

    outputs/geometry_sparse_stride10/<scene_id>/occupancy/grid_2p5d.npz

and publishes ROS 2 topics that can be visualized in RViz2 and connected to a
Nav2 map/static layer configuration.

Published topics by default:

    /occ3d/occupancy_grid   nav_msgs/msg/OccupancyGrid
        free=0, occupied=100, occluded/unknown=-1

    /occ3d/risk_costmap     nav_msgs/msg/OccupancyGrid
        free=0, occupied=100, occluded/unknown=<occluded-risk-value>

    /occ3d/risky_path       nav_msgs/msg/Path, if navigation_paths.npz exists
    /occ3d/naive_path       nav_msgs/msg/Path, if navigation_paths.npz exists

Example:

    source /opt/ros/humble/setup.bash
    python3 ros2_nav2/publish_occ3d_costmap.py \
        --scene-id scene0084_00 \
        --output-root outputs/geometry_sparse_stride10

For a one-shot smoke check:

    python3 ros2_nav2/publish_occ3d_costmap.py \
        --scene-id scene0084_00 \
        --publish-once \
        --hold-sec 3
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import OccupancyGrid, Path as RosPathMsg
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
except ImportError as exc:  # Allows a clean error message on non-ROS machines.
    rclpy = None
    PoseStamped = None
    OccupancyGrid = None
    RosPathMsg = None
    Node = object
    DurabilityPolicy = None
    HistoryPolicy = None
    QoSProfile = None
    ReliabilityPolicy = None
    ROS_IMPORT_ERROR = exc
else:
    ROS_IMPORT_ERROR = None


STATE_FREE = 0
STATE_OCCUPIED = 1
STATE_OCCLUDED = 2


@dataclass(frozen=True)
class Grid2p5D:
    """Container for the OCC3D 2.5D grid and map metadata."""

    state_xy: np.ndarray
    origin_xy: np.ndarray
    resolution: float
    path: Path

    @property
    def width(self) -> int:
        return int(self.state_xy.shape[0])

    @property
    def height(self) -> int:
        return int(self.state_xy.shape[1])


def resolve_grid_path(scene_id: str | None, output_root: Path, grid_file: Path | None) -> Path:
    if grid_file is not None:
        return grid_file.expanduser().resolve()

    if not scene_id:
        raise ValueError("Provide --scene-id or --grid-file.")

    return (output_root / scene_id / "occupancy" / "grid_2p5d.npz").resolve()


def resolve_navigation_path(
    scene_id: str | None,
    output_root: Path,
    navigation_file: Path | None,
) -> Path | None:
    if navigation_file is not None:
        return navigation_file.expanduser().resolve()

    if not scene_id:
        return None

    return (output_root / scene_id / "navigation" / "navigation_paths.npz").resolve()


def load_grid_2p5d(path: Path) -> Grid2p5D:
    """Load OCC3D grid_2p5d.npz in either the new or legacy key format."""
    if not path.exists():
        raise FileNotFoundError(f"2.5D grid file not found: {path}")

    data = np.load(path)
    keys = set(data.files)

    if "state" in keys:
        state = data["state"]
    elif "grid" in keys:
        state = data["grid"]
    else:
        raise KeyError(f"{path} must contain either 'state' or 'grid'. Found: {sorted(keys)}")

    state = np.asarray(state, dtype=np.uint8)
    if state.ndim != 2:
        raise ValueError(f"Expected a 2D state grid, got shape {state.shape} in {path}")

    bad = ~np.isin(state, [STATE_FREE, STATE_OCCUPIED, STATE_OCCLUDED])
    if bool(bad.any()):
        values = np.unique(state[bad])
        raise ValueError(f"Grid contains unsupported state values {values.tolist()} in {path}")

    if "origin_xy" in keys:
        origin_xy = np.asarray(data["origin_xy"], dtype=np.float32).reshape(-1)[:2]
    elif "origin" in keys:
        origin_xy = np.asarray(data["origin"], dtype=np.float32).reshape(-1)[:2]
    else:
        origin_xy = np.zeros(2, dtype=np.float32)

    if origin_xy.shape[0] != 2:
        raise ValueError(f"Invalid origin_xy shape in {path}: {origin_xy.shape}")

    resolution = float(data["voxel"]) if "voxel" in keys else 0.05
    if not np.isfinite(resolution) or resolution <= 0:
        raise ValueError(f"Invalid map resolution/voxel value in {path}: {resolution}")

    return Grid2p5D(
        state_xy=state,
        origin_xy=origin_xy.astype(np.float32),
        resolution=resolution,
        path=path,
    )


def state_to_occupancy_values(state_xy: np.ndarray) -> np.ndarray:
    """Convert OCC3D states to a standard occupancy map: free, occupied, unknown."""
    out = np.full(state_xy.shape, -1, dtype=np.int16)
    out[state_xy == STATE_FREE] = 0
    out[state_xy == STATE_OCCUPIED] = 100
    out[state_xy == STATE_OCCLUDED] = -1
    return out


def state_to_risk_values(state_xy: np.ndarray, occluded_risk_value: int) -> np.ndarray:
    """Convert OCC3D states to a graded risk map for Nav2/RViz2 visualization."""
    risk = int(np.clip(occluded_risk_value, 0, 99))
    out = np.zeros(state_xy.shape, dtype=np.int16)
    out[state_xy == STATE_FREE] = 0
    out[state_xy == STATE_OCCUPIED] = 100
    out[state_xy == STATE_OCCLUDED] = risk
    return out


def xy_grid_to_ros_row_major(values_xy: np.ndarray) -> list[int]:
    """
    Convert OCC3D's [x, y] grid layout to ROS OccupancyGrid row-major layout.

    ROS OccupancyGrid data is row-major over y rows and x columns. OCC3D stores
    grid cells as state[x, y], so we transpose before flattening.
    """
    values_xy = np.asarray(values_xy, dtype=np.int16)
    values_xy = np.clip(values_xy, -1, 100)
    return values_xy.T.reshape(-1).astype(np.int8).tolist()


def build_occupancy_grid_msg(
    grid: Grid2p5D,
    values_xy: np.ndarray,
    frame_id: str,
    origin_is_center: bool,
):
    """Create a nav_msgs/msg/OccupancyGrid from OCC3D grid values."""
    msg = OccupancyGrid()
    msg.header.frame_id = frame_id

    msg.info.resolution = float(grid.resolution)
    msg.info.width = int(grid.width)
    msg.info.height = int(grid.height)

    # OCC3D's stored origin is the center of grid cell (0, 0). ROS OccupancyGrid
    # expects the lower-left corner of cell (0, 0). Keep an override for files
    # generated by other pipelines.
    origin_xy = grid.origin_xy.astype(np.float64).copy()
    if origin_is_center:
        origin_xy -= 0.5 * float(grid.resolution)

    msg.info.origin.position.x = float(origin_xy[0])
    msg.info.origin.position.y = float(origin_xy[1])
    msg.info.origin.position.z = 0.0
    msg.info.origin.orientation.x = 0.0
    msg.info.origin.orientation.y = 0.0
    msg.info.origin.orientation.z = 0.0
    msg.info.origin.orientation.w = 1.0

    msg.data = xy_grid_to_ros_row_major(values_xy)
    return msg


def load_navigation_paths(path: Path | None) -> dict[str, np.ndarray]:
    """Load risky/naive path world coordinates from navigation_paths.npz if present."""
    if path is None or not path.exists():
        return {}

    data = np.load(path)
    out: dict[str, np.ndarray] = {}

    for output_name, key in (
        ("risky", "risky_path_world"),
        ("naive", "naive_path_world"),
    ):
        if key not in data.files:
            continue

        points = np.asarray(data[key], dtype=np.float32)
        if points.ndim == 2 and points.shape[1] >= 2 and len(points) > 0:
            out[output_name] = points[:, :2]

    return out


def build_path_msg(points_xy: np.ndarray, frame_id: str):
    msg = RosPathMsg()
    msg.header.frame_id = frame_id

    for x, y in np.asarray(points_xy, dtype=np.float32):
        pose = PoseStamped()
        pose.header.frame_id = frame_id
        pose.pose.position.x = float(x)
        pose.pose.position.y = float(y)
        pose.pose.position.z = 0.0
        pose.pose.orientation.x = 0.0
        pose.pose.orientation.y = 0.0
        pose.pose.orientation.z = 0.0
        pose.pose.orientation.w = 1.0
        msg.poses.append(pose)

    return msg


class Occ3DNav2Publisher(Node):
    """ROS 2 node that publishes OCC3D occupancy and risk maps."""

    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("occ3d_nav2_costmap_publisher")

        output_root = Path(args.output_root).expanduser().resolve()
        grid_path = resolve_grid_path(args.scene_id, output_root, args.grid_file)
        navigation_path = resolve_navigation_path(args.scene_id, output_root, args.navigation_file)

        self.grid = load_grid_2p5d(grid_path)
        self.frame_id = args.frame_id

        occupancy_values = state_to_occupancy_values(self.grid.state_xy)
        risk_values = state_to_risk_values(self.grid.state_xy, args.occluded_risk_value)

        self.occupancy_msg = build_occupancy_grid_msg(
            grid=self.grid,
            values_xy=occupancy_values,
            frame_id=args.frame_id,
            origin_is_center=not args.origin_is_corner,
        )
        self.risk_msg = build_occupancy_grid_msg(
            grid=self.grid,
            values_xy=risk_values,
            frame_id=args.frame_id,
            origin_is_center=not args.origin_is_corner,
        )

        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        self.occupancy_pub = self.create_publisher(OccupancyGrid, args.occupancy_topic, qos)
        self.risk_pub = self.create_publisher(OccupancyGrid, args.risk_topic, qos)

        self.path_publishers = {}
        self.path_messages = {}

        if not args.no_paths:
            paths = load_navigation_paths(navigation_path)

            if "risky" in paths:
                self.path_publishers["risky"] = self.create_publisher(
                    RosPathMsg,
                    args.risky_path_topic,
                    qos,
                )
                self.path_messages["risky"] = build_path_msg(paths["risky"], args.frame_id)

            if "naive" in paths:
                self.path_publishers["naive"] = self.create_publisher(
                    RosPathMsg,
                    args.naive_path_topic,
                    qos,
                )
                self.path_messages["naive"] = build_path_msg(paths["naive"], args.frame_id)

        self.get_logger().info(f"Loaded OCC3D grid: {self.grid.path}")
        self.get_logger().info(
            f"Grid size: width={self.grid.width}, height={self.grid.height}, "
            f"resolution={self.grid.resolution:.3f} m"
        )
        self.get_logger().info(f"Publishing occupancy map on: {args.occupancy_topic}")
        self.get_logger().info(f"Publishing risk map on: {args.risk_topic}")

        if self.path_messages:
            for name in sorted(self.path_messages):
                self.get_logger().info(
                    f"Publishing {name} navigation path with "
                    f"{len(self.path_messages[name].poses)} poses"
                )
        elif not args.no_paths:
            self.get_logger().info("No navigation_paths.npz found or no paths stored; path topics skipped.")

        self.timer = self.create_timer(1.0 / float(args.rate_hz), self.publish_all)
        self.publish_all()

    def publish_all(self) -> None:
        stamp = self.get_clock().now().to_msg()

        self.occupancy_msg.header.stamp = stamp
        self.risk_msg.header.stamp = stamp

        self.occupancy_pub.publish(self.occupancy_msg)
        self.risk_pub.publish(self.risk_msg)

        for name, msg in self.path_messages.items():
            msg.header.stamp = stamp
            for pose in msg.poses:
                pose.header.stamp = stamp
            self.path_publishers[name].publish(msg)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Publish OCC3D 2.5D occupancy/costmap outputs as ROS 2 topics."
    )

    parser.add_argument(
        "--scene-id",
        default=None,
        help="Scene id, for example scene0084_00. Required unless --grid-file is supplied.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/geometry_sparse_stride10"),
        help="OCC3D output root. Default: outputs/geometry_sparse_stride10",
    )
    parser.add_argument(
        "--grid-file",
        type=Path,
        default=None,
        help="Optional direct path to grid_2p5d.npz. Overrides --scene-id/--output-root.",
    )
    parser.add_argument(
        "--navigation-file",
        type=Path,
        default=None,
        help="Optional direct path to navigation_paths.npz.",
    )
    parser.add_argument(
        "--frame-id",
        default="map",
        help="Frame id for published maps and paths. Default: map",
    )
    parser.add_argument(
        "--rate-hz",
        type=float,
        default=1.0,
        help="Publish rate. Default: 1 Hz",
    )
    parser.add_argument(
        "--occluded-risk-value",
        type=int,
        default=60,
        help="OccupancyGrid value assigned to occluded cells in /occ3d/risk_costmap. Default: 60",
    )
    parser.add_argument(
        "--occupancy-topic",
        default="/occ3d/occupancy_grid",
        help="Standard occupancy topic. Default: /occ3d/occupancy_grid",
    )
    parser.add_argument(
        "--risk-topic",
        default="/occ3d/risk_costmap",
        help="Risk-aware costmap topic. Default: /occ3d/risk_costmap",
    )
    parser.add_argument(
        "--risky-path-topic",
        default="/occ3d/risky_path",
        help="Risk-aware path topic. Default: /occ3d/risky_path",
    )
    parser.add_argument(
        "--naive-path-topic",
        default="/occ3d/naive_path",
        help="Naive path topic. Default: /occ3d/naive_path",
    )
    parser.add_argument(
        "--no-paths",
        action="store_true",
        help="Do not try to publish navigation path topics.",
    )
    parser.add_argument(
        "--origin-is-corner",
        action="store_true",
        help=(
            "Use this only if the grid origin in grid_2p5d.npz is already the "
            "ROS OccupancyGrid lower-left corner. OCC3D default is cell center."
        ),
    )
    parser.add_argument(
        "--publish-once",
        action="store_true",
        help="Publish once, spin briefly, then exit. Useful for smoke tests.",
    )
    parser.add_argument(
        "--hold-sec",
        type=float,
        default=2.0,
        help="Seconds to keep node alive after --publish-once. Default: 2",
    )

    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.grid_file is None and not args.scene_id:
        raise SystemExit("ERROR: provide --scene-id or --grid-file.")

    if args.rate_hz <= 0:
        raise SystemExit("ERROR: --rate-hz must be > 0.")

    if not (0 <= args.occluded_risk_value <= 99):
        raise SystemExit("ERROR: --occluded-risk-value must be in [0, 99].")


def main() -> None:
    if rclpy is None:
        print(
            "ERROR: ROS 2 Python packages are not available.\n"
            "Install/source ROS 2 first, for example:\n"
            "  source /opt/ros/humble/setup.bash\n"
            f"Original import error: {ROS_IMPORT_ERROR}",
            file=sys.stderr,
        )
        raise SystemExit(2)

    args = build_parser().parse_args()
    validate_args(args)

    rclpy.init(args=None)
    node = Occ3DNav2Publisher(args)

    try:
        if args.publish_once:
            node.publish_all()
            end_time = time.time() + max(0.0, float(args.hold_sec))
            while time.time() < end_time:
                rclpy.spin_once(node, timeout_sec=0.1)
        else:
            rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
