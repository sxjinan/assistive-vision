from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .traffic_yolov5 import TrafficYoloV5Backend, TrafficYoloV5Config


@dataclass(frozen=True)
class ObstacleYoloV5Config(TrafficYoloV5Config):
    @classmethod
    def from_dict(cls, data: dict[str, Any], project_root: Path, output_dir: Path) -> "ObstacleYoloV5Config":
        obstacle_data = dict(data)
        obstacle_data.setdefault("run_name", "obstacle_yolov5")
        obstacle_data.setdefault("raw_source", "yolov5_obstacle")
        obstacle_data.setdefault("class_map", {})
        return super().from_dict(obstacle_data, project_root=project_root, output_dir=output_dir)


class ObstacleYoloV5Backend(TrafficYoloV5Backend):
    """Run the sidewalk-hazard YOLOv5 obstacle model through the shared YOLOv5 runtime."""

    def __init__(self, config: ObstacleYoloV5Config):
        super().__init__(config)
