"""Model backends used by the isolated dual-model runtime."""

from .hf_local_cache import resolve_hf_model_id
from .k1_spacemit_yolo import K1SpacemitYoloBackend, K1SpacemitYoloConfig
from .obstacle_yolov5 import ObstacleYoloV5Backend, ObstacleYoloV5Config
from .onnx_segformer import OnnxSegFormerBackend, OnnxSegFormerConfig
from .pynq_vart_yolo import PynqVartYoloBackend, PynqVartYoloConfig
from .traffic_yolov5 import TrafficYoloV5Backend, TrafficYoloV5Config

__all__ = [
    "resolve_hf_model_id",
    "K1SpacemitYoloBackend",
    "K1SpacemitYoloConfig",
    "ObstacleYoloV5Backend",
    "ObstacleYoloV5Config",
    "OnnxSegFormerBackend",
    "OnnxSegFormerConfig",
    "PynqVartYoloBackend",
    "PynqVartYoloConfig",
    "TrafficYoloV5Backend",
    "TrafficYoloV5Config",
]
