"""Fusion primitives for the isolated dual-model assistive vision runtime."""

from .types import (
    DETECTION_CLASSES,
    EVENT_SEVERITIES,
    FUSION_STATES,
    FusionStateSnapshot,
    ModelRuntimeStats,
    RegionInfo,
    SchedulerDecision,
    SemanticEvent,
    StableObject,
    UnifiedDetection,
)
from .region_mapping import RegionMappingConfig, map_detection_to_region, map_detections_to_regions
from .area_conflicts import AreaConflictConfig, resolve_area_conflicts
from .scheduler import (
    ModelScheduler,
    PeriodRange,
    RoadAttentionConfig,
    RoadAttentionDecision,
    SchedulerConfig,
    StatePeriods,
    TrafficAttentionConfig,
    TrafficAttentionDecision,
    road_attention_for_events,
    traffic_attention_for_events,
)
from .semantic_events import AdaptiveEventConfirmationConfig, AdaptiveEventRuleConfig, SemanticEventBuilder, SemanticEventConfig
from .state_machine import FusionStateMachine, StateMachineConfig, StateTransition
from .temporal_memory import TemporalMemory, TemporalMemoryConfig, bbox_iou, ema_bbox, ema_float
from .announcements import AnnouncementConfig, AnnouncementDecision, AnnouncementManager

__all__ = [
    "DETECTION_CLASSES",
    "EVENT_SEVERITIES",
    "FUSION_STATES",
    "FusionStateSnapshot",
    "ModelRuntimeStats",
    "RegionInfo",
    "SchedulerDecision",
    "SemanticEvent",
    "StableObject",
    "UnifiedDetection",
    "RegionMappingConfig",
    "map_detection_to_region",
    "map_detections_to_regions",
    "AreaConflictConfig",
    "resolve_area_conflicts",
    "ModelScheduler",
    "PeriodRange",
    "RoadAttentionConfig",
    "RoadAttentionDecision",
    "SchedulerConfig",
    "StatePeriods",
    "TrafficAttentionConfig",
    "TrafficAttentionDecision",
    "road_attention_for_events",
    "traffic_attention_for_events",
    "AdaptiveEventConfirmationConfig",
    "AdaptiveEventRuleConfig",
    "SemanticEventBuilder",
    "SemanticEventConfig",
    "FusionStateMachine",
    "StateMachineConfig",
    "StateTransition",
    "TemporalMemory",
    "TemporalMemoryConfig",
    "bbox_iou",
    "ema_bbox",
    "ema_float",
    "AnnouncementConfig",
    "AnnouncementDecision",
    "AnnouncementManager",
]
