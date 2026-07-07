from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fusion import AnnouncementConfig, AnnouncementManager  # noqa: E402


def main() -> int:
    manager = AnnouncementManager(AnnouncementConfig(global_min_gap_sec=1.5))
    results = {
        "initial_clear": _update(manager, "CRUISE", ["WalkwayAvailable", "PathLikelyClear"], 0.0),
        "repeated_clear_suppressed": _update(manager, "CRUISE", ["WalkwayAvailable", "PathLikelyClear"], 0.5),
        "red_over_green": _update(
            manager,
            "WAIT_RED_LIGHT",
            ["WaitAtCrosswalk", "PedestrianRedLight", "PedestrianGreenLight", "CrossingPermittedCandidate"],
            2.0,
        ),
        "direct_green_wait": _update_events(
            AnnouncementManager(AnnouncementConfig(global_min_gap_sec=1.5)),
            "APPROACH_CROSSWALK",
            [
                {"event_type": "CrosswalkInPath", "region": {"y_zone": "near", "in_path": True}},
                {"event_type": "PedestrianGreenLight", "region": {"y_zone": "far", "in_path": False}},
                {"event_type": "CrossingPermittedCandidate", "region": {"y_zone": "near", "in_path": True}},
            ],
            0.0,
        ),
        "ready_over_person_ahead": _update(
            manager,
            "READY_TO_CROSS",
            ["PersonAheadInPath", "CrosswalkInPath", "PedestrianGreenLight", "CrossingPermittedCandidate"],
            11.0,
        ),
        "ready_green_near_risk": _update(
            AnnouncementManager(AnnouncementConfig(global_min_gap_sec=1.5)),
            "READY_TO_CROSS",
            ["ObstacleNearInPath", "CrosswalkInPath", "PedestrianGreenLight", "CrossingPermittedCandidate"],
            0.0,
        ),
        "ready_repeat_suppressed": _update(
            manager,
            "READY_TO_CROSS",
            ["PersonAheadInPath", "CrosswalkInPath", "PedestrianGreenLight", "CrossingPermittedCandidate"],
            11.5,
        ),
        "crossing_person_ahead": _update(
            manager,
            "CROSSING",
            ["PersonAheadInPath", "CrosswalkInPath", "PedestrianGreenLight", "CrossingPermittedCandidate"],
            13.0,
        ),
        "unsignalized_crosswalk": _update(
            AnnouncementManager(AnnouncementConfig(global_min_gap_sec=1.5)),
            "APPROACH_CROSSWALK",
            ["CrosswalkInPath", "CrosswalkAhead", "UnsignalizedCrosswalk"],
            17.0,
        ),
        "person_nearby_info": _update(manager, "CRUISE", ["PersonNearby", "WalkwayAvailable"], 26.0),
        "near_obstacle_interrupts": _update(
            manager,
            "AVOID_OBSTACLE",
            ["ObstacleNearInPath", "CrosswalkInPath", "PedestrianGreenLight", "CrossingPermittedCandidate"],
            27.0,
        ),
        "crossing_stale_red_shadowed": _update(
            manager,
            "CROSSING",
            ["PedestrianRedLight", "PedestrianGreenLight", "CrossingPermittedCandidate", "PersonNearby"],
            36.0,
        ),
        "far_red_light_ahead": _update_events(
            AnnouncementManager(AnnouncementConfig(global_min_gap_sec=1.5)),
            "WAIT_RED_LIGHT",
            [
                {"event_type": "PedestrianRedLight", "region": {"y_zone": "far", "in_path": False}},
                {"event_type": "IntersectionAhead", "region": {"y_zone": "far", "in_path": False, "box_area_ratio": 0.03}},
                {"event_type": "WalkwayAvailable"},
            ],
            0.0,
        ),
        "near_red_wait": _update_events(
            AnnouncementManager(AnnouncementConfig(global_min_gap_sec=1.5)),
            "WAIT_RED_LIGHT",
            [
                {"event_type": "PedestrianRedLight", "region": {"y_zone": "far", "in_path": False}},
                {"event_type": "CrosswalkInPath", "region": {"y_zone": "near", "in_path": True}},
            ],
            0.0,
        ),
        "side_near_red_wait": _update_events(
            AnnouncementManager(AnnouncementConfig(global_min_gap_sec=1.5)),
            "WAIT_RED_LIGHT",
            [
                {"event_type": "PedestrianRedLight", "region": {"y_zone": "far", "in_path": False}},
                {
                    "event_type": "CrosswalkNearSide",
                    "region": {"x_zone": "right", "y_zone": "mid", "in_path": False, "box_area_ratio": 0.06},
                },
            ],
            0.0,
        ),
        "left_side_near_red_wait": _update_events(
            AnnouncementManager(AnnouncementConfig(global_min_gap_sec=1.5)),
            "WAIT_RED_LIGHT",
            [
                {"event_type": "PedestrianRedLight", "region": {"y_zone": "far", "in_path": False}},
                {
                    "event_type": "CrosswalkNearSide",
                    "region": {"x_zone": "left", "y_zone": "mid", "in_path": False, "box_area_ratio": 0.06},
                },
            ],
            0.0,
        ),
        "side_near_crosswalk_hint": _update_events(
            AnnouncementManager(AnnouncementConfig(global_min_gap_sec=1.5)),
            "CRUISE",
            [
                {
                    "event_type": "CrosswalkNearSide",
                    "region": {"x_zone": "right", "y_zone": "mid", "in_path": False, "box_area_ratio": 0.06},
                },
            ],
            0.0,
        ),
        "spanning_crosswalk_hint_prefers_front": _update_events(
            AnnouncementManager(AnnouncementConfig(global_min_gap_sec=1.5)),
            "CRUISE",
            [
                {
                    "event_type": "CrosswalkNearSide",
                    "region": {
                        "x_zone": "left",
                        "y_zone": "near",
                        "in_path": False,
                        "box_area_ratio": 0.10,
                        "attributes": {"image_width": 800.0, "image_height": 1000.0},
                    },
                    "attributes": {"object_bbox": [80.0, 650.0, 520.0, 900.0]},
                },
            ],
            0.0,
        ),
        "spanning_crosswalk_red_prefers_front_stop": _update_events(
            AnnouncementManager(AnnouncementConfig(global_min_gap_sec=1.5)),
            "WAIT_RED_LIGHT",
            [
                {"event_type": "PedestrianRedLight", "region": {"y_zone": "far", "in_path": False}},
                {
                    "event_type": "CrosswalkNearSide",
                    "region": {
                        "x_zone": "left",
                        "y_zone": "near",
                        "in_path": False,
                        "box_area_ratio": 0.10,
                        "attributes": {"image_width": 800.0, "image_height": 1000.0},
                    },
                    "attributes": {"object_bbox": [80.0, 650.0, 520.0, 900.0]},
                },
            ],
            0.0,
        ),
    }
    tree_manager = AnnouncementManager(AnnouncementConfig(global_min_gap_sec=1.5, ambient_repeat_cooldown_sec=300.0))
    results["roadside_trees_initial"] = _update(tree_manager, "CRUISE", ["RoadsideTreesNearby"], 0.0)
    results["roadside_trees_repeat_suppressed"] = _update(tree_manager, "CRUISE", ["RoadsideTreesNearby"], 120.0)
    results["roadside_trees_after_5min"] = _update(tree_manager, "CRUISE", ["RoadsideTreesNearby"], 301.0)

    results["left_obstacle_nearby"] = _update_events(
        AnnouncementManager(AnnouncementConfig(global_min_gap_sec=1.5)),
        "CRUISE",
        [{"event_type": "ObstacleNearby", "region": {"x_zone": "left", "y_zone": "near", "in_path": False}}],
        0.0,
    )
    results["right_obstacle_nearby"] = _update_events(
        AnnouncementManager(AnnouncementConfig(global_min_gap_sec=1.5)),
        "CRUISE",
        [{"event_type": "ObstacleNearby", "region": {"x_zone": "right", "y_zone": "near", "in_path": False}}],
        0.0,
    )
    cluster_manager = AnnouncementManager(AnnouncementConfig(global_min_gap_sec=1.5))
    results["obstacle_nearby_before_cluster"] = _update_events(
        cluster_manager,
        "CRUISE",
        [{"event_type": "ObstacleNearby", "region": {"x_zone": "left", "y_zone": "near", "in_path": False}}],
        0.0,
    )
    results["obstacle_cluster_interrupts"] = _update_events(
        cluster_manager,
        "CRUISE",
        [
            {
                "event_type": "ObstacleClusterNearby",
                "region": {"x_zone": "right", "y_zone": "near", "in_path": False},
                "attributes": {"obstacle_count": 5, "left_count": 2, "right_count": 3, "center_count": 0},
            },
            {"event_type": "ObstacleNearby", "region": {"x_zone": "right", "y_zone": "near", "in_path": False}},
        ],
        4.0,
    )
    mandatory_permit_manager = AnnouncementManager(AnnouncementConfig(global_min_gap_sec=99.0))
    results["mandatory_wait_red_seed"] = _update(
        mandatory_permit_manager,
        "WAIT_RED_LIGHT",
        ["WaitAtCrosswalk", "PedestrianRedLight"],
        0.0,
    )
    results["mandatory_red_to_green_permit"] = _update(
        mandatory_permit_manager,
        "READY_TO_CROSS",
        ["CrosswalkInPath", "PedestrianGreenLight", "CrossingPermittedCandidate"],
        0.2,
    )
    mandatory_risk_manager = AnnouncementManager(AnnouncementConfig(global_min_gap_sec=99.0))
    results["mandatory_wait_red_risk_seed"] = _update(
        mandatory_risk_manager,
        "WAIT_RED_LIGHT",
        ["WaitAtCrosswalk", "PedestrianRedLight"],
        0.0,
    )
    results["mandatory_red_to_green_near_risk"] = _update(
        mandatory_risk_manager,
        "READY_TO_CROSS",
        ["ObstacleNearInPath", "CrosswalkInPath", "PedestrianGreenLight", "CrossingPermittedCandidate"],
        0.2,
    )
    green_confirm_manager = AnnouncementManager(AnnouncementConfig(global_min_gap_sec=1.5))
    results["green_confirm_wait_seed"] = _update(
        green_confirm_manager,
        "WAIT_RED_LIGHT",
        ["WaitAtCrosswalk", "PedestrianRedLight"],
        0.0,
    )
    results["green_confirm_does_not_repeat_red"] = _update(
        green_confirm_manager,
        "WAIT_RED_LIGHT",
        ["WaitAtCrosswalk", "PedestrianRedLight", "PedestrianGreenLight", "CrosswalkInPath"],
        10.0,
    )

    _assert(results["initial_clear"]["spoken_announcement"] == "沿人行道继续直行", "initial cruise prompt should speak once")
    _assert(results["repeated_clear_suppressed"]["spoken_announcement"] == "", "low-value frame events should not repeat")
    _assert(results["red_over_green"]["spoken_announcement"] == "红灯，请停下等待", "red should suppress green permission")
    _assert(
        results["direct_green_wait"]["announcement_candidate_key"] == "direct_green_wait_next_cycle",
        "direct green should not be announced as permission to cross",
    )
    _assert(
        results["direct_green_wait"]["spoken_announcement"] == "前方路口绿灯，但无法确认剩余时间，请停下等待下一轮红转绿",
        "direct green should ask the user to wait for the next red-to-green cycle",
    )
    _assert(
        results["ready_over_person_ahead"]["spoken_announcement"] == "绿灯，可以通行，请沿斑马线直行，注意车辆声音",
        "ready-to-cross should prioritize green permission over mid-distance person info",
    )
    _assert(
        results["ready_green_near_risk"]["spoken_announcement"] == "绿灯已亮，但正前方近处有行人或障碍物，请先停下确认",
        "ready-to-cross with near risk should announce green but keep the user stopped",
    )
    _assert(results["ready_repeat_suppressed"]["spoken_announcement"] == "", "green permission should not repeat immediately")
    _assert(
        results["crossing_person_ahead"]["spoken_announcement"] == "正前方有人，请放慢脚步，保持距离",
        "crossing should allow nearby person prompts after the green permission",
    )
    _assert(
        results["unsignalized_crosswalk"]["spoken_announcement"] == "斑马线前信号不明确，请停下等待，不要进入斑马线",
        "unsignalized crosswalk should not ask the user to observe the signal",
    )
    _assert(results["person_nearby_info"]["spoken_announcement"] == "附近有人，请放慢脚步，保持距离", "nearby person should be informative")
    _assert(
        results["near_obstacle_interrupts"]["spoken_announcement"] == "正前方近处有障碍物，请停下或向侧方避让",
        "near obstacle should interrupt lower-priority crossing guidance",
    )

    _assert(
        results["crossing_stale_red_shadowed"]["announcement_candidate_key"] != "wait_red",
        "stale red event should not create wait-red candidate during green crossing",
    )
    _assert(
        results["far_red_light_ahead"]["announcement_candidate_key"] == "red_light_ahead",
        "far red light should be a slow-down warning instead of wait-red",
    )
    _assert(
        results["far_red_light_ahead"]["spoken_announcement"] == "前方路口红灯，请放慢脚步",
        "far red light should say to slow down",
    )
    _assert(
        results["near_red_wait"]["announcement_candidate_key"] == "wait_red",
        "near crosswalk red should still ask the user to wait",
    )
    _assert(
        results["side_near_red_wait"]["announcement_candidate_key"] == "wait_red_right_crosswalk",
        "side near crosswalk red should keep the user stopped with direction",
    )
    _assert(
        results["side_near_red_wait"]["spoken_announcement"] == "红灯，请停下等待，斑马线在右前方，过马路请从斑马线上通行",
        "side near crosswalk red should say where the crosswalk is and stop",
    )
    _assert(
        results["left_side_near_red_wait"]["spoken_announcement"] == "红灯，请停下等待，斑马线在左前方，过马路请从斑马线上通行",
        "left side near crosswalk red should say where the crosswalk is and stop",
    )
    _assert(
        results["side_near_crosswalk_hint"]["spoken_announcement"] == "斑马线在右前方，过马路请从斑马线上通行，请放慢脚步，靠近入口",
        "side near crosswalk without signal should first announce crosswalk direction",
    )
    _assert(results["roadside_trees_initial"]["spoken_announcement"] == "道路两侧有行道树", "roadside trees may speak once")
    _assert(results["roadside_trees_repeat_suppressed"]["spoken_announcement"] == "", "roadside trees should not repeat within five minutes")
    _assert(results["roadside_trees_after_5min"]["spoken_announcement"] == "道路两侧有行道树", "roadside trees may repeat after five minutes")
    _assert(
        results["left_obstacle_nearby"]["spoken_announcement"] == "左前方有障碍物，请放慢脚步，不要向左偏移",
        "left peripheral obstacle should include direction",
    )
    _assert(
        results["right_obstacle_nearby"]["spoken_announcement"] == "右前方有障碍物，请放慢脚步，不要向右偏移",
        "right peripheral obstacle should include direction",
    )
    _assert(
        results["obstacle_cluster_interrupts"]["spoken_announcement"] == "前方两侧有障碍物，请放慢脚步，沿中间空隙通行，注意行人",
        "dense obstacle cluster should upgrade beyond ordinary obstacle cooldown",
    )
    _assert(
        results["mandatory_red_to_green_permit"]["spoken_announcement_key"] == "crossing_permitted",
        "red-to-green permission must bypass global cooldown",
    )
    _assert(
        results["mandatory_red_to_green_permit"]["announcement_suppressed_reason"] == "",
        "red-to-green permission must not be suppressed",
    )
    _assert(
        results["mandatory_red_to_green_near_risk"]["spoken_announcement_key"] == "green_near_risk",
        "red-to-green with near risk must still announce the green transition",
    )
    _assert(
        results["mandatory_red_to_green_near_risk"]["announcement_suppressed_reason"] == "",
        "red-to-green near-risk prompt must not be suppressed",
    )
    _assert(
        results["green_confirm_does_not_repeat_red"]["spoken_announcement_key"] == "green_confirming_after_red",
        "green-confirming frames during red wait should not repeat wait-red speech",
    )

    _assert(
        results["spanning_crosswalk_hint_prefers_front"]["announcement_candidate_key"] == "crosswalk_near_side",
        "center-spanning crosswalk should not be announced as left/right",
    )
    _assert(
        results["spanning_crosswalk_red_prefers_front_stop"]["announcement_candidate_key"] == "wait_red",
        "center-spanning crosswalk red stop should not be announced as left/right",
    )

    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


def _update(manager: AnnouncementManager, state: str, event_types: list[str], now: float) -> dict[str, Any]:
    decision = manager.update(state=state, events=[{"event_type": event_type} for event_type in event_types], now=now)
    return decision.to_dict()


def _update_events(manager: AnnouncementManager, state: str, events: list[dict[str, Any]], now: float) -> dict[str, Any]:
    decision = manager.update(state=state, events=events, now=now)
    return decision.to_dict()


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


if __name__ == "__main__":
    raise SystemExit(main())
