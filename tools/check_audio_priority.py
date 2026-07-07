from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_audio_module():
    audio_path = PROJECT_ROOT / "runtime" / "audio.py"
    spec = importlib.util.spec_from_file_location("audio_under_test", audio_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load {audio_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    audio = _load_audio_module()
    player = audio.AudioPlayer.__new__(audio.AudioPlayer)

    _assert(
        player._can_interrupt(
            {"key": "green_near_risk", "level": "P0", "category": "critical", "priority": 97},
            {"key": "obstacle_near", "level": "P0", "category": "critical", "priority": 94},
        ),
        "green-near-risk must interrupt lower-priority stale near-risk speech",
    )
    _assert(
        player._can_interrupt(
            {"key": "green_near_risk", "level": "P0", "category": "critical", "priority": 97},
            {"key": "wait_red_near_risk", "level": "P0", "category": "critical", "priority": 97},
        ),
        "green-near-risk must interrupt stale wait-red near-risk speech at the same priority",
    )
    _assert(
        player._can_interrupt(
            {"key": "crossing_permitted", "level": "P1", "category": "action", "priority": 90},
            {"key": "wait_red", "level": "P0", "category": "critical", "priority": 96},
        ),
        "red-to-green permission must interrupt stale wait-red speech",
    )
    _assert(
        player._can_interrupt(
            {"key": "crossing_permitted", "level": "P1", "category": "action", "priority": 90},
            {"key": "red_light_ahead", "level": "P2", "category": "warning", "priority": 86},
        ),
        "red-to-green permission must interrupt stale red-light-ahead speech",
    )
    _assert(
        not player._can_interrupt(
            {"key": "crossing_permitted", "level": "P1", "category": "action", "priority": 90},
            {"key": "obstacle_near", "level": "P0", "category": "critical", "priority": 94},
        ),
        "plain permission must not interrupt an active critical near-obstacle warning",
    )
    _assert(
        not player._can_interrupt(
            {"key": "obstacle_near", "level": "P0", "category": "critical", "priority": 94},
            {
                "key": "crossing_permitted",
                "level": "P1",
                "category": "action",
                "priority": 90,
                "interrupt_protected_until_monotonic": audio.time.monotonic() + 10.0,
            },
        ),
        "near-obstacle warning must wait until mandatory red-to-green speech has played enough",
    )
    _assert(
        player._can_interrupt(
            {"key": "obstacle_near", "level": "P0", "category": "critical", "priority": 94},
            {"key": "crossing_permitted", "level": "P1", "category": "action", "priority": 90},
        ),
        "near-obstacle warning may interrupt red-to-green speech after the protected window",
    )

    print("audio priority ok")
    return 0


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


if __name__ == "__main__":
    raise SystemExit(main())
