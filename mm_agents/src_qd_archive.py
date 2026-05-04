from __future__ import annotations

import json
import threading
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


def _action_type(command: str) -> str:
    text = str(command)
    if text in {"WAIT", "DONE", "FAIL"}:
        return text.lower()
    if "click" in text or "Click" in text:
        return "click"
    if "typewrite" in text or "write" in text:
        return "type"
    if "scroll" in text:
        return "scroll"
    if "press" in text or "hotkey" in text or "keyDown" in text or "keyUp" in text:
        return "key"
    if "moveTo" in text or "dragTo" in text:
        return "move"
    return "other"


def _action_type_dist(actions_per_step: List[List[str]]) -> Dict[str, int]:
    counter: Counter = Counter()
    for step_actions in actions_per_step:
        for action in step_actions:
            counter[_action_type(action)] += 1
    return dict(counter)


def _dominant_bucket(dist: Dict[str, int]) -> str:
    if not dist:
        return "none"
    top = max(dist.items(), key=lambda item: item[1])[0]
    if top in {"click", "type", "scroll", "key"}:
        return top
    return "other"


def _length_bucket(length: int) -> str:
    if length <= 5:
        return "lenA_short"
    if length <= 12:
        return "lenB_medium"
    if length <= 25:
        return "lenC_long"
    return "lenD_xlong"


def _intervention_bucket(count: int) -> str:
    if count == 0:
        return "int0"
    if count == 1:
        return "int1"
    if count == 2:
        return "int2"
    return "int3plus"


def _max_consecutive_repeat(actions_per_step: List[List[str]]) -> int:
    signatures = []
    for step_actions in actions_per_step:
        for action in step_actions:
            text = str(action)
            signatures.append((_action_type(text), text[:160]))
    best = 0
    current = 0
    last = None
    for signature in signatures:
        if signature == last:
            current += 1
        else:
            current = 1
            last = signature
        best = max(best, current)
    return best


class QDArchive:
    def __init__(
        self,
        root: Path,
        *,
        max_length: int = 60,
        max_repeat: int = 4,
        max_interventions: int = 6,
    ):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_length = max_length
        self.max_repeat = max_repeat
        self.max_interventions = max_interventions
        self._lock = threading.Lock()

    def admit(
        self,
        *,
        task_id: str,
        passed: bool,
        trajectory: Dict[str, Any],
        quality_score: float | None = None,
    ) -> Dict[str, Any]:
        actions_per_step = trajectory.get("actions_per_step", [])
        step_count = len(actions_per_step)
        intervention_count = int(trajectory.get("teacher_interventions", 0) or 0)
        dist = _action_type_dist(actions_per_step)
        max_repeat = _max_consecutive_repeat(actions_per_step)

        gates = {
            "verifier_passed": bool(passed),
            "length_ok": step_count <= self.max_length,
            "repeat_ok": max_repeat <= self.max_repeat,
            "intervention_ok": intervention_count <= self.max_interventions,
        }
        if not all(gates.values()):
            return {
                "admitted": False,
                "reason": "quality gate",
                "gates": gates,
                "stats": {
                    "steps": step_count,
                    "max_repeat": max_repeat,
                    "interventions": intervention_count,
                },
            }

        bin_id = "__".join(
            [
                _length_bucket(step_count),
                _dominant_bucket(dist),
                _intervention_bucket(intervention_count),
            ]
        )
        out_dir = self.root / task_id / bin_id
        out_dir.mkdir(parents=True, exist_ok=True)
        index_file = out_dir / "index.json"

        payload = {
            **trajectory,
            "task_id": task_id,
            "bin": bin_id,
            "n_steps": step_count,
            "teacher_interventions": intervention_count,
            "action_type_distribution": dist,
            "max_consecutive_repeat": max_repeat,
            "quality_score": quality_score,
            "trajectory_id": uuid.uuid4().hex,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }

        with self._lock:
            existing = []
            if index_file.exists():
                try:
                    existing = json.loads(index_file.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    existing = []
            existing.append(payload)

            def _sort_key(record: Dict[str, Any]) -> tuple:
                score = record.get("quality_score")
                score_rank = -score if isinstance(score, (int, float)) else float("inf")
                return (score_rank, record.get("n_steps", 10**9), record.get("teacher_interventions", 10**9))

            existing.sort(key=_sort_key)
            existing = existing[:3]
            index_file.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")

        return {
            "admitted": True,
            "bin": bin_id,
            "trajectory_id": payload["trajectory_id"],
            "gates": gates,
            "stats": {
                "steps": step_count,
                "max_repeat": max_repeat,
                "interventions": intervention_count,
                "quality_score": quality_score,
            },
        }