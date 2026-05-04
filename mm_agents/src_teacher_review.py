from __future__ import annotations

import base64
import io
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import OpenAI
from PIL import Image, ImageDraw, ImageFont


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _load_prompt(path_env: str, default_name: str) -> str:
    prompt_path = Path(os.environ.get(path_env, Path(__file__).with_name(default_name)))
    return prompt_path.read_text(encoding="utf-8").strip()


def _extract_xy(command: str) -> Optional[tuple[int, int]]:
    match = re.search(
        r"pyautogui\.(?:click|rightClick|middleClick|doubleClick|moveTo|dragTo)\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)",
        command,
    )
    if not match:
        return None
    try:
        return int(float(match.group(1))), int(float(match.group(2)))
    except (TypeError, ValueError):
        return None


def _annotate_screenshot(png_b64: str, actions: List[str]) -> str:
    try:
        image = Image.open(io.BytesIO(base64.b64decode(png_b64))).convert("RGB")
    except Exception:
        return png_b64

    draw = ImageDraw.Draw(image, "RGBA")
    width, height = image.size
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22
        )
    except Exception:
        font = ImageFont.load_default()

    captions: List[str] = []
    for action in actions or []:
        action_text = str(action)
        captions.append(action_text[:120])
        xy = _extract_xy(action_text)
        if xy:
            x, y = xy
            radius = 42
            draw.ellipse(
                [x - radius, y - radius, x + radius, y + radius],
                fill=(255, 0, 0, 45),
                outline=(255, 0, 0, 255),
                width=7,
            )
            draw.ellipse([x - 10, y - 10, x + 10, y + 10], fill=(255, 0, 0, 255))
            draw.line([(x - radius - 10, y), (x + radius + 10, y)], fill=(255, 0, 0, 230), width=5)
            draw.line([(x, y - radius - 10), (x, y + radius + 10)], fill=(255, 0, 0, 230), width=5)
        elif "pyautogui.scroll" in action_text:
            amount_match = re.search(r"scroll\(\s*(-?\d+)", action_text)
            amount = int(amount_match.group(1)) if amount_match else -5
            magnitude = min(int(height * 0.45), max(int(height * 0.10), abs(amount) * int(height * 0.03)))
            center_x, center_y = width // 2, height // 2
            y0, y1 = (center_y - magnitude // 2, center_y + magnitude // 2)
            if amount > 0:
                y0, y1 = y1, y0
            draw.line([(center_x, y0), (center_x, y1)], fill=(255, 165, 0, 255), width=8)
            head = 18
            if y1 > y0:
                points = [(center_x, y1 + head), (center_x - head, y1 - 2), (center_x + head, y1 - 2)]
            else:
                points = [(center_x, y1 - head), (center_x - head, y1 + 2), (center_x + head, y1 + 2)]
            draw.polygon(points, fill=(255, 165, 0, 255))

    if captions:
        caption = " | ".join(captions)[:240]
        box_height = 34
        draw.rectangle([0, 0, width, box_height], fill=(0, 0, 0, 165))
        draw.text((8, 5), caption, fill=(255, 255, 255, 255), font=font)

    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _first_json_object(text: str) -> Optional[Dict[str, Any]]:
    stripped = text.strip()
    stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped, flags=re.MULTILINE)
    match = re.search(r"\{.*\}", stripped, re.DOTALL)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _sanitize_action(action: Any) -> Optional[str]:
    text = str(action).strip()
    if not text:
        return None
    if text in {"WAIT", "DONE", "FAIL"}:
        return text
    if text.startswith("pyautogui."):
        return text
    return None


@dataclass
class TeacherDecision:
    accept: bool
    rollback_to: int = 0
    reason: str = ""
    raw: str = ""
    error: Optional[str] = None

    def to_record(self) -> Dict[str, Any]:
        return {
            "accept": self.accept,
            "rollback_to": self.rollback_to,
            "reason": self.reason,
            "error": self.error,
            "raw": self.raw,
        }


@dataclass
class TeacherCorrection:
    action_summary: str = ""
    actions: List[str] = field(default_factory=list)
    raw: str = ""
    error: Optional[str] = None

    def response_text(self) -> str:
        summary = self.action_summary or "Teacher corrective action"
        return "Action: " + summary


@dataclass
class BranchStep:
    index_in_branch: int
    screenshot_b64: str
    response: str
    action_summary: str
    actions: List[str] = field(default_factory=list)


@dataclass
class ReviewContextStep:
    absolute_step: int
    screenshot_b64: str
    action_summary: str
    actions: List[str] = field(default_factory=list)


class TeacherReviewer:
    def __init__(
        self,
        *,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: float = 0.0,
        review_context_steps: Optional[int] = None,
        timeout: Optional[float] = None,
    ):
        self.base_url = base_url or os.environ.get("OSWORLD_SRC_TEACHER_BASE_URL", os.environ.get("TEACHER_BASE_URL", "http://localhost:9002/v1"))
        self.api_key = api_key or os.environ.get("OSWORLD_SRC_TEACHER_API_KEY", os.environ.get("TEACHER_API_KEY", "EMPTY"))
        self.model = model or os.environ.get("OSWORLD_SRC_TEACHER_MODEL", os.environ.get("TEACHER_MODEL", "Qwen3.6-27B"))
        self.max_tokens = max_tokens if max_tokens is not None else _env_int("OSWORLD_SRC_TEACHER_MAX_TOKENS", 8192)
        self.temperature = temperature
        self.review_context_steps = review_context_steps if review_context_steps is not None else _env_int("OSWORLD_SRC_REVIEW_CONTEXT_STEPS", 4)
        self.timeout = timeout if timeout is not None else _env_float("OSWORLD_SRC_TEACHER_TIMEOUT", 180.0)
        try:
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout)
        except TypeError:
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def review(
        self,
        *,
        task: str,
        branch_start: int,
        branch: List[BranchStep],
        post_branch_screenshot_b64: str,
        accepted_prefix: Optional[List[ReviewContextStep]] = None,
    ) -> TeacherDecision:
        messages = self._build_review_messages(
            task=task,
            branch_start=branch_start,
            branch=branch,
            post_branch_screenshot_b64=post_branch_screenshot_b64,
            accepted_prefix=accepted_prefix or [],
        )
        try:
            content = self._call(messages)
        except Exception as exc:
            return TeacherDecision(accept=True, reason=f"teacher error: {exc}", error=str(exc))
        return self._parse_decision(content, k=len(branch))

    def correct(
        self,
        *,
        task: str,
        current_screenshot_b64: str,
        previous_actions: str,
        rollback_reason: str,
        screen_size: tuple[int, int],
    ) -> TeacherCorrection:
        messages = self._build_correction_messages(
            task=task,
            current_screenshot_b64=current_screenshot_b64,
            previous_actions=previous_actions,
            rollback_reason=rollback_reason,
            screen_size=screen_size,
        )
        try:
            content = self._call(messages)
        except Exception as exc:
            return TeacherCorrection(error=str(exc))
        return self._parse_correction(content)

    def _build_review_messages(
        self,
        *,
        task: str,
        branch_start: int,
        branch: List[BranchStep],
        post_branch_screenshot_b64: str,
        accepted_prefix: List[ReviewContextStep],
    ) -> List[Dict[str, Any]]:
        user_blocks: List[Dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Task: {task}\n"
                    f"Branch length K = {len(branch)}\n\n"
                    f"Below are {len(accepted_prefix)} recent pre-branch context step(s), "
                    "then the student branch steps in order, then the screenshot taken AFTER the branch finished."
                ),
            }
        ]

        if accepted_prefix:
            user_blocks.append({"type": "text", "text": "--- PRE-BRANCH CONTEXT ---"})
        for context in accepted_prefix:
            annotated = _annotate_screenshot(context.screenshot_b64, context.actions)
            user_blocks.extend(
                [
                    {
                        "type": "text",
                        "text": (
                            f"--- Context absolute step {context.absolute_step} "
                            "(screenshot is BEFORE the action; annotation marks the executed action) ---"
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{annotated}"}},
                    {
                        "type": "text",
                        "text": (
                            f"Action summary: {context.action_summary}\n"
                            f"Executed actions: {json.dumps(context.actions, ensure_ascii=False)}"
                        ),
                    },
                ]
            )

        for step in branch:
            abs_step = branch_start + step.index_in_branch
            annotated = _annotate_screenshot(step.screenshot_b64, step.actions)
            user_blocks.extend(
                [
                    {
                        "type": "text",
                        "text": (
                            f"--- Branch step {step.index_in_branch} / absolute step {abs_step} "
                            "(screenshot is BEFORE the action; annotation marks the executed action) ---"
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{annotated}"}},
                    {
                        "type": "text",
                        "text": (
                            f"Action summary: {step.action_summary}\n"
                            f"Executed actions: {json.dumps(step.actions, ensure_ascii=False)}\n"
                            f"Student response: {step.response}"
                        ),
                    },
                ]
            )

        user_blocks.extend(
            [
                {"type": "text", "text": "--- Screenshot AFTER the K-step branch ---"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{post_branch_screenshot_b64}"}},
                {"type": "text", "text": "Now respond with the JSON object only."},
            ]
        )
        return [
            {"role": "system", "content": _load_prompt("OSWORLD_SRC_TEACHER_REVIEW_PROMPT_PATH", "src_teacher_review_prompt.md")},
            {"role": "user", "content": user_blocks},
        ]

    def _build_correction_messages(
        self,
        *,
        task: str,
        current_screenshot_b64: str,
        previous_actions: str,
        rollback_reason: str,
        screen_size: tuple[int, int],
    ) -> List[Dict[str, Any]]:
        prompt = _load_prompt("OSWORLD_SRC_TEACHER_CORRECTION_PROMPT_PATH", "src_teacher_correction_prompt.md")
        prompt = prompt.replace("{{task}}", task)
        prompt = prompt.replace("{{rollback_reason}}", rollback_reason or "(no reason given)")
        prompt = prompt.replace("{{previous_actions}}", previous_actions or "None")
        width, height = screen_size
        prompt += f"\n\nScreenshot resolution: {width}x{height}."
        return [
            {"role": "system", "content": "You are a precise desktop GUI correction teacher. Return strict JSON only."},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{current_screenshot_b64}"}},
                    {"type": "text", "text": prompt},
                ],
            },
        ]

    def _call(self, messages: List[Dict[str, Any]]) -> str:
        last_error: Optional[Exception] = None
        for attempt in range(1, 4):
            try:
                kwargs = {
                    "model": self.model,
                    "messages": messages,
                    "max_tokens": self.max_tokens,
                    "temperature": self.temperature,
                    "top_p": 0.9,
                }
                if os.environ.get("OSWORLD_SRC_DISABLE_THINKING", "1") not in {"0", "false", "False"}:
                    kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
                try:
                    response = self._client.chat.completions.create(**kwargs)
                except TypeError:
                    kwargs.pop("extra_body", None)
                    response = self._client.chat.completions.create(**kwargs)
                return response.choices[0].message.content or ""
            except Exception as exc:
                last_error = exc
                time.sleep(min(2.0 * attempt, 8.0))
        if last_error is not None:
            raise last_error
        return ""

    @staticmethod
    def _parse_decision(content: str, *, k: int) -> TeacherDecision:
        obj = _first_json_object(content)
        if obj is None:
            return TeacherDecision(accept=True, raw=content, reason="no JSON in teacher response", error="parse")
        accept = bool(obj.get("accept", True))
        try:
            rollback_to = int(obj.get("rollback_to", 0) or 0)
        except (TypeError, ValueError):
            rollback_to = 0
        rollback_to = max(0, min(rollback_to, max(0, k - 1)))
        return TeacherDecision(
            accept=accept,
            rollback_to=rollback_to,
            reason=str(obj.get("reason", ""))[:500],
            raw=content,
        )

    @staticmethod
    def _parse_correction(content: str) -> TeacherCorrection:
        obj = _first_json_object(content)
        if obj is None:
            return TeacherCorrection(raw=content, error="parse")
        raw_actions = obj.get("actions", [])
        if isinstance(raw_actions, str):
            raw_actions = [raw_actions]
        actions = []
        if isinstance(raw_actions, list):
            for raw_action in raw_actions:
                action = _sanitize_action(raw_action)
                if action is not None:
                    actions.append(action)
        return TeacherCorrection(
            action_summary=str(obj.get("action_summary", ""))[:300],
            actions=actions,
            raw=content,
            error=None if actions else "no_valid_actions",
        )
