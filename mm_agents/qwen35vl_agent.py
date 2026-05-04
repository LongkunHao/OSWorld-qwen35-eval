import base64
import json
import logging
import os
import re
import time
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import openai
from PIL import Image
from requests.exceptions import SSLError

from mm_agents.utils.qwen_vl_utils import smart_resize


logger = None

MAX_RETRY_TIMES = int(os.getenv("OSWORLD_MAX_RETRY_TIMES", "5"))


def process_image(image_bytes: bytes) -> str:
    """Resize + re-encode screenshot and return base64 PNG."""
    image = Image.open(BytesIO(image_bytes))
    width, height = image.size

    resized_height, resized_width = smart_resize(
        height=height,
        width=width,
        factor=32,
        max_pixels=16 * 16 * 4 * 12800,
    )

    image = image.resize((resized_width, resized_height))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


class Qwen35VLAgent:
    """
    Lightweight Qwen3.5-VL agent.

    Characteristics:
    - OpenAI-compatible API only.
    - XML tool-call output format.
    - History truncation by `history_n`.
    - Old screenshot folding by `image_max` / `fold_size`.
    """

    COLLAPSED_SCREENSHOT_TEXT = "This screenshot has been collapsed."

    def __init__(
        self,
        platform: str = "ubuntu",
        model: str = "qwen35-vl",
        max_tokens: int = 32768,
        top_p: float = 0.9,
        temperature: float = 0.0,
        action_space: str = "pyautogui",
        observation_type: str = "screenshot",
        history_n: int = 30,
        add_thought_prefix: bool = False,
        coordinate_type: str = "relative",
        api_backend: str = "openai",
        image_max: int = 3,
        fold_size: int = 10,
        collapse_text: Optional[str] = None,
        enable_src: bool = False,
        src_k: int = 3,
        src_max_interventions: int = 6,
        src_archive_dir: Optional[str] = None,
        src_archive_max_length: int = 60,
        src_archive_max_repeat: int = 4,
        src_teacher_base_url: Optional[str] = None,
        src_teacher_api_key: Optional[str] = None,
        src_teacher_model: Optional[str] = None,
        src_teacher_max_tokens: int = 8192,
        src_teacher_temperature: float = 0.0,
        src_review_context_steps: int = 4,
    ):
        self.platform = platform
        self.model = model
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.temperature = temperature
        self.action_space = action_space
        self.observation_type = observation_type
        self.history_n = history_n
        self.add_thought_prefix = add_thought_prefix
        self.coordinate_type = coordinate_type
        self.api_backend = api_backend
        self.image_max = int(image_max)
        self.fold_size = int(fold_size)
        self.collapse_text = collapse_text or self.COLLAPSED_SCREENSHOT_TEXT

        if action_space != "pyautogui":
            raise ValueError("qwen35vl_agent only supports pyautogui action space")
        if observation_type != "screenshot":
            raise ValueError("qwen35vl_agent only supports screenshot observations")
        if api_backend != "openai":
            raise ValueError("qwen35vl_agent only supports OpenAI-compatible APIs")
        if self.image_max < 1:
            raise ValueError("image_max must be >= 1")
        if self.fold_size < 1:
            raise ValueError("fold_size must be >= 1")

        self.thoughts: List[str] = []
        self.actions: List[str] = []
        self.observations: List[Dict] = []
        self.responses: List[str] = []
        self.screenshots: List[str] = []
        self.action_codes: List[List[str]] = []
        self.folded_prefix_k = 0

        self.src_enabled = bool(enable_src)
        self.src_k = max(1, int(src_k))
        self.src_max_interventions = max(0, int(src_max_interventions))
        self.src_teacher_interventions = 0
        self.src_teacher_decisions: List[Dict[str, Any]] = []
        self.src_branch_records: List[Dict[str, Any]] = []
        self.src_teacher = None
        self.src_archive = None

        if self.src_enabled:
            from mm_agents.src_teacher_review import TeacherReviewer

            self.src_teacher = TeacherReviewer(
                base_url=src_teacher_base_url,
                api_key=src_teacher_api_key,
                model=src_teacher_model,
                max_tokens=src_teacher_max_tokens,
                temperature=src_teacher_temperature,
                review_context_steps=src_review_context_steps,
            )
            if src_archive_dir:
                from mm_agents.src_qd_archive import QDArchive

                self.src_archive = QDArchive(
                    Path(src_archive_dir),
                    max_length=src_archive_max_length,
                    max_repeat=src_archive_max_repeat,
                    max_interventions=self.src_max_interventions,
                )

    @staticmethod
    def _py_string(text: str) -> str:
        return json.dumps("" if text is None else str(text), ensure_ascii=False)

    def _update_folding_state(self, total_screenshots: int) -> None:
        while (total_screenshots - self.folded_prefix_k) > self.image_max:
            self.folded_prefix_k += self.fold_size
        if self.folded_prefix_k > total_screenshots:
            self.folded_prefix_k = total_screenshots

    def _should_collapse_step(self, step_num_1based: int) -> bool:
        return step_num_1based <= self.folded_prefix_k

    def _wrap_tool_response(self, parts: List[Dict]) -> List[Dict]:
        return (
            [{"type": "text", "text": "<tool_response>\n"}]
            + parts
            + [{"type": "text", "text": "\n</tool_response>"}]
        )

    @staticmethod
    def _sanitize_messages_for_dump(messages: List[Dict]) -> List[Dict]:
        sanitized: List[Dict] = []
        for message in messages:
            cloned = {"role": message.get("role"), "content": []}
            for part in message.get("content", []) or []:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    url = ((part.get("image_url") or {}).get("url")) or ""
                    if url.startswith("data:image/"):
                        cloned["content"].append(
                            {
                                "type": "image_url",
                                "image_url": {"url": url[:40] + "...<omitted>"},
                            }
                        )
                    else:
                        cloned["content"].append(part)
                else:
                    cloned["content"].append(part)
            sanitized.append(cloned)
        return sanitized

    def predict(self, instruction: str, obs: Dict) -> Tuple[str, List[str]]:
        screenshot_bytes = obs["screenshot"]

        original_img = Image.open(BytesIO(screenshot_bytes))
        original_width, original_height = original_img.size

        processed_b64 = process_image(screenshot_bytes)
        processed_img = Image.open(BytesIO(base64.b64decode(processed_b64)))
        processed_width, processed_height = processed_img.size

        self.screenshots.append(processed_b64)
        total_steps = len(self.screenshots)
        self._update_folding_state(total_steps)

        start_step = max(1, total_steps - self.history_n)

        previous_actions = [
            f"Step {i + 1}: {self.actions[i]}"
            for i in range(0, min(start_step - 1, len(self.actions)))
        ]
        previous_actions_str = "\n".join(previous_actions) if previous_actions else "None"

        description_prompt_lines = [
            "Use a mouse and keyboard to interact with a computer, and take screenshots.",
            "* This is an interface to a desktop GUI. You do not have access to a terminal or applications menu. You must click on desktop icons to start applications.",
            "* Some applications may take time to start or process actions, so you may need to wait and take successive screenshots to see the results of your actions.",
            (
                f"* The screen's resolution is {processed_width}x{processed_height}."
                if self.coordinate_type == "absolute"
                else "* The screen's resolution is 1000x1000."
            ),
            "* Whenever you intend to move the cursor to click on an element like an icon, you should consult a screenshot to determine the coordinates of the element before moving the cursor.",
            "* If you tried clicking on a program or link but it failed to load, even after waiting, try adjusting your cursor position so that the tip of the cursor visually falls on the element that you want to click.",
            "* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges unless asked.",
        ]
        description_prompt = "\n".join(description_prompt_lines)

        action_description_prompt = """
* `key`: Performs key down presses on the arguments passed in order, then performs key releases in reverse order.
* `type`: Type a string of text on the keyboard.
* `mouse_move`: Move the cursor to a specified (x, y) pixel coordinate on the screen.
* `left_click`: Click the left mouse button at a specified (x, y) pixel coordinate on the screen. Optional `text` parameter can specify modifier keys (e.g., "ctrl", "shift", "ctrl+shift") that will be held during the click.
* `left_click_drag`: Click and drag the cursor to a specified (x, y) coordinate.
* `right_click`: Click the right mouse button at a specified (x, y) pixel coordinate on the screen. Optional `text` parameter can specify modifier keys that will be held during the click.
* `middle_click`: Click the middle mouse button at a specified (x, y) pixel coordinate on the screen. Optional `text` parameter can specify modifier keys that will be held during the click.
* `double_click`: Double-click the left mouse button at a specified (x, y) pixel coordinate on the screen. Optional `text` parameter can specify modifier keys that will be held during the click.
* `triple_click`: Triple-click the left mouse button at a specified (x, y) pixel coordinate on the screen (simulated as double-click since it's the closest action). Optional `text` parameter can specify modifier keys that will be held during the click.
* `scroll`: Performs a scroll of the mouse scroll wheel. Optional `text` parameter can specify a modifier key (e.g., "shift", "ctrl") that will be held during scrolling.
* `hscroll`: Performs a horizontal scroll (mapped to regular scroll). Optional `text` parameter can specify a modifier key that will be held during scrolling.
* `wait`: Wait specified seconds for the change to happen.
* `terminate`: Terminate the current task and report its completion status.
* `answer`: Answer a question."""

        tools_def = {
            "type": "function",
            "function": {
                "name": "computer_use",
                "description": description_prompt,
                "parameters": {
                    "type": "object",
                    "required": ["action"],
                    "properties": {
                        "action": {
                            "type": "string",
                            "description": action_description_prompt,
                            "enum": [
                                "key",
                                "type",
                                "mouse_move",
                                "left_click",
                                "left_click_drag",
                                "right_click",
                                "middle_click",
                                "double_click",
                                "triple_click",
                                "scroll",
                                "hscroll",
                                "wait",
                                "terminate",
                                "answer",
                            ],
                        },
                        "keys": {"type": "array", "description": "Required only by `action=key`."},
                        "text": {
                            "type": "string",
                            "description": "Required by `action=type` and `action=answer`. Optional for click actions (left_click, right_click, middle_click, double_click, triple_click) to specify modifier keys (e.g., 'ctrl', 'shift', 'ctrl+shift'). Optional for scroll actions (scroll, hscroll) to specify a modifier key (e.g., 'shift', 'ctrl') to hold during scrolling.",
                        },
                        "coordinate": {"type": "array", "description": "(x, y) coordinates."},
                        "pixels": {"type": "number", "description": "Scroll amount."},
                        "time": {"type": "number", "description": "Seconds to wait."},
                        "status": {
                            "type": "string",
                            "description": "Task status for terminate.",
                            "enum": ["success", "failure"],
                        },
                    },
                },
            },
        }

        system_prompt = (
            "You are a multi-purpose intelligent assistant. Based on my requests, you can use tools to help me complete various tasks.\n\n"
            "# Tools\n\n"
            "You have access to the following functions:\n\n"
            "<tools>\n"
            + json.dumps(tools_def)
            + "\n</tools>\n\n"
            "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
            "<tool_call>\n"
            "<function=example_function_name>\n"
            "<parameter=example_parameter_1>\n"
            "value_1\n"
            "</parameter>\n"
            "<parameter=example_parameter_2>\n"
            "This is the value for the second parameter\n"
            "that can span\n"
            "multiple lines\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>\n\n"
            "<IMPORTANT>\n"
            "Reminder:\n"
            "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
            "- Required parameters MUST be specified\n"
            "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
            "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
            f"- The current date is {datetime.today().strftime('%A, %B %d, %Y')}.\n"
            f"- Collapsed screenshots appear as text: {self.collapse_text}\n"
            "</IMPORTANT>\n\n"
            "# Response format\n\n"
            "Response format for every step:\n"
            "1) Action: a short imperative describing what to do in the UI.\n"
            "2) A single <tool_call>...</tool_call> block.\n\n"
            "Rules:\n"
            "- Output exactly in the order: Action, <tool_call>.\n"
            "- Be brief: one sentence for Action.\n"
            "- Do not output anything else outside those parts.\n"
            "- If finishing, use action=terminate in the tool call."
        )

        instruction_prompt = (
            f"\nPlease generate the next move according to the UI screenshot, instruction and previous actions.\n\n"
            f"Instruction: {instruction}\n\n"
            f"Previous actions:\n"
            f"{previous_actions_str}"
        )

        messages: List[Dict] = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]}
        ]

        for step_num in range(start_step, total_steps + 1):
            is_first_turn = step_num == start_step
            is_collapsed = self._should_collapse_step(step_num)

            if is_collapsed:
                parts = [{"type": "text", "text": self.collapse_text}]
                if is_first_turn:
                    # Align with the formal agent: when the first historical image is
                    # collapsed, keep only the instruction/user text instead of adding
                    # an extra placeholder block.
                    user_content = [{"type": "text", "text": instruction_prompt}]
                else:
                    user_content = self._wrap_tool_response(parts)
                messages.append({"role": "user", "content": user_content})
            else:
                img_url = f"data:image/png;base64,{self.screenshots[step_num - 1]}"
                if is_first_turn:
                    user_content = [
                        {"type": "image_url", "image_url": {"url": img_url}},
                        {"type": "text", "text": instruction_prompt},
                    ]
                else:
                    user_content = self._wrap_tool_response(
                        [{"type": "image_url", "image_url": {"url": img_url}}]
                    )
                messages.append({"role": "user", "content": user_content})

            if step_num <= total_steps - 1 and (step_num - 1) < len(self.responses):
                messages.append(
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": self.responses[step_num - 1]}],
                    }
                )

        try:
            draft_dir = "./draft/message_cache"
            os.makedirs(draft_dir, exist_ok=True)
            step_idx = total_steps - 1
            message_file_path = os.path.join(draft_dir, f"qwen35vl_messages_step_{step_idx}.json")
            with open(message_file_path, "w", encoding="utf-8") as file_obj:
                json.dump(self._sanitize_messages_for_dump(messages), file_obj, ensure_ascii=False, indent=2)
        except Exception as exc:
            if logger:
                logger.warning("[Qwen35VLAgent] failed to dump debug messages: %s", exc)

        response = self.call_llm(
            {
                "model": self.model,
                "messages": messages,
                "max_tokens": self.max_tokens,
                "top_p": self.top_p,
                "temperature": self.temperature,
            },
            self.model,
        )

        if logger:
            logger.info("Qwen35VL Output: %s", response)
        self.responses.append(response or "")

        low_level_instruction, pyautogui_code = self.parse_response(
            response or "",
            original_width=original_width,
            original_height=original_height,
            processed_width=processed_width,
            processed_height=processed_height,
        )

        if logger:
            logger.info("Low level instruction: %s", low_level_instruction)
            logger.info("Pyautogui code: %s", pyautogui_code)

        self.actions.append(low_level_instruction)
        self.action_codes.append(list(pyautogui_code))
        return response or "", pyautogui_code

    def parse_response(
        self,
        response: str,
        original_width: int = None,
        original_height: int = None,
        processed_width: int = None,
        processed_height: int = None,
    ) -> Tuple[str, List[str]]:
        low_level_instruction = ""
        pyautogui_code: List[str] = []

        if not response or not response.strip():
            return low_level_instruction, pyautogui_code

        def adjust_coordinates(x: float, y: float) -> Tuple[int, int]:
            if not (original_width and original_height):
                return int(x), int(y)
            if self.coordinate_type == "absolute":
                if processed_width and processed_height:
                    x_scale = original_width / processed_width
                    y_scale = original_height / processed_height
                    return int(x * x_scale), int(y * y_scale)
                return int(x), int(y)
            x_scale = original_width / 999
            y_scale = original_height / 999
            return int(x * x_scale), int(y * y_scale)

        def parse_xml_tool_call(xml_content: str) -> Optional[Dict]:
            params: Dict = {}
            func_match = re.search(r"<function=([^>]+)>", xml_content)
            if not func_match or func_match.group(1) != "computer_use":
                return None

            for match in re.finditer(r"<parameter=([^>]+)>\s*(.*?)\s*</parameter>", xml_content, re.DOTALL):
                name = match.group(1)
                value = match.group(2).strip()
                if value.startswith("[") or value.startswith("{"):
                    try:
                        params[name] = json.loads(value)
                        continue
                    except json.JSONDecodeError:
                        pass
                params[name] = value
            return params

        def parse_keys(raw_keys):
            if isinstance(raw_keys, str):
                try:
                    raw_keys = json.loads(raw_keys)
                except Exception:
                    raw_keys = [raw_keys]
            if isinstance(raw_keys, list):
                return [str(key).strip() for key in raw_keys]
            return [str(raw_keys).strip()]

        def parse_coordinate(raw_coord):
            if isinstance(raw_coord, str):
                try:
                    raw_coord = json.loads(raw_coord)
                except Exception:
                    return None
            if isinstance(raw_coord, list) and len(raw_coord) >= 2:
                return raw_coord[0], raw_coord[1]
            return None

        def process_tool_call_params(params: Dict) -> None:
            action = params.get("action")
            if not action:
                return

            coordinate = parse_coordinate(params.get("coordinate"))
            text = params.get("text")

            def press_modifier_keys() -> None:
                if text:
                    for key in str(text).split("+"):
                        key = key.strip().lower()
                        if key:
                            pyautogui_code.append(f"pyautogui.keyDown({self._py_string(key)})")

            def release_modifier_keys() -> None:
                if text:
                    keys = [key.strip().lower() for key in str(text).split("+") if key.strip()]
                    for key in reversed(keys):
                        pyautogui_code.append(f"pyautogui.keyUp({self._py_string(key)})")

            if action == "left_click":
                press_modifier_keys()
                if coordinate:
                    x, y = adjust_coordinates(*coordinate)
                    pyautogui_code.append(f"pyautogui.click({x}, {y})")
                else:
                    pyautogui_code.append("pyautogui.click()")
                release_modifier_keys()
            elif action == "right_click":
                press_modifier_keys()
                if coordinate:
                    x, y = adjust_coordinates(*coordinate)
                    pyautogui_code.append(f"pyautogui.rightClick({x}, {y})")
                else:
                    pyautogui_code.append("pyautogui.rightClick()")
                release_modifier_keys()
            elif action == "middle_click":
                press_modifier_keys()
                if coordinate:
                    x, y = adjust_coordinates(*coordinate)
                    pyautogui_code.append(f"pyautogui.middleClick({x}, {y})")
                else:
                    pyautogui_code.append("pyautogui.middleClick()")
                release_modifier_keys()
            elif action == "double_click":
                press_modifier_keys()
                if coordinate:
                    x, y = adjust_coordinates(*coordinate)
                    pyautogui_code.append(f"pyautogui.doubleClick({x}, {y})")
                else:
                    pyautogui_code.append("pyautogui.doubleClick()")
                release_modifier_keys()
            elif action == "triple_click":
                press_modifier_keys()
                if coordinate:
                    x, y = adjust_coordinates(*coordinate)
                    pyautogui_code.append(f"pyautogui.doubleClick({x}, {y})")
                else:
                    pyautogui_code.append("pyautogui.doubleClick()")
                release_modifier_keys()
            elif action == "type":
                text = params.get("text", "")
                pyautogui_code.append(f"pyautogui.typewrite({self._py_string(text)})")
            elif action == "key":
                keys = parse_keys(params.get("keys", []))
                keys_str = ", ".join(self._py_string(key) for key in keys)
                if len(keys) > 1:
                    pyautogui_code.append(f"pyautogui.hotkey({keys_str})")
                else:
                    pyautogui_code.append(f"pyautogui.press({keys_str})")
            elif action in {"scroll", "hscroll"}:
                press_modifier_keys()
                pixels = params.get("pixels", 0)
                try:
                    pixels = int(float(pixels))
                except Exception:
                    pixels = 0
                pyautogui_code.append(f"pyautogui.scroll({pixels})")
                release_modifier_keys()
            elif action == "wait":
                pyautogui_code.append("WAIT")
            elif action in {"terminate", "answer"}:
                pyautogui_code.append("DONE")
            elif action == "mouse_move":
                if coordinate:
                    x, y = adjust_coordinates(*coordinate)
                    pyautogui_code.append(f"pyautogui.moveTo({x}, {y})")
                else:
                    pyautogui_code.append("pyautogui.moveTo(0, 0)")
            elif action == "left_click_drag":
                if coordinate:
                    x, y = adjust_coordinates(*coordinate)
                    duration = 0.5
                    if "duration" in params:
                        try:
                            duration = float(params["duration"])
                        except Exception:
                            duration = 0.5
                    pyautogui_code.append(f"pyautogui.dragTo({x}, {y}, duration={duration})")
                else:
                    pyautogui_code.append("pyautogui.dragTo(0, 0)")

        for line in response.split("\n"):
            stripped = line.strip()
            if stripped.lower().startswith("action:"):
                low_level_instruction = stripped.split("Action:", 1)[-1].strip()
                break

        for tool_call_match in re.finditer(r"<tool_call>(.*?)</tool_call>", response, re.DOTALL):
            params = parse_xml_tool_call(tool_call_match.group(1))
            if params:
                process_tool_call_params(params)

        if not low_level_instruction and pyautogui_code:
            first_code = pyautogui_code[0]
            if first_code == "DONE":
                low_level_instruction = "Task completed"
            elif first_code == "WAIT":
                low_level_instruction = "Waiting"
            elif "." in first_code:
                low_level_instruction = f"Performing {first_code.split('.', 1)[1].split('(', 1)[0]} action"
            else:
                low_level_instruction = "Performing action"

        return low_level_instruction, pyautogui_code

    @staticmethod
    def _scale_teacher_action_coordinates(
        actions: List[str],
        *,
        source_size: Tuple[int, int],
        target_size: Tuple[int, int],
    ) -> List[str]:
        source_width, source_height = source_size
        target_width, target_height = target_size
        if source_width <= 0 or source_height <= 0:
            return list(actions)
        if source_size == target_size:
            return list(actions)

        pattern = re.compile(
            r"(pyautogui\.(?:click|rightClick|middleClick|doubleClick|moveTo|dragTo)\(\s*)"
            r"(-?\d+(?:\.\d+)?)"
            r"(\s*,\s*)"
            r"(-?\d+(?:\.\d+)?)"
        )

        def replace(match: re.Match) -> str:
            x = int(float(match.group(2)) * target_width / source_width)
            y = int(float(match.group(4)) * target_height / source_height)
            return f"{match.group(1)}{x}{match.group(3)}{y}"

        return [pattern.sub(replace, action) if isinstance(action, str) else action for action in actions]

    def src_should_review(self, branch_start: int, current_steps: int, done: bool, max_steps: int) -> bool:
        if not self.src_enabled:
            return False
        if current_steps <= branch_start:
            return False
        return (current_steps - branch_start) >= self.src_k or done or current_steps >= max_steps

    def src_truncate(self, n_steps: int) -> None:
        n_steps = max(0, int(n_steps))
        del self.screenshots[n_steps:]
        del self.responses[n_steps:]
        del self.actions[n_steps:]
        del self.action_codes[n_steps:]
        self.folded_prefix_k = min(self.folded_prefix_k, n_steps)

    def _src_review_context(self, branch_start: int):
        if self.src_teacher is None:
            return []
        from mm_agents.src_teacher_review import ReviewContextStep

        context_count = max(0, int(getattr(self.src_teacher, "review_context_steps", 0) or 0))
        if context_count <= 0 or branch_start <= 0:
            return []
        start = max(0, branch_start - context_count)
        context = []
        for step_idx in range(start, branch_start):
            if step_idx >= len(self.screenshots):
                continue
            context.append(
                ReviewContextStep(
                    absolute_step=step_idx,
                    screenshot_b64=self.screenshots[step_idx],
                    action_summary=self.actions[step_idx] if step_idx < len(self.actions) else "",
                    actions=list(self.action_codes[step_idx]) if step_idx < len(self.action_codes) else [],
                )
            )
        return context

    def src_review_branch(self, instruction: str, branch_start: int, post_obs: Dict):
        from mm_agents.src_teacher_review import BranchStep, TeacherDecision

        if not self.src_enabled or self.src_teacher is None:
            return TeacherDecision(accept=True, reason="SRC disabled")
        if self.src_teacher_interventions >= self.src_max_interventions:
            return TeacherDecision(accept=True, reason="teacher intervention budget exhausted")

        branch_end = len(self.screenshots)
        branch = []
        for step_idx in range(branch_start, branch_end):
            branch.append(
                BranchStep(
                    index_in_branch=step_idx - branch_start,
                    screenshot_b64=self.screenshots[step_idx],
                    response=self.responses[step_idx] if step_idx < len(self.responses) else "",
                    action_summary=self.actions[step_idx] if step_idx < len(self.actions) else "",
                    actions=list(self.action_codes[step_idx]) if step_idx < len(self.action_codes) else [],
                )
            )
        if not branch:
            return TeacherDecision(accept=True, reason="empty branch")

        post_branch_screenshot_b64 = process_image(post_obs["screenshot"])
        decision = self.src_teacher.review(
            task=instruction,
            branch_start=branch_start,
            branch=branch,
            post_branch_screenshot_b64=post_branch_screenshot_b64,
            accepted_prefix=self._src_review_context(branch_start),
        )
        record = decision.to_record()
        record.update({"branch_start": branch_start, "branch_end": branch_end})
        self.src_teacher_decisions.append(record)
        self.src_branch_records.append(
            {
                "branch_start": branch_start,
                "branch_end": branch_end,
                "steps": [
                    {
                        "absolute_step": branch_start + step.index_in_branch,
                        "action_summary": step.action_summary,
                        "actions": step.actions,
                    }
                    for step in branch
                ],
                "decision": record,
            }
        )
        if not decision.accept:
            self.src_teacher_interventions += 1
        return decision

    def _src_previous_actions_text(self) -> str:
        if not self.actions:
            return "None"
        return "\n".join(f"Step {idx + 1}: {action}" for idx, action in enumerate(self.actions))

    def _src_action_summary_from_actions(self, actions: List[str]) -> str:
        if not actions:
            return "No corrective action"
        first_action = actions[0]
        if first_action == "DONE":
            return "Task completed"
        if first_action == "WAIT":
            return "Wait for the interface"
        if first_action == "FAIL":
            return "Report failure"
        match = re.search(r"pyautogui\.([A-Za-z_]+)", first_action)
        if match:
            return f"Perform {match.group(1)} action"
        return "Perform corrective action"

    def src_correct(self, instruction: str, rollback_reason: str, obs: Dict) -> Tuple[str, List[str]]:
        if not self.src_enabled or self.src_teacher is None:
            return "", []

        screenshot_bytes = obs["screenshot"]
        original_img = Image.open(BytesIO(screenshot_bytes))
        original_width, original_height = original_img.size
        processed_b64 = process_image(screenshot_bytes)
        processed_img = Image.open(BytesIO(base64.b64decode(processed_b64)))
        processed_width, processed_height = processed_img.size

        correction = self.src_teacher.correct(
            task=instruction,
            current_screenshot_b64=processed_b64,
            previous_actions=self._src_previous_actions_text(),
            rollback_reason=rollback_reason,
            screen_size=(processed_width, processed_height),
        )
        actions = self._scale_teacher_action_coordinates(
            correction.actions,
            source_size=(processed_width, processed_height),
            target_size=(original_width, original_height),
        )
        response = correction.response_text()
        action_summary = correction.action_summary or self._src_action_summary_from_actions(actions)
        if not actions:
            return response, []

        self.screenshots.append(processed_b64)
        self._update_folding_state(len(self.screenshots))
        self.responses.append(response)
        self.actions.append(action_summary)
        self.action_codes.append(list(actions))
        return response, actions

    def src_archive_admit(self, example: Dict, result: float, example_result_dir: str) -> Optional[Dict[str, Any]]:
        if not self.src_enabled or self.src_archive is None:
            return None
        passed = float(result) > 0.0
        task_id = str(example.get("id") or Path(example_result_dir).name or "unknown")
        trajectory = {
            "instruction": example.get("instruction", ""),
            "actions_per_step": [list(step_actions) for step_actions in self.action_codes],
            "action_summaries": list(self.actions),
            "responses": list(self.responses),
            "teacher_decisions": list(self.src_teacher_decisions),
            "branch_records": list(self.src_branch_records),
            "teacher_interventions": self.src_teacher_interventions,
            "result": float(result),
            "result_dir": example_result_dir,
        }
        quality_score = float(result) - 0.001 * len(self.action_codes) - 0.01 * self.src_teacher_interventions
        return self.src_archive.admit(
            task_id=task_id,
            passed=passed,
            trajectory=trajectory,
            quality_score=quality_score,
        )

    @staticmethod
    def _extract_content_text(content) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, dict):
                    if "text" in part:
                        parts.append(part.get("text", ""))
                else:
                    text = getattr(part, "text", None)
                    if text:
                        parts.append(text)
            return "".join(parts)
        return str(content)

    def call_llm(self, payload: Dict, model: str) -> str:
        base_url = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")
        api_key = os.environ.get("OPENAI_API_KEY", "dummy")
        default_timeout = str(
            float(os.environ.get("OSWORLD_HTTP_CONNECT_TIMEOUT", "10"))
            + float(os.environ.get("OSWORLD_HTTP_READ_TIMEOUT", "120"))
        )
        timeout_s = float(os.environ.get("OSWORLD_OPENAI_TIMEOUT", default_timeout))

        try:
            client = openai.OpenAI(base_url=base_url, api_key=api_key, timeout=timeout_s)
        except TypeError:
            client = openai.OpenAI(base_url=base_url, api_key=api_key)

        retryable_types = tuple(
            exc
            for exc in [
                SSLError,
                getattr(openai, "APIConnectionError", None),
                getattr(openai, "APITimeoutError", None),
                getattr(openai, "RateLimitError", None),
                getattr(openai, "InternalServerError", None),
            ]
            if isinstance(exc, type)
        )

        last_err: Optional[Exception] = None
        for attempt in range(1, MAX_RETRY_TIMES + 1):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=payload["messages"],
                    max_tokens=payload.get("max_tokens", self.max_tokens),
                    temperature=payload.get("temperature", self.temperature),
                    top_p=payload.get("top_p", self.top_p),
                )
                content = response.choices[0].message.content
                return self._extract_content_text(content)
            except retryable_types as exc:
                last_err = exc
                if logger:
                    logger.warning(
                        "[Qwen35VLAgent] call_llm failed attempt %d/%d: %s",
                        attempt,
                        MAX_RETRY_TIMES,
                        exc,
                    )
                time.sleep(min(5.0 * attempt, 30.0))

        if last_err is not None:
            raise last_err
        return ""

    def reset(self, _logger=None, **kwargs):
        global logger
        logger = _logger if _logger is not None else logging.getLogger("desktopenv.qwen35vl_agent")
        self.thoughts = []
        self.actions = []
        self.observations = []
        self.responses = []
        self.screenshots = []
        self.action_codes = []
        self.folded_prefix_k = 0
        self.src_teacher_interventions = 0
        self.src_teacher_decisions = []
        self.src_branch_records = []
