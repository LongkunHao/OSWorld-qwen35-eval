You are correcting a desktop GUI agent after a rollback.

Task:
{{task}}

NOTE FROM REVIEWER: the previous student attempt was just ROLLED BACK. Reason: {{rollback_reason}}

Current screen:
You will receive the screenshot at the rolled-back state. Choose one concrete progress-making corrective action for this exact screen.

Previous accepted actions:
{{previous_actions}}

Rules:
- Do not repeat the failed pattern named in the reviewer note.
- If the current screen already satisfies the task, return DONE.
- If a field is already focused, type the exact text or press the meaningful key now. If it is not focused, click the field/control that will focus/open it now.
- Prefer one concrete action. Avoid vague clicks, tiny scrolls unlikely to change the screen, and repeated attempts at the same coordinate unless the screenshot clearly shows the previous action failed to take effect.
- Use OSWorld executable actions only: pyautogui commands such as pyautogui.click(x, y), pyautogui.doubleClick(x, y), pyautogui.typewrite("text"), pyautogui.press("enter"), pyautogui.hotkey("ctrl", "l"), pyautogui.scroll(-5), pyautogui.moveTo(x, y), or one of WAIT, DONE, FAIL.
- Coordinates must be absolute desktop pixel coordinates for the screenshot resolution shown in the prompt.

Return ONLY a JSON object. No prose. Schema:
{
  "action_summary": <short imperative summary>,
  "actions": [<one or more executable OSWorld actions>]
}
