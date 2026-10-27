"""双手关节键盘。

按住对应键，该关节持续转动；松开停住。每组前一个键正向，后一个键反向。
夹爪键切换开合。字母键、主键盘数字和数字小键盘都认。

Piper 每条臂 6 个关节，左夹爪是 L。OpenArm 多第 7 关节：左臂 O/L，右臂 1/3，
左夹爪改到分号键，避免和左臂关节 7 抢 L。
"""

from __future__ import annotations

import weakref
from collections.abc import Callable

import numpy as np

# key -> (side, joint_index, sign). joint_index 从 0 起。
_ARM6_BINDINGS: dict[str, tuple[str, int, float]] = {
    "W": ("left", 0, 1.0),
    "S": ("left", 0, -1.0),
    "A": ("left", 1, 1.0),
    "D": ("left", 1, -1.0),
    "Y": ("left", 2, 1.0),
    "H": ("left", 2, -1.0),
    "U": ("left", 3, 1.0),
    "J": ("left", 3, -1.0),
    "Q": ("left", 4, 1.0),
    "E": ("left", 4, -1.0),
    "I": ("left", 5, 1.0),
    "K": ("left", 5, -1.0),
    "UP": ("right", 0, 1.0),
    "DOWN": ("right", 0, -1.0),
    "LEFT": ("right", 1, 1.0),
    "RIGHT": ("right", 1, -1.0),
    "PAGE_UP": ("right", 2, 1.0),
    "PAGE_DOWN": ("right", 2, -1.0),
    "8": ("right", 3, 1.0),
    "NUMPAD_8": ("right", 3, 1.0),
    "2": ("right", 3, -1.0),
    "NUMPAD_2": ("right", 3, -1.0),
    "4": ("right", 4, 1.0),
    "NUMPAD_4": ("right", 4, 1.0),
    "6": ("right", 4, -1.0),
    "NUMPAD_6": ("right", 4, -1.0),
    "7": ("right", 5, 1.0),
    "NUMPAD_7": ("right", 5, 1.0),
    "9": ("right", 5, -1.0),
    "NUMPAD_9": ("right", 5, -1.0),
}
# OpenArm 左右肩轴镜像：左臂 +J1 向后、+J2 向内；右臂 +J1 向前、+J2 向外。
# 因此 W/↑ 向前、S/↓ 向后、A/→ 向外、D/← 向内。Piper 基座同向，不套这组符号。
_OPENARM_SHOULDER: dict[str, tuple[str, int, float]] = {
    "W": ("left", 0, -1.0),
    "S": ("left", 0, 1.0),
    "A": ("left", 1, -1.0),
    "D": ("left", 1, 1.0),
    "UP": ("right", 0, 1.0),
    "DOWN": ("right", 0, -1.0),
    "RIGHT": ("right", 1, 1.0),
    "LEFT": ("right", 1, -1.0),
}
# carb.input.KeyboardInput.SEMICOLON.name == "SEMICOLON"；字符串形式也认。
_OPENARM_EXTRA: dict[str, tuple[str, int, float]] = {
    "O": ("left", 6, 1.0),
    "L": ("left", 6, -1.0),
    "1": ("right", 6, 1.0),
    "NUMPAD_1": ("right", 6, 1.0),
    "3": ("right", 6, -1.0),
    "NUMPAD_3": ("right", 6, -1.0),
}
_PIPER_GRIPPERS = {"L": "left", "0": "right", "NUMPAD_0": "right"}
_OPENARM_GRIPPERS = {"SEMICOLON": "left", ";": "left", "0": "right", "NUMPAD_0": "right"}

_PIPER_HELP = """\
[teleop] both arms, hold to move, release to stop. Click the sim window first.
  left  J1 W/S  J2 A/D  J3 Y/H  J4 U/J  J5 Q/E  J6 I/K  gripper L
  right J1 Up/Down  J2 Left/Right  J3 PageUp/PageDown  J4 8/2  J5 4/6  J6 7/9  gripper 0
  first key of each pair is positive. L and 0 toggle the gripper.
"""
_OPENARM_HELP = """\
[teleop] both arms, hold to move, release to stop. Click the sim window first.
  left  J1 W/S forward/back  J2 A/D out/in  J3 Y/H  J4 U/J  J5 Q/E  J6 I/K  J7 O/L  gripper ;
  right J1 Up/Down forward/back  J2 Right/Left out/in  J3 PageUp/PageDown  J4 8/2  J5 4/6  J6 7/9  J7 1/3  gripper 0
  J1/J2 match on both arms. Other pairs: first key is positive. ; and 0 toggle the gripper.
"""
CONTROL_HELP = _PIPER_HELP


def control_help(arm_dof: int) -> str:
    return _OPENARM_HELP if int(arm_dof) >= 7 else _PIPER_HELP


def _layout(arm_dof: int) -> tuple[dict[str, tuple[str, int, float]], dict[str, str]]:
    if int(arm_dof) >= 7:
        bindings = dict(_ARM6_BINDINGS)
        bindings.update(_OPENARM_SHOULDER)
        bindings.update(_OPENARM_EXTRA)
        return bindings, dict(_OPENARM_GRIPPERS)
    return dict(_ARM6_BINDINGS), dict(_PIPER_GRIPPERS)


def _canon(name: str) -> str:
    key = name.upper()
    if key.startswith("KEY_") and key[4:].isdigit():
        return key[4:]
    return key


class DualArmKeyState:
    """不依赖仿真器的按键状态，方便单测。"""

    def __init__(self, sensitivity: float = 0.04, arm_dof: int = 6) -> None:
        if int(arm_dof) < 1:
            raise ValueError(f"arm_dof must be positive, got {arm_dof}")
        self.sensitivity = float(sensitivity)
        self.arm_dof = int(arm_dof)
        self._bindings, self._grippers = _layout(self.arm_dof)
        self._rate = {
            "left": np.zeros(self.arm_dof, dtype=np.float32),
            "right": np.zeros(self.arm_dof, dtype=np.float32),
        }
        self._close = {"left": False, "right": False}
        self._down: set[str] = set()
        self._callbacks: dict[str, Callable] = {}

    def add_callback(self, key: str, func: Callable) -> None:
        self._callbacks[_canon(key)] = func

    def reset(self) -> None:
        for side in ("left", "right"):
            self._rate[side][:] = 0.0
            self._close[side] = False
        self._down.clear()

    def on_key(self, name: str, pressed: bool) -> None:
        key = _canon(name)
        if pressed:
            if key in self._down:
                return
            self._down.add(key)
            callback = self._callbacks.get(key)
            if callback is not None:
                callback()
            if key in self._grippers:
                self._close[self._grippers[key]] = not self._close[self._grippers[key]]
                return
            self._add_joint(key, 1.0)
            return
        if key not in self._down:
            return
        self._down.discard(key)
        if key in self._grippers:
            return
        self._add_joint(key, -1.0)

    def commands(self) -> tuple[np.ndarray, np.ndarray, float, float]:
        return (
            self._rate["left"].copy(),
            self._rate["right"].copy(),
            -1.0 if self._close["left"] else 1.0,
            -1.0 if self._close["right"] else 1.0,
        )

    def _add_joint(self, key: str, direction: float) -> None:
        binding = self._bindings.get(key)
        if binding is None:
            return
        side, index, sign = binding
        if index >= self.arm_dof:
            return
        delta = np.float32(self.sensitivity * sign)
        if direction < 0.0:
            delta = -delta
        self._rate[side][index] = np.float32(self._rate[side][index] + delta)


class DualArmKeyboard(DualArmKeyState):
    """订阅 Isaac Sim 窗口键盘。左右臂各 arm_dof 个关节速度，外加夹爪开合。"""

    def __init__(self, sensitivity: float = 0.04, arm_dof: int = 6) -> None:
        super().__init__(sensitivity=sensitivity, arm_dof=arm_dof)
        import carb
        import omni

        self._carb = carb
        self._appwindow = omni.appwindow.get_default_app_window()
        self._input = carb.input.acquire_input_interface()
        self._keyboard = self._appwindow.get_keyboard()
        self._keyboard_sub = self._input.subscribe_to_keyboard_events(
            self._keyboard,
            lambda event, *args, obj=weakref.proxy(self): obj._on_keyboard_event(event, *args),
        )
        disable_conflicting_hotkeys(set(self._bindings) | set(self._grippers))

    def __del__(self) -> None:
        sub = getattr(self, "_keyboard_sub", None)
        if sub is None:
            return
        self._input.unsubscribe_to_keyboard_events(self._keyboard, sub)
        self._keyboard_sub = None

    def advance(self) -> tuple[np.ndarray, np.ndarray, float, float]:
        return self.commands()

    def _on_keyboard_event(self, event, *args, **kwargs):
        kind = event.type
        pressed = kind == self._carb.input.KeyboardEventType.KEY_PRESS
        released = kind == self._carb.input.KeyboardEventType.KEY_RELEASE
        if pressed or released:
            self.on_key(event.input.name, pressed)
        return True


def disable_conflicting_hotkeys(keys: set[str] | None = None) -> None:
    """卸掉和双手键位重合、且没有修饰键的界面快捷键，避免 Q/W/E 去切左侧工具。"""
    try:
        import omni.kit.hotkeys.core as hotkeys
    except Exception as exc:
        print(f"[teleop] hotkey registry unavailable: {exc}")
        return
    registry = hotkeys.get_hotkey_registry()
    if keys is None:
        keys = set(_ARM6_BINDINGS) | set(_PIPER_GRIPPERS)
    blocked = {_canon(key) for key in keys}
    removed: list[str] = []
    for hotkey in list(registry.get_all_hotkeys()):
        text = (hotkey.key_text or "").upper()
        if "+" in text:
            continue
        plain = text.replace(" ", "")
        if plain not in blocked:
            continue
        try:
            if registry.deregister_hotkey(hotkey):
                removed.append(plain)
        except Exception:
            continue
    if removed:
        print("[teleop] disabled UI hotkeys: " + ", ".join(sorted(set(removed))))
