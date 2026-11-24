"""Keyboard jogging through the shared joint action adapter."""
from __future__ import annotations

import math
import weakref

import numpy as np

from simulation_rl_infra.sim_tensors import as_torch


class JointKeyboardController:
    """Jog one configured arm at a time, retaining targets when keys are released."""

    JOINT_KEYS = (("Q", "A"), ("W", "S"), ("E", "D"), ("R", "F"),
                  ("T", "G"), ("Y", "H"), ("U", "J"), ("I", "K"), ("O", "L"))

    def __init__(self, adapter, *, joint_speed_degrees: float = 30.0,
                 gripper_speed_percent: float = 100.0) -> None:
        if not all(math.isfinite(v) and v > 0 for v in (joint_speed_degrees, gripper_speed_percent)):
            raise ValueError("keyboard joint/gripper speeds must be finite and positive")
        state = adapter.observe().detach().cpu().numpy()
        if state.shape != (1, adapter.spec.action_dim):
            raise ValueError("keyboard teleoperation requires exactly one environment")
        if any(len(arm.joints) > len(self.JOINT_KEYS) for arm in adapter.spec.arms):
            raise ValueError("keyboard supports up to nine joints per configured arm")
        self.adapter = adapter
        self.targets = state[0].copy()
        self.joint_speed = (joint_speed_degrees if adapter.spec.units == "degrees"
                            else math.radians(joint_speed_degrees))
        lo, hi = adapter.spec.gripper_range
        self.gripper_speed = gripper_speed_percent * (hi - lo) / 100.0
        self.active_arm = 0
        self.stop_requested = False
        self._pressed: set[str] = set()
        self._hold_requested = False
        self._input = self._keyboard = self._subscription = self._window = None
        # Express simulator limits in the existing action convention. Clamping
        # retained targets avoids accumulating unreachable commands at a limit.
        bounds = []
        for arm, (ids, _) in zip(adapter.spec.arms, adapter.indices):
            robot = adapter.robots[arm.robot]
            limits = as_torch(robot.data.soft_joint_pos_limits)[0, ids].detach().cpu().numpy().copy()
            if adapter.spec.mode == "default_offset":
                limits -= as_torch(robot.data.default_joint_pos)[0, ids].detach().cpu().numpy()[:, None]
            limits = (limits - np.asarray(arm.offsets)[:, None]) * np.asarray(arm.signs)[:, None]
            if adapter.spec.units == "degrees":
                limits = np.rad2deg(limits)
            bounds.extend((min(pair), max(pair)) for pair in limits)
            bounds.append((lo, hi))
        self._lower, self._upper = np.asarray(bounds, dtype=np.float32).T
        np.clip(self.targets, self._lower, self._upper, out=self.targets)

    def arm_description(self) -> str:
        arm = self.adapter.spec.arms[self.active_arm]
        return f"第 {self.active_arm + 1} 臂：{arm.robot} / {', '.join(arm.joints)}"

    def __str__(self) -> str:
        count = max(len(arm.joints) for arm in self.adapter.spec.arms)
        bindings = "，".join(f"{up}/{down}=关节{i + 1}增加/减小"
                             for i, (up, down) in enumerate(self.JOINT_KEYS[:count]))
        return (f"[keyboard] {bindings}\n"
                "[keyboard] Z/X=夹爪关闭/打开；Tab=切换控制臂；空格=停止并保持当前姿态；P=保存退出。\n"
                f"[keyboard] 按住移动、松开保持目标。先点击仿真视口。当前控制{self.arm_description()}")

    def handle_key(self, key: str, pressed: bool) -> None:
        key = key.upper()
        if not pressed:
            self._pressed.discard(key)
            return
        if key in self._pressed:
            return
        self._pressed.add(key)
        if key == "P":
            self.stop_requested = True
        elif key == "TAB":
            self.active_arm = (self.active_arm + 1) % len(self.adapter.spec.arms)
            self._pressed.clear()
            self._pressed.add(key)
            print(f"[keyboard] 当前控制{self.arm_description()}", flush=True)
        elif key == "SPACE":
            self._hold_requested = True
            self._pressed.clear()
            self._pressed.add(key)

    def advance(self, dt: float) -> np.ndarray:
        """Integrate key state over one control interval, independent of OS repeat."""
        if not math.isfinite(dt) or dt < 0:
            raise ValueError("keyboard time step must be finite and non-negative")
        if self._window is not None and not self._window.is_focused():
            self._pressed.clear()
        if self._hold_requested:
            self.targets[:] = self.adapter.observe()[0].detach().cpu().numpy()
            self._hold_requested = False
        if "SPACE" not in self._pressed and not self.stop_requested:
            arm = self.adapter.spec.arms[self.active_arm]
            offset = sum(len(a.joints) + 1 for a in self.adapter.spec.arms[:self.active_arm])
            for i, (up, down) in enumerate(self.JOINT_KEYS[:len(arm.joints)]):
                direction = int(up in self._pressed) - int(down in self._pressed)
                self.targets[offset + i] += direction * self.joint_speed * dt
            direction = int("X" in self._pressed) - int("Z" in self._pressed)
            self.targets[offset + len(arm.joints)] += direction * self.gripper_speed * dt
        np.clip(self.targets, self._lower, self._upper, out=self.targets)
        return self.targets.copy()

    def subscribe(self) -> None:
        import carb.input
        import omni.appwindow

        if self._subscription is not None:
            return
        window = omni.appwindow.get_default_app_window()
        keyboard = window.get_keyboard() if window is not None else None
        if keyboard is None:
            raise RuntimeError("键盘遥操需要 Kit 窗口，请使用 --viz kit 并在桌面终端运行")
        self._window = window
        self._input = carb.input.acquire_input_interface()
        self._keyboard = keyboard
        self._subscription = self._input.subscribe_to_keyboard_events(
            keyboard, lambda event, *args, obj=weakref.proxy(self): obj._on_keyboard_event(event, *args)
        )

    def _on_keyboard_event(self, event, *_args) -> bool:
        import carb.input

        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            self.handle_key(event.input.name, True)
        elif event.type == carb.input.KeyboardEventType.KEY_RELEASE:
            self.handle_key(event.input.name, False)
        return True

    def close(self) -> None:
        if self._subscription is not None:
            self._input.unsubscribe_to_keyboard_events(self._keyboard, self._subscription)
        self._subscription = None
        self._window = self._input = self._keyboard = None
        self._pressed.clear()
