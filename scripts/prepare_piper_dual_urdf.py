#!/usr/bin/env python3
"""把单臂 Piper-X URDF 拼成左右双臂 URDF（juyue/robots 风格网格）。"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "assets/robots/piper/piper_gripper.urdf"
OUT = ROOT / "assets/robots/piper/piper_dual.urdf"

# 肩距略宽于垫台半宽，侧夹从台外侧探入（肘不压在台面上）
LEFT_Y = 0.16
RIGHT_Y = -0.16


def extract_body(text: str) -> str:
    text = re.sub(r"<\?xml[^?]*\?>", "", text)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"<robot[^>]*>", "", text)
    text = re.sub(r"</robot>\s*$", "", text)
    return text.strip()


def prefix_body(body: str, prefix: str) -> str:
    body = re.sub(r'<link\s+name="([^"]+)"', lambda m: f'<link name="{prefix}{m.group(1)}"', body)
    body = re.sub(r'<joint\s+name="([^"]+)"', lambda m: f'<joint name="{prefix}{m.group(1)}"', body)
    body = re.sub(
        r'(<(?:parent|child)\s+link=")([^"]+)(")',
        lambda m: f"{m.group(1)}{prefix}{m.group(2)}{m.group(3)}",
        body,
    )
    return body


def main() -> None:
    raw = SRC.read_text()
    body = extract_body(raw)
    left = prefix_body(body, "left_")
    right = prefix_body(body, "right_")
    dual = f"""<?xml version="1.0" encoding="utf-8"?>
<robot name="piper_dual">
  <link name="world"/>
  <joint name="world_to_left_base" type="fixed">
    <origin xyz="0 {LEFT_Y} 0" rpy="0 0 0"/>
    <parent link="world"/>
    <child link="left_base_link"/>
  </joint>
  <joint name="world_to_right_base" type="fixed">
    <origin xyz="0 {RIGHT_Y} 0" rpy="0 0 0"/>
    <parent link="world"/>
    <child link="right_base_link"/>
  </joint>
{left}
{right}
</robot>
"""
    OUT.write_text(dual)
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
