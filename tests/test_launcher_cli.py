"""校验用户实际使用的 Isaac Lab 参数解析器，不启动 Kit。"""

import argparse
import sys

import pytest

from simulation_rl_infra import parse_launcher_args

pytest.importorskip("isaaclab_physx")


@pytest.mark.parametrize("option", ["--headless", "--enable_cameras", "--cpu"])
def test_removed_options_are_rejected_before_launch(monkeypatch, capsys, option):
    monkeypatch.setattr(sys, "argv", ["sim", option, "--device", "cuda:0"])
    with pytest.raises(SystemExit) as error:
        parse_launcher_args(argparse.ArgumentParser())
    assert error.value.code == 2
    assert f"unrecognized arguments: {option}" in capsys.readouterr().err


def test_deprecated_visualizer_reports_current_name(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["sim", "--viz", "kit,newton"])
    with pytest.raises(SystemExit) as error:
        parse_launcher_args(argparse.ArgumentParser())
    assert error.value.code == 2
    assert "newton_gl" in capsys.readouterr().err


def test_current_options_reach_the_launcher(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["sim", "--device", "cuda:0", "--viz", "kit,newton_gl"])
    args = parse_launcher_args(argparse.ArgumentParser())
    assert args.device == "cuda:0"
    assert args.visualizer == ["kit", "newton_gl"]
