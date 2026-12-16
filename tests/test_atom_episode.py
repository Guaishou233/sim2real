import json
from fractions import Fraction
from types import SimpleNamespace

import av
import numpy as np
import pytest
import torch
from PIL import Image

from simulation_rl_infra.data.atom_episode import CAMERAS, JOINT26, REFERENCE, TIPS, AtomEpisodeWriter


def _camera_images(level):
    images = {}
    for channel, name in enumerate(CAMERAS):
        pixels = np.zeros((480, 640, 3), dtype=np.uint8)
        pixels[:, :, channel % 3] = level
        if name == "right_wrist":
            pixels[:, :, 1] = level
        images[name] = pixels
    return images


def _check_episode_video(path, manifest, levels):
    view_order = ["top", "head", "left_wrist", "right_wrist"]
    assert manifest["camera_order"] == view_order
    assert manifest["video"]["file"] == "episode.mp4"
    if "camera_order" in manifest["video"]:
        assert manifest["video"]["camera_order"] == view_order
    assert set(manifest["camera_videos"]) == set(view_order)
    videos = [manifest["video"], *manifest["camera_videos"].values()]
    assert set(path.rglob("*.mp4")) == {path / v["file"] for v in videos}
    for video in videos:
        names = video["camera_order"]
        assert video["frames"] == 3
        with av.open(str(path / video["file"])) as container:
            (stream,) = container.streams.video
            assert stream.codec_context.name == "h264"
            frames = list(container.decode(stream))
        assert [f.pts * f.time_base for f in frames] == [Fraction(tick, 120) for tick in (0, 4, 5)]
        for frame, level in zip(frames, levels, strict=True):
            assert (frame.width, frame.height) == (640 * len(names), 480)
            panels = frame.to_ndarray(format="rgb24")[240, 320 + 640 * np.arange(len(names))]
            np.testing.assert_allclose(panels, [_camera_images(level)[n][240, 320] for n in names], atol=6)


def _masks(frame):
    masks = {}
    for index, camera in enumerate(CAMERAS):
        shape = np.zeros((480, 640), dtype=bool)
        x = 15 + 12 * frame + 7 * index
        if (index, frame) != (2, 2):  # target has left the right wrist's field of view
            shape[10:40, x:x+36] = True
        visible = shape.copy()
        visible[:, x:x+10] = False
        if (index, frame) == (1, 1):  # target is present but fully occluded
            visible[:] = False
        masks[camera] = {"visible": visible, "amodal": shape}
    return masks


def test_target_mask_and_episode_streams(tmp_path):
    joints = torch.arange(26, dtype=torch.float32).reshape(1, -1) / 10
    poses = torch.tensor([[[0., 0., 1., 0., 0., 0., 1.],
                           [.1, 0., 1., 0., 0., 0., 1.],
                           [0., .2, 1., 0., 0., 0., 1.]]])
    robot = SimpleNamespace(joint_names=JOINT26, body_names=(REFERENCE, *TIPS),
                            data=SimpleNamespace(joint_pos=joints, joint_pos_target=joints + .05,
                                                 body_link_pose_w=poses))
    timing = {"source": "runtime", "physics_steps": 5, "simulation_seconds": 5 / 120,
              "wall_seconds": .1, "phases": []}
    env = SimpleNamespace(phase_timing=lambda: timing, target=1, place_pose=[.2, .3, .05, 0., 0., 0., 1.], side=0,
                          object_paths=["/a", "/b"], names=["A", "B"], dimensions=[[.1, .07, .02]] * 2,
                          runtime=SimpleNamespace(robot=robot, scene_root="/World/Cell"),
                          adapter=SimpleNamespace(commanded=lambda: torch.ones(1, 16)),
                          layout=SimpleNamespace(to_config=lambda: {"action_dim": 16}),
                          observation_key="medicine_poses", dt=1 / 120, tick=0)
    obs = {"joint_state": np.arange(16)[None, :], "medicine_poses": np.ones((2, 7))}
    levels = (230, 190, 150)
    images = _camera_images(levels[0])
    masks = [_masks(i) for i in range(3)]
    mask = masks[0]["top"]["visible"]
    route = {"route": "handoff", "pickup_arm": "left", "placement_arm": "right",
             "bin_pose_world": np.array([.4, .2, .02, 0, 0, 0, 1.])}
    env.route_metadata = route
    writer = AtomEpisodeWriter(tmp_path, 0, 77, env)
    writer.capture(env, obs, obs["joint_state"], images, masks[0], phase="initial")
    assert not writer.path.exists()
    env.tick = 4
    writer.capture(env, obs, obs["joint_state"], _camera_images(levels[1]), masks[1], phase="lower")
    env.tick = 5
    writer.capture(env, obs, obs["joint_state"], _camera_images(levels[2]), masks[2], phase="release", done=True)
    path = writer.finish({"phase": "release"})
    manifest = json.loads((path / "episode.json").read_text())
    assert not manifest["success"]
    assert manifest["scene"]["metadata"]["pickup_arm"] == "left"
    assert manifest["scene"]["metadata"]["placement_arm"] == "right"
    assert json.loads((path / manifest["phase_timings_file"]).read_text()) == timing
    _check_episode_video(path, manifest, levels)
    target = json.loads((path / "target.json").read_text())
    assert target["route"] == "handoff" and target["bin_pose_world"] == route["bin_pose_world"].tolist()
    assert target["target_path"] == "/World/Cell/b" and target["visible_pixels"] == mask.sum()
    ix, iy = target["mask_point_xy"]
    assert mask[iy, ix]
    np.testing.assert_array_equal(np.array(Image.open(path / "target_mask.png")), mask.astype(np.uint8) * 255)
    with np.load(path / "frames.npz") as frames:
        assert frames["done"].tolist() == [False, False, True]
        np.testing.assert_allclose(frames["command_joint26_rad"][0], (joints + .05).numpy()[0])
        np.testing.assert_array_equal(frames["action"], np.ones((3, 16)))
        np.testing.assert_array_equal(frames["requested_action"][0], frames["action"][0])
        np.testing.assert_array_equal(frames["requested_action"][1], obs["joint_state"][0])
        np.testing.assert_allclose(frames["measured_EEF30"][0, :9], [.1, 0, 0, 1, 0, 0, 0, 1, 0])
        np.testing.assert_array_equal(frames["camera_steps"], [[0] * 4, [4] * 4, [5] * 4])
        assert frames["measured_EEF20_compat"].shape == (3, 20)
    rows = [json.loads(line) for line in (path / "frames.jsonl").read_text().splitlines()]
    assert len(rows) == manifest["masks"]["frames"] == 3
    assert manifest["masks"]["target_path"] == "/World/Cell/b"
    for camera in CAMERAS:
        assert sorted(p.name for p in (path / "images" / camera).iterdir()) == ["000000.jpg", "000001.jpg", "000002.jpg"]
        for kind in ("visible", "amodal"):
            for i, bundle in enumerate(masks):
                filename = manifest["masks"][kind].format(camera=camera, frame_index=i)
                with Image.open(path / filename) as image:
                    np.testing.assert_array_equal(np.array(image), bundle[camera][kind].astype(np.uint8) * 255)
                assert rows[i]["metadata"]["camera_health"][camera][kind + "_pixels"] == bundle[camera][kind].sum()
    with pytest.raises(FileExistsError):
        AtomEpisodeWriter(tmp_path, 0, 77, env)
    env.tick = 0
    writer = AtomEpisodeWriter(tmp_path, 1, 77, env)
    masks[0]["top"]["visible"] = np.zeros_like(mask)
    writer.capture(env, obs, obs["joint_state"], images, masks[0], phase="initial")
    assert json.loads((writer._staging / "target.json").read_text())["mask_point_xy"] is None
    env.tick = 4
    masks[1]["right_wrist"]["amodal"] = np.ones((2, 2), dtype=np.uint8)
    with pytest.raises(ValueError, match="binary target mask"):
        writer.capture(env, obs, obs["joint_state"], images, masks[1], phase="lower")
    writer.abort()
    assert list(tmp_path.iterdir()) == [path]
