"""Tests for record_video argument validation and env cleanup.

torch / gymnasium / ale_py are not required: lightweight fakes are
injected into sys.modules before record_video is imported, so these
tests cover validation, output-directory creation and env.close()
behaviour only -- not real video recording.
"""

import importlib.util
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path


class _FakeActionSpace:
    n = 4


class _FakeEnv:
    created = 0
    closed = 0

    def __init__(self):
        type(self).created += 1
        self.action_space = _FakeActionSpace()

    def reset(self):
        return "obs", {}

    def step(self, action):
        return "obs", 1.0, True, False, {"lives": 5}

    def close(self):
        type(self).closed += 1


class _FakeRecordVideo:
    fps_seen = []

    def __init__(self, env, video_folder, episode_trigger, name_prefix, fps):
        type(self).fps_seen.append(fps)
        self._env = env
        self.action_space = env.action_space

    def reset(self):
        return self._env.reset()

    def step(self, action):
        return self._env.step(action)

    def close(self):
        self._env.close()


class _FakeConfig:
    ENV_NAME = "ALE/Breakout-v5"
    FRAME_WIDTH = 84
    FRAME_HEIGHT = 84
    FRAME_STACK = 4
    FRAME_SKIP = 4
    NO_OP_MAX = 0


class _FakePreprocessor:
    def __init__(self, width, height, num_frames):
        pass

    def reset(self, obs):
        return "state"

    def step(self, obs):
        return "state"


class _FakeNetwork:
    def load_state_dict(self, state_dict):
        pass

    def eval(self):
        pass


class _FakeAgent:
    raise_on_select = False
    epsilons_seen = []

    def __init__(self, num_actions, config):
        self.device = "cpu"
        self.q_network = _FakeNetwork()

    def select_action(self, state, training=True, eval_epsilon=None):
        type(self).epsilons_seen.append(eval_epsilon)
        if type(self).raise_on_select:
            raise RuntimeError("select_action failed")
        return 0


def _fake_torch_load(path, map_location=None):
    if path == "bad-checkpoint":
        raise RuntimeError("cannot load checkpoint")
    return {"q_network_state_dict": {}}


def _load_record_video():
    gym = types.ModuleType("gymnasium")
    gym.register_envs = lambda module: None
    gym.make = lambda *args, **kwargs: _FakeEnv()
    gym.wrappers = types.SimpleNamespace(RecordVideo=_FakeRecordVideo)

    torch = types.ModuleType("torch")
    torch.load = _fake_torch_load

    src = types.ModuleType("src")
    config_mod = types.ModuleType("src.config")
    config_mod.DQNConfig = _FakeConfig
    preprocessing_mod = types.ModuleType("src.preprocessing")
    preprocessing_mod.AtariPreprocessor = _FakePreprocessor
    agent_mod = types.ModuleType("src.agent")
    agent_mod.DQNAgent = _FakeAgent

    fakes = {
        "gymnasium": gym,
        "torch": torch,
        "ale_py": types.ModuleType("ale_py"),
        "src": src,
        "src.config": config_mod,
        "src.preprocessing": preprocessing_mod,
        "src.agent": agent_mod,
    }
    saved = {name: sys.modules.get(name) for name in fakes}
    sys.modules.update(fakes)
    try:
        path = Path(__file__).resolve().parents[1] / "record_video.py"
        spec = importlib.util.spec_from_file_location("record_video_under_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


record_video = _load_record_video()


class RecordEpisodesTest(unittest.TestCase):
    def setUp(self):
        _FakeEnv.created = 0
        _FakeEnv.closed = 0
        _FakeRecordVideo.fps_seen = []
        _FakeAgent.raise_on_select = False
        _FakeAgent.epsilons_seen = []
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.output_dir = str(Path(self._tmp.name) / "videos")

    def record(self, **overrides):
        kwargs = dict(
            model_path="model.pt",
            num_episodes=2,
            output_dir=self.output_dir,
            epsilon=0.05,
            fps=30,
            max_steps=10,
        )
        kwargs.update(overrides)
        return record_video.record_episodes(**kwargs)

    def test_valid_run_closes_env(self):
        self.record()
        self.assertEqual(_FakeEnv.created, 1)
        self.assertEqual(_FakeEnv.closed, 1)
        self.assertEqual(_FakeRecordVideo.fps_seen, [30])

    def test_invalid_arguments_rejected_without_side_effects(self):
        invalid = [
            {"num_episodes": 0},
            {"num_episodes": -2},
            {"num_episodes": 1.5},
            {"num_episodes": True},
            {"epsilon": -0.1},
            {"epsilon": 1.1},
            {"epsilon": math.nan},
            {"epsilon": math.inf},
            {"epsilon": "0.1"},
            {"fps": 0},
            {"fps": -30},
            {"fps": 29.5},
            {"max_steps": 0},
            {"max_steps": -5},
        ]
        for overrides in invalid:
            with self.subTest(overrides=overrides):
                with self.assertRaises((TypeError, ValueError)):
                    self.record(**overrides)
                # Validation happens before any side effect.
                self.assertEqual(_FakeEnv.created, 0)
                self.assertFalse(Path(self.output_dir).exists())

    def test_boundary_values_accepted(self):
        self.record(num_episodes=1, epsilon=0.0, fps=1, max_steps=1)
        self.record(num_episodes=1, epsilon=1.0, fps=1, max_steps=1)
        self.assertEqual(_FakeEnv.closed, 2)
        self.assertEqual(_FakeAgent.epsilons_seen, [0.0, 1.0])

    def test_nested_output_dir_created(self):
        nested = Path(self._tmp.name) / "a" / "b" / "videos"
        self.record(output_dir=str(nested))
        self.assertTrue(nested.is_dir())
        self.assertEqual(_FakeEnv.closed, 1)

    def test_env_closed_when_checkpoint_load_fails(self):
        with self.assertRaises(RuntimeError):
            self.record(model_path="bad-checkpoint")
        self.assertEqual(_FakeEnv.created, 1)
        self.assertEqual(_FakeEnv.closed, 1)

    def test_env_closed_when_action_selection_fails(self):
        _FakeAgent.raise_on_select = True
        with self.assertRaises(RuntimeError):
            self.record()
        self.assertEqual(_FakeEnv.created, 1)
        self.assertEqual(_FakeEnv.closed, 1)


if __name__ == "__main__":
    unittest.main()
