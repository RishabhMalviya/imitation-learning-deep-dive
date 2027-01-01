import os
import tempfile
import unittest

import numpy as np
import torch

from imitation_learning_deep_dive.rollouts import (
    _load_rollouts,
    _save_rollouts,
    get_oracle_demos,
    get_rollouts,
    rollout_one_trajectory,
)


class _FakeOracle:
    def __init__(self, action_fn=None):
        self._action_fn = action_fn or (lambda obs: np.array([obs[0] * 2.0, -1.0], dtype=np.float32))
        self.calls = []

    def get_action(self, obs):
        self.calls.append(obs.copy())
        return self._action_fn(obs)


class _FakeEnv:
    """Minimal scripted env matching BaseEnv's interface."""

    def __init__(self, episodes_by_seed=None, default_steps=2, success_seeds=None, mutate_buffers=False):
        self.episodes_by_seed = episodes_by_seed or {}
        self.default_steps = default_steps
        self.success_seeds = set(success_seeds or [])
        self.mutate_buffers = mutate_buffers

        self.oracle = _FakeOracle()
        self.reset_seeds = []
        self.step_actions = []
        self.render_calls = 0
        self.close_calls = 0

        self._current_seed = None
        self._step_idx = 0
        self._obs_buf = None
        self._info_buf = None

    def reset(self, seed):
        self.reset_seeds.append(seed)
        self._current_seed = seed
        self._step_idx = 0
        self._obs_buf = np.array([float(seed), 0.0], dtype=np.float32)
        self._info_buf = {"seed": seed}
        return self._obs_buf

    def step(self, action):
        self.step_actions.append(np.array(action, copy=True))
        self._step_idx += 1

        scripted = self.episodes_by_seed.get(self._current_seed)
        if scripted is not None:
            reward, terminated, truncated, info = scripted[self._step_idx - 1]
            if self.mutate_buffers:
                self._obs_buf[:] = [float(self._current_seed), float(self._step_idx)]
                self._info_buf.clear()
                self._info_buf.update(info)
                return self._obs_buf, reward, terminated, truncated, self._info_buf
            next_obs = np.array([float(self._current_seed), float(self._step_idx)], dtype=np.float32)
            return next_obs, reward, terminated, truncated, dict(info)

        done = self._step_idx >= self.default_steps
        solved = done and (self._current_seed in self.success_seeds)
        info = {"seed": self._current_seed, "step": self._step_idx, "success": int(solved)}
        next_obs = np.array([float(self._current_seed), float(self._step_idx)], dtype=np.float32)
        reward = 1.0 if solved else -0.1
        terminated = done
        truncated = False
        return next_obs, reward, terminated, truncated, info

    def render(self):
        self.render_calls += 1
        return np.full((2, 2, 3), self.render_calls, dtype=np.uint8)

    def close(self):
        self.close_calls += 1


class TestSaveAndLoadRollouts(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.file_path = os.path.join(self.tmpdir.name, "rollouts.pt")

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_load_rollouts_missing_file_returns_none(self):
        self.assertIsNone(_load_rollouts(self.file_path, num_rollouts=2))

    def test_save_and_load_rollouts_roundtrip_and_dtypes(self):
        timesteps = [1, 2, 1]
        observations = [np.array([1.0, 2.0]), np.array([3.0, 4.0]), np.array([5.0, 6.0])]
        actions = [np.array([0.5]), np.array([-0.5]), np.array([1.0])]

        saved = _save_rollouts(
            num_rollouts=2,
            timesteps=timesteps,
            observations=observations,
            actions=actions,
            file_path=self.file_path,
        )

        self.assertTrue(os.path.exists(self.file_path))
        self.assertEqual(saved["num_trajectories"], 2)
        self.assertEqual(saved["transitions"]["timesteps"].dtype, np.int32)
        self.assertEqual(saved["transitions"]["observations"].dtype, np.float32)
        self.assertEqual(saved["transitions"]["actions"].dtype, np.float32)

        loaded = _load_rollouts(self.file_path, num_rollouts=2)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["num_trajectories"], 2)
        np.testing.assert_array_equal(loaded["transitions"]["timesteps"], np.array([1, 2, 1], dtype=np.int32))
        np.testing.assert_allclose(
            loaded["transitions"]["observations"],
            np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32),
        )
        np.testing.assert_allclose(
            loaded["transitions"]["actions"],
            np.array([[0.5], [-0.5], [1.0]], dtype=np.float32),
        )

    def test_load_rollouts_count_mismatch_returns_none(self):
        _save_rollouts(
            num_rollouts=3,
            timesteps=[1],
            observations=[[0.0, 0.0]],
            actions=[[0.0]],
            file_path=self.file_path,
        )

        self.assertIsNone(_load_rollouts(self.file_path, num_rollouts=2))

    def test_load_rollouts_invalid_or_empty_cache_returns_none(self):
        for payload in (None, {}):
            with self.subTest(payload=payload):
                torch.save(payload, self.file_path)
                self.assertIsNone(_load_rollouts(self.file_path, num_rollouts=2))
                self.assertIsNone(_load_rollouts(self.file_path, num_rollouts=0))

    def test_save_rollouts_empty_transitions(self):
        saved = _save_rollouts(
            num_rollouts=0,
            timesteps=[],
            observations=[],
            actions=[],
            file_path=self.file_path,
        )

        self.assertEqual(saved["num_trajectories"], 0)
        self.assertEqual(saved["transitions"]["timesteps"].dtype, np.int32)
        self.assertEqual(saved["transitions"]["observations"].dtype, np.float32)
        self.assertEqual(saved["transitions"]["actions"].dtype, np.float32)
        self.assertEqual(saved["transitions"]["timesteps"].size, 0)
        self.assertEqual(saved["transitions"]["observations"].size, 0)
        self.assertEqual(saved["transitions"]["actions"].size, 0)

        loaded = _load_rollouts(self.file_path, num_rollouts=0)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["num_trajectories"], 0)


class TestRolloutOneTrajectory(unittest.TestCase):
    def test_terminated_trajectory_records_all_fields_and_closes_env(self):
        episodes = {
            7: [
                (0.5, False, False, {"success": 0, "step": 1}),
                (1.5, True, False, {"success": 0, "step": 2}),
            ]
        }
        env = _FakeEnv(episodes_by_seed=episodes)
        seen_obs = []

        def policy(obs):
            seen_obs.append(obs.copy())
            return np.array([obs[1] + 10.0], dtype=np.float32)

        solved, t, frames, traj = rollout_one_trajectory(env, seed=7, policy_act_fn=policy, render=False)

        self.assertFalse(solved)
        self.assertEqual(t, 2)
        self.assertEqual(frames, [])
        self.assertEqual(env.reset_seeds, [7])
        self.assertEqual(env.render_calls, 0)
        self.assertEqual(env.close_calls, 1)

        self.assertEqual(traj["timestep"], [1, 2])
        np.testing.assert_allclose(seen_obs, [[7.0, 0.0], [7.0, 1.0]])
        np.testing.assert_allclose(traj["obs"], [[7.0, 0.0], [7.0, 1.0]])
        np.testing.assert_allclose(traj["next_obs"], [[7.0, 1.0], [7.0, 2.0]])
        np.testing.assert_allclose(traj["actions"], [[10.0], [11.0]])
        self.assertEqual(traj["rewards"], [0.5, 1.5])
        self.assertEqual(traj["terminated"], [False, True])
        self.assertEqual(traj["truncated"], [False, False])
        self.assertEqual(traj["infos"], [{"success": 0, "step": 1}, {"success": 0, "step": 2}])

    def test_truncated_trajectory_stops_and_returns_unsolved(self):
        episodes = {
            3: [
                (-1.0, False, False, {}),
                (-1.0, False, True, {}),
            ]
        }
        env = _FakeEnv(episodes_by_seed=episodes)

        solved, t, frames, traj = rollout_one_trajectory(
            env, seed=3, policy_act_fn=lambda obs: np.array([0.0], dtype=np.float32)
        )

        self.assertFalse(solved)
        self.assertEqual(t, 2)
        self.assertEqual(frames, [])
        self.assertEqual(traj["terminated"], [False, False])
        self.assertEqual(traj["truncated"], [False, True])
        self.assertEqual(env.close_calls, 1)

    def test_success_info_stops_early_and_marks_solved(self):
        episodes = {
            1: [
                (0.0, False, False, {"success": 0}),
                (1.0, False, False, {"success": 1}),
                # Should never be reached
                (99.0, True, False, {"success": 1}),
            ]
        }
        env = _FakeEnv(episodes_by_seed=episodes)

        solved, t, _, traj = rollout_one_trajectory(
            env, seed=1, policy_act_fn=lambda obs: np.array([0.25], dtype=np.float32)
        )

        self.assertTrue(solved)
        self.assertEqual(t, 2)
        self.assertEqual(len(env.step_actions), 2)
        self.assertEqual(traj["timestep"], [1, 2])
        self.assertEqual(traj["terminated"], [False, False])
        self.assertEqual(traj["truncated"], [False, False])
        self.assertEqual(env.close_calls, 1)

    def test_render_collects_frame_per_step_including_success_step(self):
        episodes = {
            0: [
                (0.0, False, False, {}),
                (1.0, False, False, {"success": True}),
            ]
        }
        env = _FakeEnv(episodes_by_seed=episodes)

        solved, t, frames, _ = rollout_one_trajectory(
            env, seed=0, policy_act_fn=lambda obs: np.array([0.0], dtype=np.float32), render=True
        )

        self.assertTrue(solved)
        self.assertEqual(t, 2)
        self.assertEqual(env.render_calls, 2)
        self.assertEqual(len(frames), 2)
        np.testing.assert_array_equal(frames[0], np.full((2, 2, 3), 1, dtype=np.uint8))
        np.testing.assert_array_equal(frames[1], np.full((2, 2, 3), 2, dtype=np.uint8))

    def test_trajectory_copies_action_and_info_buffers(self):
        episodes = {
            5: [
                (0.0, False, False, {"marker": "first"}),
                (1.0, True, False, {"marker": "second"}),
            ]
        }
        env = _FakeEnv(episodes_by_seed=episodes)
        shared_action = np.array([0.0], dtype=np.float32)

        def policy(obs):
            shared_action[0] = obs[1] + 5.0
            return shared_action

        _, _, _, traj = rollout_one_trajectory(env, seed=5, policy_act_fn=policy)

        np.testing.assert_allclose(traj["obs"], [[5.0, 0.0], [5.0, 1.0]])
        np.testing.assert_allclose(traj["next_obs"], [[5.0, 1.0], [5.0, 2.0]])
        np.testing.assert_allclose(traj["actions"], [[5.0], [6.0]])
        self.assertEqual(traj["infos"], [{"marker": "first"}, {"marker": "second"}])

        # Mutating caller's action buffer afterward should not affect stored trajectory.
        shared_action[0] = -999.0
        np.testing.assert_allclose(traj["actions"], [[5.0], [6.0]])

    def test_trajectory_copies_when_env_reuses_obs_buffer(self):
        episodes = {
            5: [
                (0.0, False, False, {"marker": "first"}),
                (1.0, True, False, {"marker": "second"}),
            ]
        }
        env = _FakeEnv(episodes_by_seed=episodes, mutate_buffers=True)

        _, _, _, traj = rollout_one_trajectory(
            env, seed=5, policy_act_fn=lambda obs: np.array([obs[1] + 5.0], dtype=np.float32)
        )

        np.testing.assert_allclose(traj["obs"], [[5.0, 0.0], [5.0, 1.0]])
        np.testing.assert_allclose(traj["next_obs"], [[5.0, 1.0], [5.0, 2.0]])
        self.assertEqual(traj["infos"], [{"marker": "first"}, {"marker": "second"}])


class TestGetRollouts(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.file_path = os.path.join(self.tmpdir.name, "policy_rollouts.pt")

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_generates_saves_and_returns_all_rollouts_when_file_missing(self):
        env = _FakeEnv(default_steps=2, success_seeds={10})
        policy = lambda obs: np.array([obs[0], obs[1]], dtype=np.float32)

        timesteps, obs, actions = get_rollouts(
            env=env, policy_act_fn=policy, num_rollouts=3, seed_offset=10, file_path=self.file_path
        )

        # Includes both solved (seed 10) and unsolved (seeds 11, 12) trajectories.
        self.assertEqual(env.reset_seeds, [10, 11, 12])
        self.assertEqual(env.close_calls, 3)
        self.assertEqual(timesteps.dtype, np.int32)
        self.assertEqual(obs.dtype, np.float32)
        self.assertEqual(actions.dtype, np.float32)
        np.testing.assert_array_equal(timesteps, [1, 2, 1, 2, 1, 2])
        np.testing.assert_allclose(
            obs,
            [
                [10.0, 0.0],
                [10.0, 1.0],
                [11.0, 0.0],
                [11.0, 1.0],
                [12.0, 0.0],
                [12.0, 1.0],
            ],
        )
        np.testing.assert_allclose(actions, obs)

        self.assertTrue(os.path.exists(self.file_path))
        disk = torch.load(self.file_path, map_location="cpu", weights_only=False)
        self.assertEqual(disk["num_trajectories"], 3)
        np.testing.assert_array_equal(disk["transitions"]["timesteps"], timesteps)
        np.testing.assert_allclose(disk["transitions"]["observations"], obs)
        np.testing.assert_allclose(disk["transitions"]["actions"], actions)

    def test_loads_cached_rollouts_without_stepping_env(self):
        _save_rollouts(
            num_rollouts=2,
            timesteps=[1, 1],
            observations=[[4.0, 5.0], [6.0, 7.0]],
            actions=[[0.1], [0.2]],
            file_path=self.file_path,
        )
        env = _FakeEnv()
        called = False

        def policy(obs):
            nonlocal called
            called = True
            return np.array([0.0], dtype=np.float32)

        timesteps, obs, actions = get_rollouts(
            env=env, policy_act_fn=policy, num_rollouts=2, seed_offset=0, file_path=self.file_path
        )

        self.assertFalse(called)
        self.assertEqual(env.reset_seeds, [])
        self.assertEqual(env.step_actions, [])
        np.testing.assert_array_equal(timesteps, np.array([1, 1], dtype=np.int32))
        np.testing.assert_allclose(obs, np.array([[4.0, 5.0], [6.0, 7.0]], dtype=np.float32))
        np.testing.assert_allclose(actions, np.array([[0.1], [0.2]], dtype=np.float32))

    def test_regenerates_and_overwrites_when_cached_count_mismatches(self):
        _save_rollouts(
            num_rollouts=1,
            timesteps=[99],
            observations=[[99.0, 99.0]],
            actions=[[99.0, 99.0]],
            file_path=self.file_path,
        )
        env = _FakeEnv(default_steps=1)

        timesteps, obs, actions = get_rollouts(
            env=env,
            policy_act_fn=lambda o: np.array([o[0], -o[0]], dtype=np.float32),
            num_rollouts=2,
            seed_offset=20,
            file_path=self.file_path,
        )

        self.assertEqual(env.reset_seeds, [20, 21])
        np.testing.assert_array_equal(timesteps, [1, 1])
        np.testing.assert_allclose(obs, [[20.0, 0.0], [21.0, 0.0]])
        np.testing.assert_allclose(actions, [[20.0, -20.0], [21.0, -21.0]])

        disk = torch.load(self.file_path, map_location="cpu", weights_only=False)
        self.assertEqual(disk["num_trajectories"], 2)

    def test_zero_rollouts_saves_empty_cache_without_calling_env(self):
        env = _FakeEnv()

        timesteps, obs, actions = get_rollouts(
            env=env,
            policy_act_fn=lambda o: np.array([0.0], dtype=np.float32),
            num_rollouts=0,
            seed_offset=0,
            file_path=self.file_path,
        )

        self.assertEqual(env.reset_seeds, [])
        self.assertEqual(env.close_calls, 0)
        self.assertEqual(timesteps.size, 0)
        self.assertEqual(obs.size, 0)
        self.assertEqual(actions.size, 0)
        self.assertEqual(timesteps.dtype, np.int32)
        self.assertEqual(obs.dtype, np.float32)
        self.assertEqual(actions.dtype, np.float32)
        self.assertTrue(os.path.exists(self.file_path))


class TestGetOracleDemos(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.file_path = os.path.join(self.tmpdir.name, "oracle_demos.pt")

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_skips_failed_seeds_and_saves_only_successful_demos(self):
        # Seeds 100 (fail), 101 (pass), 102 (fail), 103 (fail), 104 (pass)
        env = _FakeEnv(default_steps=2, success_seeds={101, 104, 105})

        timesteps, obs, actions = get_oracle_demos(
            env=env, num_rollouts=2, seed_offset=100, file_path=self.file_path
        )

        self.assertEqual(env.reset_seeds, [100, 101, 102, 103, 104])
        self.assertEqual(env.close_calls, 5)
        self.assertEqual(len(env.oracle.calls), 10)  # 5 episodes * 2 steps
        self.assertEqual(timesteps.dtype, np.int32)
        self.assertEqual(obs.dtype, np.float32)
        self.assertEqual(actions.dtype, np.float32)
        np.testing.assert_array_equal(timesteps, [1, 2, 1, 2])
        np.testing.assert_allclose(
            obs,
            [
                [101.0, 0.0],
                [101.0, 1.0],
                [104.0, 0.0],
                [104.0, 1.0],
            ],
        )
        np.testing.assert_allclose(
            actions,
            [
                [202.0, -1.0],
                [202.0, -1.0],
                [208.0, -1.0],
                [208.0, -1.0],
            ],
        )

        disk = torch.load(self.file_path, map_location="cpu", weights_only=False)
        self.assertEqual(disk["num_trajectories"], 2)
        np.testing.assert_allclose(disk["transitions"]["observations"], obs)

    def test_loads_cached_oracle_demos_without_calling_env_or_oracle(self):
        _save_rollouts(
            num_rollouts=2,
            timesteps=[1, 2],
            observations=[[1.0, 2.0], [3.0, 4.0]],
            actions=[[2.0, -1.0], [6.0, -1.0]],
            file_path=self.file_path,
        )
        env = _FakeEnv()

        timesteps, obs, actions = get_oracle_demos(
            env=env, num_rollouts=2, seed_offset=50, file_path=self.file_path
        )

        self.assertEqual(env.reset_seeds, [])
        self.assertEqual(env.oracle.calls, [])
        np.testing.assert_array_equal(timesteps, np.array([1, 2], dtype=np.int32))
        np.testing.assert_allclose(obs, np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
        np.testing.assert_allclose(actions, np.array([[2.0, -1.0], [6.0, -1.0]], dtype=np.float32))

    def test_regenerates_oracle_demos_when_cached_count_mismatches(self):
        _save_rollouts(
            num_rollouts=5,
            timesteps=[1],
            observations=[[0.0, 0.0]],
            actions=[[0.0, 0.0]],
            file_path=self.file_path,
        )
        env = _FakeEnv(default_steps=1, success_seeds={10, 11})

        timesteps, obs, actions = get_oracle_demos(
            env=env, num_rollouts=2, seed_offset=10, file_path=self.file_path
        )

        self.assertEqual(env.reset_seeds, [10, 11])
        np.testing.assert_array_equal(timesteps, [1, 1])
        np.testing.assert_allclose(obs, [[10.0, 0.0], [11.0, 0.0]])
        np.testing.assert_allclose(actions, [[20.0, -1.0], [22.0, -1.0]])

        disk = torch.load(self.file_path, map_location="cpu", weights_only=False)
        self.assertEqual(disk["num_trajectories"], 2)


if __name__ == "__main__":
    unittest.main()
