import numpy as np
import pytest
import torch

from arcade_rl.config import EnvironmentConfig
from arcade_rl.contracts import EnvironmentAdapter
from arcade_rl.dqn import compute_bellman_targets, gather_action_q_values, sync_target_network
from arcade_rl.env import GymnasiumAtariEnvironmentAdapter, make_env
from arcade_rl.network import NatureCNN
from arcade_rl.replay import ReplayBuffer
from arcade_rl.schedules import EpsilonSchedule, epsilon_after_warmup, epsilon_greedy_action


def test_nature_network_shape() -> None:
    network = NatureCNN((4, 84, 84), 6)
    values = network(torch.zeros(3, 4, 84, 84, dtype=torch.uint8))
    assert values.shape == (3, 6)


def test_nature_network_requires_raw_uint8_contract() -> None:
    network = NatureCNN((4, 84, 84), 2)
    with pytest.raises(TypeError, match="uint8"):
        network(torch.zeros(1, 4, 84, 84, dtype=torch.float32))


def test_replay_buffer_samples_raw_pixels_and_keeps_boundary_flags() -> None:
    buffer = ReplayBuffer(3, (4, 2, 2), seed=7)
    observation = np.full((4, 2, 2), 255, dtype=np.uint8)
    next_observation = np.zeros_like(observation)
    buffer.add(observation, 2, 1.5, next_observation, terminated=False, truncated=True)
    batch = buffer.sample(1)
    assert batch.observations.dtype == torch.uint8
    assert torch.equal(batch.observations, torch.full_like(batch.observations, 255))
    assert torch.equal(batch.terminated, torch.tensor([False]))
    assert torch.equal(batch.truncated, torch.tensor([True]))
    assert torch.equal(batch.dones, torch.tensor([True]))


def test_replay_validates_shapes() -> None:
    buffer = ReplayBuffer(2, (2,), seed=1)
    with pytest.raises(ValueError, match="observation shape"):
        buffer.add(np.zeros(3, dtype=np.uint8), 0, 0.0, np.zeros(2, dtype=np.uint8), False)


def test_epsilon_schedule_reaches_end() -> None:
    schedule = EpsilonSchedule(start=1.0, end=0.2, decay_steps=10)
    assert schedule.value(0) == 1.0
    assert schedule.value(5) == pytest.approx(0.6)
    assert schedule.value(10) == pytest.approx(0.2)
    assert schedule.value(100) == pytest.approx(0.2)


def test_epsilon_after_warmup_anchors_annealing() -> None:
    schedule = EpsilonSchedule(start=1.0, end=0.0, decay_steps=10)
    assert epsilon_after_warmup(3, 3, schedule) == pytest.approx(1.0)
    assert epsilon_after_warmup(8, 3, schedule) == pytest.approx(0.5)


def test_epsilon_greedy_action_can_be_greedy_or_random() -> None:
    q_values = torch.tensor([1.0, 4.0, 2.0])
    assert epsilon_greedy_action(q_values, 0.0, rng=np.random.default_rng(1)) == 1
    # A full-epsilon draw is still bounded by the derived action count.
    action = epsilon_greedy_action(q_values, 1.0, rng=np.random.default_rng(1))
    assert action in {0, 1, 2}


def test_bellman_target_stops_only_on_true_termination() -> None:
    rewards = torch.tensor([1.0, 2.0])
    next_q = torch.tensor([[3.0, 4.0], [5.0, 6.0]])
    targets = compute_bellman_targets(rewards, next_q, torch.tensor([True, False]), 0.5)
    assert torch.allclose(targets, torch.tensor([1.0, 5.0]))


def test_gather_and_target_sync() -> None:
    online = NatureCNN((4, 84, 84), 3)
    target = NatureCNN((4, 84, 84), 3)
    with torch.no_grad():
        for parameter in online.parameters():
            parameter.fill_(0.25)
    sync_target_network(online, target)
    assert all(
        torch.equal(a, b) for a, b in zip(online.parameters(), target.parameters(), strict=True)
    )
    values = torch.tensor([[1.0, 5.0], [8.0, 2.0]])
    assert torch.equal(
        gather_action_q_values(values, torch.tensor([1, 0])), torch.tensor([5.0, 8.0])
    )


def test_environment_adapter_is_an_orchestration_seam() -> None:
    sentinel = object()

    class FixtureAdapter:
        name = "fixture-v1"

        def create(self, config: object, **options: object) -> object:
            assert isinstance(config, EnvironmentConfig)
            assert options == {"training": True, "seed": 7, "render_mode": "rgb_array"}
            return sentinel

    adapter = FixtureAdapter()
    assert isinstance(adapter, EnvironmentAdapter)
    assert isinstance(GymnasiumAtariEnvironmentAdapter(), EnvironmentAdapter)
    assert (
        make_env(
            EnvironmentConfig(),
            training=True,
            seed=7,
            render_mode="rgb_array",
            adapter=adapter,
        )
        is sentinel
    )
