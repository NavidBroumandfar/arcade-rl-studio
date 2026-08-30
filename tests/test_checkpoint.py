from pathlib import Path

import pytest
import torch

from arcade_rl.checkpoint import load_checkpoint, restore_rng_state, save_checkpoint
from arcade_rl.config import AppConfig
from arcade_rl.network import NatureCNN


def test_checkpoint_roundtrip(tmp_path: Path) -> None:
    online = NatureCNN((4, 84, 84), 2)
    target = NatureCNN((4, 84, 84), 2)
    optimizer = torch.optim.Adam(online.parameters(), lr=1e-3)
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(
        path,
        step=17,
        config=AppConfig(),
        online_network=online,
        target_network=target,
        optimizer=optimizer,
    )
    restored_online = NatureCNN((4, 84, 84), 2)
    restored_target = NatureCNN((4, 84, 84), 2)
    restored_optimizer = torch.optim.Adam(restored_online.parameters(), lr=1e-3)
    checkpoint = load_checkpoint(
        path,
        online_network=restored_online,
        target_network=restored_target,
        optimizer=restored_optimizer,
    )
    assert checkpoint["step"] == 17
    assert checkpoint["config"] == AppConfig().to_dict()
    assert all(
        torch.equal(a, b)
        for a, b in zip(online.parameters(), restored_online.parameters(), strict=True)
    )


@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="requires Apple MPS for relocation regression"
)
def test_restore_cpu_rng_accepts_state_relocated_to_mps() -> None:
    restore_rng_state({"torch": torch.get_rng_state().to("mps")})
