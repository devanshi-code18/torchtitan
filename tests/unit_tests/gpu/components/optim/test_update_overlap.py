# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Callable

import pytest
import torch
import torch.nn as nn
from torch.distributed.fsdp import fully_shard
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)

from torchtitan.components.optim import AdamW, OptimizersContainer
from torchtitan.components.optim.update_overlap import UpdateOverlap
from torchtitan.distributed.utils import get_local_tensor

_DIM = 512
_NUM_STEPS = 4
# About 10 ms of GPU time before each unit's update: long enough that a read
# that does not wait for an update sees the parameters from before it.
_SLEEP_CYCLES = 20_000_000


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(_DIM))
        self.layers = nn.ModuleDict(
            {str(i): nn.Sequential(nn.Linear(_DIM, _DIM), nn.ReLU()) for i in range(4)}
        )
        self.head = nn.Linear(_DIM, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.scale
        for layer in self.layers.values():
            x = layer(x)
        return self.head(x)


def _optimizers(
    model: nn.Module, fraction: float, *, overlap: bool
) -> OptimizersContainer:
    config = OptimizersContainer.Config(
        optimizers=[
            # A second optimizer with its own lr, like the MoE router gate's.
            AdamW.Config(pattern=r"^head\.", lr=3e-3),
            AdamW.Config(pattern=r".*", lr=1e-2, moment_cpu_offload_fraction=fraction),
        ]
    )
    optimizers = config.build(model_parts=[model])
    if overlap:
        optimizers.update_overlap = UpdateOverlap(model, optimizers.optimizers)
        for optimizer in optimizers.optimizers:
            # Runs on the update stream, before each unit's update.
            optimizer.register_step_pre_hook(
                lambda *args: torch.cuda._sleep(_SLEEP_CYCLES)
            )
    return optimizers


def _tensors(state: dict) -> list[torch.Tensor]:
    return [get_local_tensor(v).cpu() for v in state.values() if torch.is_tensor(v)]


def _train_step(model: nn.Module, optimizers: OptimizersContainer, x: torch.Tensor):
    output = model(x)
    output.square().mean().backward()
    # Small enough that every step clips.
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1e-3)
    optimizers.step()
    return output


def _check_bitwise_parity(build: Callable[[], nn.Module], fraction: float) -> None:
    """Train two copies, one with the update overlapped, and compare bitwise.

    Each unit's overlapped update first sleeps. A forward that does not wait
    for an update it reads, a state_dict that does not wait, or gradient memory
    reused before the update reads it, shows up as a mismatch.
    """
    reference, overlapped = build(), build()
    reference_optimizers = _optimizers(reference, fraction, overlap=False)
    optimizers = _optimizers(overlapped, fraction, overlap=True)
    torch.manual_seed(1)
    inputs = [torch.randn(64, _DIM, device="cuda") for _ in range(_NUM_STEPS)]
    for step, x in enumerate(inputs):
        expected = _train_step(reference, reference_optimizers, x)
        actual = _train_step(overlapped, optimizers, x)
        assert torch.equal(actual, expected), f"forward of step {step + 1}"
        optimizers.zero_grad()
        # Fill memory the dropped gradients may hand back to the current stream,
        # before the reference's gradients are freed.
        fillers = [
            torch.full_like(get_local_tensor(p), float("nan"))
            for p in overlapped.parameters()
        ]
        reference_optimizers.zero_grad()
        del fillers
    # The optimizers' state_dict waits on its own, before the model's.
    actual_tensors = _tensors(optimizers.state_dict())
    expected_tensors = _tensors(reference_optimizers.state_dict())
    for actual, expected in zip(actual_tensors, expected_tensors, strict=True):
        assert torch.equal(actual, expected), "optimizer state"
    for actual, expected in zip(
        _tensors(overlapped.state_dict()), _tensors(reference.state_dict()), strict=True
    ):
        assert torch.equal(actual, expected), "parameters"


def _check_load_waits(build: Callable[[], nn.Module], fraction: float) -> None:
    """A load must not be overwritten by an update that is still running."""
    model = build()
    optimizers = _optimizers(model, fraction, overlap=True)
    x = torch.randn(64, _DIM, device="cuda")
    _train_step(model, optimizers, x)
    optimizers.zero_grad()
    model_state = {k: v.clone() for k, v in model.state_dict().items()}
    optimizer_state = {
        k: v.clone() if torch.is_tensor(v) else v
        for k, v in optimizers.state_dict().items()
    }
    # Each load runs while the next update is still sleeping on its stream.
    _train_step(model, optimizers, x)
    optimizers.zero_grad()
    model.load_state_dict(model_state)
    for actual, expected in zip(
        _tensors(model.state_dict()), _tensors(model_state), strict=True
    ):
        assert torch.equal(actual, expected), "parameters after load"
    _train_step(model, optimizers, x)
    optimizers.zero_grad()
    optimizers.load_state_dict(optimizer_state)
    for actual, expected in zip(
        _tensors(optimizers.state_dict()), _tensors(optimizer_state), strict=True
    ):
        assert torch.equal(actual, expected), "optimizer state after load"


def _build() -> nn.Module:
    torch.manual_seed(0)
    return _Model().cuda()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("fraction", [0.0, 1.0])
def test_bitwise_parity(fraction: float) -> None:
    _check_bitwise_parity(_build, fraction)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("fraction", [0.0, 1.0])
def test_load_state_dict_waits(fraction: float) -> None:
    _check_load_waits(_build, fraction)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_rejects_step_post_hooks() -> None:
    model = _build()
    optimizers = _optimizers(model, 0.0, overlap=True)
    optimizers.register_step_post_hook(lambda *args: None)
    model(torch.randn(2, _DIM, device="cuda")).sum().backward()
    with pytest.raises(ValueError, match="post-hooks"):
        optimizers.step()


def _build_fsdp(mesh) -> nn.Module:
    model = _build()
    blocks = list(model.layers.values())
    for block in blocks:
        fully_shard(block, mesh=mesh)
    fully_shard(model.head, mesh=mesh)
    fully_shard(model, mesh=mesh)
    # Each block's pre-forward also all-gathers the next unit.
    for block, next_unit in zip(blocks, [*blocks[1:], model.head]):
        block.set_modules_to_forward_prefetch([next_unit])
    return model


@pytest.mark.multi_gpu
class TestUpdateOverlapFSDP(DTensorTestBase):
    @property
    def world_size(self) -> int:
        return 2

    @with_comms
    def test_bitwise_parity_with_forward_prefetch(self) -> None:
        mesh = self.build_device_mesh()
        _check_bitwise_parity(lambda: _build_fsdp(mesh), 1.0)
