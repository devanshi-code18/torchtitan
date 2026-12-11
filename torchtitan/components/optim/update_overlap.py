# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import functools
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
from torch.distributed.fsdp import FSDPModule
from torch.optim import Optimizer

from torchtitan.distributed.fsdp_lifecycle import fsdp_units


@dataclass(kw_only=True, slots=True)
class _Unit:
    """Parameters whose update one forward pre-hook waits for."""

    modules: list[nn.Module]
    params: list[nn.Parameter]
    # Units (this one included) whose parameters may be read when the forward
    # of ``modules`` starts: its own all-gather and its forward prefetches.
    waits_for: list[int] = field(default_factory=list)
    # Per optimizer, the unit's parameters in each param group.
    param_subsets: list[tuple[Optimizer, list[list[nn.Parameter]]]] = field(
        default_factory=list
    )
    event: torch.Event = field(default_factory=torch.Event)
    pending: bool = False
    # Gradients the update reads, kept alive until a stream that may reuse
    # their memory has waited for ``event``.
    grads: list[torch.Tensor] = field(default_factory=list)


def _units(model: nn.Module) -> list[_Unit]:
    """Split the model's parameters into units, in module (forward) order."""
    if isinstance(model, FSDPModule):
        return [
            _Unit(modules=modules, params=params, waits_for=[index, *prefetches])
            for index, (modules, params, prefetches) in enumerate(fsdp_units(model))
        ]
    if any(isinstance(m, FSDPModule) for m in model.modules()):
        # Their all-gathers would not wait for the update.
        raise ValueError(
            "overlap_update_with_forward requires fully_shard on the model root "
            "when a submodule uses FSDP."
        )
    # Without FSDP (one device): the model's own parameters, then each child,
    # or each entry of a ModuleDict / ModuleList child (a transformer block).
    modules: list[nn.Module] = [model]
    for child in model.children():
        if isinstance(child, (nn.ModuleDict, nn.ModuleList)):
            modules.extend(child.children())
        else:
            modules.append(child)
    owner: dict[nn.Parameter, int] = {}
    units: list[_Unit] = []
    for module in modules:
        params = list(module.parameters(recurse=module is not model))
        index = len(units)
        owned = [p for p in params if p not in owner]
        owner.update((p, index) for p in owned)
        # A tied parameter belongs to its first unit; later users wait for it.
        waits_for = sorted({index, *(owner[p] for p in params)})
        units.append(_Unit(modules=[module], params=owned, waits_for=waits_for))
    return units


class UpdateOverlap:
    """Run Adam/AdamW updates on a side stream, overlapping the next forward.

    ``issue`` launches the same optimizer steps ``OptimizersContainer.step``
    would, one unit at a time in forward order, and records an event per unit.
    A unit is an FSDP unit, or without FSDP a top-level child module. A forward
    pre-hook on each unit makes the current stream and FSDP's all-gather copy-in
    stream wait for the units its forward reads: itself and, under FSDP, the
    units it prefetches. ``state_dict`` and ``load_state_dict`` of the model and
    the optimizers first block until the whole update is done.

    Each parameter goes through the same fused kernel with the same inputs, so
    parameters and optimizer state are bitwise identical to the default step.
    Gradient clipping still finishes before the update starts.
    """

    def __init__(self, model: nn.Module, optimizers: list[Optimizer]) -> None:
        accelerator = torch.accelerator.current_accelerator()
        if accelerator is None:
            raise ValueError("overlap_update_with_forward requires an accelerator.")
        self.model = model
        self.units = _units(model)
        unit_of = {param: unit for unit in self.units for param in unit.params}
        for optimizer in optimizers:
            for group in optimizer.param_groups:
                if any(param not in unit_of for param in group["params"]):
                    raise ValueError(
                        "overlap_update_with_forward requires every optimized "
                        "parameter to belong to the model."
                    )
            for unit in self.units:
                subsets = [
                    [p for p in group["params"] if unit_of[p] is unit]
                    for group in optimizer.param_groups
                ]
                if any(subsets):
                    unit.param_subsets.append((optimizer, subsets))
        self.stream = torch.Stream(
            device=torch.device(
                accelerator.type, torch.accelerator.current_device_index()
            )
        )
        self.last_event: torch.Event | None = None
        for unit in self.units:
            for module in unit.modules:
                # prepend=True runs this before FSDP's pre-forward hook, which
                # issues the unit's all-gather and its prefetches.
                module.register_forward_pre_hook(
                    functools.partial(self._wait_for_units, unit.waits_for),
                    prepend=True,
                )
        model.register_state_dict_pre_hook(lambda *args: self.wait())
        model.register_load_state_dict_pre_hook(lambda *args: self.wait())
        for optimizer in optimizers:
            optimizer.register_state_dict_pre_hook(lambda *args: self.wait())
            # prepend=True: wait before other hooks copy into the moments.
            optimizer.register_load_state_dict_pre_hook(
                lambda *args: self.wait(), prepend=True
            )

    def issue(self) -> None:
        """Launch every optimizer's step, one unit at a time, on the side stream."""
        current = torch.accelerator.current_stream()
        for unit in self.units:
            if unit.pending:
                # No forward read this unit since the last update.
                current.wait_event(unit.event)
                unit.pending = False
                unit.grads = []
        self.stream.wait_stream(current)
        with self.stream:
            for unit in self.units:
                for optimizer, subsets in unit.param_subsets:
                    groups = optimizer.param_groups
                    all_params = [group["params"] for group in groups]
                    for group, subset in zip(groups, subsets, strict=True):
                        group["params"] = subset
                    try:
                        optimizer.step()
                    finally:
                        for group, params in zip(groups, all_params, strict=True):
                            group["params"] = params
                unit.event.record(self.stream)
                unit.pending = True
                # zero_grad(set_to_none=True) drops the gradients before the
                # update reads them.
                unit.grads = [p.grad for p in unit.params if p.grad is not None]
                self.last_event = unit.event

    def wait(self) -> None:
        """Block until the whole update is done.

        Checkpointers may read parameters and moments on the host or on their
        own streams, so this waits on the host, not only in stream order.
        """
        if self.last_event is None:
            return
        self.last_event.synchronize()
        for unit in self.units:
            unit.pending = False
            unit.grads = []
        self.last_event = None

    def _wait_for_units(
        self, waits_for: list[int], module: nn.Module, args: tuple[Any, ...]
    ) -> None:
        """Forward pre-hook: order the unit's reads after the updates they need."""
        pending = [self.units[i] for i in waits_for if self.units[i].pending]
        if not pending:
            return
        # Under FSDP the copy-ins run on the copy-in stream, or on the current
        # stream for a size-1 mesh (e.g. experts when EP spans all ranks).
        streams = [torch.accelerator.current_stream()]
        if isinstance(self.model, FSDPModule):
            streams.append(self.model.get_all_gather_copy_in_stream())
        for unit in pending:
            for stream in streams:
                stream.wait_event(unit.event)
            unit.pending = False
            # Both streams that allocate over gradients (the current stream,
            # and the reduce-scatter stream, which waits for it) now follow
            # the update, so their memory may be reused.
            unit.grads = []
