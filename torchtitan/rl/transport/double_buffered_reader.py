# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Reads remote bytes into output tensors through two GPU staging buffers, with
one-sided reads over a ``torch.distributed._transport`` backend."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import torch

# Byte alignment of each part in a staging buffer, so it can be viewed as any dtype.
_ALIGNMENT = 16


class RemoteRead(NamedTuple):
    """A run of remote bytes that fills one output tensor."""

    remote: Any
    """The ``RemoteBuffer`` to read, sliced to the read's bytes."""
    nbytes: int
    unit_nbytes: int
    """The read is split only at multiples of this many bytes: one first-dim slice
    of its output tensor, or the whole read for a 0-dim output."""


class DoubleBufferedReader:
    """Reads groups of remote reads through two registered staging buffers of at
    most ``max_nbytes`` each, and hands each part to the caller once it lands.

    The reads are split into chunks that fill a staging buffer, each group
    starting a new chunk, and chunk ``i`` is read into buffer ``i % 2``: while the
    caller copies chunk ``i`` out of one buffer, chunk ``i + 1`` is read into the
    other. E.g. with 1 GiB buffers, groups of 0.5, 2.4 and 0.1 GiB are read in
    chunks ``[0.5] [1, 1, 0.4] [0.1]``::

               +---------+---------+---------+---------+---------+
     RDMA read | c0 -> A | c1 -> B | c2 -> A | c3 -> B | c4 -> A |
               +---------+---------+---------+---------+---------+---------+
     copy out            | c0 of A | c1 of B | c2 of A | c3 of B | c4 of A |
                         +---------+---------+---------+---------+---------+

    The caller reads the groups in order, one ``read`` call per group, and the
    read of the next chunk stays in flight between calls. The buffers exist only
    while a pass over the groups runs: its first chunk allocates and registers
    them, and its last chunk releases them.

    Args:
        transport: A ``torch.distributed._transport`` transport connected to the
            remote buffers of the reads.
        groups: Each group's reads, in read order.
        max_nbytes: Most bytes in a staging buffer.
        timeout_s: Seconds to wait for the reads of a chunk of the given size.

    Raises:
        ValueError: if a read's ``unit_nbytes`` exceeds ``max_nbytes``.
    """

    def __init__(
        self,
        transport: Any,
        groups: Sequence[Sequence[RemoteRead]],
        *,
        max_nbytes: int,
        timeout_s: Callable[[int], float],
    ) -> None:
        self._transport = transport
        self._timeout_s = timeout_s
        # Per chunk: its reads as (offset in a staging buffer, size, remote
        # buffer), and its parts as (index of the read in its group, first unit,
        # number of units, offset in a staging buffer, size).
        self._chunks: list[list[tuple[int, int, Any]]] = []
        self._parts: list[list[tuple[int, int, int, int, int]]] = []
        self._group_num_reads = [len(group) for group in groups]
        self._group_num_chunks: list[int] = []
        # At least one byte: backends reject registering empty tensors.
        self._nbytes = 1
        for group in groups:
            num_chunks = len(self._chunks)
            used = max_nbytes
            for i, read in enumerate(group):
                num_units = read.nbytes // read.unit_nbytes
                unit = 0
                while unit < num_units:
                    take = min(
                        num_units - unit, (max_nbytes - used) // read.unit_nbytes
                    )
                    if take == 0:
                        if used == 0:
                            raise ValueError(
                                f"a {read.unit_nbytes}-byte unit of a read exceeds "
                                f"the {max_nbytes}-byte staging buffer"
                            )
                        self._chunks.append([])
                        self._parts.append([])
                        used = 0
                        continue
                    nbytes = take * read.unit_nbytes
                    self._chunks[-1].append(
                        (
                            used,
                            nbytes,
                            read.remote.slice(unit * read.unit_nbytes, nbytes),
                        )
                    )
                    self._parts[-1].append((i, unit, take, used, nbytes))
                    self._nbytes = max(self._nbytes, used + nbytes)
                    used += -(-nbytes // _ALIGNMENT) * _ALIGNMENT
                    unit += take
            self._group_num_chunks.append(len(self._chunks) - num_chunks)
        # The group the next ``read`` reads, and the chunk it starts from.
        self._next_group = 0
        self._next_chunk = 0
        # During a pass: each staging buffer as (tensor, registered memory, event
        # recorded after the last copy out of it, or None on CPU, where the
        # copies are synchronous).
        self._buffers: list[tuple[torch.Tensor, Any, torch.Event | None]] = []
        # During a pass: the reads of the current or next chunk.
        self._work: Any = None
        self._failed = False

    @property
    def next_group(self) -> int:
        """The group the next ``read`` reads."""
        return self._next_group

    def read(
        self,
        outputs: Sequence[torch.Tensor],
        consume: Callable[[torch.Tensor, torch.Tensor], None],
    ) -> None:
        """Read the next group, calling ``consume(data, out)`` on each part once it
        lands.

        ``outputs`` holds each read's output tensor, in the group's read order.
        ``data`` is a part's bytes in a staging buffer, and ``out`` the first-dim
        slice of its read's output they fill (the whole output if 0-dim).
        ``consume`` copies ``data`` into ``out`` on the current stream: the next
        read into the buffer waits for the copies queued there. If a read or
        copy fails, the reader cannot be reused; the buffers stay registered
        until the transport closes.
        """
        if self._failed:
            raise RuntimeError("cannot reuse a staging reader after a failed load")
        group = self._next_group
        assert len(outputs) == self._group_num_reads[group]
        try:
            for _ in range(self._group_num_chunks[group]):
                chunk = self._next_chunk
                if chunk == 0:
                    self._allocate()
                    self._work = self._start(0)
                self._work.wait()
                self._work = None
                self._next_chunk = (chunk + 1) % len(self._chunks)
                if self._next_chunk:
                    self._work = self._start(chunk + 1)
                buffer, _, event = self._buffers[chunk % 2]
                for i, first, num, offset, nbytes in self._parts[chunk]:
                    out = outputs[i]
                    if out.dim():
                        out = out[first : first + num]
                    consume(buffer[offset : offset + nbytes], out)
                if event is not None:
                    event.record()
                if not self._next_chunk:
                    self._release_completed_buffers()
        except BaseException:
            # A failed wait does not prove that RDMA stopped writing.
            self._failed = True
            raise
        self._next_group = (group + 1) % len(self._group_num_chunks)

    def _release_completed_buffers(self) -> None:
        """Release the staging buffers after all reads and copies complete."""
        for _, memory, event in self._buffers:
            if event is not None:
                event.synchronize()
            self._transport.unregister_memory(memory)
        self._buffers = []

    def _allocate(self) -> None:
        """Allocate and register the two staging buffers on the current
        accelerator."""
        device = torch.accelerator.current_accelerator()
        # Allocated on the current stream, so freeing them after the pass is
        # ordered after the copies out of them.
        for _ in range(2):
            buffer = torch.empty(self._nbytes, dtype=torch.uint8, device=device)
            self._buffers.append(
                (
                    buffer,
                    self._transport.register_memory(buffer),
                    torch.Event(device=device) if device is not None else None,
                )
            )
        if device is not None:
            # RDMA writes outside the current stream, and the caching allocator
            # may hand back blocks that queued kernels still use.
            torch.accelerator.current_stream().synchronize()

    def _start(self, chunk: int) -> Any:
        """Start reading ``chunk`` into staging buffer ``chunk % 2`` in one batch."""
        _, memory, event = self._buffers[chunk % 2]
        if event is not None:
            # The copies of the previous chunk out of this buffer must finish first.
            event.synchronize()
        reads = self._chunks[chunk]
        return self._transport.read_batch(
            [
                (memory.to_mutable_view(offset, nbytes), remote)
                for offset, nbytes, remote in reads
            ],
            async_op=True,
            timeout=self._timeout_s(sum(nbytes for _, nbytes, _ in reads)),
        )
