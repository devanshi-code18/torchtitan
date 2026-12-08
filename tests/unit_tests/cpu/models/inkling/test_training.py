# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from contextlib import closing

import pytest
import torch
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.config import ConfigLoader
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.moe import MoE
from torchtitan_recipes.tests.models.inkling import (
    inkling_debug_mini,
    inkling_debug_small,
)


def _first_batch(config):
    tokenizer = config.tokenizer.build(tokenizer_path=config.hf_assets_path)
    with closing(
        config.dataloader.build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=tokenizer,
            max_context_length=config.model.max_context_length,
            num_tokens_per_microbatch=config.training.num_tokens_per_microbatch_per_dp_rank,
        )
    ) as loader:
        return tokenizer, next(iter(loader))


@pytest.mark.parametrize(
    "degree", ["tensor_parallel_degree", "pipeline_parallel_degree"]
)
def test_config_loader_rejects_parallelism_changed_by_recipe(monkeypatch, degree):
    # With EP 2, generic Trainer validation would accept both TP 2 and PP 2.
    config = inkling_debug_small(
        parallelism=ParallelismConfig(expert_parallel_degree=2)
    )
    setattr(config.parallelism, degree, 2)
    module = "torchtitan_recipes.tests.models.inkling"
    monkeypatch.setattr(f"{module}.inkling_debug_small", lambda: config)

    with pytest.raises(ValueError, match="not TP, CP or PP"):
        ConfigLoader().load(["--module", module, "--config", "inkling_debug_small"])


def test_c4_segment_predicts_eos_and_ignores_padding():
    config = inkling_debug_small(seq_len=1024)
    config.dataloader.shuffle = False
    tokenizer, batch = _first_batch(config)
    n = batch.loss_token_counts.item()
    assert 1 < n < batch.labels.numel()
    assert batch.input[0].item() == tokenizer.bos_id
    assert batch.labels[n - 1].item() == tokenizer.eos_id
    torch.testing.assert_close(batch.labels[: n - 1], batch.input[1:n])
    assert (batch.labels[n:] == IGNORE_INDEX).all()
    torch.testing.assert_close(batch.padding_mask, batch.labels == IGNORE_INDEX)


def test_full_parameter_optimizer_step():
    torch.manual_seed(42)
    config = inkling_debug_mini()
    _, batch = _first_batch(config)
    model = config.model.build()
    model.init_states()
    initial = {n: p.detach().clone() for n, p in model.named_parameters()}
    optimizer = config.optim.optimizer.build(model_parts=[model])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits = model(
            batch.input, positions=batch.positions, padding_mask=batch.padding_mask
        )
        loss, _ = config.loss.build()(logits, batch.labels, batch.loss_token_counts)
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
        assert param.grad.count_nonzero(), name
    optimizer.step()
    for name, param in model.named_parameters():
        assert not torch.equal(initial[name], param), name


@torch.no_grad()
def test_packed_documents_match_independent_logits_and_router_counts():
    torch.manual_seed(42)
    model = inkling_debug_mini().model.build()
    model.init_states()
    experts = [m for m in model.modules() if isinstance(m, MoE)]
    assert experts
    docs = [torch.tensor([3, 11, 21, 17, 2]), torch.tensor([18, 21, 7, 14])]
    positions = [torch.arange(len(doc)) for doc in docs]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        expected = torch.cat(
            [
                model(doc, positions=pos)
                for doc, pos in zip(docs, positions, strict=True)
            ]
        )
        counts = [m.router.tokens_per_expert_E.clone() for m in experts]
        for moe in experts:
            moe.router.tokens_per_expert_E.zero_()
        tokens = torch.cat([*docs, torch.tensor([4, 11, 17])])
        actual = model(
            tokens,
            positions=torch.cat([*positions, torch.arange(3)]),
            padding_mask=torch.arange(len(tokens)) >= len(expected),
        )
    torch.testing.assert_close(actual[: len(expected)], expected)
    for moe, count in zip(experts, counts, strict=True):
        assert count.sum() >= len(expected) * moe.router.top_k
        torch.testing.assert_close(moe.router.tokens_per_expert_E, count)
