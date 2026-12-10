# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.muse_spark import build_model_config
from torchtitan.models.muse_spark.model import MuseSparkTransformerBlock


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

# The per-module regions of the boundary modules, as in the 64-GPU recipes.
_MODULE_REGIONS = [
    "muse_spark_rmsnorm",
    "muse_spark_input_scaled_rmsnorm",
    "muse_spark_residual",
]
_BOUNDARY_MODULES = (
    "attention_norm",
    "post_attention_norm",
    "attention_residual",
    "ffn_norm",
    "post_ffn_norm",
    "ffn_residual",
)


class _BranchStub(torch.nn.Module):
    """Stands in for attention or the FFN: a fixed BF16 branch output."""

    def __init__(self, output_TD: torch.Tensor) -> None:
        super().__init__()
        self.output_TD = output_TD

    def forward(self, input_TD: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        return self.output_TD + 0 * input_TD


def _block(flavor: str, layer_id: int) -> MuseSparkTransformerBlock:
    config = build_model_config(flavor).layers[layer_id]
    # Only the norms and residuals run; keep attention and experts on meta.
    with torch.device("meta"):
        block = config.build()
    torch.manual_seed(1)
    for name in _BOUNDARY_MODULES:
        module = getattr(config, name).build().cuda().to(torch.bfloat16)
        for parameter in module.parameters():
            with torch.no_grad():
                parameter.copy_(torch.randn_like(parameter) * 0.5)
        setattr(block, name, module)
    return block


def _forward_backward(block, num_tokens: int, regions: list[str]):
    LocalCompileConfig(regions=regions).apply()
    torch._dynamo.reset()
    dim = block.ffn_norm.normalized_shape[0]
    torch.manual_seed(3)
    x_TD = torch.randn(num_tokens, dim, device="cuda", requires_grad=True)
    attention_TD = torch.randn(
        num_tokens, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    ffn_TD = torch.randn_like(attention_TD).requires_grad_()
    block.attention = _BranchStub(attention_TD)
    block.feed_forward = _BranchStub(ffn_TD)
    for name in _BOUNDARY_MODULES:
        getattr(block, name).zero_grad(set_to_none=True)
    output_TD = block(x_TD, None)
    torch.manual_seed(4)
    output_TD.backward(torch.randn_like(output_TD))
    grads = [x_TD.grad, attention_TD.grad, ffn_TD.grad]
    grads += [
        parameter.grad
        for name in _BOUNDARY_MODULES
        for parameter in getattr(block, name).parameters()
    ]
    assert all(grad is not None for grad in grads)
    return [output_TD, *grads]


@pytest.mark.parametrize(
    "flavor,layer_id,num_tokens",
    [("debugmodel", 0, 96), ("816B-A42B", 0, 32768), ("816B-A42B", 1, 32768)],
)
def test_residual_and_norm_region_matches_module_regions_bitwise(
    flavor, layer_id, num_tokens
):
    block = _block(flavor, layer_id)
    try:
        expected = _forward_backward(block, num_tokens, _MODULE_REGIONS)
        actual = _forward_backward(
            block, num_tokens, [*_MODULE_REGIONS, "muse_spark_residual_and_norm"]
        )
    finally:
        LocalCompileConfig().apply()
    for index, (a, e) in enumerate(zip(actual, expected, strict=True)):
        assert torch.equal(a, e), f"tensor {index} differs"
