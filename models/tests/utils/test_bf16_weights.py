# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import torch
from torch import nn

from anemoi.models.utils.bf16_weights import cast_to_bf16_weights


class _Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(16)
        self.lin = nn.Linear(16, 16)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        h = self.lin(self.norm(x))
        if cond is not None:
            h = h + self.lin(cond)
        return self.act(h)


def test_weights_become_bf16_and_hooks_counted() -> None:
    net = _Net()
    assert cast_to_bf16_weights(net) == 2  # LayerNorm and Linear own a weight, GELU does not
    assert all(p.dtype == torch.bfloat16 for p in net.parameters())


def test_fp32_args_and_kwargs_are_accepted_and_close_to_fp32() -> None:
    torch.manual_seed(0)
    net = _Net()
    x, cond = torch.randn(4, 16), torch.randn(4, 16)
    with torch.no_grad():
        ref = net(x, cond=cond)
        cast_to_bf16_weights(net)
        out = net(x, cond=cond)  # fp32 positional and keyword inputs
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out.float(), ref, atol=5e-2, rtol=5e-2)


def test_non_floating_inputs_are_untouched() -> None:
    emb = nn.Embedding(8, 4)
    cast_to_bf16_weights(emb)
    assert emb(torch.arange(8)).dtype == torch.bfloat16
