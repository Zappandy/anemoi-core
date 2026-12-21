# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Opt-in bf16 weights for inference.

Autocast casts weights and activations to bf16 on every op. Converting the weights once
and casting only the floating inputs of weight-bearing modules gives the same arithmetic
without the per-op cast cost, and halves weight memory.

The prognostic state stays in fp32: the decoder output is promoted to fp32 before the
residual skip is added, so only the network internals run in bf16. Use with autocast off.
"""

import logging

import torch
from torch import nn

LOGGER = logging.getLogger(__name__)


def _cast_inputs_to_weight_dtype(module: nn.Module, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
    dtype = module.weight.dtype

    def cast(a):
        return a.to(dtype) if torch.is_tensor(a) and a.is_floating_point() and a.dtype != dtype else a

    return tuple(cast(a) for a in args), {k: cast(v) for k, v in kwargs.items()}


def cast_to_bf16_weights(network: nn.Module) -> int:
    """Cast ``network`` to bf16 in place and make it accept fp32 inputs.

    A forward-pre-hook is registered on every module that owns a floating ``weight``
    parameter; it casts floating tensor arguments to that weight's dtype. This covers
    inputs created inline in fp32 (hidden-node latents, ensemble noise conditioning).

    Parameters
    ----------
    network : nn.Module
        The network (e.g. ``interface.model``). Must be used without autocast.

    Returns
    -------
    int
        Number of modules that received an input-cast hook.
    """
    network.to(torch.bfloat16)
    count = 0
    for module in network.modules():
        weight = module._parameters.get("weight", None)
        if weight is not None and weight.is_floating_point():
            module.register_forward_pre_hook(_cast_inputs_to_weight_dtype, with_kwargs=True)
            count += 1
    LOGGER.info("bf16 weights: network cast, input-cast hooks on %d modules", count)
    return count
