---
layout: post
title: "With full recompute, LoRA adapters in the first pipeline stage of Megatron's hybrid stack get no gradient"
date: 2026-12-03 12:00:00 +0000
description: "Half the model never trained while the loss fell: cause, fix and a check that runs on a CPU."
---
A falling loss curve doesn't prove that the whole model is training. In October, when I fine-tuned GLM-5.3-Flash with LoRA in Megatron-SWIFT, half of the model never trained, and the loss curve looked completely normal. With LoRA, full activation recompute and Megatron's hybrid attention stack, the first pipeline stage receives no gradient. I hit it on AMD GPUs, but nothing in it is hardware-specific: the same recipe on NVIDIA GPUs gives the same result. Here's what caused it, how it showed, how I fixed it, where the fix lives upstream, and three checks, one of which runs on a CPU. The stack was ms-swift, mcore-bridge and Megatron-Core.

## At a glance

<div class="table-wrap"><table>
<tr><th scope="row">Model it hit</th><td>GLM-5.3-Flash (45-layer hybrid MoE), pipeline parallel 2</td></tr>
<tr><th scope="row">Hardware</th><td>Any. The cause is in Megatron and PyTorch autograd.</td></tr>
<tr><th scope="row">What the loss curve showed</th><td>Loss and eval loss fell normally</td></tr>
<tr><th scope="row">What was actually wrong</th><td>Layers 0 to 22 bit-identical to the base after training</td></tr>
<tr><th scope="row">Check that catches it</th><td>Every LoRA B matrix nonzero after one optimizer step</td></tr>
<tr><th scope="row">Fix</th><td>Selective recompute, or the one-line fix in mcore-bridge's Megatron patch</td></tr>
</table></div>

## Why the loss curve cannot see it

The loss curve couldn't warn me, because the training loop only compares the model with itself. A model whose first half never trains still has a second half that does, so loss and eval loss both fall. The bug is visible only against something outside the trainer: the saved adapter weights, or a diff of the merged model against the base.

## Cause

Megatron implements full recompute with re-entrant checkpointing, and PyTorch autograd calls a checkpointed segment's backward only if at least one of its inputs requires a gradient. With LoRA the embedding is frozen, so the input to the first pipeline stage carries no gradient, and no adapter in that stage receives one.

Megatron's standard transformer block forces `requires_grad` on its input and is not affected. The hybrid stack, used for models that mix attention with linear-attention layers such as GLM-5.3-Flash, does not. Later stages receive their input with `requires_grad=True` and train normally.

## How it showed

I trained a LoRA on GLM-5.3-Flash (45 layers) with pipeline parallel 2 and full recompute. Loss and eval loss fell, and gradient norms were ordinary, so I took it for a healthy run. After training, layers 0 to 22, exactly the first pipeline stage, were bit-identical to the base, and only layers 23 to 44 had trained.

With pipeline parallel 1 nothing trains, which at least shows as a gradient norm of 0.0. My dense and MoE controls on the standard block trained every layer.

## Fix

I switched to selective recompute, which avoids the block-level checkpoint; for my 45-layer model at 4.6k tokens the extra memory fit on 256 GB cards. The real fix is one line at the checkpoint boundary: when no input carries a gradient, detach the input and set `requires_grad_(True)`.

## Where the fix lives

That line is not in Megatron-LM. It is in the patch that mcore-bridge applies to a pinned Megatron version ([mcore-bridge PR #252](https://github.com/modelscope/mcore-bridge/pull/252), 2026-11-03), and it has shipped in mcore-bridge releases since 1.7.0 (2026-11-11). Megatron-LM main still lacked it on 2026-12-10 (commit `2906deb`, [hybrid\_block.py](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/models/hybrid/hybrid_block.py)), and I found no public issue for it. A likely reason: in pretraining the embedding is trainable, so the engine's own users never meet the condition.

Two things follow:

- Anyone who uses the hybrid stack without the adapter's patch is exposed.
- A published fix reaches you only when your environment is rebuilt. My training image carried the bug a month after the fix, because its framework layer was built on 2026-10-08 and later rebuilds replaced only the top layer. Check the build date of the framework layer, not the image tag.

## Checks

- LoRA B matrices start at zero, so after one optimizer step every one must be nonzero. Read the `lora_B` norms per layer from the saved adapter. It takes seconds.
- With only merged weights, diff a few tensors per layer against the base. A layer with zero changed elements did not train.
- Test the mechanism against the Megatron version you have, on a CPU, with the script below.

{% raw %}
```python
import contextlib, torch
from megatron.core import tensor_parallel
from megatron.core.tensor_parallel import random as tp_random

# No GPU here: skip saving and restoring GPU random-number state.
tp_random._get_all_rng_states = lambda *a, **k: ()
tp_random._set_all_rng_states = lambda *a, **k: None
tp_random._fork_rng = lambda *a, **k: contextlib.nullcontext()

def run(fix):
    torch.manual_seed(0)
    inside = torch.nn.Linear(8, 8)   # a layer in the checkpointed region
    after = torch.nn.Linear(8, 1)    # a layer after it
    x = torch.randn(4, 8)            # output of a frozen embedding
    if fix:
        x = x.detach().requires_grad_(True)
    out = tensor_parallel.checkpoint(lambda h: inside(h), False, x)
    after(out).sum().backward()
    return inside.weight.grad, after.weight.grad

for fix in (False, True):
    g_inside, g_after = run(fix)
    print(fix, None if g_inside is None else g_inside.abs().sum().item(), g_after.abs().sum().item())
```
{% endraw %}

My run on Megatron-LM main at commit `079f1d4` (2026-12-03):

<div class="table-wrap"><table>
<thead><tr><th>Input to the checkpointed region</th><th>Gradient on the layer inside</th><th>Gradient on the layer after</th></tr></thead>
<tbody>
<tr><td>no gradient (frozen embedding)</td><td>none</td><td>11.44</td></tr>
<tr><td>gradient forced on (the fix)</td><td>23.99</td><td>11.44</td></tr>
</tbody></table></div>

The layer after the region trains either way, which is why the loss still falls.
