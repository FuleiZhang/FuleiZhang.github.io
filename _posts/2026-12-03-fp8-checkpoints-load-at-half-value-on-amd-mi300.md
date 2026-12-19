---
layout: post
title: "On AMD MI300-series GPUs, FP8 checkpoints load at half their value in mcore-bridge"
date: 2026-12-03 14:00:00 +0000
description: "Why a DeepSeek-V4-Flash fine-tune started at loss 8.5 on MI325X, and two checks that catch it."
---
Training settings that work on NVIDIA GPUs can silently go wrong on AMD. In October, when I started fine-tuning DeepSeek-V4-Flash with LoRA in Megatron-SWIFT on AMD MI325X GPUs, I hit exactly that problem. The run looked healthy: loss started at 8.5 and fell fast. But every FP8 weight in the checkpoint had loaded at half its true value, and the LoRA spent its whole run undoing that. The culprit is Transformer Engine on MI300-series GPUs, which reads the checkpoint's FP8 bytes in the wrong format. Here's how I found it, how I fixed it, and the two checks (minutes each) that would have caught it before training started. The stack was ms-swift, mcore-bridge and Megatron-Core. I hit a second silent bug in the same work, one that happens on any GPU; it has its own article: [With full recompute, LoRA adapters in the first pipeline stage of Megatron's hybrid stack get no gradient]({{ '/writing/lora-first-pipeline-stage-no-gradient-full-recompute/' | relative_url }})

## At a glance

<div class="table-wrap"><table>
<tr><th scope="row">Model it hit</th><td>DeepSeek-V4-Flash (FP8 + FP4 checkpoint)</td></tr>
<tr><th scope="row">Hardware</th><td>AMD MI300A, MI300X, MI325X (CDNA3). Not NVIDIA, not AMD MI350-series.</td></tr>
<tr><th scope="row">What the loss curve showed</th><td>Step-1 loss 8.5 instead of about 1.1, then a steep fall</td></tr>
<tr><th scope="row">What was actually wrong</th><td>All 322 FP8 tensors at 0.5x, about 40,000 NaN weights</td></tr>
<tr><th scope="row">Check that catches it</th><td>Decode one tensor yourself and compare</td></tr>
<tr><th scope="row">Fix</th><td>Dequantize FP8 in plain PyTorch, not in Transformer Engine</td></tr>
</table></div>

## Why the loss curve cannot see it

The loss curve couldn't warn me, because the training loop only compares the model with itself. A wrongly decoded checkpoint is still a consistent model: loss starts high, and the optimizer happily repairs what the loader broke. The only way to see the bug is to check against something outside the trainer: your own decode of one tensor, or the served base model's score on the same data.

## Cause

The root cause is two FP8 formats that share a name. Public FP8 checkpoints, PyTorch and NVIDIA GPUs use the `e4m3fn` convention. AMD CDNA3 GPUs (MI300A, MI300X, MI325X) natively use `e4m3fnuz`, which has an exponent bias of 8 instead of 7 and reads the byte `0x80` as NaN instead of negative zero ([AMD ROCm precision support](https://rocm.docs.amd.com/en/latest/reference/precision-support.html)). AMD's CDNA4 GPUs (MI350X, MI355X) use `e4m3fn` and are not affected.

mcore-bridge hands block-scaled FP8 tensors to Transformer Engine, which decodes them in the GPU's native convention. So on my MI325X, every FP8 weight came out at exactly half its value, and every negative zero became NaN. In DeepSeek-V4-Flash that meant all 322 FP8 tensors: attention projections, shared experts and the attention indexer. Only the FP4 expert weights, which are decoded in plain PyTorch, came through intact.

## How it showed

The first sign was about 40,000 NaN weights at load time. I zeroed them, moved on, and missed the bigger problem. The loss started at 8.5 on step 1, but the base model, served on its own, scores about 1.1 on the same data. A fine-tune should start right about there. Over 170 steps the loss fell to 1.2, and I read that as a productive fine-tune.

The truth came out at serving time. The merged model scored worse than the untouched base: a loss of 1.88 against 1.06. The LoRA had learned to undo the halving, and applied to correctly loaded weights, that correction is pure damage.

## Fix

The fix is to skip Transformer Engine for this step and dequantize block-scaled FP8 tensors in plain PyTorch: view the bytes as `float8_e4m3fn`, multiply by the block scales, cast to bf16. After the change, step-1 loss was 1.098 against a served base NLL of 1.059, with zero NaNs. I train with bf16 weights, so that was all I needed.

## Checks

Either of these would have caught the bug before I spent a single GPU-hour on training:

- Decode one FP8 tensor on the CPU with `torch.float8_e4m3fn` and its block scales, and compare it with the trainer's parameter. Pass: ratio 1.0, zero NaNs. A ratio of exactly 0.5 means this bug. It takes seconds.
- Compare the trainer's step-1 loss with the served base model's teacher-forced NLL on the same rows. They should agree within a few hundredths. Mine differed by more than 7.

## Status upstream

Open in mcore-bridge as of 2026-12-10: the block-scaled FP8 path in [gpt\_bridge.py](https://github.com/modelscope/mcore-bridge/blob/main/src/mcore_bridge/bridge/gpt_bridge.py) still goes through Transformer Engine, with no separate path for AMD. Re-check before relying on this.
