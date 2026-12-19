---
layout: post
title: "Fine-tuning MoE models on AMD Instinct with Megatron-SWIFT: a working recipe and its sharp edges"
date: 2026-11-26 12:00:00 +0000
description: "Flags, layout, versions and a launch command for MoE fine-tuning on 8x MI325X."
---
This is the practical companion to three shorter articles: [On AMD MI300-series GPUs, FP8 checkpoints load at half their value in mcore-bridge]({{ '/writing/fp8-checkpoints-load-at-half-value-on-amd-mi300/' | relative_url }}), [With full recompute, LoRA adapters in the first pipeline stage of Megatron's hybrid stack get no gradient]({{ '/writing/lora-first-pipeline-stage-no-gradient-full-recompute/' | relative_url }}) and [What quantization does to a LoRA update: merging and serving in bf16, FP8 and FP4]({{ '/writing/quantization-and-lora-updates-bf16-fp8-fp4/' | relative_url }}). It is the recipe I arrived at for LoRA and full fine-tuning of large mixture-of-experts (MoE) models (DeepSeek-V4-Flash, GLM-5.3-Flash, Gemma-4 26B-A4B) on 8x MI325X nodes with Megatron-Core, mcore-bridge and ms-swift, plus the flags, defaults and version pins that cost me time. Everything here was verified against upstream documentation and source in early November 2026; dates are given where the state is likely to move.

## What this covers

Three models, one stack, one kind of node.

<div class="table-wrap"><table>
<thead><tr><th>Model</th><th>Shape</th><th>What I trained</th><th>Notable for this recipe</th></tr></thead>
<tbody>
<tr><td>DeepSeek-V4-Flash</td><td>~290B MoE, sparse attention with a learned indexer, FP8 + FP4 checkpoint</td><td>LoRA, both SFT and GRPO</td><td>FP8 load path, FP4 experts, Hadamard kernel, no ROCm wheel for several CUDA-only packages</td></tr>
<tr><td>GLM-5.3-Flash</td><td>MoE with a hybrid attention / linear-attention stack</td><td>LoRA SFT</td><td>hybrid stack code path, recompute interaction, requires a Megatron patch from the bridge</td></tr>
<tr><td>Gemma-4 26B-A4B</td><td>MoE with a multimodal-class chat template</td><td>full fine-tune SFT</td><td>template rejects packing and padding-free, template auto-matching</td></tr>
</tbody></table></div>

Hardware is a node of eight MI325X (CDNA3, 256 GB HBM each, ROCm 7.2) on Kubernetes. The stack is Megatron-Core on the dev branch, mcore-bridge for Hugging Face to Megatron conversion, and ms-swift as the trainer front end (together, "Megatron-SWIFT"), with vLLM ROCm images for rollouts and evaluation serving.

Two kinds of problem show up on this path. The silent ones, where numbers change without an error, are the subject of the three companion articles. This one is about the loud but opaque ones: a flag that hangs for nine hours at 100% GPU utilization, a default that rejects a template, a package with no ROCm build, an image tag that changed under a working recipe. None of them are hard once named. All of them cost a day when unnamed, because the error message, if there is one, names a symptom three layers away from the cause.

If you only read one section, read the flags table and the pre-flight checklist.

## Hardware facts that change the numerics

**FP8 is not one format.** CDNA3 (MI300A, MI300X, MI325X) implements the `fnuz` variants of FP8 natively; the Open Compute Project (OCP) `e4m3fn` used by public checkpoints and by NVIDIA Hopper arrives only with CDNA4 (MI350X, MI355X) and RDNA4. Source: AMD's ROCm precision-support reference. Three consequences:

- An OCP FP8 checkpoint must be dequantized in plain PyTorch, or re-encoded byte by byte, before its bytes touch a CDNA3 FP8 kernel. A loader that hands raw `fn` bytes to Transformer Engine's FP8 kernel reads every value at half scale and turns negative zeros into NaN. (The subject of the FP8 companion article.)
- FP8 training with FP8-resident parameters on CDNA3 needs the same re-encode in the other direction. I stayed in bf16 compute with FP8 storage dequantized at load.
- FP4 has no hardware support on CDNA3 at all. Frameworks convert FP4 expert weights to FP8 or bf16 at load; ms-swift's documentation now states this explicitly. Budget memory for the dequantized size, not the checkpoint size.

**256 GB per card changes the parallel layout.** A ~290B-parameter MoE in bf16 is about 600 GB of weights. On eight MI325X that fits with expert parallel 8, tensor parallel 1, pipeline parallel 1, LoRA and optimizer CPU offload, which would be impossible on 80 GB cards without tensor parallelism. ms-swift's AMD guidance is the same as mine: tune pipeline and expert parallelism first and reach for tensor parallelism last, because every split you avoid is communication you do not pay for and a parallel-dimension bug you do not meet. The 45-layer hybrid model trained at tensor parallel 2, pipeline parallel 2, expert parallel 4 with about 75 GB of bf16 weights per GPU; the same model at pipeline parallel 1 with full recompute peaked at 179 GiB per GPU and still fit.

**MoE kernels take a different path.** The grouped GEMM used for experts has a Triton implementation that is the supported one on ROCm (`NVTE_USE_GROUPED_GEMM_TRITON=1`). Several CUDA-only accelerators have no ROCm wheel: the fast Hadamard transform that DeepSeek-V4's attention needs, context-parallel attention built on CuTeDSL, and some fused hyper-connection kernels. Each needs a pure-PyTorch fallback or has to be turned off; the flags table lists them.

## The stack and how to pin it

The working environment is a vendor ROCm image plus three repositories installed from specific commits with `pip install --no-deps git+...@<sha>`, so that none of them drags in a different PyTorch.

<div class="table-wrap"><table>
<thead><tr><th>Component</th><th>Pin I ran</th><th>Role</th><th>Notes</th></tr></thead>
<tbody>
<tr><td>Base image</td><td><code>amdagi/modelscope:ubuntu22.04-rocm7.2.0-py312-torch2.10.0-...-swift4.1.0</code></td><td>ROCm 7.2, PyTorch 2.10, Triton, Transformer Engine for ROCm</td><td>the image ms-swift's AMD page recommends; the bundled ms-swift is replaced by the pin below</td></tr>
<tr><td>Megatron-Core</td><td>dev branch <code>fd1121b8</code></td><td>the model and parallelism code</td><td>the commit ms-swift's DeepSeek-V4 guide lists as tested; newer <code>main</code> broke ms-swift imports at the time; one community fork of the same vintage had a bf16/fp32 dtype bug in its fused hyper-connection fallback</td></tr>
<tr><td>mcore-bridge</td><td><code>bc58ea9c</code> (GLM work: <code>main</code> plus its <code>megatron_glm53_dev.patch</code>)</td><td>Hugging Face to Megatron weight conversion and export</td><td>the bridge ships patches that must be applied to Megatron for hybrid-stack models; the 2026-11-03 version of the GLM patch also fixes the recompute gradient bug</td></tr>
<tr><td>ms-swift</td><td><code>e672d99e</code> (<a href="http://4.6.0.dev">4.6.0.dev</a>0)</td><td>trainer front end, templates, LoRA</td><td>template registry changes between versions; see the flags table</td></tr>
<tr><td>transformers</td><td>5.9.0 (5.17.0 for GLM-5.3-Flash)</td><td>tokenizers, configs, processor classes</td><td>GLM-5.3-Flash's architecture class needs the newer release; newer transformers needed <code>mistral_common &gt;= 1.12</code> for the Gemma-4 processor import</td></tr>
<tr><td>vLLM</td><td>not in this environment</td><td>rollouts and evaluation serving</td><td>vLLM 0.25 and later require PyTorch 2.11; installing it into the training environment replaced the ROCm PyTorch with a CUDA build. Serve from a separate container (official <code>vllm-openai-rocm</code> images) and talk to it over HTTP</td></tr>
</tbody></table></div>

**Pin by digest, not by tag.** The one outage in this list that was not a bug was a mutable `latest` tag. A training image rebuilt from the same Dockerfile picked up a newer ms-swift whose template registry resolved a renamed Gemma-4 repository to two candidates instead of one, and every job on the new image died 30 seconds after start. The Kubernetes job reported Complete, the pod and its logs were garbage-collected after ten minutes, and the cause was only visible when a launch was watched live. Two habits prevent this: reference the training image by digest in the launcher, and print `pip show` for the four packages above as the first line of every job log.

**Keep the trainer's command on your side of the seam.** If a job server builds the training command from its own checkout, any argument it does not know is dropped silently. I found runs that had evaluated on a 1% slice of the training set because the server's version did not know `val_dataset`, and had lost a per-row column because it did not know `remove_unused_columns`. The saved `args.json` of a run is the only record of what actually ran; diff it against the launcher before trusting a result.

## Flags that hang or abort on ROCm

Sorted by how much time each one cost. "Upstream" is the state of the documentation or code on 2026-11-06.

<div class="table-wrap"><table>
<thead><tr><th>Flag or default</th><th>What happens on ROCm</th><th>Fix</th><th>Upstream</th></tr></thead>
<tbody>
<tr><td><code>--gradient_accumulation_fusion</code> (Megatron default <code>true</code>)</td><td>On an MoE model with full recompute, the first backward pass never completes: 9.5 hours at iteration 1, every GPU at 100% utilization, no error, no log line. The busy stack is in the token dispatcher's backward.</td><td><code>--gradient_accumulation_fusion false</code> together with <code>NVTE_USE_GROUPED_GEMM_TRITON=1</code>; verified on two Megatron vintages</td><td>ms-swift's AMD page now recommends both, "to reduce occasional GPU hangs", plus <code>HSA_NO_SCRATCH_RECLAIM=1</code>. Megatron itself still defaults the fusion on.</td></tr>
<tr><td><code>recompute_granularity full</code> with LoRA on a hybrid stack</td><td>First pipeline stage builds no autograd graph; half the model never trains, loss falls anyway</td><td><code>--recompute_granularity selective</code>, or a bridge version from 2026-11-03 or later whose Megatron patch forces <code>requires_grad</code> at the checkpoint boundary</td><td>fixed in mcore-bridge's patch; not in Megatron-LM main</td></tr>
<tr><td><code>padding_free</code> (megatron-swift default <code>true</code>; HF-swift default <code>false</code>)</td><td>Multimodal-class templates (Gemma-4 among them) reject it: <code>Template gemma4 does not support padding free or packing</code>, even with <code>--packing false</code></td><td>emit <code>--padding_free false --packing false</code> explicitly for those templates; text templates keep both</td><td>still the default; the error is clear</td></tr>
<tr><td>template auto-matching</td><td>A fine-tuned checkpoint published under a new name no longer matches the registry's explicit repository ids and falls through to the architecture string, which two Gemma-4 groups share. The run aborts after 30 s: <code>Multiple possible types found: ['gemma4_nothinking', 'gemma4']</code></td><td>pass <code>--template &lt;name&gt;</code> explicitly on every run; it is harmless when the match would have succeeded</td><td>open; the registry is a list of exact repository ids per group</td></tr>
<tr><td><code>--report_to none</code></td><td>crashes Megatron trainers at callback setup (missing entry in the callbacks map)</td><td>use <code>tensorboard</code> or <code>wandb</code></td><td>trivial fix, not yet filed</td></tr>
<tr><td><code>fast_hadamard_transform</code></td><td>no ROCm wheel; DeepSeek-V4 import fails</td><td>a pure-PyTorch fast Walsh-Hadamard shim on <code>PYTHONPATH</code>, exact to the CUDA kernel's definition (max error 0.0)</td><td>ms-swift could fall back to torch when the package is missing</td></tr>
<tr><td>context parallelism</td><td>the CuTeDSL attention it relies on has no ROCm build</td><td><code>--context_parallel_size 1</code>; sequence length is bounded by memory per card instead</td><td>hardware-specific; documented nowhere I found</td></tr>
<tr><td><code>core_attn</code> selective recompute and activation CPU offload on DeepSeek-V4</td><td>asserted away by the model's attention variant</td><td><code>--recompute_granularity full --recompute_method uniform --recompute_num_layers 1</code> (now ms-swift's documented default for V4 LoRA)</td><td>already the documented recipe</td></tr>
<tr><td>fused hyper-connection kernels (community Megatron fork)</td><td>bf16/fp32 dtype mismatch in the fallback path</td><td>use the NVIDIA dev-branch commit instead, or disable the fusion</td><td>fork-specific</td></tr>
<tr><td>vLLM inside the training environment</td><td>vLLM 0.25+ pulls PyTorch 2.11 and replaces the ROCm build with a CUDA one</td><td>separate serving container; trainer talks to it over HTTP</td><td>a doc note for AMD users would save a reinstall</td></tr>
</tbody></table></div>

One pattern is worth naming: the two expensive rows are the ones with no error. A hang at 100% utilization and a half-trained model both look like work being done. Everything that printed an error was fixed within the hour.

## Recompute and parallel layout for 256 GB cards

**Recompute.** ms-swift's documentation recommends `selective` as the default, and after the gradient bug above I agree, with one exception. Some attention variants assert away the selective modules, and DeepSeek-V4 is one of them, so it runs with `full`, `uniform`, one layer. On a standard transformer block that is safe with LoRA because the block forces `requires_grad` on its input. On a hybrid stack it was not, until the bridge's November patch. The rule I use now: `selective` everywhere it is accepted; `full` only where the model forces it, and then only with a bridge that carries the fix, verified by the adapter-norm check in the checklist.

**Layout.** With 256 GB per card the order of preference is expert parallel, then pipeline parallel, then tensor parallel.

<div class="table-wrap"><table>
<thead><tr><th>Model</th><th>Tuning</th><th>Layout</th><th>Recompute</th><th>Memory</th><th>Notes</th></tr></thead>
<tbody>
<tr><td>DeepSeek-V4-Flash (~290B MoE)</td><td>LoRA r64, bf16</td><td>TP1 PP1 EP8, optimizer CPU offload</td><td>full / uniform / 1</td><td>fits 8× MI325X at 4,096 tokens, micro-batch 1, global batch 64</td><td>FP8 storage dequantized to bf16 at load; FP4 experts converted at load</td></tr>
<tr><td>GLM-5.3-Flash (45-layer hybrid MoE)</td><td>LoRA r64, bf16</td><td>TP2 PP2 EP4</td><td>selective</td><td>~75 GB bf16 weights per GPU plus the un-recomputed activations of 23 layers at 4,608 tokens</td><td>the layout the trainer defaulted to; PP2 splits the layers 23/22</td></tr>
<tr><td>GLM-5.3-Flash</td><td>LoRA r64, bf16</td><td>TP2 PP1 EP4</td><td>full</td><td>179 GiB per GPU</td><td>fits, but see the gradient bug: with PP1 and full recompute nothing trained</td></tr>
<tr><td>Gemma-4 26B-A4B</td><td>full fine-tune, bf16</td><td>TP1 PP1 EP8</td><td>selective</td><td>not recorded</td><td>multimodal-class template: packing and padding-free off</td></tr>
</tbody></table></div>

**Batch geometry for RL.** Data parallel equals the number of GPUs divided by the model-parallel product, and the prompts per step must divide by it. At data parallel 8 a GRPO global batch below 64 fails the shape check; 64 or a multiple of it is the floor, not a tuning choice.

**What the memory buys you.** The point of avoiding tensor parallelism is not only speed. Every parallel dimension is a place where a bug can hide per rank, as the pipeline-stage bug shows. A layout that fits with fewer splits is a layout with fewer places to look when something is wrong.

## Loading, merging and serving the result

**Loading an FP8 checkpoint.** On CDNA3, make the bridge dequantize block-scaled FP8 tensors in plain PyTorch and copy the bf16 result into the parameter, instead of handing the bytes to Transformer Engine's FP8 kernel. Then run the step-0 check: the trainer's loss at iteration 1 must match the served base model's teacher-forced NLL to within a few hundredths. I saw 8.5 versus 1.1 before the fix and 1.098 versus 1.059 after it. If you train with the Transformer Engine path, you are training a different model from the one you downloaded.

**Merging the adapter.** Two routes, choose explicitly:

1. *Route B: adapter only, merge into bf16.* Save with `--merge_lora false`, merge into a bf16 copy of the base, accumulate in fp32 before the final cast, and let the serving stack quantize. This is what ms-swift now documents for LoRA on FP8 models and is the simplest route when a bf16 base exists. The served model has then been quantized twice.
1. *Route A: merge into the native FP8/FP4 layout.* Dequantize each touched tensor, add the delta, requantize with the checkpoint's exact rules (block scale format, nibble order, sign convention), so the result is a byte-compatible drop-in for the original repository and serves with the original configuration. Required when no bf16 base exists or when the serving config is tied to the quantized format. Validate with a zero-delta round trip before the real merge.

Naive in-place addition into quantized weights rounds a LoRA delta to zero; both routes exist because of that. The companion article on quantization compares the two side by side.

**Serving with vLLM on ROCm.** Serve from the official `vllm-openai-rocm` image in its own container. For architectures with a sparse-attention indexer two settings are mandatory, and the startup checks say so clearly:

<div class="table-wrap"><table>
<thead><tr><th>Setting</th><th>Error without it</th></tr></thead>
<tbody>
<tr><td><code>VLLM_ROCM_USE_AITER=1</code> (I also set <code>VLLM_ROCM_USE_AITER_MOE=1</code>, <code>VLLM_USE_TRITON_FLASH_ATTN=0</code>)</td><td><code>Sparse attention indexer ROCm path is only supported on AITER</code></td></tr>
<tr><td><code>--kv-cache-dtype fp8_e4m3</code></td><td><code>fp8_ds_mla layout only supports fp8 kv-cache, got auto</code></td></tr>
</tbody></table></div>

For the hybrid GLM model the equivalent is the `ROCM_AITER_MLA_SPARSE` attention backend with the same AITER flag. Version matters more than usual: an early-2026 release served for minutes and then died with a GPU memory access fault under load, repeatedly, with no runtime hint, and a later release did not. Record the server version, restart count and request error rate next to every evaluation number, and never point an evaluation at a server that is also taking other traffic.

## A working launch, annotated

The DeepSeek-V4-Flash LoRA SFT launch as it ran, with dataset names replaced by placeholders. Every line that exists because of ROCm or because of one of the problems above is marked.

{% raw %}
```bash
export NPROC_PER_NODE=8
export NVTE_USE_GROUPED_GEMM_TRITON=1      # ROCm: Triton grouped GEMM for the experts (pairs with the fusion flag below)
export HSA_NO_SCRATCH_RECLAIM=1            # ROCm: ms-swift's stability recommendation
export PYTHONPATH=/workspace/patches:$PYTHONPATH   # sitecustomize: host-side FP8 dequant in the bridge + pure-torch Hadamard shim

megatron sft --model deepseek-ai/DeepSeek-V4-Flash-0731 --use_hf true \
  --dataset <train-dataset> --val_dataset <eval-dataset> \
  --use_chat_template true --loss_scale last_round+ignore_empty_think --max_length 4096 \
  --tuner_type lora --lora_rank 64 --lora_alpha 128 --lora_dropout 0.05 --target_modules all-linear \
  --merge_lora false \                              # merge afterwards, against bf16 or into the native layout (see above)
  --tensor_model_parallel_size 1 --expert_model_parallel_size 8 --pipeline_model_parallel_size 1 \   # EP before TP on 256 GB cards
  --moe_grouped_gemm true --bf16 true --attention_backend flash --optimizer_cpu_offload true \
  --recompute_granularity full --recompute_method uniform --recompute_num_layers 1 \   # V4 asserts away selective; standard block, so safe with LoRA
  --gradient_accumulation_fusion false \            # ROCm: the default hangs forever on MoE + full recompute
  --packing false --padding_free true \             # text template: padding-free is fine; multimodal-class templates need both false
  --lr 5e-5 --lr_warmup_fraction 0.05 --lr_decay_style constant --num_train_epochs 1 \
  --micro_batch_size 1 --global_batch_size 64 --save_interval 25 --eval_interval 25 \
  --save_safetensors true --no_save_optim --no_save_rng --report_to wandb   # never --report_to none on Megatron trainers
```
{% endraw %}

**Deltas for the other two models.**

- GLM-5.3-Flash (hybrid stack): `--template <glm template name>` explicit; `--tensor_model_parallel_size 2 --pipeline_model_parallel_size 2 --expert_model_parallel_size 4`; `--recompute_granularity selective` and no `--recompute_method` / `--recompute_num_layers` (Megatron rejects them with `selective`); apply the bridge's GLM Megatron patch, November version or later; transformers 5.17.
- Gemma-4 26B-A4B (full fine-tune, multimodal-class template): `--template gemma4` explicit; `--tuner_type full`; `--packing false --padding_free false`; `--tensor_model_parallel_size 1 --expert_model_parallel_size 8 --recompute_granularity selective`; micro-batch 1, global batch 64.

**What is not in the command but matters.** The container is referenced by image digest. The first lines of the job log print the versions of PyTorch, Megatron-Core, mcore-bridge, ms-swift and transformers. The run's `args.json` is diffed against this command before the first checkpoint is trusted. Logs are shipped somewhere that outlives the pod.

## Pre-flight checklist

Ten checks, in the order they become possible. The first six take under ten minutes together; the last four each need one small run.

1. **Versions are in the log.** Image digest and `pip show` for PyTorch, Megatron-Core, mcore-bridge, ms-swift and transformers, printed before anything else. A recipe that worked last week ran on last week's versions.
1. **Every flag is explicit.** Template, `padding_free`, `packing`, `gradient_accumulation_fusion false`, grouped GEMM Triton, recompute granularity, context parallel 1. Defaults are where the vendor-specific surprises live.
1. **The command survives the launcher.** Dry-run and read the generated command, then after launch read the saved `args.json`. Anything the launcher did not know is silently gone.
1. **One FP8 tensor decodes correctly.** Reference decode in plain PyTorch versus the loaded parameter: ratio 1.0, zero NaNs. Seconds, and it catches the fnuz problem outright.
1. **Step-0 loss matches the served base.** Iteration-1 training loss within a few hundredths of the serving stack's teacher-forced NLL on the same rows.
1. **The first two minutes are watched live.** Template resolution, imports and the first iteration all fail inside that window. An iteration that is still running after ten minutes on a model that should take seconds is the fusion hang, not slow hardware.
1. **Every adapter B matrix is nonzero after the first save.** Per layer, per pipeline stage. If any stage is all zeros, the recompute path is dropping gradients.
1. **The merge round-trips.** Zero-delta merge byte-identical to the input; merged model's NLL equal to base-plus-adapter within the serving gap.
1. **The server is pinned and healthy before evaluation.** Version recorded, mandatory kernel settings set, warm, latency measured, restart counter at zero at the start of the evaluation window and checked at the end.
1. **Trainer and server agree per token.** Teacher-forced log-probabilities on a few hundred held-out rows: mean about 0.02 to 0.03, median near zero, heavy tail. Above 0.05, stop and find the bug upstream.
