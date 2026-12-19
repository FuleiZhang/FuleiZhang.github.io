---
layout: post
title: "What quantization does to a LoRA update: merging and serving in bf16, FP8 and FP4"
date: 2026-11-26 14:00:00 +0000
description: "How much of a LoRA update survives merging and serving in bf16, FP8 and FP4."
---
A LoRA fine-tune changes each weight by about one part in a thousand. The weight formats a model is stored and served in cannot represent a change that small: bf16 steps in increments of about half a percent, FP8 in increments of several percent, FP4 in increments of a third. So every time the adapter is folded into the weights, or the merged weights are quantized by an inference server, some of the update is rounded away. The trainer never sees it, because it keeps the base weights and the adapter separate and never evaluates the merged model. This article gives the numbers I measured at each of these steps on large mixture-of-experts (MoE) models, explains when the loss is real and when it only looks real, and ends with the checks that tell the two apart.

## The sizes: a LoRA update versus the step of each weight format

A LoRA update is small by design. In my runs the relative change per weight matrix, the norm of the update divided by the norm of the weight, was about 0.1%. Whether a change that small survives being written into a weight depends on the smallest step the weight's format can represent: the gap between a value and the next value the format can store, as a fraction of the value. A change smaller than that gap rounds back to the original number. (The formal name for the gap is the ulp, "unit in the last place"; this article just says step.)

<div class="table-wrap"><table>
<thead><tr><th>Format</th><th>Mantissa bits</th><th>Smallest relative step</th><th>What happens to a 0.1% change</th></tr></thead>
<tbody>
<tr><td>fp32</td><td>23</td><td>about 0.00001%</td><td>kept exactly for all practical purposes</td></tr>
<tr><td>bf16</td><td>7</td><td>0.4% to 0.8%</td><td>usually rounds away; sometimes jumps one full step</td></tr>
<tr><td>FP8 e4m3</td><td>3</td><td>6% to 12%</td><td>rounds away</td></tr>
<tr><td>FP4 e2m1</td><td>1</td><td>33% to 50%</td><td>rounds away</td></tr>
</tbody></table></div>

So a LoRA delta sits below the step of bf16 and far below the step of FP8 or FP4. Every merge into stored weights therefore loses something; the questions are how much, and whether what is lost is random (harmless when averaged over a layer) or systematic (the update is gone).

## Why the trainer never sees any of this

During training, the base weights and the adapter are two separate pieces. The forward pass computes the base layer's output and adds the adapter's output on top; the sum is formed in the activations, never written back into the weight matrix. Every loss and eval number the trainer logs measures this unmerged model.

The merge, folding the adapter into the weights so that one matrix can be served, happens after training, offline, in a separate script. No number the trainer ever logs covers the merged weights. The first evaluation of the merged model is on the inference server, which has its own kernels and often its own quantization, so a merge that lost the update looks exactly like a fine-tune that did not work. The checks at the end of this article exist to tell those two apart.

## Merging into bf16: about half the update survives

**What the usual merge does.** The common implementation is `W.data += (alpha / r) * B @ A`, evaluated in bf16. Each step of that expression rounds to the bf16 grid: the product `B @ A`, the scaling, and the final add. Because the update is smaller than one bf16 step for most weights, the final add is where most of it disappears.

**What I measured.** On a trained layer, 20% to 35% of the elements changed at all, and about 65% of those changed by exactly one bf16 step, meaning the weight jumped to its neighbouring representable value rather than moving by the intended amount. Regressing the change that actually landed on the change the adapter intended, roughly half of the update's energy survives, and its low-rank structure is destroyed. Serving a merged bf16 model therefore evaluates a different, noisier model than the trainer's base-plus-adapter.

**The cheap improvement: accumulate in fp32 and round once.** Compute `B @ A`, the scaling and the sum `W + delta` in fp32, where all three steps are near-exact, then cast to bf16 at the end. Each weight then lands on the bf16 value nearest its true merged value, instead of accumulating three rounding errors. This is my own recommendation, not something the framework documentation addresses, and it has a limit: a change smaller than half a bf16 step still rounds back to the original value. fp32 accumulation removes the avoidable rounding, not the fundamental one.

## Merging into an FP8 or FP4 checkpoint: two routes

Some checkpoints ship only in block-quantized form, FP8 for the attention and shared experts and FP4 for the routed experts. Adding the delta to the quantized values in place rounds it to zero: a 0.1% change does not move a value whose smallest step is 6% or more. There are two ways around that, and they produce different models, so the choice should be explicit.

<div class="table-wrap"><table>
<thead><tr><th></th><th>Route A: merge into the quantized checkpoint</th><th>Route B: merge into a bf16 base</th></tr></thead>
<tbody>
<tr><td>Steps</td><td>Dequantize each touched tensor to fp32, add the delta, requantize with the checkpoint's exact rules</td><td>Keep a bf16 copy of the base, add the delta (in fp32, cast once), let the serving stack quantize at load</td></tr>
<tr><td>Output</td><td>A byte-compatible drop-in for the original repository, served with the original configuration</td><td>A bf16 checkpoint</td></tr>
<tr><td>Times quantized</td><td>Once, by the vendor</td><td>Twice: by the vendor, then by your server</td></tr>
<tr><td>Needs</td><td>The exact format rules, which are usually only in the reference inference code</td><td>A bf16 base to exist (about twice the disk of the FP8 one)</td></tr>
<tr><td>Check</td><td>A zero-delta merge reproduces the input byte for byte</td><td>Merged NLL matches base-plus-adapter NLL</td></tr>
<tr><td>Who recommends it</td><td>This article, when you need a drop-in replacement or no bf16 base exists</td><td>ms-swift's DeepSeek-V4 guide, as the simpler route</td></tr>
</tbody></table></div>

**Why route A works in fp32 and not bf16.** Dequantizing is exact in either: an FP8 or FP4 value times a power-of-two block scale fits in bf16 without rounding. The loss is in the add and the requantize. In bf16, `W + delta` rounds to the bf16 grid, and requantizing to FP8 rounds again; the two roundings can land on the wrong FP8 value. In fp32 the sum is effectively exact, so the requantize is the only rounding and it picks the nearest FP8 value.

**The format rules you need for route A.** They are usually not in the model card. For the FP8/FP4 checkpoint I merged, they had to be read out of the reference inference code: FP4 nibbles packed low-nibble-first, `e8m0` block scales, and a sign convention in which negative zero is a legal FP4 value. The last one is a trap: `x < 0` and `torch.signbit(x)` disagree on `-0.0`, and my round trip failed on exactly the bytes that contained it until the comparison used the sign bit.

**The zero-delta test.** This is a test of your merge script, not of the model, and it applies to route A only. Run the merge with the adapter zeroed. A correct dequantize-requantize pair must reproduce every tensor byte for byte; any byte that differs is a format rule you have wrong (nibble order, scale encoding, the sign of zero). Run it once before the first real merge and again whenever the script changes. Without it, a format bug corrupts every merge and is indistinguishable from bad training.

## Serving: the server quantizes again, and the update survives anyway

Inference servers commonly quantize bf16 weights to FP8 when they load them. By the table at the top, that should destroy a 0.1% update completely: FP8's smallest step is 6% or more. I measured what actually happens on a 26B MoE model, comparing the served fine-tune against the served base.

**The result.** The fine-tune's effect on the model's outputs came through at about 1.0 times its intended magnitude, even though, weight by weight, the FP8 rounding error (about 2.7% relative) was roughly thirty times larger than the change the fine-tune had made (0.02% to 0.08% relative).

**Why.** The two are different kinds of error. FP8 rounding is random in sign: across the thousands of weights a layer sums over, the errors cancel, and their net effect on the layer's output is small. The fine-tune's change is systematic: it pushes consistently in one direction, so it adds up over the same sum. Noise that is thirty times larger per weight can still be much smaller in aggregate.

**What this means in practice.** Do not conclude that a fine-tune "did nothing" from a per-element comparison of served weights. A delta can be invisible per element and fully present in the model's behaviour. Conversely, the merge losses in the previous two sections are systematic (the update is rounded away, not perturbed), which is why they do not cancel and do show up in behaviour.

## How much trainer and server should disagree

Even with identical weights, the inference server scores text slightly differently from the trainer: its kernels, its attention implementation and its quantization all differ. The useful fact is the size of the normal gap. A gap of a few hundredths in per-token loss is normal. A gap of tenths means something upstream is wrong: a loader bug, an untrained stage, or a merge that lost the update.

**My measurement.** I put 384 held-out rows (about 37,000 target tokens) through both the trainer's forward pass and the server's teacher-forced log-probabilities, with identical token ids. The mean gap was 0.031 per token, with a standard error of 0.003. Published measurements of the same quantity on MoE models of this size land in the same range, roughly 0.02 to 0.03, and are described as good alignment.

**The shape matters more than the mean.** The median gap was zero: most tokens scored identically on both sides. The gap lives in a small, heavy tail, with the top 1% of tokens carrying half of it. A check that reports only the mean cannot tell a normal tail from a real bug spread thinly, so report the mean, the median and the share carried by the tail.

**How to run it.** Score the same rows on both sides and compare per-token log-probabilities as a distribution. Do it once per stack change, on a dedicated serving instance: prompt-logprob requests are expensive and should never be aimed at an instance that is also serving traffic. Treat anything above about 0.05 mean as a bug to find, not a property of the model.

## The checks

Each check compares two things that should agree, costs minutes, and tells a lost update apart from a weak fine-tune.

<div class="table-wrap"><table>
<thead><tr><th>Check</th><th>When</th><th>How to run it</th><th>Pass</th><th>Catches</th></tr></thead>
<tbody>
<tr><td>Zero-delta merge is byte-identical</td><td>Before the first route A merge, and after every change to the merge script</td><td>Run the merge with the adapter zeroed; compare every tensor's bytes with the input</td><td>identical</td><td>every quantization-format rule you have wrong, including the sign of zero</td></tr>
<tr><td>Merged NLL equals base-plus-adapter NLL</td><td>After every real merge</td><td>Teacher-forced NLL on a few hundred held-out rows, merged weights versus the trainer's base-plus-adapter</td><td>agree within the serving gap (a few hundredths)</td><td>updates lost to rounding; wrong scale on the delta</td></tr>
<tr><td>Trainer and server agree per token</td><td>Once per stack change</td><td>Same rows, identical token ids, both sides teacher-forced; report mean, median and tail share</td><td>mean about 0.02 to 0.03, median near 0</td><td>kernel and quantization differences; above about 0.05 is a bug upstream</td></tr>
<tr><td>Evaluation metadata travels with the metric</td><td>Every evaluation</td><td>Log server version, restarts, error rate and instance count beside every evaluation number</td><td>recorded</td><td>a metric contaminated by an unstable or reloading server</td></tr>
</tbody></table></div>

A merged model that scores worse than its own base has lost the update, not learned the wrong thing. The first two checks say which merge step lost it; the third says whether what remains is the normal serving gap or another bug.
