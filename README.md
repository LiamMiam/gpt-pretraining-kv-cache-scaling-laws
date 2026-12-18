# GPT Pre-training, KV Cache and Scaling Laws

> Course project from **Multimodal Intelligent System Design (MISD)**, The University of Tokyo, School of Engineering (Fall 2026), done during my exchange from INSA Lyon.
>
> **What is in this repository:** my report and my results. The assignment's starter code, tests and data pipeline were provided by the course and are **not** published here; The missing components were coded with heavy help from AI coding assistants; my own work was mainly running the experiments, designing the ablations, analysing the results and writing the report.

## Summary
I trained a family of small **GPT language models** on TinyStories on my laptop GPU (RTX 3060, 6 GB, bfloat16), then studied inference efficiency, scaling laws and training stability.

**Components completed in the course framework:** the **KV cache**, causal self-attention with RoPE offsets, temperature / **top-k / top-p** sampling, generation, training-FLOPs estimation (C ≈ 6ND) and **power-law fitting** in log-log space. All course tests pass.

## Results
**Base model** (13.8M parameters): validation loss **1.523** after 100M tokens (21.5 min).

**KV cache speed-up** (tokens/s, batch 16): ×1.06 at 256 tokens → **×2.66 at 1,024 tokens**. With batch 1 it does not help: a step of such a small model is dominated by kernel-launch and Python overheads, not by compute.

**Scaling law** fitted on 4 model sizes (0.43M → 10.6M non-embedding parameters): `L = 8.063 · N^-0.1035`. It predicted 1.383 for the largest model, which reached 1.435: with a fixed 100M-token budget, the largest model sees only 3.4 tokens per parameter (vs ~20 for Chinchilla) and becomes data-limited. The compute frontier points to an optimum between ~10 and 30 tokens per parameter.

## Experiment: pre-norm vs post-norm
| Final validation loss | Default (warmup, lr 1e-3) | No warmup | lr 3e-3 |
|---|---|---|---|
| Pre-norm | 1.523 | 1.519 | **1.468** |
| Post-norm | 1.531 | **5.809** | 1.548 |

Without warmup, the post-norm model **collapses to the unigram distribution**: its loss stays at 5.81, which I verified is exactly the cross-entropy of the token frequencies of the data (5.805). Pre-norm keeps an identity path through the residual stream and turns a higher learning rate into faster learning.

## Report
📄 [`Assignment2_Report.pdf`](Assignment2_Report.pdf)

**Skills:** PyTorch · GPT pre-training · KV cache · sampling strategies · scaling laws (Chinchilla) · training stability · experiment design

---
Liam Le Touzé — final-year Computer Science engineering student, INSA Lyon · exchange student, The University of Tokyo
