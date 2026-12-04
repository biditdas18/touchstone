# Touchstone

A resource-efficient post-training study: QLoRA supervised fine-tuning followed by direct preference optimization (DPO) on a 3B instruction model, evaluated three ways.

## Research question

Does DPO measurably improve a small instruction-tuned model over SFT alone, and can a calibrated judge panel be trusted to say so? The study tests the post-training recipe at a scale one GPU can reproduce, with the evaluation designed to catch the judges when they are wrong.

## Pre-registered hypotheses

Registered before the full training runs. Results are reported as measured, including negative results.

- **H1.** DPO improves the calibrated-judge score over SFT by a margin that survives a second-seed replication.
- **H2.** IFEval and calibrated-judge rankings of the three conditions agree in ordering.
- **H3.** Judge consensus will overstate alignment with blind human scores on at least one condition.

## Method

- **Base model:** Qwen2.5-3B-Instruct (fallback: Llama-3.2-3B-Instruct).
- **Training:** QLoRA, 4-bit base with LoRA adapters. No full fine-tuning.
- **SFT data:** bounded subset (10k-20k examples) of the Tulu-3 SFT mixture or UltraChat.
- **DPO data:** binarized UltraFeedback subsample (5k-10k pairs).
- **Conditions:** base vs SFT vs SFT+DPO, same prompts and decoding, at least two seeds for the headline comparison.

## Evaluation

Three layers, applied to all three conditions:

1. **IFEval**, instruction following.
2. **Calibrated rubric judges**, in the style of CRUCIBLE, with agreement and its limits reported.
3. **Blind human validation**, target n=100, testing whether judge consensus tracks human judgment.

## Repository layout

- `src/` — training and evaluation code
- `configs/` — run configurations
- `results/` — outputs and cost accounting
- `paper/` — write-up
- `walkthrough/` — demo walkthrough

## Status

In progress. Eight-week plan, Dec 4, 2026 to Jan 28, 2027. Current work: reference implementation of the transformer components and the training loop.

## Costs and reproducibility

- **Compute budget:** $125/month hard cap, $250 total. Single-GPU runs (RTX 4090-class) on RunPod Secure; the pod stops after every run.
- **Reproducibility:** pinned dependencies, config-pinned runs, and a `reproduce.py` verified from a clean checkout.

## Scope

Out of scope: pretraining, full fine-tuning above 3B, multi-GPU or distributed training, parity-with-frontier claims, serving or UI.

## License

MIT.
