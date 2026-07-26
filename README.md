# Structured Dynamics from Video — bounded reproduction

[![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/alphaXiv/self-supervised-learning-of-structured-dynamics/blob/main/notebooks/reproduction.py)

This public repository reproduces the central representation claim from [*Self-Supervised Learning of Structured Dynamics from Videos* (arXiv:2607.21576)](https://arxiv.org/abs/2607.21576): sequential primary and residual motion tokens should separate camera motion from object motion better than frozen or unstructured descriptors.

**Assessment: partially reproduced.** Across four fresh seeds, the paper's task-selected structured tokens—primary for camera, residual for object—beat frozen DINOv2 summaries on held-out camera/object probes (**0.838/0.964 normalized MSE** versus **1.021–1.037/1.207–1.240**), but did not consistently beat the single-token control (**0.834/0.978**). The primary token carried more camera information on average, while residual object specialization was unresolved and the residual stage worsened combined-motion prediction in every seed.

The paper reports a **0.16** camera probe result for its structured model versus **0.96** average pooling and **1.16** class token; its token analysis reports **0.21 primary / 0.19 residual / 0.14 concatenated** object error. Our numbers are on a smaller normalized protocol and are not directly comparable in absolute scale.

- [Illustrated scientific report](reports/structured-dynamics/report.md)
- [Self-contained marimo notebook](notebooks/reproduction.py)
- [Open the notebook directly in Molab](https://molab.marimo.io/github/alphaXiv/self-supervised-learning-of-structured-dynamics/blob/main/notebooks/reproduction.py)
- [Machine-readable results](reports/structured-dynamics/results.json)

## Scope and compute

The fixed corpus has 840 balanced camera-only, object-only, and combined-motion clips generated with public Kubric/PyBullet abstractions and exact simulator labels. We cached frozen DINOv2-B/14-with-registers final patch features, trained structured, single-token, primary-only, and joint-token variants for 32 epochs, and used identical validation-selected ridge probes on held-out scene seeds.

This downscales the paper to five 112×112 frames, a lightweight deterministic rasterizer, width-128 decoders, and no real-video transfer; the paper used far more data, 224-pixel inputs, intermediate features, and undisclosed details for which no author code, ProbeMotion assets, or checkpoint were linked.

All formal runs used **Kubernetes**, **NVIDIA RTX PRO 6000 Blackwell** GPUs, **16 GPUs peak** (four concurrent 4-GPU experiments), and **0.337593 actual elapsed wall hours** for the fresh campaign.

## Experiment log

Every experiment below was submitted with `orx exp run --backend k8s`. The command column is copied verbatim from `orx exp status`.

| Branch / experiment | Purpose or change | Exact run command | Assessment / outcome | Compute |
|---|---|---|---|---|
| `main` | Public report, notebook, and reusable implementation | Not run as an experiment (publication surface) | Presentation only | Kubernetes campaign summary: 16 GPUs peak, 0.337593 h |
| [`orx/training-runtime-fix`](https://github.com/alphaXiv/self-supervised-learning-of-structured-dynamics/tree/orx/training-runtime-fix) | Runtime-stable seed 0 and default anchor 0.5 | `bash scripts/run.sh` | Successful; formal base result | 4× RTX PRO 6000 Blackwell, 1m55s |
| [`orx/runtime-stable-sdm-seed-1`](https://github.com/alphaXiv/self-supervised-learning-of-structured-dynamics/tree/orx/runtime-stable-sdm-seed-1) | Matched training seed 1 | `bash scripts/run.sh` | Successful replicate | 4× RTX PRO 6000 Blackwell, 1m55s |
| [`orx/runtime-stable-sdm-seed-2`](https://github.com/alphaXiv/self-supervised-learning-of-structured-dynamics/tree/orx/runtime-stable-sdm-seed-2) | Matched training seed 2 | `bash scripts/run.sh` | Successful replicate | 4× RTX PRO 6000 Blackwell, 2m10s |
| [`orx/runtime-stable-sdm-seed-3`](https://github.com/alphaXiv/self-supervised-learning-of-structured-dynamics/tree/orx/runtime-stable-sdm-seed-3) | Matched training seed 3 | `bash scripts/run.sh` | Successful replicate | 4× RTX PRO 6000 Blackwell, 2m05s |
| [`orx/no-static-camera-anchor`](https://github.com/alphaXiv/self-supervised-learning-of-structured-dynamics/tree/orx/no-static-camera-anchor) | Anchor weight 0 | `bash scripts/run.sh` | Successful robustness point | 4× RTX PRO 6000 Blackwell, 2m00s |
| [`orx/static-camera-anchor-1`](https://github.com/alphaXiv/self-supervised-learning-of-structured-dynamics/tree/orx/static-camera-anchor-1) | Anchor weight 1 | `bash scripts/run.sh` | Successful robustness point | 4× RTX PRO 6000 Blackwell, 1m55s |
| [`orx/static-camera-anchor-2`](https://github.com/alphaXiv/self-supervised-learning-of-structured-dynamics/tree/orx/static-camera-anchor-2) | Anchor weight 2 | `bash scripts/run.sh` | Successful robustness point | 4× RTX PRO 6000 Blackwell, 2m00s |
| [`orx/static-camera-anchor-4`](https://github.com/alphaXiv/self-supervised-learning-of-structured-dynamics/tree/orx/static-camera-anchor-4) | Anchor weight 4 | `bash scripts/run.sh` | Successful robustness point | 4× RTX PRO 6000 Blackwell, 2m26s |

Initial Kubernetes startup branches exposed shell dispatch, dependency, process-group, and data-loader failures; they contain no scientific evidence and are omitted from the reader-facing table. The repaired implementation on `main` preserves the runtime-stable configuration used by the successful branches.

## Reproduce

The formal entry point is:

```bash
orx exp run 2835e848-dddc-4b5b-9a2e-98bbe6cd1300 --backend k8s
```

This reruns the published seed-0 experiment; its fixed inner command is `bash scripts/run.sh`. The committed Kubernetes manifest requests four GPUs. The script installs pinned dependencies, launches four ranks, generates the fixed corpus, caches frozen features once, trains one matched model per rank, and prints a nonempty `FINAL_RESULT_JSON` record to the terminal log.

To inspect the already-produced evidence locally:

```bash
marimo edit notebooks/reproduction.py
marimo run notebooks/reproduction.py
python reports/structured-dynamics/make_figures.py
```

No alphaXiv submission has been made.
