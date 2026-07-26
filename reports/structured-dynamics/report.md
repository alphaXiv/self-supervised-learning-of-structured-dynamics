# Can two motion tokens separate camera and object dynamics?

Videos mix motion caused by the camera with motion caused by objects, even though those two sources mean different things. The paper proposes learning one summary for the dominant change and a second summary for what remains after compensating for it. This reproduction asks whether that sequence produces more useful and more specialized motion descriptions than simpler summaries of the same frozen visual features.

## Verdict

**Partially reproduced.** On a fixed, held-out Kubric motion corpus, the learned structured descriptor improved substantially over frozen image summaries, and its primary token carried more camera information on average. It did not outperform the learned single-token or primary-only controls, the residual token did not add measurable object specialization, and adding the residual stage worsened combined-motion prediction. This is a bounded test of the central decomposition, not a reproduction of the paper's full training scale or real-video transfer.

![Mean held-out camera- and object-motion probe errors for frozen and learned descriptors.](images/headline_probes.png)

Lower bars are better. Following the paper's task-selected convention—primary for camera and residual for object—the structured model reduced normalized probe error from 1.021–1.037 to 0.838 for camera motion and from 1.207–1.240 to 0.964 for object motion. It did not dominate the learned controls: the single token reached 0.834/0.978, and the primary-only model reached 0.844/0.956.

[![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/alphaXiv/self-supervised-learning-of-structured-dynamics/blob/main/notebooks/reproduction.py)

The [self-contained interactive notebook](https://molab.marimo.io/github/alphaXiv/self-supervised-learning-of-structured-dynamics/blob/main/notebooks/reproduction.py) embeds the terminal-log measurements and recreates the main analyses without rerunning training.

## What was tested

The paper reports a camera-motion probe error of **0.16** for its structured dynamics model versus **0.96** for average pooling and **1.16** for the frozen class token. Its specialization analysis reports camera error **0.16 primary / 0.28 residual** and object error **0.21 primary / 0.19 residual**, with **0.14** after concatenation. Those values come from the paper's much larger protocol and are not numerically commensurate with the normalized errors below.

| Claim | Fresh observation (mean over 4 seeds) | Assessment |
|---|---:|---|
| Structured beats frozen and single-token descriptors | Camera: structured primary 0.838, frozen 1.021/1.037, single 0.834. Object: structured residual 0.964, frozen 1.207/1.240, single 0.978. | **Partially aligned:** clear gain over frozen controls, but no consistent gain over the learned control. |
| Primary carries camera; residual adds object information | Primary minus residual error: −0.016 camera, −0.001 object. | **Partially aligned:** camera tendency appears; object specialization is unresolved. |
| Removing the residual stage degrades mixed-motion prediction | Primary + residual 1.149 versus primary-only 1.121 normalized prediction error. | **Divergent under this setup:** residual worsened all four seeds. |

Each claim used Kubernetes on NVIDIA RTX PRO 6000 Blackwell GPUs. The seed comparison used four concurrent 4-GPU jobs; the supervision sweep used the same 4-GPU shape and reached a peak of 16 concurrent GPUs. The complete fresh campaign took **0.337593 wall hours**.

## Implementation

The fixed corpus contains 840 five-frame clips at 112×112 pixels: 480 train, 120 validation, and 240 test examples, balanced across camera-only, object-only, and combined motion. Scene seeds never cross splits. We used the public Kubric scene and PyBullet abstractions at commit `e140e24`, a deterministic lightweight primitive rasterizer, and exact relative camera pose and simulated object displacement labels.

Frozen `dinov2_vitb14_reg` final-layer patch features feed recurrent transformer decoders of width 128. The primary decoder predicts the next feature map; the residual decoder sees the compensated primary prediction before producing a correction. A weak loss anchors the primary stage on object-only clips. Four matched models—structured, single token, primary only, and an unstructured two-token control—train for 32 epochs, one per GPU rank. All reported representations use the same validation-selected ridge probe and held-out test scenes.

The key substitutions are consequential: 840 clips instead of roughly 180,000, 112 rather than 224 pixels, only the final DINOv2 layer rather than intermediate features, a simple rasterizer rather than Blender, and no real-video transfer benchmark. There was no author implementation, ProbeMotion asset, or checkpoint to resolve architectural ambiguities.

## Where the decomposition worked

![Paired primary and residual probe errors across four seeds.](images/token_specialization.png)

The primary token had lower camera error in three of four seeds and by 0.016 on average. That directional effect supports the proposed dominant-motion role, but the sample is small. For object motion the tokens were effectively tied: the mean gap was only 0.001, and it changed sign across seeds. The claimed complementary object specialization is therefore inconclusive here.

## Where it did not

![Paired combined-motion prediction errors with and without the residual stage.](images/mixed_prediction.png)

The most direct ablation disagreed with the expected direction. Adding the residual stage raised combined-motion feature-prediction error by 0.028 on average, and every seed moved upward. This does not establish that the paper's mechanism is ineffective; it shows that the benefit did not survive the smaller corpus and from-scratch substitutions.

![Effect of the weak static-camera supervision weight.](images/anchor_sweep.png)

Increasing the weak anchor from 0 to 4 strengthened the primary-versus-residual camera gap and modestly improved the structured predictor. It never produced a residual advantage on the object probe and never caught the primary-only prediction baseline. The negative ablation is therefore not explained by the single default supervision weight.

## Assessment

The bounded evidence supports representation learning over frozen DINOv2 descriptors and a modest camera-specialization tendency. It does not support the stronger claim that sequential primary-plus-residual compensation is better than matched learned controls, nor the residual-stage benefit. A full reproduction still needs the paper-scale rendered corpus, intermediate-layer features, exact undisclosed training choices, more seeds, and the real-video benchmarks.

Experiment branches: [four-seed base](https://github.com/alphaXiv/self-supervised-learning-of-structured-dynamics/tree/orx/training-runtime-fix), [seed 1](https://github.com/alphaXiv/self-supervised-learning-of-structured-dynamics/tree/orx/runtime-stable-sdm-seed-1), [seed 2](https://github.com/alphaXiv/self-supervised-learning-of-structured-dynamics/tree/orx/runtime-stable-sdm-seed-2), [seed 3](https://github.com/alphaXiv/self-supervised-learning-of-structured-dynamics/tree/orx/runtime-stable-sdm-seed-3), and anchor weights [0](https://github.com/alphaXiv/self-supervised-learning-of-structured-dynamics/tree/orx/no-static-camera-anchor), [1](https://github.com/alphaXiv/self-supervised-learning-of-structured-dynamics/tree/orx/static-camera-anchor-1), [2](https://github.com/alphaXiv/self-supervised-learning-of-structured-dynamics/tree/orx/static-camera-anchor-2), and [4](https://github.com/alphaXiv/self-supervised-learning-of-structured-dynamics/tree/orx/static-camera-anchor-4).
