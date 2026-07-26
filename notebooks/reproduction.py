# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "marimo==0.23.15",
#   "matplotlib==3.10.3",
#   "numpy==2.2.6",
# ]
# ///

import marimo

__generated_with = "0.23.15"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    return mo, np, plt


@app.cell
def _(mo):
    mo.md(r"""
    # Structured dynamics from video: a bounded reproduction

    A moving camera and a moving object can produce similar pixel changes.
    The paper *Self-Supervised Learning of Structured Dynamics from Videos*
    proposes a primary motion summary followed by a residual summary of what
    remains. We tested whether that ordering makes frozen DINOv2 video
    features more useful and separates the two motion sources.

    **Verdict — partially reproduced.** Learned structured tokens beat
    frozen descriptors, and the primary token leaned toward camera motion.
    The two-stage representation did not beat the learned controls, residual
    object specialization was unresolved, and the residual stage worsened
    mixed-motion prediction in every seed.
    """)
    return


@app.cell
def _(np):
    seeds = np.array([0, 1, 2, 3])
    probe = {
        "Frozen CLS": {
            "camera": np.array([1.0369425059] * 4),
            "object": np.array([1.2068886295] * 4),
        },
        "Frozen average": {
            "camera": np.array([1.0205396613] * 4),
            "object": np.array([1.2402538938] * 4),
        },
        "Single token": {
            "camera": np.array([0.8725207838, 0.8383635638, 0.8388989144, 0.7848498290]),
            "object": np.array([0.9632527652, 0.9683763303, 0.9822895977, 0.9981464259]),
        },
        "Primary only": {
            "camera": np.array([0.8480619112, 0.8353585374, 0.8639984526, 0.8287320939]),
            "object": np.array([0.9380972134, 0.9556568045, 0.9801151960, 0.9490481334]),
        },
        "SDM task token": {
            "camera": np.array([0.8352540347, 0.8560002855, 0.8109087520, 0.8512156181]),
            "object": np.array([0.9575791722, 0.9509719128, 0.9437060621, 1.0028814102]),
        },
    }
    primary_camera = np.array([0.8352540347, 0.8560002855, 0.8109087520, 0.8512156181])
    residual_camera = np.array([0.8640407577, 0.8450909554, 0.8363387153, 0.8711224084])
    primary_object = np.array([0.9483879855, 0.9542065066, 0.9409454167, 1.0073297521])
    residual_object = np.array([0.9575791722, 0.9509719128, 0.9437060621, 1.0028814102])
    structured_prediction = np.array([1.1427876564, 1.1499288913, 1.1622228541, 1.1412968989])
    primary_prediction = np.array([1.1243743532, 1.1038775817, 1.1432646520, 1.1108474950])
    anchor_weight = np.array([0.0, 0.5, 1.0, 2.0, 4.0])
    anchor_results = {
        "primary camera": np.array([0.8343245570, 0.8352540347, 0.8348542256, 0.8268862509, 0.8211162601]),
        "residual camera": np.array([0.8633845012, 0.8640407577, 0.8627858616, 0.8537816423, 0.8412671241]),
        "primary object": np.array([0.9499812805, 0.9483879855, 0.9476068186, 0.9441325079, 0.9455074180]),
        "residual object": np.array([0.9602519874, 0.9575791722, 0.9558146590, 0.9508465542, 0.9497951258]),
        "structured prediction": np.array([1.1450299672, 1.1427876564, 1.1382438349, 1.1382852544, 1.1363239436]),
    }
    return (
        anchor_results,
        anchor_weight,
        primary_camera,
        primary_object,
        primary_prediction,
        probe,
        residual_camera,
        residual_object,
        seeds,
        structured_prediction,
    )


@app.cell
def _(np, plt, probe):
    headline_colors = ["#8A94A6", "#A7AFBD", "#F28E2B", "#18A999", "#276FBF"]
    headline_labels = list(probe)
    headline_figure, headline_axes = plt.subplots(1, 2, figsize=(11, 4.1))
    for headline_axis, headline_task in zip(headline_axes, ["camera", "object"]):
        headline_means = np.array([probe[label][headline_task].mean() for label in headline_labels])
        headline_stds = np.array([probe[label][headline_task].std(ddof=1) for label in headline_labels])
        headline_axis.bar(
            np.arange(len(headline_labels)),
            headline_means,
            yerr=headline_stds,
            capsize=3,
            color=headline_colors,
        )
        headline_axis.set_xticks(
            np.arange(len(headline_labels)),
            headline_labels,
            rotation=20,
            ha="right",
        )
        headline_axis.set_title(f"{headline_task.title()} motion")
        headline_axis.set_ylabel("Held-out normalized MSE ↓")
        headline_axis.grid(axis="y", alpha=0.25)
        headline_axis.set_ylim(0.72, 1.31)
    headline_figure.suptitle(
        "Structured tokens beat frozen descriptors but do not dominate learned controls",
        fontweight="bold",
    )
    headline_figure.tight_layout()
    headline_figure
    return


@app.cell
def _(mo):
    mo.md(r"""
    Following the paper's task-selected convention, the primary camera token
    and residual object token reached **0.838 camera / 0.964 object** normalized
    probe error. That is a large improvement over the frozen
    class token (**1.037 / 1.207**) and frozen average (**1.021 / 1.240**),
    but does not consistently beat the single learned token (**0.834 / 0.978**).
    Error bars are
    standard deviations over four training seeds; frozen controls are
    deterministic for this fixed feature cache.

    The paper reports **0.16** camera error for its structured model versus
    **0.96** average pooling and **1.16** class-token baselines. Its
    paper-scale protocol differs enough that those absolute values are not
    directly comparable to this normalized test.
    """)
    return


@app.cell
def _(
    np,
    plt,
    primary_camera,
    primary_object,
    residual_camera,
    residual_object,
    seeds,
):
    specialization_figure, specialization_axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for specialization_axis, specialization_primary, specialization_residual, specialization_title in [
        (specialization_axes[0], primary_camera, residual_camera, "Camera probe"),
        (specialization_axes[1], primary_object, residual_object, "Object probe"),
    ]:
        for specialization_seed in seeds:
            specialization_axis.plot(
                [0, 1],
                [specialization_primary[specialization_seed], specialization_residual[specialization_seed]],
                color="#E9EEF5",
                linewidth=2,
            )
        specialization_axis.scatter(np.zeros(4), specialization_primary, color="#276FBF", label="Primary")
        specialization_axis.scatter(np.ones(4), specialization_residual, color="#D1495B", label="Residual")
        specialization_axis.set_xticks([0, 1], ["Primary", "Residual"])
        specialization_axis.set_ylabel("Normalized MSE ↓")
        specialization_axis.set_title(specialization_title)
        specialization_axis.grid(axis="y", alpha=0.25)
    specialization_axes[0].legend(frameon=False)
    specialization_figure.suptitle(
        "Camera specialization appears on average; object specialization does not",
        fontweight="bold",
    )
    specialization_figure.tight_layout()
    specialization_figure
    return


@app.cell
def _(
    mo,
    np,
    primary_camera,
    primary_object,
    residual_camera,
    residual_object,
):
    camera_gap = float(np.mean(primary_camera - residual_camera))
    object_gap = float(np.mean(primary_object - residual_object))
    mo.md(
        f"""
        Lower is better, so the mean primary-minus-residual gap of
        **{camera_gap:+.3f}** supports a camera-motion tendency. The object gap
        is only **{object_gap:+.3f}** and changes sign across seeds; this bounded
        experiment does not resolve the claimed residual specialization.
        """
    )
    return


@app.cell
def _(np, plt, primary_prediction, seeds, structured_prediction):
    ablation_figure, ablation_axis = plt.subplots(figsize=(7.3, 4))
    for ablation_seed in seeds:
        ablation_axis.plot(
            [0, 1],
            [primary_prediction[ablation_seed], structured_prediction[ablation_seed]],
            color="#E9EEF5",
            linewidth=2.5,
        )
    ablation_axis.scatter(np.zeros(4), primary_prediction, color="#18A999", s=55, label="Primary only")
    ablation_axis.scatter(np.ones(4), structured_prediction, color="#276FBF", s=55, label="Primary + residual")
    ablation_axis.set_xticks([0, 1], ["Primary only", "Primary + residual"])
    ablation_axis.set_ylabel("Combined-motion prediction NMSE ↓")
    ablation_axis.set_title("Residual compensation worsened all four seeds", fontweight="bold")
    ablation_axis.grid(axis="y", alpha=0.25)
    ablation_axis.legend(frameon=False)
    ablation_axis.text(
        0.5,
        structured_prediction.max() + 0.002,
        f"mean change = {np.mean(structured_prediction - primary_prediction):+.3f}",
        ha="center",
        color="#D1495B",
        fontweight="bold",
    )
    ablation_figure.tight_layout()
    ablation_figure
    return


@app.cell
def _(anchor_weight, mo):
    anchor_picker = mo.ui.slider(
        start=0,
        stop=len(anchor_weight) - 1,
        value=1,
        step=1,
        label="Anchor setting",
        show_value=False,
    )
    mo.hstack([anchor_picker, mo.md("Move the slider to inspect the five formal sweep points.")])
    return (anchor_picker,)


@app.cell
def _(anchor_picker, anchor_results, anchor_weight, mo):
    anchor_index = anchor_picker.value
    anchor_lambda = anchor_weight[anchor_index]
    mo.md(
        f"""
        **Anchor weight {anchor_lambda:g}:**
        primary/residual camera error =
        **{anchor_results["primary camera"][anchor_index]:.3f} /
        {anchor_results["residual camera"][anchor_index]:.3f}**;
        primary/residual object error =
        **{anchor_results["primary object"][anchor_index]:.3f} /
        {anchor_results["residual object"][anchor_index]:.3f}**;
        structured prediction error =
        **{anchor_results["structured prediction"][anchor_index]:.3f}**.

        Stronger anchoring sharpens the camera gap but never creates a residual
        object advantage or beats the primary-only prediction baseline.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Protocol and limits

    We generated 840 balanced Kubric/PyBullet clips (480 train, 120
    validation, 240 held-out test), each with five 112×112 frames and exact
    camera-pose and object-displacement labels. Frozen DINOv2-B/14-with-
    registers final patch features fed width-128 recurrent transformer
    decoders for 32 epochs. Every representation used the same
    validation-selected ridge probe.

    Formal evidence came from Kubernetes on NVIDIA RTX PRO 6000 Blackwell
    GPUs: four concurrent 4-GPU jobs, **16 GPUs peak**, and **0.337593 hours**
    actual campaign wall time. Substitutions include a deterministic
    lightweight rasterizer, 840 rather than roughly 180,000 clips, 112
    rather than 224 pixels, final-layer rather than intermediate DINO
    features, and no real-video transfer. There was no author code,
    ProbeMotion asset, or checkpoint.

    The full measurements are embedded above, so opening this notebook does
    not rerun expensive training. See the repository report for exact
    branch provenance and interpretation.
    """)
    return


if __name__ == "__main__":
    app.run()
