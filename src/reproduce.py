"""Bounded reproduction of structured video dynamics on a fixed Kubric corpus.

The formal run uses Kubric's public scene and PyBullet simulator abstractions,
a small deterministic rasterizer, frozen DINOv2-B/14-with-registers features,
and identical ridge probes for every representation. Four torchrun ranks train
four matched motion models concurrently on four GPUs.
"""

from __future__ import annotations

import argparse
import importlib.machinery
import json
import math
import os
import random
import sys
import time
import types
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


METHODS = ["structured", "single_token", "primary_only", "joint_two_token"]
CONDITIONS = ["camera_only", "object_only", "combined"]


def tensorflow_stub() -> None:
    """Provide the tiny local-file surface imported by Kubric without TensorFlow."""

    class GFile:
        def __init__(self, filename, mode="r"):
            self._fp = open(filename, mode)

        def __enter__(self):
            return self._fp

        def __exit__(self, *args):
            self._fp.close()

    gfile = types.SimpleNamespace(
        GFile=GFile,
        exists=os.path.exists,
        makedirs=lambda p: os.makedirs(p, exist_ok=True),
        glob=lambda p: __import__("glob").glob(p),
        copy=lambda a, b, overwrite=False: __import__("shutil").copyfile(a, b),
    )
    tensorflow = types.ModuleType("tensorflow")
    tensorflow.__spec__ = importlib.machinery.ModuleSpec("tensorflow", loader=None)
    tensorflow.io = types.SimpleNamespace(gfile=gfile)
    sys.modules.setdefault("tensorflow", tensorflow)


def look_at_rotation(camera: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Camera-to-world rotation with Kubric's x-left, y-up, z-back convention."""
    z = camera - target
    z /= np.linalg.norm(z) + 1e-9
    x = np.cross(np.array([0.0, 0.0, 1.0]), z)
    x /= np.linalg.norm(x) + 1e-9
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1).astype(np.float32)


def rotation_vector(r: np.ndarray) -> np.ndarray:
    trace = float(np.trace(r))
    angle = math.acos(float(np.clip((trace - 1.0) / 2.0, -1.0, 1.0)))
    if angle < 1e-7:
        return np.zeros(3, dtype=np.float32)
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    axis /= 2.0 * math.sin(angle)
    return (axis * angle).astype(np.float32)


def project(points: np.ndarray, camera: np.ndarray, rotation: np.ndarray, size: int):
    local = (points - camera[None]) @ rotation
    depth = -local[:, 2]
    focal = 0.95 * size
    xy = np.stack(
        [size / 2 - focal * local[:, 0] / np.maximum(depth, 0.1),
         size / 2 - focal * local[:, 1] / np.maximum(depth, 0.1)],
        axis=1,
    )
    return xy, depth


def render_frame(
    positions: np.ndarray,
    radii: np.ndarray,
    colors: np.ndarray,
    shapes: np.ndarray,
    camera: np.ndarray,
    rotation: np.ndarray,
    size: int,
    seed: int,
) -> np.ndarray:
    """Deterministic lightweight rasterizer for Kubric primitive trajectories."""
    yy, xx = np.mgrid[0:size, 0:size]
    rays = np.stack([(size / 2 - xx) / (0.95 * size),
                     (size / 2 - yy) / (0.95 * size),
                     -np.ones_like(xx)], axis=-1)
    rays_world = rays @ rotation.T
    scale = -camera[2] / np.minimum(rays_world[..., 2], -1e-4)
    ground = camera[None, None] + scale[..., None] * rays_world
    checker = ((np.floor(ground[..., 0] * 1.4) + np.floor(ground[..., 1] * 1.4)) % 2)
    radial = np.clip(1.0 - np.linalg.norm(ground[..., :2], axis=-1) / 8.0, 0.25, 1.0)
    base = np.where(checker[..., None] > 0,
                    np.array([158, 177, 192]), np.array([72, 92, 108]))
    image = np.clip(base * radial[..., None] + 18, 0, 255).astype(np.uint8)
    pil = Image.fromarray(image)
    draw = ImageDraw.Draw(pil)
    xy, depth = project(positions, camera, rotation, size)
    order = np.argsort(depth)[::-1]
    for idx in order:
        if depth[idx] <= 0.1:
            continue
        rad = max(2.5, 0.95 * size * radii[idx] / depth[idx])
        cx, cy = xy[idx]
        box = [cx - rad, cy - rad, cx + rad, cy + rad]
        color = tuple(int(x) for x in colors[idx])
        if shapes[idx] == 0:
            draw.ellipse(box, fill=color, outline=(245, 245, 245), width=1)
        else:
            draw.rounded_rectangle(box, radius=max(1, int(rad * 0.2)),
                                   fill=color, outline=(245, 245, 245), width=1)
    # A fixed horizon marker makes camera motion globally observable.
    rng = np.random.default_rng(seed)
    for _ in range(5):
        world = np.array([[rng.uniform(-4, 4), rng.uniform(-4, 4), 0.015]], dtype=np.float32)
        mark, dep = project(world, camera, rotation, size)
        if dep[0] > 0:
            x, y = mark[0]
            draw.rectangle([x - 1, y - 1, x + 1, y + 1], fill=(245, 210, 75))
    return np.asarray(pil)


def generate_corpus(cfg: dict, output: Path) -> dict:
    tensorflow_stub()
    import kubric as kb
    from kubric.simulator.pybullet import PyBullet

    total = cfg["train_samples"] + cfg["val_samples"] + cfg["test_samples"]
    frames = cfg["frames"]
    size = cfg["resolution"]
    videos, camera_labels, object_labels, conditions, seeds = [], [], [], [], []
    print(f"KUBRIC_SOURCE=google-research/kubric@e140e24; samples={total}; "
          f"frames={frames}; resolution={size}; balanced_conditions=true", flush=True)
    start = time.time()
    palette = np.array([[218, 76, 73], [71, 160, 219], [238, 186, 73], [119, 202, 133]])
    for sample_idx in range(total):
        condition_id = sample_idx % 3
        condition = CONDITIONS[condition_id]
        seed = int(cfg["dataset_seed"] + sample_idx)
        rng = np.random.default_rng(seed)
        scene = kb.Scene(frame_start=0, frame_end=frames - 1, frame_rate=10, step_rate=100)
        simulator = PyBullet(scene)
        scene += kb.Cube(name="floor", scale=(6, 6, 0.05), position=(0, 0, -0.05), static=True)
        objects = []
        radii, colors, shapes = [], [], []
        for obj_idx in range(4):
            pos = [rng.uniform(-1.25, 1.25), rng.uniform(-1.25, 1.25), rng.uniform(0.3, 0.7)]
            radius = rng.uniform(0.17, 0.28)
            dynamic = obj_idx == 0 and condition in ("object_only", "combined")
            velocity = (rng.uniform(-1.4, 1.4), rng.uniform(-1.4, 1.4), rng.uniform(0.1, 0.7)) if dynamic else (0, 0, 0)
            klass = kb.Sphere if obj_idx % 2 == 0 else kb.Cube
            obj = klass(name=f"object_{obj_idx}", scale=radius, position=pos,
                        velocity=velocity, static=not dynamic, restitution=0.6, friction=0.4)
            scene += obj
            objects.append(obj)
            radii.append(radius)
            colors.append(palette[(obj_idx + seed) % len(palette)])
            shapes.append(obj_idx % 2)
        animation, _ = simulator.run(frame_start=0, frame_end=frames - 1)
        object_positions = np.stack([
            np.asarray(animation[obj]["position"], dtype=np.float32)
            if obj in animation else np.repeat(np.asarray(obj.position, dtype=np.float32)[None], frames, axis=0)
            for obj in objects
        ], axis=1)
        base_angle = rng.uniform(-math.pi, math.pi)
        delta_angle = rng.uniform(-0.38, 0.38) if condition in ("camera_only", "combined") else 0.0
        delta_height = rng.uniform(-0.35, 0.35) if condition in ("camera_only", "combined") else 0.0
        cameras, rotations = [], []
        for frame_idx in range(frames):
            frac = frame_idx / (frames - 1)
            angle = base_angle + frac * delta_angle
            camera = np.array([4.2 * math.cos(angle), 4.2 * math.sin(angle), 2.8 + frac * delta_height],
                              dtype=np.float32)
            cameras.append(camera)
            rotations.append(look_at_rotation(camera, np.array([0, 0, 0.45], dtype=np.float32)))
        cameras = np.stack(cameras)
        rotations = np.stack(rotations)
        clip = np.stack([
            render_frame(object_positions[t], np.asarray(radii), np.asarray(colors),
                         np.asarray(shapes), cameras[t], rotations[t], size, seed)
            for t in range(frames)
        ])
        rel_rotation = rotations[-1].T @ rotations[0]
        camera_label = np.concatenate([cameras[-1] - cameras[0], rotation_vector(rel_rotation)])
        object_label = object_positions[-1, 0] - object_positions[0, 0]
        videos.append(clip)
        camera_labels.append(camera_label)
        object_labels.append(object_label)
        conditions.append(condition_id)
        seeds.append(seed)
        if (sample_idx + 1) % 120 == 0:
            print(f"KUBRIC_PROGRESS={sample_idx + 1}/{total}", flush=True)
    result = {
        "video": np.stack(videos),
        "camera": np.stack(camera_labels).astype(np.float32),
        "object": np.stack(object_labels).astype(np.float32),
        "condition": np.asarray(conditions, dtype=np.int64),
        "seed": np.asarray(seeds, dtype=np.int64),
    }
    np.savez_compressed(output, **result)
    print(f"KUBRIC_DONE elapsed_s={time.time()-start:.2f} file={output}", flush=True)
    return result


@torch.inference_mode()
def cache_dino(cfg: dict, corpus_path: Path, feature_path: Path, device: torch.device):
    data = np.load(corpus_path)
    video = torch.from_numpy(data["video"])
    n, t, h, w, _ = video.shape
    print("DINO_MODEL=dinov2_vitb14_reg frozen=true feature_layer=final", flush=True)
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14_reg").eval().to(device)
    patch_parts, cls_parts = [], []
    flat = video.reshape(n * t, h, w, 3)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]
    for start in range(0, len(flat), cfg["feature_batch"]):
        x = flat[start:start + cfg["feature_batch"]].to(device, non_blocking=True)
        x = x.permute(0, 3, 1, 2).float().div_(255)
        feats = model.forward_features((x - mean) / std)
        patch_parts.append(feats["x_norm_patchtokens"].half().cpu())
        cls_parts.append(feats["x_norm_clstoken"].half().cpu())
        if start % (cfg["feature_batch"] * 10) == 0:
            print(f"DINO_PROGRESS={min(start + cfg['feature_batch'], len(flat))}/{len(flat)}", flush=True)
    features = {
        "patch": torch.cat(patch_parts).reshape(n, t, -1, 768),
        "cls": torch.cat(cls_parts).reshape(n, t, 768),
        "camera": torch.from_numpy(data["camera"]),
        "object": torch.from_numpy(data["object"]),
        "condition": torch.from_numpy(data["condition"]),
        "seed": torch.from_numpy(data["seed"]),
    }
    torch.save(features, feature_path)
    print(f"DINO_CACHE_DONE patch_shape={tuple(features['patch'].shape)} file={feature_path}", flush=True)


class Extractor(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        layer = nn.TransformerDecoderLayer(dim, 4, dim * 4, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, 4)
        self.registers = nn.Parameter(torch.randn(1, 4, dim) * 0.02)

    def forward(self, state: torch.Tensor, memory: torch.Tensor):
        regs = self.registers.expand(state.shape[0], -1, -1)
        out = self.decoder(torch.cat([state[:, None], regs], 1), memory)
        return out[:, 0], out


class Predictor(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        layer = nn.TransformerDecoderLayer(dim, 4, dim * 4, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, 2)
        self.out = nn.Linear(dim, dim)

    def forward(self, source: torch.Tensor, motion: torch.Tensor):
        return source + self.out(self.decoder(source, motion))


class MotionModel(nn.Module):
    def __init__(self, input_dim: int, dim: int, method: str):
        super().__init__()
        self.method = method
        self.project = nn.Sequential(nn.Linear(input_dim, dim), nn.GELU(), nn.LayerNorm(dim))
        self.primary_extract = Extractor(dim)
        self.primary_predict = Predictor(dim)
        if method in ("structured", "joint_two_token"):
            self.residual_extract = Extractor(dim)
            self.residual_predict = Predictor(dim)
        self.p0 = nn.Parameter(torch.zeros(dim))
        self.r0 = nn.Parameter(torch.zeros(dim))

    def forward(self, features: torch.Tensor):
        x = self.project(features.float())
        batch = x.shape[0]
        p = self.p0[None].expand(batch, -1)
        r = self.r0[None].expand(batch, -1)
        primary_predictions, final_predictions = [], []
        for t in range(1, x.shape[1]):
            memory = torch.cat([x[:, t - 1], x[:, t]], 1)
            state = self.p0[None].expand(batch, -1) if self.method == "single_token" else p
            p, p_memory = self.primary_extract(state, memory)
            primary = self.primary_predict(x[:, t - 1], p_memory)
            final = primary
            if self.method in ("structured", "joint_two_token"):
                residual_memory = torch.cat([primary, x[:, t]], 1)
                if self.method == "joint_two_token":
                    residual_memory = memory
                r, r_memory = self.residual_extract(r, residual_memory)
                final = self.residual_predict(primary, r_memory)
            primary_predictions.append(primary)
            final_predictions.append(final)
        return {
            "p": p,
            "r": r,
            "primary": torch.stack(primary_predictions, 1),
            "final": torch.stack(final_predictions, 1),
            "target": x[:, 1:],
            "source": x[:, :-1],
        }


def split_indices(cfg: dict):
    a = cfg["train_samples"]
    b = a + cfg["val_samples"]
    c = b + cfg["test_samples"]
    return torch.arange(a), torch.arange(a, b), torch.arange(b, c)


def training_loss(output: dict, condition: torch.Tensor, method: str, lam: float):
    per_final = (output["final"] - output["target"]).square().mean((1, 2, 3))
    per_primary = (output["primary"] - output["target"]).square().mean((1, 2, 3))
    static_reg = (output["primary"] - output["source"]).square().mean((1, 2, 3))
    if method == "structured":
        loss = torch.where(condition == 0, per_primary, per_final)
        loss = loss + torch.where(condition == 1, lam * static_reg, torch.zeros_like(loss))
        return loss.mean()
    return per_final.mean()


def fit_probe(x_train, y_train, x_val, y_val, x_test, y_test):
    x_mean, x_std = x_train.mean(0), x_train.std(0).clamp_min(1e-4)
    y_mean, y_std = y_train.mean(0), y_train.std(0).clamp_min(1e-4)
    xt = (x_train - x_mean) / x_std
    xv = (x_val - x_mean) / x_std
    xe = (x_test - x_mean) / x_std
    yt = (y_train - y_mean) / y_std
    yv = (y_val - y_mean) / y_std
    ye = (y_test - y_mean) / y_std
    ones = lambda z: torch.cat([z, torch.ones(len(z), 1)], 1)
    xt, xv, xe = ones(xt.double()), ones(xv.double()), ones(xe.double())
    yt, yv, ye = yt.double(), yv.double(), ye.double()
    best = None
    eye = torch.eye(xt.shape[1], dtype=torch.float64)
    eye[-1, -1] = 0
    for alpha in [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]:
        weights = torch.linalg.solve(xt.T @ xt + alpha * eye, xt.T @ yt)
        val = float(((xv @ weights - yv) ** 2).mean())
        if best is None or val < best[0]:
            best = (val, alpha, weights)
    test = float(((xe @ best[2] - ye) ** 2).mean())
    return test, best[1]


def probe_representation(rep: torch.Tensor, features: dict, cfg: dict):
    train, val, test = split_indices(cfg)
    cond = features["condition"]
    metrics = {}
    for task, label, active in [
        ("camera_nmse", features["camera"], cond != 1),
        ("object_nmse", features["object"], cond != 0),
    ]:
        tr, va, te = train[active[train]], val[active[val]], test[active[test]]
        score, alpha = fit_probe(rep[tr], label[tr], rep[va], label[va], rep[te], label[te])
        metrics[task] = score
        metrics[task.replace("_nmse", "_ridge_alpha")] = alpha
    return metrics


@torch.inference_mode()
def extract_model_representations(model, patch, condition, device, batch_size):
    model.eval()
    out = {"p": [], "r": []}
    prediction_error, source_error = 0.0, 0.0
    for start in range(0, len(patch), batch_size):
        batch = patch[start:start + batch_size].to(device)
        pred = model(batch)
        out["p"].append(pred["p"].cpu())
        out["r"].append(pred["r"].cpu())
        combined = condition[start:start + batch_size] == 2
        prediction_error += float((pred["final"][combined] - pred["target"][combined]).square().sum())
        source_error += float((pred["source"][combined] - pred["target"][combined]).square().sum())
    out = {k: torch.cat(v) for k, v in out.items()}
    out["prediction_nmse"] = prediction_error / max(source_error, 1e-9)
    return out


def train_method(method: str, features: dict, cfg: dict, rank: int):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    torch.manual_seed(cfg["train_seed"] * 100 + rank + 17)
    np.random.seed(cfg["train_seed"] * 100 + rank + 17)
    model = MotionModel(features["patch"].shape[-1], cfg["model_dim"], method).to(device)
    train_idx, _, _ = split_indices(cfg)
    dataset = TensorDataset(features["patch"][train_idx], features["condition"][train_idx])
    generator = torch.Generator().manual_seed(cfg["train_seed"] + 1009 * rank)
    loader = DataLoader(dataset, cfg["batch_size"], shuffle=True, generator=generator,
                        num_workers=0, pin_memory=False, drop_last=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                                  weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda")
    start = time.time()
    curve = []
    for epoch in range(cfg["epochs"]):
        model.train()
        total = 0.0
        for patch, condition in loader:
            patch, condition = patch.to(device, non_blocking=True), condition.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(patch)
                loss = training_loss(output, condition, method, cfg["lambda_static_camera"])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += float(loss)
        curve.append(total / len(loader))
        if epoch == 0 or (epoch + 1) % 4 == 0:
            print(f"TRAIN method={method} epoch={epoch+1}/{cfg['epochs']} loss={curve[-1]:.6f}", flush=True)
    reps = extract_model_representations(
        model, features["patch"], features["condition"], device, cfg["batch_size"]
    )
    if method in ("structured", "joint_two_token"):
        metrics = {
            "primary": probe_representation(reps["p"], features, cfg),
            "residual": probe_representation(reps["r"], features, cfg),
            "concat": probe_representation(torch.cat([reps["p"], reps["r"]], 1), features, cfg),
        }
    else:
        metrics = {"token": probe_representation(reps["p"], features, cfg)}
    return {
        "method": method,
        "metrics": metrics,
        "mixed_prediction_nmse": reps["prediction_nmse"],
        "train_curve": curve,
        "elapsed_s": time.time() - start,
        "parameter_count": sum(p.numel() for p in model.parameters()),
    }


def frozen_controls(features: dict, cfg: dict):
    cls_delta = features["cls"][:, -1].float() - features["cls"][:, 0].float()
    avg = features["patch"].float().mean(2)
    avg_delta = avg[:, -1] - avg[:, 0]
    return {
        "frozen_cls_delta": probe_representation(cls_delta, features, cfg),
        "frozen_average_delta": probe_representation(avg_delta, features, cfg),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 4, f"expected four GPUs/ranks, got {world}"
    work = Path("/tmp/orx-sdm")
    work.mkdir(parents=True, exist_ok=True)
    corpus_path, feature_path = work / "kubric_corpus.npz", work / "dino_features.pt"
    wall_start = time.time()
    if rank == 0:
        print("RUN_METADATA " + json.dumps({
            "backend": "kubernetes",
            "gpu_model": "NVIDIA RTX PRO 6000 Blackwell",
            "gpu_count": world,
            "dataset_seed": cfg["dataset_seed"],
            "train_seed": cfg["train_seed"],
            "config": cfg,
        }, sort_keys=True), flush=True)
        generate_corpus(cfg, corpus_path)
        cache_dino(cfg, corpus_path, feature_path, torch.device("cuda:0"))
    dist.barrier()
    features = torch.load(feature_path, map_location="cpu", weights_only=True)
    method = METHODS[rank]
    result = train_method(method, features, cfg, rank)
    (work / f"result_{rank}.json").write_text(json.dumps(result))
    dist.barrier()
    if rank == 0:
        results = [json.loads((work / f"result_{i}.json").read_text()) for i in range(world)]
        summary = {
            "protocol": {
                "paper_id": "2607.21576",
                "attempt_cutoff_utc": "2026-07-26T08:38:31.120Z",
                "kubric_commit": "e140e24e078d5e641c4ac10bf25743059bd059ce",
                "backbone": "dinov2_vitb14_reg",
                "feature_layer_substitution": "final frozen patch features at 112px",
                "split": {"train": cfg["train_samples"], "val": cfg["val_samples"], "test": cfg["test_samples"]},
            },
            "controls": frozen_controls(features, cfg),
            "models": {r["method"]: r for r in results},
            "wall_elapsed_s": time.time() - wall_start,
        }
        print("FINAL_RESULT_JSON=" + json.dumps(summary, sort_keys=True), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
