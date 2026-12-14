"""PaDiM-Lite: a small, exportable PaDiM for on-device fabric inspection.

PaDiM models "normal" as a multivariate Gaussian over CNN features and scores each location
by its Mahalanobis distance to that Gaussian. Original PaDiM fits one Gaussian **per position**
(64x64 = 4096 covariance matrices). Knit fabric is a stationary texture: normal fabric looks
statistically the same everywhere, so here we also allow **one shared Gaussian** for all
positions (``cov_mode="shared"``), which is ~4000x smaller and is estimated from far more samples.
``cov_mode="hybrid"`` keeps a mean per position (absorbs CNN border/padding effects, which make
feature statistics position-dependent even on a uniform texture) but one pooled covariance.

Knobs that control size / speed:
    backbone      resnet18 (PaDiM default) or a mobile backbone, e.g. mobilenetv3_large_100
    n_features    random subset of feature channels (covariance size grows with n_features²)
    cov_mode      "per_position" (original) or "shared"

``PadimLite.scorer()`` returns a plain ``torch.nn.Module``: image (B,3,256,256) in [0,1]
-> (anomaly map (B,1,256,256), score (B,)). It exports to ONNX as a single graph.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- data


class FolderDataset(torch.utils.data.Dataset):
    """MVTec-style folder: train/good, test/good, test/<defect>, ground_truth/<defect>/*_mask.png."""

    def __init__(self, root: str | Path, split: str = "train", image_size: int = 256, max_items: int | None = None, seed: int = 42):
        root = Path(root)
        self.image_size = image_size
        items: list[tuple[Path, Path | None, int]] = []
        if split == "train":
            items = [(p, None, 0) for p in sorted((root / "train/good").glob("*.png"))]
        else:
            for d in sorted((root / "test").iterdir()):
                if not d.is_dir():
                    continue
                for p in sorted(d.glob("*.png")):
                    if d.name == "good":
                        items.append((p, None, 0))
                    else:
                        items.append((p, root / "ground_truth" / d.name / f"{p.stem}_mask.png", 1))
        if max_items is not None and len(items) > max_items:
            rng = np.random.default_rng(seed)
            items = [items[i] for i in sorted(rng.choice(len(items), max_items, replace=False))]
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, mask_path, label = self.items[i]
        img = cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        if mask_path is not None and mask_path.exists():
            m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            m = cv2.resize(m, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)
            mask = torch.from_numpy((m > 0).astype(np.uint8))
        else:
            mask = torch.zeros(self.image_size, self.image_size, dtype=torch.uint8)
        return x, mask, label


# --------------------------------------------------------------------------- model


@dataclass
class PadimConfig:
    backbone: str = "resnet18"
    layers: tuple[int, ...] = (1, 2, 3)  # timm feature indices: strides 4, 8, 16
    n_features: int = 100
    cov_mode: str = "per_position"  # "per_position" | "shared" | "hybrid" (per-position mean, shared covariance)
    image_size: int = 256
    blur_sigma: float = 4.0
    reg: float = 0.01  # added to the covariance diagonal (as in PaDiM)
    seed: int = 42
    pretrained: bool = True

    @property
    def name(self) -> str:
        short = {"resnet18": "r18", "mobilenetv3_large_100": "mnv3", "efficientnet_lite0": "effl0"}.get(self.backbone, self.backbone)
        mode = {"shared": "shared", "hybrid": "hybrid"}.get(self.cov_mode, "perpos")
        return f"{short}-d{self.n_features}-{mode}"


class FeatureEmbedder(nn.Module):
    """Backbone features from several layers -> upsample to the first layer -> channel subset."""

    def __init__(self, cfg: PadimConfig):
        super().__init__()
        import timm

        self.backbone = timm.create_model(cfg.backbone, pretrained=cfg.pretrained, features_only=True, out_indices=cfg.layers)
        self._prune_unused_blocks()
        self.backbone.eval()
        total = sum(self.backbone.feature_info.channels())
        if cfg.n_features > total:
            raise ValueError(f"n_features={cfg.n_features} > available channels {total} for {cfg.backbone}")
        g = torch.Generator().manual_seed(cfg.seed)
        idx = torch.randperm(total, generator=g)[: cfg.n_features].sort().values
        self.register_buffer("idx", idx)
        self.register_buffer("mean_rgb", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std_rgb", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def _prune_unused_blocks(self) -> None:
        """timm keeps (and runs) MobileNet/EfficientNet blocks after the last requested feature.

        For mobilenetv3_large_100 with layers (1,2,3) that's 2.2M of 3.0M parameters doing
        nothing useful. Drop them so the exported model is small and fast.
        """
        blocks = getattr(self.backbone, "blocks", None)
        if not isinstance(blocks, nn.Sequential):
            return
        names = [n for n in self.backbone.feature_info.module_name() if n.startswith("blocks.")]
        if not names:
            return
        last = max(int(n.split(".")[1]) for n in names)
        self.backbone.blocks = blocks[: last + 1]
        for attr in ("conv_head", "bn2", "act2"):  # head layers, if present, are unused too
            if hasattr(self.backbone, attr):
                setattr(self.backbone, attr, nn.Identity())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean_rgb) / self.std_rgb
        feats = self.backbone(x)
        h, w = feats[0].shape[-2:]
        feats = [feats[0]] + [F.interpolate(f, size=(h, w), mode="nearest") for f in feats[1:]]
        emb = torch.cat(feats, dim=1)
        return emb.index_select(1, self.idx)  # (B, d, H, W)


def gaussian_kernel(sigma: float) -> torch.Tensor:
    radius = int(math.ceil(4 * sigma))
    x = torch.arange(-radius, radius + 1, dtype=torch.float32)
    k1 = torch.exp(-(x**2) / (2 * sigma**2))
    k1 = k1 / k1.sum()
    return (k1[:, None] * k1[None, :])[None, None]  # (1,1,K,K)


class PadimScorer(nn.Module):
    """Exportable inference module: image -> (anomaly map, image score)."""

    def __init__(self, embedder: FeatureEmbedder, mean: torch.Tensor, inv_cov: torch.Tensor, shared: bool, image_size: int, blur_sigma: float):
        super().__init__()
        self.embedder = embedder
        self.shared = shared
        self.image_size = image_size
        self.register_buffer("mean", mean)  # shared: (d,)   per-position / hybrid: (P, d)
        self.register_buffer("inv_cov", inv_cov)  # shared / hybrid: (d, d)   per-position: (P, d, d)
        self.register_buffer("blur", gaussian_kernel(blur_sigma))

    def forward(self, x: torch.Tensor):
        emb = self.embedder(x)  # (B, d, H, W)
        b, d, h, w = emb.shape
        e = emb.permute(0, 2, 3, 1).reshape(b, h * w, d)  # (B, P, d)
        delta = e - self.mean
        if self.shared:
            m = torch.matmul(delta, self.inv_cov)  # (B, P, d)
        else:
            # batched MatMul (P,B,d) @ (P,d,d): same result as einsum("bpd,pde->bpe"), ~3x faster in ONNX Runtime
            m = torch.matmul(delta.transpose(0, 1), self.inv_cov).transpose(0, 1)
        dist = torch.sqrt(torch.clamp((m * delta).sum(-1), min=0.0))  # (B, P)
        amap = dist.reshape(b, 1, h, w)
        amap = F.interpolate(amap, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        k = self.blur.shape[-1]
        pad = k // 2
        # The Gaussian is separable (outer product of a 1D kernel): two 1D passes give the same map
        # with 2k instead of k*k multiplies per pixel. The 33x33 2D blur was over half the latency.
        k1 = self.blur[0, 0].sum(1)
        amap = F.pad(amap, (pad, pad, pad, pad), mode="reflect")
        amap = F.conv2d(F.conv2d(amap, k1.view(1, 1, k, 1)), k1.view(1, 1, 1, k))
        score = amap.amax(dim=(1, 2, 3))
        return amap, score


class PadimLite:
    def __init__(self, cfg: PadimConfig, device: str | None = None):
        self.cfg = cfg
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.embedder = FeatureEmbedder(cfg).to(self.device).eval()
        self.mean: torch.Tensor | None = None
        self.inv_cov: torch.Tensor | None = None
        self.fit_seconds: float | None = None
        self.n_fit_images = 0

    @torch.no_grad()
    def fit(self, loader) -> "PadimLite":
        """Streaming mean/covariance (float64), so memory doesn't grow with the number of images."""
        t0 = time.perf_counter()
        s1 = s2 = None
        n = 0
        for x, *_ in loader:
            emb = self.embedder(x.to(self.device)).double()  # (B, d, H, W)
            b, d, h, w = emb.shape
            e = emb.permute(0, 2, 3, 1).reshape(b, h * w, d)
            if self.cfg.cov_mode == "shared":
                flat = e.reshape(-1, d)
                s1 = flat.sum(0) if s1 is None else s1 + flat.sum(0)
                s2 = flat.T @ flat if s2 is None else s2 + flat.T @ flat
                n += flat.shape[0]
            elif self.cfg.cov_mode == "hybrid":
                flat = e.reshape(-1, d)
                s1 = e.sum(0) if s1 is None else s1 + e.sum(0)  # per position (P, d)
                s2 = flat.T @ flat if s2 is None else s2 + flat.T @ flat  # pooled (d, d)
                n += b
            else:
                s1 = e.sum(0) if s1 is None else s1 + e.sum(0)
                outer = torch.einsum("bpd,bpe->pde", e, e)
                s2 = outer if s2 is None else s2 + outer
                n += b
            self.n_fit_images += b
        if n < 2:
            raise ValueError("need at least 2 samples to fit")
        mean = s1 / n
        if self.cfg.cov_mode == "shared":
            cov = (s2 - n * torch.outer(mean, mean)) / (n - 1)
        elif self.cfg.cov_mode == "hybrid":
            # pooled within-position covariance: sum_p sum_i (x_ip - mu_p)(x_ip - mu_p)^T / (n*P - P)
            n_pos = mean.shape[0]
            cov = (s2 - n * mean.T @ mean) / (n * n_pos - n_pos)
        else:
            cov = (s2 - n * torch.einsum("pd,pe->pde", mean, mean)) / (n - 1)
        eye = torch.eye(cov.shape[-1], dtype=cov.dtype, device=cov.device)
        cov = cov + self.cfg.reg * eye
        # Invert on CPU: large batched GPU inversion crashed on Colab (see benchmark.patch_padim_cpu_inverse)
        inv = torch.linalg.inv(cov.cpu())
        self.mean = mean.float().to(self.device)
        self.inv_cov = inv.float().to(self.device)
        if self.device == "cuda":
            torch.cuda.synchronize()
        self.fit_seconds = time.perf_counter() - t0
        return self

    def scorer(self) -> PadimScorer:
        if self.mean is None:
            raise RuntimeError("call fit() first")
        return PadimScorer(
            self.embedder, self.mean, self.inv_cov, self.cfg.cov_mode in ("shared", "hybrid"), self.cfg.image_size, self.cfg.blur_sigma
        ).eval()

    def stats_mb(self) -> float:
        return (self.mean.numel() + self.inv_cov.numel()) * 4 / 1e6


def module_mb(module: nn.Module) -> float:
    """fp32 size of parameters + buffers (what an exported model has to carry)."""
    n = sum(p.numel() for p in module.parameters()) + sum(b.numel() for b in module.buffers())
    return n * 4 / 1e6


# --------------------------------------------------------------------------- evaluation


def auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Exact AUROC via ranks (Mann-Whitney U). Works for millions of pixels."""
    scores = scores.flatten().double()
    labels = labels.flatten().bool()
    n_pos = int(labels.sum())
    n_neg = labels.numel() - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = torch.argsort(scores)
    ranks = torch.empty_like(order, dtype=torch.float64)
    ranks[order] = torch.arange(1, scores.numel() + 1, dtype=torch.float64, device=scores.device)
    # average ranks for ties
    sorted_scores = scores[order]
    uniq, inverse, counts = torch.unique_consecutive(sorted_scores, return_inverse=True, return_counts=True)
    if len(uniq) < len(sorted_scores):
        ends = torch.cumsum(counts, 0).double()
        avg = ends - (counts.double() - 1) / 2
        ranks[order] = avg[inverse]
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


@torch.no_grad()
def predict(scorer: nn.Module, loader, device: str):
    maps, scores, masks, labels = [], [], [], []
    scorer = scorer.to(device).eval()
    for x, m, y in loader:
        amap, s = scorer(x.to(device))
        maps.append(amap.squeeze(1).half().cpu())
        scores.append(s.float().cpu())
        masks.append(m)
        labels.append(torch.as_tensor(y))
    return torch.cat(maps), torch.cat(scores), torch.cat(masks), torch.cat(labels)


def evaluate(scorer: nn.Module, loader, device: str) -> dict:
    maps, scores, masks, labels = predict(scorer, loader, device)
    dev = device if device == "cuda" else "cpu"
    return {
        "image_AUROC": auroc(scores, labels),
        "pixel_AUROC": auroc(maps.float().to(dev), masks.to(dev)),
    }


@torch.no_grad()
def latency_ms(module: nn.Module, device: str = "cpu", threads: int | None = None, runs: int = 20, warmup: int = 3, image_size: int = 256) -> float:
    """Median ms per 256x256 tile, batch 1."""
    prev = torch.get_num_threads()
    if threads:
        torch.set_num_threads(threads)
    module = module.to(device).eval()
    x = torch.rand(1, 3, image_size, image_size, device=device)
    t = []
    for i in range(warmup + runs):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        module(x)
        if device == "cuda":
            torch.cuda.synchronize()
        if i >= warmup:
            t.append((time.perf_counter() - t0) * 1000)
    torch.set_num_threads(prev)
    return float(np.median(t))


def run_config(cfg: PadimConfig, root: str | Path, batch_size: int = 32, num_workers: int = 2, max_train: int | None = None, device: str | None = None, cpu_threads: int = 4) -> tuple[dict, PadimLite]:
    """Fit on train/good, evaluate on test, measure size and CPU latency."""
    model = PadimLite(cfg, device)
    train = FolderDataset(root, "train", cfg.image_size, max_items=max_train, seed=cfg.seed)
    test = FolderDataset(root, "test", cfg.image_size)
    dl = lambda ds: torch.utils.data.DataLoader(ds, batch_size=batch_size, num_workers=num_workers)
    model.fit(dl(train))
    scorer = model.scorer()
    row = {"dataset": Path(root).name, "config": cfg.name, **asdict(cfg)}
    row.pop("layers")
    row.update(evaluate(scorer, dl(test), model.device))
    row.update(
        {
            "size_MB": round(module_mb(scorer), 2),
            "stats_MB": round(model.stats_mb(), 2),
            "fit_s": round(model.fit_seconds, 2),
            "n_train": len(train),
            "n_test": len(test),
            "cpu_ms": round(latency_ms(scorer, "cpu", threads=cpu_threads), 1),
        }
    )
    scorer.to(model.device)
    return row, model
