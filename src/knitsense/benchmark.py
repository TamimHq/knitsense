"""Train and evaluate anomaly-detection baselines with anomalib.

One experiment = one model x one dataset. Each returns a flat dict of metrics, timing
and size, so all runs can go into one results table.
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

MODELS = ("padim", "patchcore", "efficientad")


@dataclass
class DatasetSpec:
    """Where a dataset lives and how anomalib should read it."""

    name: str  # e.g. "carpet", "aitex_all", "aitex_fabric_02"
    kind: str  # "mvtec" or "folder"
    root: Path
    category: str | None = None  # MVTec category

    def datamodule(self, train_batch_size: int = 32, eval_batch_size: int = 32, num_workers: int = 4, seed: int = 42):
        # Validation = full test set: we report threshold-free AUROC on the whole test set
        # and don't throw away half of the (few) defect tiles.
        from anomalib.data import Folder, MVTecAD
        from anomalib.data.utils import ValSplitMode

        common = dict(
            train_batch_size=train_batch_size,
            eval_batch_size=eval_batch_size,
            num_workers=num_workers,
            val_split_mode=ValSplitMode.SAME_AS_TEST,
            seed=seed,
        )
        if self.kind == "mvtec":
            return MVTecAD(root=self.root, category=self.category, **common)
        return Folder(
            name=self.name,
            root=self.root,
            normal_dir="train/good",
            normal_test_dir="test/good",
            abnormal_dir="test/defect",
            mask_dir="ground_truth/defect",
            **common,
        )


@dataclass
class ModelConfig:
    name: str
    pre_trained: bool = True
    padim_backbone: str = "resnet18"
    patchcore_backbone: str = "wide_resnet50_2"
    coreset_sampling_ratio: float = 0.1
    # PatchCore keeps every training patch feature on the GPU before coreset sampling
    # (~4.8 MB per 256px tile with wide_resnet50). 1603 AITEX tiles don't fit on a 16 GB T4,
    # so train on a fixed random subset of at most this many tiles (None = all).
    patchcore_max_train: int | None = 1000
    efficientad_steps: int = 5000  # paper uses 70k; 5k is a practical baseline budget
    imagenet_dir: str = "./datasets/imagenette"
    extra: dict = field(default_factory=dict)


def evaluator():
    """Image AUROC / F1, pixel AUROC / F1 and pixel AUPRO (localisation quality)."""
    from anomalib.metrics import AUPRO, AUROC, Evaluator, F1Score

    return Evaluator(
        test_metrics=[
            AUROC(fields=["pred_score", "gt_label"], prefix="image_"),
            F1Score(fields=["pred_label", "gt_label"], prefix="image_"),
            AUROC(fields=["anomaly_map", "gt_mask"], prefix="pixel_", strict=False),
            F1Score(fields=["pred_mask", "gt_mask"], prefix="pixel_", strict=False),
            AUPRO(fields=["anomaly_map", "gt_mask"], prefix="pixel_", strict=False),
        ]
    )


_PADIM_PATCHED = False


def patch_padim_cpu_inverse() -> None:
    """Invert PaDiM's covariance matrices on the CPU.

    PaDiM fits one Gaussian per feature-map position and inverts all covariance matrices
    in one batched ``torch.linalg.inv`` call (e.g. 4096 x 100x100). On some CUDA builds / GPUs
    (seen on a Colab L4) that batched GPU inversion crashes with
    "CUDA error: an illegal memory access". anomalib already does the inversion on the CPU
    for Apple MPS; this applies the same fallback for every device. Same result, ~1-2 s.
    """
    global _PADIM_PATCHED
    if _PADIM_PATCHED:
        return
    from anomalib.models.components.stats.multi_variate_gaussian import MultiVariateGaussian

    def forward(self, embedding: torch.Tensor) -> list[torch.Tensor]:
        device = embedding.device
        batch, channel, height, width = embedding.size()
        vectors = embedding.view(batch, channel, height * width)
        self.mean = torch.mean(vectors, dim=0)
        identity = torch.eye(channel, device=device)
        covariance = torch.zeros(size=(channel, channel, height * width), device=device)
        for i in range(height * width):
            covariance[:, :, i] = self._cov(vectors[:, :, i], rowvar=False) + 0.01 * identity
        stabilized = covariance.permute(2, 0, 1) + 1e-5 * identity
        self.inv_covariance = torch.linalg.inv(stabilized.double().cpu()).float().to(device)
        return [self.mean, self.inv_covariance]

    MultiVariateGaussian.forward = forward
    _PADIM_PATCHED = True


def build_model(cfg: ModelConfig):
    from anomalib.models import EfficientAd, Padim, Patchcore

    if cfg.name == "padim":
        patch_padim_cpu_inverse()
        return Padim(backbone=cfg.padim_backbone, pre_trained=cfg.pre_trained, evaluator=evaluator(), **cfg.extra)
    if cfg.name == "patchcore":
        return Patchcore(
            backbone=cfg.patchcore_backbone,
            pre_trained=cfg.pre_trained,
            coreset_sampling_ratio=cfg.coreset_sampling_ratio,
            evaluator=evaluator(),
            **cfg.extra,
        )
    if cfg.name == "efficientad":
        return EfficientAd(imagenet_dir=cfg.imagenet_dir, model_size="small", evaluator=evaluator(), **cfg.extra)
    raise ValueError(f"unknown model {cfg.name!r}; choose from {MODELS}")


def model_size_mb(model: torch.nn.Module) -> float:
    """Parameters + buffers (PaDiM's Gaussian stats, PatchCore's memory bank) in MB."""
    n = sum(p.numel() * p.element_size() for p in model.parameters())
    n += sum(b.numel() * b.element_size() for b in model.buffers())
    return n / 1e6


@torch.no_grad()
def measure_latency(model: torch.nn.Module, device: str, image_size: int = 256, runs: int = 30, warmup: int = 5) -> float:
    """Median milliseconds for one 256x256 tile (batch size 1), forward pass incl. anomaly map."""
    model = model.to(device).eval()
    x = torch.rand(1, 3, image_size, image_size, device=device)
    times = []
    for i in range(warmup + runs):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        if i >= warmup:
            times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return times[len(times) // 2]


def run_experiment(
    model_cfg: ModelConfig,
    data: DatasetSpec,
    out_dir: str | Path = "results/runs",
    num_workers: int = 4,
    accelerator: str = "auto",
    measure_cpu_latency: bool = True,
    return_predictions: bool = True,
):
    """Train ``model_cfg`` on ``data``, test it, time it. Returns (row, predictions, model)."""
    from anomalib.engine import Engine

    train_bs = 1 if model_cfg.name == "efficientad" else 32
    # PatchCore compares every test patch with every memory-bank patch at once:
    # (batch x 784) x (bank size) distances. Batch 32 vs a 78k-patch bank is ~8 GB, so use 8.
    eval_bs = 8 if model_cfg.name == "patchcore" else 32
    dm = data.datamodule(train_batch_size=train_bs, eval_batch_size=eval_bs, num_workers=num_workers)
    model = build_model(model_cfg)

    n_train_total = None
    if model_cfg.name == "patchcore" and model_cfg.patchcore_max_train:
        from lightning.pytorch.trainer.states import TrainerFn

        # Setting up with the trainer's stage marks the datamodule as set up, so the
        # trainer won't rebuild (and un-subsample) the training set later.
        dm.setup(TrainerFn.FITTING)
        n_train_total = len(dm.train_data)
        if n_train_total > model_cfg.patchcore_max_train:
            g = torch.Generator().manual_seed(42)
            keep = torch.randperm(n_train_total, generator=g)[: model_cfg.patchcore_max_train].tolist()
            dm.train_data.subsample(sorted(keep), inplace=True)

    # enable_progress_bar=False: Lightning's Rich progress bar captures notebook output, and the
    # tqdm bars that PatchCore (coreset) and EfficientAD (weight download) start inside training
    # then fail with "RecursionError: maximum recursion depth exceeded" in Jupyter/Colab.
    trainer_kwargs = dict(
        default_root_dir=str(Path(out_dir) / data.name / model_cfg.name),
        logger=False,
        accelerator=accelerator,
        enable_progress_bar=False,
    )
    if model_cfg.name == "efficientad":
        trainer_kwargs.update(max_steps=model_cfg.efficientad_steps, max_epochs=-1)
    engine = Engine(**trainer_kwargs)

    t0 = time.perf_counter()
    engine.fit(model=model, datamodule=dm)
    train_s = time.perf_counter() - t0

    metrics = engine.test(model=model, datamodule=dm, verbose=False)[0]

    preds = None
    if return_predictions:
        preds = engine.predict(model=model, dataloaders=dm.test_dataloader(), return_predictions=True)

    torch_model = model.model
    gpu = torch.cuda.is_available() and accelerator != "cpu"
    row = {
        "dataset": data.name,
        "model": model_cfg.name,
        "image_AUROC": metrics.get("image_AUROC"),
        "pixel_AUROC": metrics.get("pixel_AUROC"),
        "pixel_AUPRO": metrics.get("pixel_AUPRO"),
        "image_F1": metrics.get("image_F1Score"),
        "pixel_F1": metrics.get("pixel_F1Score"),
        "train_s": round(train_s, 1),
        "size_MB": round(model_size_mb(torch_model), 1),
        "gpu_ms": round(measure_latency(torch_model, "cuda"), 2) if gpu else None,
        "cpu_ms": round(measure_latency(torch_model, "cpu", runs=10, warmup=2), 1) if measure_cpu_latency else None,
        "n_train": len(dm.train_data),
        "n_train_total": n_train_total or len(dm.train_data),
        "n_test": len(dm.test_data),
    }
    row = {k: (float(v) if torch.is_tensor(v) else v) for k, v in row.items()}
    return row, preds, model


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
