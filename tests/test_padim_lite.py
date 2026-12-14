"""Tests for PaDiM-Lite: AUROC, Gaussian fitting, scorer shapes, pruning and ONNX round trip."""

import numpy as np
import pytest
import torch
from torch import nn

from knitsense.padim_lite import FeatureEmbedder, PadimConfig, PadimLite, auroc


class Identity(nn.Module):
    def forward(self, x):
        return x


def _fit(emb, cov_mode):
    m = PadimLite.__new__(PadimLite)
    m.cfg, m.device, m.n_fit_images, m.embedder = PadimConfig(n_features=emb.shape[1], cov_mode=cov_mode, pretrained=False), "cpu", 0, Identity()
    return m.fit([(emb[i : i + 8],) for i in range(0, len(emb), 8)])


def test_auroc_known_values():
    assert auroc(torch.tensor([0.1, 0.2, 0.8, 0.9]), torch.tensor([0, 0, 1, 1])) == 1.0
    assert auroc(torch.tensor([0.9, 0.8, 0.2, 0.1]), torch.tensor([0, 0, 1, 1])) == 0.0
    assert auroc(torch.tensor([0.5, 0.5, 0.5, 0.5]), torch.tensor([0, 1, 0, 1])) == 0.5  # ties
    assert np.isnan(auroc(torch.tensor([0.1, 0.2]), torch.tensor([0, 0])))


def test_per_position_matches_torch_cov():
    torch.manual_seed(0)
    emb = torch.randn(40, 6, 4, 4)
    m = _fit(emb, "per_position")
    assert m.mean.shape == (16, 6) and m.inv_cov.shape == (16, 6, 6)
    x = emb[:, :, 1, 2].double()  # position p = 1*4 + 2
    ref = torch.linalg.inv(torch.cov(x.T) + 0.01 * torch.eye(6, dtype=torch.float64)).float()
    assert torch.allclose(m.inv_cov[6], ref, rtol=1e-4, atol=1e-5)


def test_shared_pools_all_positions():
    torch.manual_seed(0)
    emb = torch.randn(40, 6, 4, 4)
    m = _fit(emb, "shared")
    assert m.mean.shape == (6,) and m.inv_cov.shape == (6, 6)
    flat = emb.permute(0, 2, 3, 1).reshape(-1, 6).double()
    ref = torch.linalg.inv(torch.cov(flat.T) + 0.01 * torch.eye(6, dtype=torch.float64)).float()
    assert torch.allclose(m.inv_cov, ref, rtol=1e-4, atol=1e-5)


def test_hybrid_is_pooled_within_position_covariance():
    torch.manual_seed(0)
    emb = torch.randn(40, 6, 4, 4)
    emb = emb + torch.arange(16.0).view(1, 1, 4, 4)  # strong position-dependent offset
    m = _fit(emb, "hybrid")
    assert m.mean.shape == (16, 6) and m.inv_cov.shape == (6, 6)
    x = emb.permute(0, 2, 3, 1).reshape(40, 16, 6).double()
    resid = (x - x.mean(0, keepdim=True)).reshape(-1, 6)
    cov = resid.T @ resid / (40 * 16 - 16) + 0.01 * torch.eye(6, dtype=torch.float64)
    assert torch.allclose(m.inv_cov, torch.linalg.inv(cov).float(), rtol=1e-4, atol=1e-5)
    # the offset is absorbed by the per-position mean, so the shared mode's covariance is much "wider"
    assert torch.linalg.inv(m.inv_cov.double()).diagonal().max() < 2.0
    assert torch.linalg.inv(_fit(emb, "shared").inv_cov.double()).diagonal().min() > 10.0


@pytest.mark.parametrize("cov_mode", ["shared", "per_position", "hybrid"])
def test_scorer_outputs_and_detects_outlier(cov_mode):
    torch.manual_seed(0)
    cfg = PadimConfig("resnet18", n_features=20, cov_mode=cov_mode, pretrained=False)
    model = PadimLite(cfg, "cpu")
    normal = torch.rand(12, 3, 256, 256) * 0.1 + 0.45
    model.fit([(normal[:6],), (normal[6:],)])
    scorer = model.scorer()
    test = normal[:2].clone()
    test[1, :, 100:140, 100:140] = 1.0  # bright square = defect
    with torch.no_grad():
        amap, score = scorer(test)
    assert amap.shape == (2, 1, 256, 256) and score.shape == (2,)
    assert score[1] > score[0]
    assert amap[1, 0, 100:140, 100:140].mean() > amap[1, 0, :40, :40].mean()


def test_mobilenet_pruned_and_small():
    e = FeatureEmbedder(PadimConfig("mobilenetv3_large_100", n_features=50, pretrained=False))
    assert sum(p.numel() for p in e.parameters()) < 1_000_000
    assert e(torch.rand(1, 3, 256, 256)).shape == (1, 50, 64, 64)


def test_onnx_roundtrip(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from knitsense import export as ex

    torch.manual_seed(0)
    model = PadimLite(PadimConfig("mobilenetv3_large_100", n_features=20, cov_mode="shared", pretrained=False), "cpu")
    model.fit([(torch.rand(8, 3, 256, 256),)])
    scorer = model.scorer()
    path = ex.export_onnx(scorer, tmp_path / "m.onnx")
    x = torch.rand(2, 3, 256, 256)
    with torch.no_grad():
        t_map, t_score = scorer(x)
    o_map, o_score = ex.session(path).run(None, {ex.INPUT: x.numpy()})
    assert np.allclose(o_score, t_score.numpy(), rtol=1e-3, atol=1e-3)
    assert np.allclose(o_map, t_map.numpy(), rtol=1e-3, atol=1e-2)


def test_separable_blur_matches_2d_gaussian():
    """The scorer's two 1D blur passes must equal the original 33x33 2D Gaussian."""
    import torch.nn.functional as F

    from knitsense.padim_lite import gaussian_kernel

    torch.manual_seed(0)
    k2 = gaussian_kernel(4.0)
    k, pad = k2.shape[-1], k2.shape[-1] // 2
    k1 = k2[0, 0].sum(1)
    x = F.pad(torch.rand(2, 1, 64, 64), (pad, pad, pad, pad), mode="reflect")
    ref = F.conv2d(x, k2)
    sep = F.conv2d(F.conv2d(x, k1.view(1, 1, k, 1)), k1.view(1, 1, 1, k))
    assert torch.allclose(sep, ref, atol=1e-6)


def test_int8_export_does_not_collapse(tmp_path):
    """Regression for two int8 failures: (1) quantizing the blur Conv tied all scores (AUROC 0.5);
    (2) static calibration on defect-free tiles clipped defect activations, so defects scored like
    good fabric. int8 must keep scores distinct and keep defects well above good tiles."""
    pytest.importorskip("onnxruntime")
    from knitsense import export as ex

    torch.manual_seed(0)
    model = PadimLite(PadimConfig("mobilenetv3_large_100", n_features=20, cov_mode="per_position", pretrained=False), "cpu")
    model.fit([(torch.rand(8, 3, 256, 256) * 0.1 + 0.45,)])
    p32 = ex.export_onnx(model.scorer(), tmp_path / "m.onnx")
    calib = (np.random.default_rng(0).random((8, 3, 256, 256)) * 0.1 + 0.45).astype(np.float32)
    p8 = ex.to_int8(p32, tmp_path / "m8.onnx", calib)
    # test tiles look like the calibration fabric (as real photos would); half get a bright defect
    x = (np.random.default_rng(1).random((6, 3, 256, 256)) * 0.1 + 0.45).astype(np.float32)
    x[3:, :, 100:140, 100:140] = 0.9
    s32 = ex.session(p32).run(None, {ex.INPUT: x})[1]
    s8 = ex.session(p8).run(None, {ex.INPUT: x})[1]
    assert len(np.unique(s8.round(4))) == len(s8)  # no tied scores
    assert s8[3:].min() > 2 * s8[:3].max()  # defects stay far above good tiles, as in fp32
    assert np.corrcoef(s32, s8)[0, 1] > 0.9
