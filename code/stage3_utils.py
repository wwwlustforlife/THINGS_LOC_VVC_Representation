# -*- coding: utf-8 -*-
"""
Stage 3 核心库（Colab Google Drive 多脑区 & 三被试适配版）
数学函数与第一版完全一致；新增 load_roi_all_subjects 支持 loc/vvc × sub01/02/03。
"""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path("/content/drive/MyDrive/THINGS_LOC_Project")
P0_FILE = PROJECT_ROOT / "artifacts" / "phase0" / "things_720_aligned_semantic_matrices.npz"
P1_ART_ROOT = PROJECT_ROOT / "artifacts" / "phase1"
PHASE3_ART_ROOT = PROJECT_ROOT / "artifacts" / "phase3"
PHASE3_RES_ROOT = PROJECT_ROOT / "results" / "phase3"

CSV_ENCODING = "utf-8-sig"


def get_phase3_dirs(roi: str, pair_name: str) -> tuple[Path, Path, Path]:
    res_dir = PHASE3_RES_ROOT / roi / pair_name
    fig_dir = res_dir / "figures"
    art_dir = PHASE3_ART_ROOT / roi / pair_name
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)
    return res_dir, fig_dir, art_dir


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_roi_all_subjects(roi: str) -> dict[str, Any]:
    p1_file = P1_ART_ROOT / roi / "phase1_banded_oos_residuals.npz"
    assert p1_file.exists(), f"未找到 Phase 1 残差文件: {p1_file}"
    assert P0_FILE.exists(), f"未找到 Phase 0 语义文件: {P0_FILE}"

    p1 = np.load(p1_file, allow_pickle=True)
    p0 = np.load(P0_FILE, allow_pickle=True)
    concepts = p1["concepts"].astype(object)
    assert np.array_equal(concepts, p0["concepts"]) and len(concepts) == 720

    labeled_592 = p0["category53_binary"].astype(np.float64).sum(axis=1) > 0
    subjects = ["sub01", "sub02", "sub03"]
    res = {s: p1[f"{s}_{roi}_oos_residual"].astype(np.float64) for s in subjects}
    core_mask = {s: p1[f"{s}_voxel_oos_r2"].astype(np.float64) > 0.0 for s in subjects}

    return {
        "roi": roi,
        "concepts": concepts,
        "labeled_592": labeled_592,
        "res": res,
        "core_mask": core_mask,
    }


def kfold_indices(
    n_samples: int,
    n_splits: int = 5,
    shuffle: bool = True,
    seed: int = 42,
    sort_like_sklearn: bool = False,
) -> list[tuple[np.ndarray, np.ndarray]]:
    indices = np.random.RandomState(seed).permutation(n_samples) if shuffle else np.arange(n_samples)
    fold_sizes = np.full(n_splits, n_samples // n_splits, dtype=int)
    fold_sizes[: n_samples % n_splits] += 1
    folds, cur = [], 0
    for fs in fold_sizes:
        te = indices[cur : cur + fs]
        if sort_like_sklearn:
            mask = np.zeros(n_samples, dtype=bool)
            mask[te] = True
            tr, te = np.flatnonzero(~mask), np.flatnonzero(mask)
        else:
            tr = np.concatenate([indices[:cur], indices[cur + fs :]])
        folds.append((tr, te))
        cur += fs
    return folds


def preprocess_center_only(
    X_tr: np.ndarray, X_te: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid = X_tr.std(axis=0, ddof=0) >= 1e-12
    X_tr_v, X_te_v = X_tr[:, valid], X_te[:, valid]
    m_tr = X_tr_v.mean(axis=0, keepdims=True)
    return X_tr_v - m_tr, X_te_v - m_tr, valid


def center_kernel(
    K_tr: np.ndarray, K_te_tr: np.ndarray, trace_norm: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    row_m = K_tr.mean(axis=1, keepdims=True)
    col_m = K_tr.mean(axis=0, keepdims=True)
    grand_m = float(K_tr.mean())
    K_tr_c = 0.5 * ((K_tr - row_m - col_m + grand_m) + (K_tr - row_m - col_m + grand_m).T)
    K_te_c = K_te_tr - K_te_tr.mean(axis=1, keepdims=True) - col_m + grand_m
    if trace_norm:
        sc = max(float(np.trace(K_tr_c)) / max(K_tr_c.shape[0], 1), 1e-12)
        K_tr_c, K_te_c = K_tr_c / sc, K_te_c / sc
    return K_tr_c, K_te_c


def pairwise_sq_dists(X: np.ndarray, Y: np.ndarray | None = None) -> np.ndarray:
    sq_x = np.sum(X * X, axis=1, keepdims=True)
    if Y is None:
        d2 = sq_x + sq_x.T - 2.0 * (X @ X.T)
        np.fill_diagonal(d2, 0.0)
    else:
        sq_y = np.sum(Y * Y, axis=1, keepdims=True)
        d2 = sq_x + sq_y.T - 2.0 * (X @ Y.T)
    return np.maximum(d2, 0.0)


def build_rbf_kernel(
    D2_tr: np.ndarray, D2_te_tr: np.ndarray, bw_mult: float = 1.0, trace_norm: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    tri = D2_tr[np.triu_indices(D2_tr.shape[0], k=1)]
    pos = tri[tri > 1e-12]
    med = float(np.median(pos)) if len(pos) > 0 else 1.0
    gamma = 1.0 / (bw_mult * med)
    return center_kernel(np.exp(-gamma * D2_tr), np.exp(-gamma * D2_te_tr), trace_norm=trace_norm)


def compute_corr_rdm(X: np.ndarray) -> np.ndarray:
    Xw = X - X.mean(axis=0, keepdims=True)
    Xc = Xw - Xw.mean(axis=1, keepdims=True)
    Xn = Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-12)
    rdm = 1.0 - np.clip(Xn @ Xn.T, -1.0, 1.0)
    np.fill_diagonal(rdm, 0.0)
    return rdm


def pearson_1d(a: np.ndarray, b: np.ndarray) -> float:
    ac, bc = a - a.mean(), b - b.mean()
    denom = float(np.linalg.norm(ac) * np.linalg.norm(bc))
    return float(np.dot(ac, bc) / denom) if denom >= 1e-15 else 0.0


def mantel_test(rdm1: np.ndarray, rdm2: np.ndarray, n_perm: int = 1000, seed: int = 42) -> dict[str, float]:
    n = rdm1.shape[0]
    tri = np.triu_indices(n, k=1)
    u1, u2 = rdm1[tri], rdm2[tri]
    u1_c, u2_m = u1 - u1.mean(), float(u2.mean())
    u2_c = u2 - u2_m
    denom = float(np.linalg.norm(u1_c) * np.linalg.norm(u2_c))
    if denom < 1e-15:
        return {"r": 0.0, "p": 1.0, "z": 0.0}
    obs = float(np.dot(u1_c, u2_c) / denom)
    u1_scaled = u1_c / denom
    rdm2_c = rdm2 - u2_m
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm, dtype=np.float64)
    for i in range(n_perm):
        p = rng.permutation(n)
        null[i] = float(np.dot(u1_scaled, rdm2_c[np.ix_(p, p)][tri]))
    p_val = float((np.sum(null >= obs) + 1.0) / (n_perm + 1.0))
    z_val = float((obs - null.mean()) / max(float(null.std(ddof=0)), 1e-12))
    return {"r": obs, "p": p_val, "z": z_val}


def bh_fdr(p_vals: np.ndarray) -> np.ndarray:
    p = np.asarray(p_vals, dtype=np.float64)
    order = np.argsort(p)
    q = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def eigh_psd(K: np.ndarray, tol: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    ev, ec = np.linalg.eigh(0.5 * (K + K.T))
    ev, ec = ev[::-1], ec[:, ::-1]
    keep = ev > (tol * ev[0]) if len(ev) > 0 and ev[0] > 0 else np.zeros(len(ev), dtype=bool)
    return ev[keep], ec[:, keep]


def fit_dual_pls(lx: np.ndarray, Px: np.ndarray, ly: np.ndarray, Py: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sx, sy = np.sqrt(lx), np.sqrt(ly)
    A, S, Bt = np.linalg.svd((sx[:, None] * (Px.T @ Py)) * sy[None, :], full_matrices=False)
    k = min(k, len(S))
    return Px @ (A[:, :k] / sx[:, None]), Py @ (Bt[:k, :].T / sy[:, None]), S[:k]


def fit_dual_pls_gxy(
    W_x: np.ndarray, P_x_inv_sqrt: np.ndarray, K_y_tr: np.ndarray, n_dims: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    G_xy = W_x.T @ K_y_tr @ W_x
    ev, A = eigh_psd(G_xy)
    k = min(n_dims, len(ev))
    S = np.sqrt(ev[:k])
    A_k = A[:, :k]
    alpha = P_x_inv_sqrt @ A_k
    beta_proj = W_x @ (A_k / np.maximum(S, 1e-12)[None, :])
    return alpha, beta_proj, S


def fit_dual_rcca(
    lx: np.ndarray, Px: np.ndarray, ly: np.ndarray, Py: np.ndarray, reg: float, k: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    wx, wy = np.sqrt(lx / (lx + reg)), np.sqrt(ly / (ly + reg))
    A, S, Bt = np.linalg.svd((wx[:, None] * (Px.T @ Py)) * wy[None, :], full_matrices=False)
    k = min(k, len(S))
    dx, dy = np.sqrt(lx * (lx + reg)), np.sqrt(ly * (ly + reg))
    return Px @ (A[:, :k] / dx[:, None]), Py @ (Bt[:k, :].T / dy[:, None]), S[:k]


def procrustes_align_weights(
    U_ref: np.ndarray, V_ref: np.ndarray, U_cur: np.ndarray, V_cur: np.ndarray
) -> tuple[np.ndarray, float]:
    Un_ref = U_ref / max(float(np.linalg.norm(U_ref)), 1e-12)
    Vn_ref = V_ref / max(float(np.linalg.norm(V_ref)), 1e-12)
    Un_cur = U_cur / max(float(np.linalg.norm(U_cur)), 1e-12)
    Vn_cur = V_cur / max(float(np.linalg.norm(V_cur)), 1e-12)
    C = (Un_cur.T @ Un_ref) + (Vn_cur.T @ Vn_ref)
    if U_ref.shape[1] == 1:
        s = 1.0 if C[0, 0] >= 0.0 else -1.0
        return np.array([[s]], dtype=np.float64), float(0.5 * s * C[0, 0])
    P, _, Qt = np.linalg.svd(C, full_matrices=False)
    R = P @ Qt
    return R, float(0.5 * np.trace(R.T @ C))


def run_math_unit_tests() -> None:
    rng = np.random.default_rng(7)
    X_tr, X_te = rng.normal(size=(24, 35)) + 1.5, rng.normal(size=(10, 35)) + 1.5
    Y_tr = 0.6 * X_tr[:, :30] + rng.normal(scale=0.7, size=(24, 30)) - 0.8
    Y_te = 0.6 * X_te[:, :30] + rng.normal(scale=0.7, size=(10, 30)) - 0.8
    Zx_tr, Zx_te, _ = preprocess_center_only(X_tr, X_te)
    Zy_tr, Zy_te, _ = preprocess_center_only(Y_tr, Y_te)

    Up, Sp, _ = np.linalg.svd(Zx_tr.T @ Zy_tr, full_matrices=False)
    lx, Px = eigh_psd(Zx_tr @ Zx_tr.T)
    ly, Py = eigh_psd(Zy_tr @ Zy_tr.T)
    ad, bd, Sd = fit_dual_pls(lx, Px, ly, Py, 4)

    W_x = Px * np.sqrt(lx)[None, :]
    P_x_inv = Px / np.sqrt(lx)[None, :]
    ag, bg, Sg = fit_dual_pls_gxy(W_x, P_x_inv, Zy_tr @ Zy_tr.T, 4)
    assert np.allclose(Sd, Sp[:4], atol=1e-10) and np.allclose(Sg, Sp[:4], atol=1e-10)
    Kx_te, Ky_te = Zx_te @ Zx_tr.T, Zy_te @ Zy_tr.T
    for d in range(4):
        assert abs(pearson_1d(Zx_te @ Up[:, d], Kx_te @ ad[:, d])) > 1.0 - 1e-10
        assert abs(pearson_1d(Kx_te @ ad[:, d], Kx_te @ ag[:, d])) > 1.0 - 1e-10
        assert abs(pearson_1d(Ky_te @ bd[:, d], Ky_te @ bg[:, d])) > 1.0 - 1e-10
        assert np.isclose(pearson_1d(Kx_te @ ad[:, d], Ky_te @ bd[:, d]), pearson_1d(Kx_te @ ag[:, d], Ky_te @ bg[:, d]), atol=1e-10)
        assert np.allclose(np.sign(np.dot(Kx_te @ ag[:, d], Kx_te @ ad[:, d])) * (Zy_tr.T @ bg[:, d]), Zy_tr.T @ bd[:, d], atol=1e-9)

    D2x_tr, D2x_te = pairwise_sq_dists(Zx_tr), pairwise_sq_dists(Zx_te, Zx_tr)
    D2y_tr, D2y_te = pairwise_sq_dists(Zy_tr), pairwise_sq_dists(Zy_te, Zy_tr)
    Kx_r, _ = build_rbf_kernel(D2x_tr, D2x_te, 1.0, trace_norm=True)
    Ky_r, _ = build_rbf_kernel(D2y_tr, D2y_te, 1.0, trace_norm=True)
    ak, bk, Sk = fit_dual_rcca(*eigh_psd(Kx_r), *eigh_psd(Ky_r), 0.5, 3)
    assert np.allclose(ak.T @ (Kx_r @ Kx_r + 0.5 * Kx_r) @ ak, np.eye(3), atol=1e-10)
    assert np.allclose(ak.T @ Kx_r @ Ky_r @ bk, np.diag(Sk), atol=1e-10)

    Kx_l, Kx_lt = center_kernel(Zx_tr @ Zx_tr.T, Zx_te @ Zx_tr.T, trace_norm=True)
    Ky_l, _ = center_kernel(Zy_tr @ Zy_tr.T, Zy_te @ Zy_tr.T, trace_norm=True)
    al, _, Sl = fit_dual_rcca(*eigh_psd(Kx_l), *eigh_psd(Ky_l), 0.5, 2)
    Kx_inf, Kx_inft = build_rbf_kernel(D2x_tr, D2x_te, 1e5, trace_norm=True)
    Ky_inf, _ = build_rbf_kernel(D2y_tr, D2y_te, 1e5, trace_norm=True)
    ainf, _, Sinf = fit_dual_rcca(*eigh_psd(Kx_inf), *eigh_psd(Ky_inf), 0.5, 2)
    assert np.allclose(Sinf, Sl, atol=1e-4)
    assert abs(pearson_1d((Kx_lt @ al)[:, 0], (Kx_inft @ ainf)[:, 0])) > 1.0 - 1e-4

    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    R_rec, sc = procrustes_align_weights(X_tr[:20, :3], Y_tr[:20, :3], X_tr[:20, :3] @ Q, Y_tr[:20, :3] @ Q)
    assert np.allclose(Q @ R_rec, np.eye(3), atol=1e-11) and np.isclose(sc, 1.0, atol=1e-11)
    print("[Self-Check PASS] G_XY 加速 PLS、RBF KCCA(含大带宽极限)及 Procrustes 单元测试全部通过。")
