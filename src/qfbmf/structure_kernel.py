from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .validation import groups


@dataclass(frozen=True)
class KernelBundle:
    names: list[str]
    kernels: list[np.ndarray]
    weights: dict[str, float]

    def validate(self) -> None:
        if len(self.names) != len(self.kernels):
            raise ValueError("names and kernels must have the same length")
        if not self.kernels:
            raise ValueError("at least one kernel is required")
        n = self.kernels[0].shape[0]
        for name, kernel in zip(self.names, self.kernels):
            if kernel.shape != (n, n):
                raise ValueError(f"kernel {name} must be square with shape {(n, n)}")
            if not np.all(np.isfinite(kernel)):
                raise ValueError(f"kernel {name} contains non-finite values")


def normalize_kernel(kernel: np.ndarray, zero_diagonal: bool = True) -> np.ndarray:
    out = np.asarray(kernel, dtype=float).copy()
    out[out < 0] = 0.0
    if zero_diagonal:
        np.fill_diagonal(out, 0.0)
    max_val = float(np.nanmax(out)) if out.size else 0.0
    if max_val > 0:
        out = out / max_val
    return out


def label_kernel(labels: pd.Series | np.ndarray, unknown_token: str = "unknown") -> np.ndarray:
    clean = groups(labels, unknown_token)
    arr = clean.fillna("").to_numpy()
    known = clean.notna().to_numpy()
    kernel = (arr[:, None] == arr[None, :]) & (known[:, None] & known[None, :])
    return normalize_kernel(kernel.astype(float), zero_diagonal=True)


def global_kernel(n: int) -> np.ndarray:
    kernel = np.ones((n, n), dtype=float)
    np.fill_diagonal(kernel, 0.0)
    return kernel


def genomic_relationship_kernel(genotype: np.ndarray) -> np.ndarray:
    """Build a simple non-negative genomic similarity kernel from marker data."""
    x = np.asarray(genotype, dtype=float)
    col_means = np.nanmean(x, axis=0)
    x = np.where(np.isfinite(x), x, col_means)
    x = x - x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True)
    std[std == 0] = 1.0
    z = x / std
    rel = (z @ z.T) / max(z.shape[1], 1)
    rel = rel - np.nanmin(rel)
    return normalize_kernel(rel, zero_diagonal=True)


def build_kernel_bundle(
    n: int,
    metadata: pd.DataFrame | None = None,
    genotype: np.ndarray | None = None,
    weights: dict[str, float] | None = None,
) -> KernelBundle:
    weights = dict(weights or {})
    names: list[str] = []
    kernels: list[np.ndarray] = []

    if metadata is not None:
        metadata_cols = [col for col in metadata.columns if weights.get(col, 0.0) > 0]
        for col in metadata_cols:
            names.append(col)
            kernels.append(label_kernel(metadata[col]))

    if genotype is not None and weights.get("G", 0.0) > 0:
        names.append("G")
        kernels.append(genomic_relationship_kernel(genotype))

    if weights.get("global", 0.0) > 0 or not kernels:
        names.append("global")
        kernels.append(global_kernel(n))
        weights.setdefault("global", 1.0)

    bundle = KernelBundle(names=names, kernels=kernels, weights=weights)
    bundle.validate()
    return bundle


def kernel_prior_mean(i: int, latent: np.ndarray, bundle: KernelBundle) -> np.ndarray:
    numerator = np.zeros(latent.shape[1], dtype=float)
    denominator = 0.0
    for name, kernel in zip(bundle.names, bundle.kernels):
        alpha = float(bundle.weights.get(name, 0.0))
        if alpha <= 0:
            continue
        w = kernel[i].astype(float)
        total = float(w.sum())
        if total <= 1e-12:
            continue
        numerator += alpha * ((w @ latent) / total)
        denominator += alpha
    if denominator <= 1e-12:
        return np.zeros(latent.shape[1], dtype=float)
    return numerator / denominator
