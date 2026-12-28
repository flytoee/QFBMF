from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .structure_kernel import KernelBundle, build_kernel_bundle, kernel_prior_mean
from .validation import align, columns, keys, markers, numeric


@dataclass
class QFBMFConfig:
    latent_dim: int = 4
    n_samples: int = 30
    burn: int = 20
    thinning: int = 1
    random_seed: int = 260606
    lambda_obs_init: float = 1.0
    lambda_U_init: float = 1.0
    lambda_V_init: float = 1.0
    a_lambda: float = 1.0
    b_lambda: float = 1.0
    ridge: float = 1e-6
    lagged_kernel_prior: bool = False


class QFBMF:
    """Structure-aware Bayesian matrix factorization for PC experiments.

    This is the first PC implementation: it uses training-only phenotype
    matrices, z-score preprocessing, and a generic structure-kernel prior over
    individual latent factors. Weight selection and fallback gates live outside
    this sampler so they can be audited inside outer folds.
    """

    def __init__(self, config: QFBMFConfig | None = None):
        self.config = config or QFBMFConfig()

    def fit(
        self,
        X: np.ndarray | pd.DataFrame,
        metadata: pd.DataFrame | None = None,
        genotype: np.ndarray | pd.DataFrame | None = None,
        kernel_weights: dict[str, float] | None = None,
        kernel_bundle: KernelBundle | None = None,
        trait_weights: np.ndarray | pd.Series | list[float] | None = None,
        *,
        genotype_ids=None,
        assume_aligned: bool = False,
    ) -> "QFBMF":
        cfg = self.config
        rng = np.random.default_rng(cfg.random_seed)

        x_raw = numeric(X, "traits")
        n, m = x_raw.shape
        index = X.index if isinstance(X, pd.DataFrame) else pd.RangeIndex(n)
        keys(index, "phenotypes")
        self.alignment_ = {}
        if metadata is not None:
            columns(metadata, "metadata")
            if {"G", "global"}.intersection(metadata):
                raise ValueError("G and global are reserved kernel names")
            metadata = align(index, metadata, "metadata", self.alignment_)
        genotype = markers(index, genotype, genotype_ids, assume_aligned, self.alignment_)
        if kernel_bundle is not None:
            if metadata is not None or genotype is not None or kernel_weights is not None:
                raise ValueError("supply a custom kernel bundle alone")
            kernel_bundle.validate()
            if len(kernel_bundle.kernels[0]) != n:
                raise ValueError("kernel size must match phenotypes")
        k = cfg.latent_dim
        self.n_ = n
        self.m_ = m
        self.k_ = k

        obs_mask = np.isfinite(x_raw)
        if trait_weights is None:
            trait_weight_arr = np.ones(m, dtype=float)
        else:
            if isinstance(trait_weights, pd.Series) and isinstance(X, pd.DataFrame):
                trait_weights = align(X.columns, trait_weights, "trait_weights", self.alignment_)
            trait_weight_arr = np.array(trait_weights, dtype=float, copy=True)
            if trait_weight_arr.shape != (m,):
                raise ValueError("trait_weights length must match phenotype column count")
            trait_weight_arr[~np.isfinite(trait_weight_arr) | (trait_weight_arr <= 0)] = 1.0
        self._trait_weights = trait_weight_arr
        self._col_means = np.nanmean(x_raw, axis=0)
        self._col_stds = np.nanstd(x_raw, axis=0)
        self._col_stds[~np.isfinite(self._col_stds) | (self._col_stds == 0)] = 1.0
        self._col_means[~np.isfinite(self._col_means)] = 0.0

        x_std = (x_raw - self._col_means) / self._col_stds
        x_std = np.where(obs_mask, x_std, 0.0)

        if kernel_bundle is None:
            kernel_bundle = build_kernel_bundle(
                n=n,
                metadata=metadata,
                genotype=genotype,
                weights=kernel_weights or {"global": 1.0},
            )
        self.kernel_bundle_ = kernel_bundle

        obs_rows = [np.flatnonzero(obs_mask[i]).tolist() for i in range(n)]
        obs_cols = [np.flatnonzero(obs_mask[:, j]).tolist() for j in range(m)]
        obs_weight = obs_mask.astype(float) * trait_weight_arr[None, :]
        nnz_eff = float(obs_weight.sum())

        U = rng.standard_normal((n, k)) * 0.1
        V = rng.standard_normal((m, k)) * 0.1
        lam_obs = float(cfg.lambda_obs_init)
        lam_U = float(cfg.lambda_U_init)
        lam_V = float(cfg.lambda_V_init)
        samples: list[np.ndarray] = []
        total = cfg.burn + cfg.n_samples * cfg.thinning

        for it in range(total):
            for j in range(m):
                idx_i = obs_cols[j]
                if not idx_i:
                    V[j] = self._sample_mvn(np.zeros(k), np.eye(k) / max(lam_V, 1e-8), rng)
                    continue
                Uo = U[idx_i]
                xo = x_std[idx_i, j]
                wj = float(trait_weight_arr[j])
                A = lam_V * np.eye(k) + lam_obs * wj * (Uo.T @ Uo) + cfg.ridge * np.eye(k)
                b = lam_obs * wj * (Uo.T @ xo)
                mu, sigma = self._solve_posterior(A, b)
                V[j] = self._sample_mvn(mu, sigma, rng)
                if np.any(~np.isfinite(V[j])):
                    warnings.warn(f"non-finite V at iter {it}, trait {j}")
                    V[j] = np.zeros(k)

            lagged_prior = None
            if cfg.lagged_kernel_prior:
                lagged_prior = self._kernel_prior_matrix(U, kernel_bundle)

            for i in range(n):
                idx_j = obs_rows[i]
                mu_prior = (
                    lagged_prior[i]
                    if lagged_prior is not None
                    else kernel_prior_mean(i, U, kernel_bundle)
                )
                if not idx_j:
                    U[i] = self._sample_mvn(mu_prior, np.eye(k) / max(lam_U, 1e-8), rng)
                    continue
                Vo = V[idx_j]
                xo = x_std[i, idx_j]
                wj = trait_weight_arr[idx_j]
                A = lam_U * np.eye(k) + lam_obs * ((Vo.T * wj) @ Vo) + cfg.ridge * np.eye(k)
                b = lam_U * mu_prior + lam_obs * (Vo.T @ (wj * xo))
                mu, sigma = self._solve_posterior(A, b)
                U[i] = self._sample_mvn(mu, sigma, rng)
                if np.any(~np.isfinite(U[i])):
                    warnings.warn(f"non-finite U at iter {it}, row {i}")
                    U[i] = mu_prior

            if cfg.lagged_kernel_prior:
                updated_prior = self._kernel_prior_matrix(U, kernel_bundle)
                ss_u = float(np.sum((U - updated_prior) ** 2))
            else:
                ss_u = 0.0
                for i in range(n):
                    mu_prior = kernel_prior_mean(i, U, kernel_bundle)
                    ss_u += float(np.sum((U[i] - mu_prior) ** 2))
            lam_U = self._sample_gamma(cfg.a_lambda + n * k / 2.0, cfg.b_lambda + 0.5 * ss_u, rng)

            ss_v = float(np.sum(V**2))
            lam_V = self._sample_gamma(cfg.a_lambda + m * k / 2.0, cfg.b_lambda + 0.5 * ss_v, rng)

            recon_std = U @ V.T
            ss_obs = float(np.sum(((x_std - recon_std) ** 2) * obs_weight))
            lam_obs = self._sample_gamma(cfg.a_lambda + nnz_eff / 2.0, cfg.b_lambda + 0.5 * ss_obs, rng)

            if it >= cfg.burn and (it - cfg.burn) % cfg.thinning == 0:
                samples.append(recon_std * self._col_stds + self._col_means)

        arr = np.asarray(samples)
        self._X_mean = arr.mean(axis=0)
        self._X_std = arr.std(axis=0)
        self._U = U
        self._V = V
        self._lambda_obs = lam_obs
        self._lambda_U = lam_U
        self._lambda_V = lam_V
        return self

    def predict(self) -> np.ndarray:
        return self._X_mean

    def predict_std(self) -> np.ndarray:
        return self._X_std

    @staticmethod
    def _kernel_prior_matrix(latent: np.ndarray, bundle: KernelBundle) -> np.ndarray:
        """Compute all kernel prior means from one lagged latent-factor state."""
        numerator = np.zeros_like(latent, dtype=float)
        denominator = np.zeros(latent.shape[0], dtype=float)
        for name, kernel in zip(bundle.names, bundle.kernels, strict=True):
            alpha = float(bundle.weights.get(name, 0.0))
            if alpha <= 0:
                continue
            row_sum = kernel.sum(axis=1, dtype=float)
            valid = row_sum > 1e-12
            if not np.any(valid):
                continue
            contribution = kernel @ latent
            numerator[valid] += alpha * contribution[valid] / row_sum[valid, None]
            denominator[valid] += alpha
        output = np.zeros_like(latent, dtype=float)
        valid = denominator > 1e-12
        output[valid] = numerator[valid] / denominator[valid, None]
        return output

    @staticmethod
    def _solve_posterior(A: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        try:
            sigma = np.linalg.inv(A)
            return sigma @ b, sigma
        except np.linalg.LinAlgError:
            sigma = np.linalg.pinv(A)
            return sigma @ b, sigma

    @staticmethod
    def _sample_mvn(mu: np.ndarray, sigma: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        try:
            return rng.multivariate_normal(mu, sigma, check_valid="ignore")
        except np.linalg.LinAlgError:
            eigvals, eigvecs = np.linalg.eigh(sigma)
            eigvals = np.maximum(eigvals, 1e-10)
            return mu + eigvecs @ (np.sqrt(eigvals) * rng.standard_normal(len(mu)))

    @staticmethod
    def _sample_gamma(shape: float, rate: float, rng: np.random.Generator) -> float:
        if shape <= 0 or rate <= 0 or not np.isfinite(rate):
            return 1.0
        return float(np.clip(rng.gamma(shape, 1.0 / rate), 1e-8, 1e6))
