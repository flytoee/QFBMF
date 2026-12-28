from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .leakage_protocol import family_mean_impute_train_only, global_mean_impute_train_only
from .qfbmf import QFBMF, QFBMFConfig
from .structure_kernel import build_kernel_bundle
from .validation import align, columns, groups, keys, markers, numeric


@dataclass(frozen=True)
class PureQFBMFConfig:
    """Frozen hyperparameters for phenotype-only QF-BMF completion."""

    latent_dim: int = 3
    secondary_latent_dim: int = 2
    primary_ensemble_weight: float = 0.5
    burn: int = 8
    posterior_samples: int = 8
    genomic_weight: float = 0.65
    structure_weight: float = 0.65
    global_weight: float = 0.10
    fallback_blend: float = 0.18
    calibration_strength: float = 0.35
    calibration_spread: float = 1.00
    marker_cap: int = 5000
    lambda_obs_init: float = 1.0
    lambda_u_init: float = 1.35
    lambda_v_init: float = 1.35


@dataclass(frozen=True)
class PureQFBMFResult:
    frame: pd.DataFrame
    posterior_sd: pd.DataFrame
    detail: dict


def _visible_trait_weights(frame: pd.DataFrame, target_col: str) -> np.ndarray:
    target = frame[target_col].to_numpy(dtype=float)
    weights: list[float] = []
    for column in frame.columns:
        if column == target_col:
            weights.append(3.0)
            continue
        other = frame[column].to_numpy(dtype=float)
        visible = np.isfinite(target) & np.isfinite(other)
        if int(visible.sum()) < 5 or not np.ptp(target[visible]) or not np.ptp(other[visible]):
            correlation = 0.0
        else:
            correlation = float(np.corrcoef(target[visible], other[visible])[0, 1])
            if not np.isfinite(correlation):
                correlation = 0.0
        weights.append(0.45 + 1.20 * abs(correlation))
    return np.clip(np.asarray(weights, dtype=float), 0.35, 3.0)


def _deterministic_marker_subset(genotype: np.ndarray | None, marker_cap: int) -> np.ndarray | None:
    if genotype is None:
        return None
    values = np.asarray(genotype, dtype=float)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        return None
    if marker_cap > 0 and values.shape[1] > marker_cap:
        indices = np.linspace(0, values.shape[1] - 1, marker_cap, dtype=int)
        values = values[:, np.unique(indices)]
    return values


def _fallback_frame(
    train_masked: pd.DataFrame,
    structure_train: pd.Series | None,
    structure_col: str | None,
) -> pd.DataFrame:
    if structure_train is not None and structure_col is not None:
        return family_mean_impute_train_only(
            train_masked.reset_index(drop=True),
            structure_train.reset_index(drop=True),
        )
    return global_mean_impute_train_only(train_masked.reset_index(drop=True))


def _calibrate_target(
    prediction: pd.DataFrame,
    train_masked: pd.DataFrame,
    target_col: str,
    fallback: pd.DataFrame,
    config: PureQFBMFConfig,
) -> tuple[pd.DataFrame, bool]:
    applied = False
    output = prediction.reset_index(drop=True).copy()
    observed = train_masked[target_col].dropna().to_numpy(dtype=float)
    values = output[target_col].to_numpy(dtype=float).copy()
    valid = np.isfinite(values)
    if observed.size >= 8 and int(valid.sum()) >= 3:
        observed_sd = float(np.std(observed))
        predicted_sd = float(np.std(values[valid]))
        if observed_sd > 1e-12 and predicted_sd > 1e-12:
            applied = config.calibration_strength > 0
            calibrated = (
                float(np.mean(observed))
                + (values - float(np.mean(values[valid])))
                / predicted_sd
                * observed_sd
                * config.calibration_spread
            )
            lower, upper = np.quantile(observed, [0.01, 0.99])
            calibrated = np.clip(calibrated, lower, upper)
            values[valid] = (
                (1.0 - config.calibration_strength) * values[valid]
                + config.calibration_strength * calibrated[valid]
            )
    output[target_col] = values
    output[target_col] = (
        (1.0 - config.fallback_blend) * output[target_col]
        + config.fallback_blend * fallback[target_col].to_numpy(dtype=float)
    )
    return output, applied


def impute_pure_qfbmf_train_only(
    train_masked: pd.DataFrame,
    structure_train: pd.Series | None,
    structure_col: str | None,
    genotype_train: np.ndarray | pd.DataFrame | None,
    target_col: str,
    seed: int,
    config: PureQFBMFConfig | None = None,
    *,
    genotype_ids=None,
    assume_aligned: bool = False,
) -> PureQFBMFResult:
    """Complete a training phenotype matrix without downstream GS information.

    The callable intentionally has no dataset, missingness-mechanism, missing-rate,
    GS-model, prediction-ability, or outer-test arguments. All learned quantities
    come from the visible entries and covariates of the supplied training fold.
    """

    cfg = config or PureQFBMFConfig()
    keys(train_masked.index, "phenotypes")
    columns(train_masked, "traits")
    if target_col not in train_masked:
        raise ValueError(f"target column not found: {target_col}")
    if train_masked[target_col].isna().all():
        raise ValueError(f"target {target_col}: all values missing")
    frame = pd.DataFrame(numeric(train_masked, "traits"), columns=train_masked.columns)
    audit = {}
    structure = None
    if (structure_train is None) != (structure_col is None):
        raise ValueError("supply structure_train and structure_col together")
    if structure_train is not None:
        if not structure_col.strip() or structure_col in {"G", "global"} or structure_col in frame:
            raise ValueError("structure column must be distinct from traits and reserved names G, global")
        aligned = align(train_masked.index, structure_train, "structure", audit)
        structure = groups(aligned).reset_index(drop=True)
    verified = markers(train_masked.index, genotype_train, genotype_ids, assume_aligned, audit)
    genotype = _deterministic_marker_subset(verified, cfg.marker_cap)

    metadata = None
    weights: dict[str, float] = {"global": cfg.global_weight}
    if structure is not None and structure_col is not None:
        metadata = pd.DataFrame({structure_col: structure})
        weights[structure_col] = cfg.structure_weight
    if genotype is not None:
        weights["G"] = cfg.genomic_weight
    if len(weights) == 1 and weights["global"] <= 0:
        weights["global"] = 1.0

    trait_weights = _visible_trait_weights(frame, target_col)
    bundle = build_kernel_bundle(len(frame), metadata, genotype, weights)

    def fit_rank(rank: int, rank_seed: int) -> tuple[np.ndarray, np.ndarray, QFBMF]:
        fitted = QFBMF(
            QFBMFConfig(
                latent_dim=rank,
                n_samples=cfg.posterior_samples,
                burn=cfg.burn,
                thinning=1,
                random_seed=rank_seed,
                lambda_obs_init=cfg.lambda_obs_init,
                lambda_U_init=cfg.lambda_u_init,
                lambda_V_init=cfg.lambda_v_init,
                lagged_kernel_prior=True,
            )
        )
        fitted.fit(
            frame,
            kernel_bundle=bundle,
            trait_weights=trait_weights,
        )
        return fitted.predict(), fitted.predict_std(), fitted

    prediction_array, sd_array, model = fit_rank(cfg.latent_dim, seed)
    ensemble_ranks = [cfg.latent_dim]
    if cfg.secondary_latent_dim > 0 and cfg.secondary_latent_dim != cfg.latent_dim:
        secondary_prediction, secondary_sd, _ = fit_rank(
            cfg.secondary_latent_dim,
            seed + 104729,
        )
        primary_weight = float(np.clip(cfg.primary_ensemble_weight, 0.0, 1.0))
        secondary_weight = 1.0 - primary_weight
        ensemble_mean = primary_weight * prediction_array + secondary_weight * secondary_prediction
        ensemble_second_moment = primary_weight * (
            np.square(sd_array) + np.square(prediction_array)
        ) + secondary_weight * (
            np.square(secondary_sd) + np.square(secondary_prediction)
        )
        sd_array = np.sqrt(np.maximum(ensemble_second_moment - np.square(ensemble_mean), 0.0))
        prediction_array = ensemble_mean
        ensemble_ranks.append(cfg.secondary_latent_dim)
    prediction = pd.DataFrame(prediction_array, columns=frame.columns)
    posterior_sd = pd.DataFrame(sd_array, columns=frame.columns)
    fallback = _fallback_frame(frame, structure, structure_col)
    prediction, calibrated = _calibrate_target(prediction, frame, target_col, fallback, cfg)

    completed = frame.copy()
    missing = completed.isna()
    completed = completed.mask(missing, prediction)
    if completed.isna().any().any():
        completed = completed.mask(completed.isna(), fallback)
    if not np.isfinite(completed.to_numpy()).all():
        raise ValueError("QF-BMF could not complete all phenotype values")

    completed.index = posterior_sd.index = train_masked.index
    detail = {
        "method": "QF-BMF",
        "software_version": "1.0.3",
        "seed": int(seed),
        "target": target_col,
        "visible_target_count": int(frame[target_col].count()),
        "calibration_applied": calibrated,
        "structure_column": structure_col,
        "unknown_group_rows": None if structure is None else int(structure.isna().sum()),
        "alignment": audit,
        "dispersion": "pre-calibration ensemble SD",
        "target_gaps": [
            {"row_0based": int(i), "reference_mean": float(fallback.at[i, target_col]),
             "pre_calibration": float(prediction_array[i, frame.columns.get_loc(target_col)]),
             "completed": float(completed[target_col].iloc[i])}
            for i in np.flatnonzero(frame[target_col].isna())
        ],
        "architecture": "fixed multi-view Bayesian phenotype matrix factorization",
        "training_scope": "supplied rows only; caller controls the split",
        "forbidden_runtime_inputs": "dataset,trait-name lookup,missingness mechanism,missing rate,GS model,PA,outer-test phenotype",
        "kernel_weights": weights,
        "kernel_names": list(model.kernel_bundle_.names),
        "latent_rank_ensemble": ensemble_ranks,
        "trait_weights": dict(zip(frame.columns, trait_weights, strict=True)),
        "retained_markers": 0 if genotype is None else int(genotype.shape[1]),
        "config": asdict(cfg),
    }
    return PureQFBMFResult(frame=completed, posterior_sd=posterior_sd, detail=detail)
