"""Shared key, numeric and group contracts for both public entry points."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


MISSING = {"", "na", "n/a", "nan", "null", "none", "<na>", "nat", "unknown", "unk", "?", "missing"}


def groups(labels, unknown_token="unknown"):
    text = pd.Series(labels, copy=True).astype("string").str.strip()
    return text.mask(text.str.casefold().isin(MISSING | {unknown_token.strip().casefold()}))


def keys(index, role):
    if isinstance(index, pd.MultiIndex):
        raise ValueError(f"{role}: supply a single unique composite ID per record")
    if not index.is_unique:
        raise ValueError(f"{role}: duplicate ID; use unique composite IDs for repeated records")
    for value in index:
        token = str(value)
        if pd.isna(value) or token.strip().casefold() in MISSING or token.strip() != token:
            raise ValueError(f"{role}: empty, missing or whitespace-padded ID")


def columns(frame, role):
    if not frame.columns.is_unique or any(not str(c).strip() for c in frame):
        raise ValueError(f"{role}: duplicate or blank column name")


def numeric(values, role):
    if isinstance(values, pd.DataFrame):
        columns(values, role)
        if any(pd.api.types.is_complex_dtype(t) for t in values.dtypes):
            raise ValueError(f"{role}: expected real numbers")
        arr = values.to_numpy(dtype=float, na_value=np.nan)
    else:
        if np.iscomplexobj(values):
            raise ValueError(f"{role}: expected real numbers")
        arr = np.asarray(values, dtype=float)
    if arr.ndim != 2 or min(arr.shape) == 0 or np.isinf(arr).any():
        raise ValueError(f"{role}: expected nonempty 2D numeric data with no infinity")
    empty = np.isnan(arr).all(axis=0)
    if empty.any():
        names = values.columns[empty].tolist() if isinstance(values, pd.DataFrame) else np.flatnonzero(empty).tolist()
        raise ValueError(f"{role}: all values missing in column(s) {names}")
    return arr


def align(index, data, role, audit):
    keys(index, "phenotypes")
    keys(data.index, role)
    order = data.index.get_indexer(index)
    missing = int((order < 0).sum())
    extra = len(data) - len(index) + missing
    if missing or extra:
        raise ValueError(f"{role}: ID mismatch: {missing} missing, {extra} extra")
    positional = isinstance(index, pd.RangeIndex) or isinstance(data.index, pd.RangeIndex)
    if positional and role in {"metadata", "structure"}:
        warnings.warn(f"UNVERIFIED {role} RangeIndex: supply explicit sample IDs", UserWarning, stacklevel=2)
    audit[role] = {"status": "unverified_range_index" if positional else "verified_by_id",
                   "source_rows_0based": order.tolist(),
                   "reordered": not np.array_equal(order, np.arange(len(index)))}
    return data.iloc[order].set_axis(index)


def markers(index, genotype, ids, assume_aligned, audit):
    if genotype is None:
        if ids is not None or assume_aligned:
            raise ValueError("genotype required for marker ID or order options")
        audit["markers"] = {"status": "absent"}
        return None
    if isinstance(genotype, pd.DataFrame):
        if ids is not None or assume_aligned or isinstance(genotype.index, pd.RangeIndex):
            raise ValueError("use an ID-indexed marker DataFrame or an array with genotype_ids")
        data = genotype
    else:
        arr = numeric(genotype, "markers")
        if len(arr) != len(index):
            raise ValueError("marker row count must match phenotypes")
        if ids is None:
            if not assume_aligned:
                raise ValueError("unkeyed marker order: supply genotype IDs or explicitly confirm aligned order")
            warnings.warn("UNVERIFIED marker order: using positional rows", UserWarning, stacklevel=2)
            audit["markers"] = {"status": "unverified_positional"}
            return arr
        if assume_aligned or len(ids) != len(arr):
            raise ValueError("supply exactly one marker ID per array row and omit order confirmation")
        data = pd.DataFrame(arr, index=pd.Index(list(ids)))
    if isinstance(index, pd.RangeIndex):
        raise ValueError("set the phenotype index to sample IDs for keyed markers")
    return numeric(align(index, data, "markers", audit), "markers")
