from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .pure_qfbmf import impute_pure_qfbmf_train_only
from .validation import columns, keys


def read_table(path, id_col):
    # Inspect the original header and row widths before any type inference.
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, strict=True)
        header = next(reader, [])
        if id_col not in header:
            raise ValueError(f"{path.name}: ID column not found: {id_col}")
        rows = []
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"{path.name}: wrong field count at line {reader.line_num}")
            rows.append(row)
    table = pd.DataFrame(rows, columns=header)
    columns(table, path.name)
    if any(name.strip() != name for name in header):
        raise ValueError(f"{path.name}: whitespace-padded column name")
    keys(pd.Index(table[id_col]), path.name)
    return table.set_index(id_col, drop=False)


def measurements(table, names):
    result = {}
    for name in names:
        raw = table[name].str.strip()
        try:
            result[name] = pd.to_numeric(raw.mask(raw.str.lower().isin(["", "na", "nan"])), errors="raise").astype(float)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{name}: expected numbers, NA, NaN or empty cells") from exc
    return pd.DataFrame(result, index=table.index)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def command_impute(args):
    inputs = {k: v for k, v in vars(args).items() if k in ("phenotypes", "genotype", "genotype_ids") and v}
    outputs = [args.output, args.posterior_sd, args.details]
    paths = [p.resolve() for p in [*inputs.values(), *outputs]]
    if len(set(paths)) != len(paths):
        raise ValueError("supply distinct input and output paths")
    source = read_table(args.phenotypes, args.id_col)
    protected = [args.id_col] + ([args.structure_col] if args.structure_col else [])
    names = protected + args.traits
    if len(set(names)) != len(names) or set(names).difference(source):
        raise ValueError("ID, structure and trait columns must exist and be distinct")
    if args.target not in args.traits:
        raise ValueError("include the target in --traits")
    traits = measurements(source, args.traits)
    genotype = ids = None
    if args.genotype:
        suffix = args.genotype.suffix.lower()
        if suffix == ".csv":
            if args.genotype_ids or args.assume_aligned:
                raise ValueError("CSV markers require their own ID column")
            table = read_table(args.genotype, args.id_col)
            genotype = measurements(table, table.columns.drop(args.id_col))
        elif suffix == ".npy":
            genotype = np.load(args.genotype, allow_pickle=False)
            if args.genotype_ids:
                sidecar = read_table(args.genotype_ids, args.id_col)
                if len(sidecar.columns) != 1:
                    raise ValueError("marker ID sidecar must contain just the ID column")
                ids = sidecar.index
        else:
            raise ValueError("expected a keyed .csv or .npy genotype file")
    elif args.genotype_ids or args.assume_aligned:
        raise ValueError("supply --genotype with order options")

    result = impute_pure_qfbmf_train_only(
        train_masked=traits, target_col=args.target, seed=args.seed,
        structure_train=source[args.structure_col] if args.structure_col else None,
        structure_col=args.structure_col, genotype_train=genotype,
        genotype_ids=ids, assume_aligned=args.assume_aligned,
    )
    output = source.copy()
    gaps = []
    for col in args.traits:
        for row in np.flatnonzero(traits[col].isna()):
            key = traits.index[row]
            output.at[key, col] = str(float(result.frame.at[key, col]))
            gaps.append({"row_0based": int(row), "id": key, "trait": col})
    result.detail.update({
        "id_column": args.id_col, "trait_columns": args.traits, "gaps": gaps,
        "input_sha256": {name: digest(path) for name, path in inputs.items()},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
    })
    details = json.dumps(result.detail, indent=2, allow_nan=False)
    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    pd.concat([source[protected], result.posterior_sd], axis=1).to_csv(args.posterior_sd, index=False)
    args.details.write_text(details + "\n", encoding="utf-8")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="qfbmf", description="QF-BMF phenotype matrix completion")
    parser.add_argument("--version", action="version", version=__version__)
    impute = parser.add_subparsers(dest="command", required=True).add_parser("impute")
    impute.add_argument("--phenotypes", type=Path, required=True)
    impute.add_argument("--id-col", required=True, help="unique text key shared by the input tables")
    impute.add_argument("--traits", nargs="+", required=True, help="ordered list of numeric traits including the target")
    impute.add_argument("--structure-col", help="unknown groups skip the label kernel and use the global mean")
    impute.add_argument("--genotype", type=Path, help="ID-keyed marker CSV or numeric NPY")
    order = impute.add_mutually_exclusive_group()
    order.add_argument("--genotype-ids", type=Path, help="one-column ID CSV in NPY row order")
    order.add_argument("--assume-aligned", action="store_true", help="confirm unverified positional NPY rows")
    impute.add_argument("--target", required=True)
    impute.add_argument("--seed", type=int, default=260801)
    impute.add_argument("--output", type=Path, required=True)
    impute.add_argument("--posterior-sd", type=Path, required=True, help="pre-calibration reconstruction dispersion")
    impute.add_argument("--details", type=Path, required=True, help="JSON alignment, gaps, settings and calibration")
    args = parser.parse_args(argv)
    try:
        return command_impute(args)
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
