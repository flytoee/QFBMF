from __future__ import annotations

import pandas as pd

from .validation import align, groups


def global_mean_impute_train_only(frame: pd.DataFrame) -> pd.DataFrame:
    """Replace missing cells with visible column means from the supplied table."""
    output = frame.copy()
    for column in output.columns:
        output[column] = output[column].fillna(output[column].mean())
    return output


def family_mean_impute_train_only(frame: pd.DataFrame, structure: pd.Series) -> pd.DataFrame:
    """Use within-structure visible means with global-mean fallback."""
    output = frame.copy()
    labels = groups(align(frame.index, structure, "mean_labels", {}))
    for column in output.columns:
        grouped = output.groupby(labels)[column].transform("mean")
        output[column] = output[column].fillna(grouped).fillna(output[column].mean())
    return output
