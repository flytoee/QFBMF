"""Caller-controlled gap filling with the marker-free generic Python API."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from qfbmf.qfbmf import QFBMF, QFBMFConfig


def run(out):
    source = pd.read_csv(Path(__file__).parent / "maize/phenotypes.csv", dtype={"sample_id": str})
    source = source.set_index("sample_id", verify_integrity=True)
    x = source[["height_cm", "drought_yield_t_ha", "normal_yield_t_ha"]]
    model = QFBMF(QFBMFConfig(random_seed=260801)).fit(
        x, metadata=source[["year"]], kernel_weights={"year": 0.65, "global": 0.10}
    )
    reconstruction = pd.DataFrame(model.predict(), index=x.index, columns=x.columns)
    filled = x.mask(x.isna(), reconstruction)
    pd.testing.assert_frame_equal(filled.mask(x.isna()), x, check_exact=True)
    assert np.isfinite(filled.values).all()
    out.mkdir(parents=True, exist_ok=True)
    reconstruction.to_csv(out / "reconstruction.csv")
    source[["year"]].join(filled).to_csv(out / "completed.csv")
    print(filled.loc[x.isna().any(axis=1)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "generic/output")
    run(parser.parse_args().out)
