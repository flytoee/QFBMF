"""Run the installed breeding CLI and export the two synthetic Figure 1 rows."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent / "maize"
target = "normal_yield_t_ha"
traits = ["height_cm", "drought_yield_t_ha", target]


def run(out):
    subprocess.run([
        sys.executable, "-m", "qfbmf", "impute", "--phenotypes", here / "phenotypes.csv",
        "--id-col", "sample_id", "--structure-col", "year", "--traits", *traits,
        "--target", target, "--genotype", here / "markers.csv", "--seed", "260801",
        "--output", out / "completed.csv", "--posterior-sd", out / "dispersion.csv",
        "--details", out / "run.json",
    ], check=True)
    meta = json.loads((out / "run.json").read_text(encoding="utf-8"))
    before = pd.read_csv(here / "phenotypes.csv", float_precision="round_trip")
    after = pd.read_csv(out / "completed.csv", float_precision="round_trip")
    gap = before[target].isna()
    pd.testing.assert_frame_equal(after.mask(before.isna()), before, check_exact=True)
    assert np.isfinite(after[traits]).all().all()
    assert meta["software_version"] == "1.0.2" and meta["calibration_applied"]
    assert meta["visible_target_count"] == 10
    assert meta["alignment"]["markers"]["source_rows_0based"] == list(reversed(range(12)))
    assert meta["gaps"] == [{"row_0based": i, "id": key, "trait": target}
                            for i, key in enumerate(["L1", "L2"])]
    rows = before.loc[gap].copy().rename(columns={target: "input_" + target})
    rows["row_0based"] = rows.index
    rows["visible_year_n"] = before.groupby("year")[target].transform("count")
    rows["year_mean_t_ha"] = before.groupby("year")[target].transform("mean")
    rows["pre_calibration_t_ha"] = [g["pre_calibration"] for g in meta["target_gaps"]]
    rows["completed_" + target] = after.loc[gap, target]
    assert rows.year.nunique() == 1 and rows.visible_year_n.eq(4).all()
    assert after.loc[gap, target].nunique() == 2
    np.testing.assert_allclose(rows.year_mean_t_ha, [g["reference_mean"] for g in meta["target_gaps"]])
    rows.to_csv(out / "figure1.csv", index=False, na_rep="NA")
    print((out / "figure1.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=here / "output")
    run(parser.parse_args().out)
