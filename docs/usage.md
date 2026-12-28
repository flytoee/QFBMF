# Inputs and outputs

## Breeding command

The bundled phenotype CSV has columns `sample_id, year, height_cm,
drought_yield_t_ha, normal_yield_t_ha`. The marker CSV has `sample_id` followed
by six marker columns. The sample ID, group field, and traits are specified
separately so numeric metadata such as year cannot inadvertently enter the
trait matrix.

~~~bash
qfbmf impute --phenotypes examples/maize/phenotypes.csv --id-col sample_id --structure-col year --traits height_cm drought_yield_t_ha normal_yield_t_ha --target normal_yield_t_ha --genotype examples/maize/markers.csv --seed 260801 --output reproduced/maize/completed.csv --posterior-sd reproduced/maize/dispersion.csv --details reproduced/maize/run.json
~~~

- `completed.csv`: original table with missing trait cells filled.
- `dispersion.csv`: dispersion of the retained reconstructions before calibration.
  The historical option name `--posterior-sd` identifies this output.
- `run.json`: input alignment details, locations of the filled cells, and target
  reconstruction and calibration details. It may contain sample IDs and local
  paths; review it before sharing results from your own data.

Group labels and markers are optional. When the group or its observed target
mean is unavailable, the final adjustment uses the mean of the available target
values across the training table. Prefer keyed CSV markers. Raw NPY inputs
require an ID sidecar unless the user explicitly confirms positional alignment.

## Python API for whole-table imputation

Pass a numeric phenotype DataFrame with sample IDs as its index. Pass metadata
indexed by those same IDs and set the weight for each intended relationship by
column name. For example, a forest inventory table can supply field metadata
instead of markers:

~~~python
import pandas as pd
from qfbmf.qfbmf import QFBMF, QFBMFConfig

records = pd.read_csv("tree_inventory.csv", dtype={"tree_id": str})
records = records.set_index("tree_id", verify_integrity=True)
traits = records[["diameter_cm", "height_m", "crown_radius_m"]]
metadata = records[["species", "genus", "family"]]
weights = {"species": 5.0, "genus": 1.0, "family": 0.05, "global": 0.01}

model = QFBMF(QFBMFConfig(random_seed=2026)).fit(
    traits, metadata=metadata, kernel_weights=weights
)
reconstruction = pd.DataFrame(model.predict(), index=traits.index, columns=traits.columns)
completed = traits.mask(traits.isna(), reconstruction)
~~~

For a runnable version with bundled synthetic input, see
[`examples/run_generic.py`](../examples/run_generic.py).
The generic API returns a reconstruction of the entire matrix. The final line
above explicitly copies only estimates at missing positions.

## Evaluation

For a genomic prediction benchmark, split individuals before masking and
impute the training table only. For imputation validation, hold out observed
cells before standardization, relationship-dependent calibration, and fitting.
Compare with a simple alternative on the same held-out entries. For selection,
evaluate the completed training table by predicting independent candidates
and comparing the resulting lists; a smaller imputation error alone does not
establish better selection.

### Software check

The synthetic example validates sample alignment and observed-value preservation.
Small floating-point differences across systems are expected. The CI smoke test
checks the rounded estimates in the worked example; it does not test the original
individual-level biological data.
