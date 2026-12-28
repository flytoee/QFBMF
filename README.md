# QF-BMF

QF-BMF is a Python package for imputing missing plant phenotypes in agriculture,
forestry, and ecology. It combines measured traits with relationships among
samples, such as trial year, provenance, taxonomy, or marker-derived similarity.
The breeding interface uses these relationships to reconstruct individual
phenotypes before adjusting the estimates toward an observed group mean.
The general Python interface can combine multiple metadata columns and returns
the reconstruction for the caller to use.

## Install

Use Python 3.10 or newer. Installation and examples are tested with Python 3.12.
Only NumPy and pandas are required at runtime; no GPU is needed.

Download the wheel from [Release 1.0.3](https://github.com/flytoee/QFBMF/releases/tag/v1.0.3)
and install it in a virtual environment:

~~~bash
python -m pip install ./qfbmf-1.0.3-py3-none-any.whl
qfbmf --version
~~~

Alternatively, clone this repository and run `python -m pip install .` from
the repository root.

## Run the examples

Run these commands from the repository root with the package installed:

~~~bash
python examples/run_maize.py --out reproduced/maize
python examples/run_generic.py --out reproduced/generic
python -m unittest discover -s checks -v
~~~

- **Breeding CLI.** The maize example takes a phenotype CSV and a marker CSV.
  It matches reversed marker rows to the phenotype table by sample ID, preserves
  all measured entries, and fills two missing yields. In
  `reproduced/maize/figure1.csv`, the estimates round to **5.40** and **7.61**
  t/ha. Both lines share a trial-year mean of **6.70** t/ha. The data are synthetic.
- **General Python API.** The marker-free example uses the same phenotype table
  and trial year. It fills missing cells from the reconstruction and writes the
  reconstruction and completed table separately.

## Use your own table

Use one row per plant, line, or accession. Supply a unique sample ID, an explicit
list of numeric traits, and a target trait. Use `NA` for unmeasured traits; a
measured zero remains an observation. A labeled marker CSV may be supplied in
any row order as long as its sample IDs match. For details, use
`qfbmf impute --help` and see [the input and output guide](docs/usage.md).

## Scope and reproducibility

The released interface checks sample identifiers and leaves observed measurements
unchanged. The plant study used an earlier research implementation; this release
adds input validation and includes self-contained software examples. It does not
include individual study records or rerun the biological benchmarks.

Use the package to fill phenotype tables. An imputation comparison on held-out
values from the input table helps determine whether it improves on a simple
reference for your trait. The exported dispersion measures variation across
retained reconstructions before calibration. It is not a calibrated prediction
interval. Dense relationship matrices limit the number of samples that can be
handled on a given machine.

## Referencing the software

Cite the tagged release with the version used. GitHub exposes citation metadata via
[CITATION.cff](CITATION.cff). The associated manuscript is titled *QF-BMF:
Integrating sample relationships and trait measurements for phenotype imputation
in agriculture and forestry*.

QF-BMF is source-available under the [QF-BMF Research Use License](LICENSE).
Noncommercial research use is permitted. Commercial use and external
redistribution of the original or modified software require prior written
authorization. Contact Qianxi Qu or Qifu Luan for licensing inquiries.
