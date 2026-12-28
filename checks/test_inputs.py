"""CPU-only entry point checks; run with unittest discovery."""
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from qfbmf import impute_pure_qfbmf_train_only as impute
from qfbmf.cli import main
from qfbmf.leakage_protocol import family_mean_impute_train_only
from qfbmf.qfbmf import QFBMF
from qfbmf.structure_kernel import label_kernel

HERE = Path(__file__).resolve().parents[1] / "examples/maize"
TARGET = "normal_yield_t_ha"
TRAITS = ["height_cm", "drought_yield_t_ha", TARGET]
PH = pd.read_csv(HERE / "phenotypes.csv", dtype=str, keep_default_na=False)
G = pd.read_csv(HERE / "markers.csv").set_index("sample_id")
X = PH.set_index("sample_id")[TRAITS].replace("NA", np.nan).astype(float)
YEAR = PH.set_index("sample_id").year


class InputTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ph = self.root / "p.csv"
        self.g = self.root / "g.csv"
        PH.to_csv(self.ph, index=False)
        G.to_csv(self.g)
        self.command = ["impute", "--phenotypes", str(self.ph), "--id-col", "sample_id",
                        "--structure-col", "year", "--target", TARGET, "--output", str(self.root / "c.csv"),
                        "--posterior-sd", str(self.root / "sd.csv"), "--details", str(self.root / "run.json")]

    def invoke(self, *options, traits=TRAITS):
        main(self.command + (["--traits", *traits] if traits else []) + list(map(str, options)))
        return ((self.root / "c.csv").read_bytes(), (self.root / "sd.csv").read_bytes(),
                json.loads((self.root / "run.json").read_text(encoding="utf-8")))

    def reject(self, message, *options, **kwargs):
        log = StringIO()
        with redirect_stderr(log), self.assertRaises(SystemExit) as exc:
            self.invoke(*options, **kwargs)
        self.assertEqual(exc.exception.code, 2)
        self.assertIn(message, log.getvalue())

    def test_permutations(self):
        c, sd, info = self.invoke("--genotype", self.g)
        self.assertTrue(info["alignment"]["markers"]["reordered"])
        G.loc[X.index].to_csv(self.g)
        c2, sd2, info2 = self.invoke("--genotype", self.g)
        self.assertFalse(info2["alignment"]["markers"]["reordered"])
        self.assertEqual((c, sd), (c2, sd2))
        self.assertEqual(info["visible_target_count"], 10)
        self.assertTrue(info["calibration_applied"])

    def test_npy(self):
        path, sidecar = self.root / "g.npy", self.root / "ids.csv"
        np.save(path, G.to_numpy())
        G.index.to_frame(index=False).to_csv(sidecar, index=False)
        self.reject("unkeyed", "--genotype", path)
        self.assertEqual(self.invoke("--genotype", path, "--genotype-ids", sidecar)[:2],
                         self.invoke("--genotype", self.g)[:2])
        with self.assertWarnsRegex(UserWarning, "UNVERIFIED"):
            info = self.invoke("--genotype", path, "--assume-aligned")[2]
        self.assertEqual(info["alignment"]["markers"]["status"], "unverified_positional")
        np.save(path, G.to_numpy()[:-1])
        self.reject("row count", "--genotype", path, "--genotype-ids", sidecar)

    def test_key_errors(self):
        for bad, msg in [("L2", "duplicate ID"), ("", "empty"), ("  ", "empty"),
                         ("L1 ", "padded"), ("NaN", "missing"), ("NA", "missing")]:
            with self.subTest(bad=bad):
                frame = PH.copy()
                frame.loc[0, "sample_id"] = bad
                frame.to_csv(self.ph, index=False)
                self.reject(msg)
                PH.to_csv(self.ph, index=False)
                G.rename(index={"L1": bad}).to_csv(self.g)
                self.reject(msg, "--genotype", self.g)
        G.iloc[1:].to_csv(self.g)
        self.reject("1 missing, 0 extra", "--genotype", self.g)
        G.rename(index={"L1": "new"}).to_csv(self.g)
        self.reject("1 missing, 1 extra", "--genotype", self.g)
        pd.concat([G, G.iloc[:1].rename(index={"L12": "new"})]).to_csv(self.g)
        self.reject("0 missing, 1 extra", "--genotype", self.g)

    def test_explicit_traits(self):
        self.reject("--traits", traits=None)
        self.reject("target", traits=TRAITS[:2])
        for invalid in ["year", "sample_id", TARGET, "bogus"]:
            self.reject("distinct", traits=TRAITS + [invalid])
        PH.rename(columns={"year": TARGET}).to_csv(self.ph, index=False)
        self.reject("duplicate")
        for token in ("inf", "invalid"):
            PH.assign(height_cm=token).to_csv(self.ph, index=False)
            self.reject("numeric" if token == "inf" else "expected numbers")
        PH.assign(normal_yield_t_ha="NA").to_csv(self.ph, index=False)
        self.reject("all values missing")
        PH.assign(height_cm="").to_csv(self.ph, index=False)
        self.reject("all values missing")

    def test_observed_text_and_zero(self):
        ph = PH.assign(plot_code=["000" + str(i) for i in range(len(PH))])
        ph.loc[0, "sample_id"] = "001"
        ph.loc[1, "sample_id"] = "1"
        ph.loc[3, TARGET] = "0.000"
        ph.loc[2, TRAITS[0]] = "181.00"
        ph.loc[4, TRAITS[1]] = ""
        ph.to_csv(self.ph, index=False)
        info = self.invoke()[2]
        self.assertEqual(info["trait_columns"], TRAITS)
        self.assertEqual(len(info["gaps"]), 3)
        result = pd.read_csv(self.root / "c.csv", dtype=str, keep_default_na=False)
        gaps = ph.isin(["", "NA"])
        pd.testing.assert_frame_equal(result.mask(gaps), ph.mask(gaps))
        self.assertTrue(np.isfinite(result[TRAITS].astype(float)).all().all())

    def test_unknown_groups(self):
        labels = pd.Series([None, pd.NA, np.nan, "", " ", "Unknown", "nan", " NA ", " A ", "A", "B"])
        k = label_kernel(labels)
        self.assertEqual(k.sum(), 2)
        self.assertEqual(k[8, 9], 1)
        x = pd.DataFrame({"y": [0., 1., 2., 3., 4., 5., 6., np.nan, 12., np.nan, np.nan]})
        means = family_mean_impute_train_only(x, labels)
        self.assertEqual(means.y[7], x.y.mean())
        self.assertEqual(means.y[9], 12.)
        self.assertEqual(means.y[10], x.y.mean())
        group = YEAR.copy()
        group.iloc[:3] = [None, "UNKNOWN", "NaN"]
        result = impute(X, group, "year", None, TARGET, 1)
        self.assertEqual(result.detail["unknown_group_rows"], 3)
        for gap in result.detail["target_gaps"]:
            self.assertEqual(gap["reference_mean"], X[TARGET].mean())

    def test_python_alignment(self):
        kwargs = {"kernel_weights": {"year": 0.65, "G": 0.65, "global": 0.1}}
        a = QFBMF().fit(X, YEAR.to_frame(), G.loc[X.index], **kwargs)
        b = QFBMF().fit(X, YEAR[::-1].to_frame(), G.to_numpy(), genotype_ids=G.index, **kwargs)
        np.testing.assert_array_equal(a.predict(), b.predict())
        np.testing.assert_array_equal(a.predict_std(), b.predict_std())
        with self.assertRaisesRegex(ValueError, "unkeyed"):
            QFBMF().fit(X, genotype=G.to_numpy())
        with self.assertRaisesRegex(ValueError, "unkeyed"):
            impute(X, YEAR, "year", G.to_numpy(), TARGET, 1)
        with self.assertRaisesRegex(ValueError, "ID mismatch"):
            QFBMF().fit(X, YEAR.iloc[1:].to_frame(), **kwargs)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            impute(X.rename(index={"L2": "L1"}), YEAR, "year", G, TARGET, 1)
        with self.assertRaisesRegex(ValueError, "all values missing"):
            QFBMF().fit(X.assign(height_cm=np.nan))

    def test_calibration_gate(self):
        for count in (7, 8):
            data = X.copy()
            data.iloc[2 + count:, -1] = np.nan
            result = impute(data, YEAR, "year", None, TARGET, 99)
            self.assertEqual(result.detail["calibration_applied"], count == 8)

    def test_holdout_shadow(self):
        traces = []
        fit = QFBMF.fit

        def trace(model, frame, **kwargs):
            fit(model, frame, **kwargs)
            traces.append([frame.to_numpy(copy=True), model._col_means, model._col_stds,
                           model._trait_weights, model.predict(), model.predict_std(),
                           *model.kernel_bundle_.kernels])
            return model

        def masked_run(hidden):
            truth = X.copy()
            truth.iloc[:2, -1] = hidden
            masked = truth.mask(X.isna())
            return impute(masked, YEAR, "year", G, TARGET, 260801)

        with patch.object(QFBMF, "fit", trace):
            a = masked_run([1., 2.])
            b = masked_run([1e12, -1e12])
        self.assertEqual(len(traces), 4)
        for rank in range(2):
            for left, right in zip(traces[rank], traces[rank + 2], strict=True):
                np.testing.assert_array_equal(left, right)
        pd.testing.assert_frame_equal(a.frame, b.frame, check_exact=True)
        pd.testing.assert_frame_equal(a.posterior_sd, b.posterior_sd, check_exact=True)
        self.assertEqual(a.detail, b.detail)
