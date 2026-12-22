"""Regressoes das melhorias restantes: python -m unittest test_melhorias -v."""
import itertools
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from hbnscores import compute_cmi_significance, order_variables_by_cmi_approximation
from HBNstatecollapse import find_best_mdl_state_pair, colapsar_estados_especificos_no
from DeltaMDL import deltaMDL
from HBNBuilder import load_training_data, fit_state_mappings
from HBNpipeline import learn_hnb_classifier, predict_hnb_model
from HBNvalidation import cross_validate_langseth_accuracy
from HBNalgorithm import add_latent_column_from_children
from HBNutils import list_dataset_files


class RemainingImprovements(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def test_fast_cmi_matches_independent_groupby_reference(self):
        rng = np.random.default_rng(8)
        data = pd.DataFrame(rng.integers(0, 3, size=(180, 7)), columns=["class", *list("abcdef")])
        fast = order_variables_by_cmi_approximation(data, list("abcdef"), "class")
        for pair in fast:
            slow = compute_cmi_significance(data, pair["X_var"], pair["Y_var"], "class")
            self.assertAlmostEqual(pair["pval"], slow, places=12)
        sparse = pd.DataFrame({"x": np.arange(1100), "y": np.arange(1100)[::-1],
                               "class": np.arange(1100) % 2})
        self.assertAlmostEqual(order_variables_by_cmi_approximation(sparse, ["x", "y"], "class")[0]["pval"],
                               compute_cmi_significance(sparse, "x", "y", "class"), places=12)

    def test_mdl_pair_matches_full_network_copy_reference(self):
        from test_regressions import Regressions
        model = Regressions().latent_model()
        data = pd.DataFrame({"class": [0, 1, 0, 1] * 10, "L": [0, 1, 2, 0] * 10})
        reference = []
        for i, j in itertools.combinations(range(3), 2):
            copy = colapsar_estados_especificos_no(model.copy(), "L", i, j)[0]
            reference.append(((i, j), deltaMDL(model, copy, data, "class", "L", i, j)))
        expected_pair, expected_delta = max(reference, key=lambda item: item[1])
        with patch.object(model, "copy", side_effect=AssertionError("nao deve copiar")):
            pair, delta = find_best_mdl_state_pair(model, data, "L")
        self.assertEqual(pair[:2], expected_pair)
        self.assertAlmostEqual(delta, expected_delta, places=12)

    def test_vectorized_cartesian_labels_preserve_order_and_reject_unknown(self):
        data = pd.DataFrame({"x": [2, 0, 2], "y": ["b", "a", "a"]})
        result = add_latent_column_from_children(data, ("x", "y"), "L")
        self.assertEqual(result["L"].tolist(), [3, 0, 2])
        with self.assertRaises(ValueError):
            add_latent_column_from_children(data, ("x", "y"), "L", {"x": [0], "y": ["a", "b"]})

    def test_training_validation_rejects_empty_labels_columns_and_duplicate_headers(self):
        for frame in [pd.DataFrame({"x": [1, 2], "class": [0, None]}),
                      pd.DataFrame({"x": [None, None], "class": [0, 1]}),
                      pd.DataFrame({"class": [0, 1]})]:
            with self.assertRaises(ValueError):
                load_training_data(frame, "class")
        path = self.folder / "duplicate.csv"
        path.write_text("x, x,class\n0,1,0\n1,0,1\n")
        with self.assertRaises(ValueError):
            load_training_data(path, "class")
        with self.assertRaisesRegex(ValueError, "vazia"):
            fit_state_mappings(pd.DataFrame({"empty": [np.nan]}))
        nullable = pd.DataFrame({"x": pd.Series([0, None, 1, 0], dtype="Int64"), "class": [0, 1, 0, 1]})
        self.assertEqual(len(load_training_data(nullable, "class")), 4)

    def test_fixed_folds_accept_rare_states_without_writing_temp_csvs(self):
        data = pd.DataFrame({"x": ["rare"] + ["a", "b"] * 19 + ["a"],
                             "class": [0, 1] * 20})
        with patch.object(pd.DataFrame, "to_csv", side_effect=AssertionError("I/O temporario")):
            result = cross_validate_langseth_accuracy(data, n_splits=2, max_iter=0, debug=False)
        self.assertEqual(result["split_random_state"], 42)
        self.assertEqual(result["n_test_total"], 40)

    def test_unknown_feature_is_marginalized_without_dropping_rows(self):
        data = pd.DataFrame({"x": [0, 1] * 10, "class": [0, 1] * 10})
        model = learn_hnb_classifier(data, max_iter=0, debug=False)[0]
        unseen = pd.DataFrame({"x": [2, 0], "class": [0, 0]})
        true, pred = predict_hnb_model(model, unseen, unknown_states="marginalize", require_all_rows=True)
        self.assertEqual(len(pred), 2)
        self.assertEqual(pred.iloc[1], 0)

    def test_base_selection_separates_numeric_variants(self):
        for name in ["Features_BIN_a.csv", "Features_BIN_a_NUM.csv", "Features_BIN_b.csv"]:
            (self.folder / name).touch()
        self.assertEqual(len(list_dataset_files(self.folder)), 2)
        self.assertEqual(len(list_dataset_files(self.folder, include_numeric_variants=True)), 3)

    def test_mapping_ignores_unused_categories_declared_outside_training(self):
        train = pd.DataFrame({"x": pd.Categorical(["b", "b"], categories=["a", "b"])})
        self.assertEqual(fit_state_mappings(train)["x"]["mapping"], {"b": 0})

    def test_gohari_failed_candidate_recorded_and_only_best_model_retained(self):
        from HBNgohari import select_gohari_components
        frame = pd.DataFrame({"x": [0, 1] * 10, "class": [0, 1] * 10})
        fake = dict(score=.5, group_size=2, num_latents=0, model=object(), df_final=frame,
                    stepmix_diagnostics=[])
        with patch("HBNgohari.run_gohari_once", side_effect=[ValueError("invalid structure"),
                   dict(fake, n_components=3)]):
            with self.assertWarns(RuntimeWarning):
                results, best, summary = select_gohari_components(
                    frame, components_range=(2, 3), save_elbow_csv=False, retain_models=False, debug=False)
        self.assertNotIn("model", results[0])
        self.assertIn("model", best)
        self.assertIn("failed", summary["status"].tolist())

    def test_invalid_insertion_does_not_mutate_hnb(self):
        from HNB import HNB
        model = HNB()
        model.create_network_topology_from_data(
            pd.DataFrame({"x": [0, 1], "y": [0, 1], "class": [0, 1]}), debug=False)
        edges = set(model.edges())
        with self.assertRaises(ValueError):
            model.change_bn_topology("class", ["x", "missing"], "L", debug=False)
        with self.assertRaisesRegex(ValueError, "memoria"):
            model.change_bn_topology("class", ["x", "y"], "L", debug=False, max_cpd_bytes=1)
        self.assertEqual(set(model.edges()), edges)

    def test_csv_error_isolated_and_explicit_target_supported(self):
        from run_cross_validation import build_parser, run
        valid = pd.DataFrame({"x": [0, 1] * 10, "truth": [0, 1] * 10})
        valid.to_csv(self.folder / "valid.csv", index=False)
        (self.folder / "bad.csv").write_text('x,truth\n"unterminated,0')
        args = build_parser().parse_args([
            "--bases-dir", str(self.folder), "--pattern", "*.csv",
            "--output-dir", str(self.folder / "output"), "--n-splits", "2",
            "--methods", "langseth", "--class-column", "truth"])
        totals = run(args)
        self.assertEqual((totals["completed"], totals["failed"]), (1, 1))

    def test_menu_recovers_from_invalid_input(self):
        import Main_menu
        with patch("builtins.input", side_effect=["invalid", "0"]), patch("builtins.print"):
            Main_menu.main()

    def test_verify_only_never_trains_incomplete_results(self):
        from run_batch import run_batch
        pd.DataFrame({"x": [0, 1] * 10, "class": [0, 1] * 10}).to_csv(self.folder / "data.csv", index=False)
        with patch("run_batch.run_langseth", side_effect=AssertionError("nao deve treinar")):
            totals = run_batch(self.folder, self.folder / "output", pattern="data.csv",
                               methods=("langseth",), verify_only=True)
        self.assertEqual(totals["failed"], 1)

    def test_supervisor_dry_run_and_verification_failure_never_shutdown(self):
        import shutil
        import subprocess
        import os
        if os.name != "nt":
            self.skipTest("Supervisor Windows")
        script = self.folder / "executar_16_bases_e_desligar.ps1"
        shutil.copyfile(Path(__file__).with_name(script.name), script)
        bases = self.folder / "bases"
        bases.mkdir()
        for index in range(16):
            (bases / f"Features_BIN_{index}.csv").touch()
        (bases / "Features_BIN_0_NUM.csv").touch()
        command = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)]
        listed = subprocess.run([*command, "-ListOnly"], capture_output=True, text=True, timeout=20)
        self.assertEqual(listed.returncode, 0, listed.stderr)
        self.assertEqual(len(listed.stdout.strip().splitlines()), 16)
        fake = self.folder / "fake_python.ps1"
        fake.write_text('param([Parameter(ValueFromRemainingArguments=$true)]$items)\n'
                        'if ($items -contains "--verify-only") { exit 2 }; exit 0\n')
        failed = subprocess.run([*command, "-NoShutdown", "-PythonExe", str(fake)],
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(failed.returncode, 2, failed.stderr)


if __name__ == "__main__":
    unittest.main()
