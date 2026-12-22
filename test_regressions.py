"""Regressoes da auditoria. Executar: python -m unittest test_regressions -v."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from pgmpy.factors.discrete import TabularCPD
from pgmpy.models import DiscreteBayesianNetwork

from HBNpipeline import learn_hnb_classifier, predict_hnb_model, _predict_latent_tree_class
from HBNartifacts import atomic_csv, load_model_bundle, save_model_bundle
from hbnscores import get_mdl_pretrained
from HBNvalidation import cross_validate_langseth_accuracy, cross_validate_gohari_accuracy
from HBNstatecollapse import infer_latent_state_indices, colapsar_estados_especificos_no
from DeltaMDL import deltaMDL


class Regressions(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.csv = self.folder / "data.csv"
        pd.DataFrame({"x": [10, 20] * 20, "class": ["a", "b"] * 20}).to_csv(self.csv, index=False)

    def test_trained_nb_and_training_mapping(self):
        model, initial, final, _ = learn_hnb_classifier(str(self.csv), max_iter=1, debug=False)
        self.assertEqual((initial, final), (1., 1.))
        subset = self.folder / "subset.csv"
        pd.DataFrame({"x": [20], "class": ["b"]}).to_csv(subset, index=False)
        true, predicted = predict_hnb_model(model, str(subset), require_all_rows=True)
        self.assertEqual(true.tolist(), [1])
        self.assertEqual(predicted.tolist(), [1])
        bundle = self.folder / "model.pkl"
        save_model_bundle(model, bundle)
        restored = load_model_bundle(bundle)
        self.assertEqual(predict_hnb_model(restored, str(subset))[1].tolist(), [1])

    def test_zero_likelihood_is_negative_infinity(self):
        model = DiscreteBayesianNetwork()
        model.add_node("x")
        model.add_cpds(TabularCPD("x", 2, [[1.], [0.]]))
        self.assertEqual(get_mdl_pretrained(model, pd.DataFrame({"x": [0, 1]})), -np.inf)

    def test_failed_atomic_write_preserves_checkpoint(self):
        path = self.folder / "checkpoint.csv"
        atomic_csv(pd.DataFrame({"value": [1]}), path)
        before = path.read_bytes()
        with patch.object(pd.DataFrame, "to_csv", side_effect=OSError("simulated failure")):
            with self.assertRaises(OSError):
                atomic_csv(pd.DataFrame({"value": [2]}), path)
        self.assertEqual(path.read_bytes(), before)

    def test_log_inference_avoids_underflow(self):
        model = DiscreteBayesianNetwork([("class", "L")])
        model.latents = {"L"}
        model.add_cpds(TabularCPD("class", 2, [[.6], [.4]]),
            TabularCPD("L", 2, [[.999, .001], [.001, .999]],
                       evidence=["class"], evidence_card=[2]))
        for index in range(400):
            name = f"x{index}"
            model.add_edge("L", name)
            model.add_cpds(TabularCPD(name, 2, [[.1, .11], [.9, .89]],
                                     evidence=["L"], evidence_card=[2]))
        features = pd.DataFrame({f"x{i}": [0] for i in range(400)})
        self.assertEqual(_predict_latent_tree_class(model, features, "class"), [1])

    def cv(self, **kwargs):
        return cross_validate_langseth_accuracy(
            str(self.csv), n_splits=2, max_iter=1, debug=False,
            results_file=str(self.folder / "folds.csv"), **kwargs)

    def test_cv_resumes_only_missing_folds_and_force_retrains(self):
        self.cv()
        folds_file = self.folder / "folds.csv"
        atomic_csv(pd.read_csv(folds_file).iloc[:1], folds_file)
        with patch("HBNvalidation.learn_hnb_classifier", wraps=learn_hnb_classifier) as train:
            self.cv()
            self.assertEqual(train.call_count, 1)
        with patch("HBNvalidation.learn_hnb_classifier", wraps=learn_hnb_classifier) as train:
            self.assertTrue(self.cv()["resumed"])
            self.assertEqual(train.call_count, 0)
            self.cv(resume=False)
            self.assertEqual(train.call_count, 2)

    def test_cv_rejects_changed_config_seed_data_and_corrupt_folds(self):
        self.cv()
        with self.assertRaises(ValueError):
            self.cv(kappa=6)
        with self.assertRaises(ValueError):
            self.cv(random_state=43)
        data = pd.read_csv(self.csv)
        data.iloc[0, 0] = 20
        data.to_csv(self.csv, index=False)
        with self.assertRaises(ValueError):
            self.cv()
        self.cv(resume=False)
        folds_file = self.folder / "folds.csv"
        rows = pd.read_csv(folds_file)
        atomic_csv(pd.concat([rows.iloc[:1], rows.iloc[:1]]), folds_file)
        with self.assertRaises(ValueError):
            self.cv()
        atomic_csv(rows.assign(Correct=-1), folds_file)
        with self.assertRaises(ValueError):
            self.cv()

    def test_cli_force_retrains_despite_existing_summary(self):
        from run_cross_validation import build_parser, run
        args = build_parser().parse_args([
            "--bases-dir", str(self.folder), "--pattern", "data.csv",
            "--output-dir", str(self.folder / "output"),
            "--methods", "langseth", "--n-splits", "2"])
        self.assertEqual(run(args)["completed"], 1)
        with patch("HBNvalidation.learn_hnb_classifier", wraps=learn_hnb_classifier) as train:
            self.assertEqual(run(args)["skipped"], 1)
            self.assertEqual(train.call_count, 0)
            args.force = True
            self.assertEqual(run(args)["completed"], 1)
            self.assertEqual(train.call_count, 2)

    def test_seeded_em_candidates_are_reproducible(self):
        from HNB import HNB
        from HBNpipeline import build_candidate_model_with_max_latent
        data = pd.DataFrame({"x": [0, 0, 1, 1] * 10,
                             "y": [0, 1, 0, 1] * 10,
                             "class": [0, 1, 1, 0] * 10})
        data.to_csv(self.csv, index=False)
        model = HNB()
        encoded = model.create_network_topology_from_data(str(self.csv), debug=False)
        options = dict(current_model=model, csv_file=str(self.csv),
                       candidate={"pair": ("x", "y"), "latent_name": "L"},
                       df_subset=encoded, max_iter_em=3, random_state=7)
        first = build_candidate_model_with_max_latent(**options)[0]
        second = build_candidate_model_with_max_latent(**options)[0]
        for node in first.nodes():
            np.testing.assert_array_equal(first.get_cpds(node).values, second.get_cpds(node).values)

    def latent_model(self):
        model = DiscreteBayesianNetwork([("class", "L"), ("L", "x")])
        model.latents = {"L"}
        model.add_cpds(TabularCPD("class", 2, [[.8], [.2]]),
            TabularCPD("L", 3, [[.7, .1], [.2, .3], [.1, .6]],
                       evidence=["class"], evidence_card=[2]),
            TabularCPD("x", 2, [[.9, .1, .4], [.1, .9, .6]],
                       evidence=["L"], evidence_card=[3]))
        return model

    def test_latent_labels_match_posterior_and_merge_uses_mass(self):
        from pgmpy.inference import VariableElimination
        model = self.latent_model()
        data = pd.DataFrame({"class": [0, 0, 1, 1], "x": [0, 1, 0, 1]})
        expected = [int(VariableElimination(model).query(
            ["L"], evidence=row, show_progress=False).values.argmax())
            for row in data.to_dict("records")]
        np.testing.assert_array_equal(infer_latent_state_indices(model, data, "L"), expected)
        permuted = model.copy()
        permutation = np.array([2, 0, 1])
        permuted.remove_cpds(permuted.get_cpds("L"), permuted.get_cpds("x"))
        permuted.add_cpds(TabularCPD("L", 3, model.get_cpds("L").get_values()[permutation],
            evidence=["class"], evidence_card=[2]),
            TabularCPD("x", 2, model.get_cpds("x").get_values()[:, permutation],
                       evidence=["L"], evidence_card=[3]))
        np.testing.assert_array_equal(
            permutation[infer_latent_state_indices(permuted, data, "L")], expected)
        collapsed = colapsar_estados_especificos_no(model, "L", 0, 1)[0]
        self.assertAlmostEqual(collapsed.get_cpds("x").get_values()[0, -1], .68)
        self.assertTrue(collapsed.check_model())
        expected_after = [int(VariableElimination(collapsed).query(
            ["L"], evidence=row, show_progress=False).values.argmax())
            for row in data.to_dict("records")]
        np.testing.assert_array_equal(infer_latent_state_indices(collapsed, data, "L"), expected_after)

    def test_fast_inference_matches_exact_small_network(self):
        from pgmpy.inference import VariableElimination
        model = self.latent_model()
        features = pd.DataFrame({"x": [0, 1]})
        expected = [int(VariableElimination(model).query(
            ["class"], evidence={"x": value}, show_progress=False).values.argmax())
            for value in (0, 1)]
        self.assertEqual(_predict_latent_tree_class(model, features, "class"), expected)

    def test_mdl_uses_consistent_natural_log_bic(self):
        original = self.latent_model()
        collapsed = colapsar_estados_especificos_no(original.copy(), "L", 0, 1)[0]
        data = pd.DataFrame({"class": [0, 0, 1, 1], "L": [0, 0, 1, 1]})
        # Rede: 8 -> 5 parametros; a fusao perde 4*ln(2) de LL.
        # Ganho BIC = 3/2*ln(4) - 4*ln(2) = -ln(2), deve rejeitar.
        self.assertAlmostEqual(deltaMDL(original, collapsed, data, "class", "L", 0, 1), -np.log(2))

    def test_kbins_bundle_roundtrip(self):
        from HBNdiscretization import fit_kbins_preprocessor, transform_dataframe_with_kbins
        raw = pd.DataFrame({"x": np.arange(40, dtype=float), "class": [0] * 20 + [1] * 20})
        prep = fit_kbins_preprocessor(raw, "class", n_bins=2)
        transformed = transform_dataframe_with_kbins(raw, prep)
        transformed.to_csv(self.csv, index=False)
        model = learn_hnb_classifier(str(self.csv), max_iter=1, debug=False)[0]
        expected = predict_hnb_model(model, str(self.csv))[1].tolist()
        bundle = self.folder / "kbins.pkl"
        save_model_bundle(model, bundle, preprocessor=prep)
        restored = load_model_bundle(bundle)
        raw.to_csv(self.csv, index=False)
        self.assertEqual(predict_hnb_model(restored, str(self.csv))[1].tolist(), expected)

    def test_gohari_cv_and_training_mapping(self):
        from HBNgohari import run_gohari_once
        pd.DataFrame({"x": [0, 1, 0, 1] * 10, "y": [0, 1, 1, 0] * 10,
                      "class": [0, 1, 0, 1] * 10}).to_csv(self.csv, index=False)
        options = dict(group_size=2, components_range=range(2, 3), n_init=1,
                       stepmix_max_iter=10, n_splits=2, debug=False)
        result = cross_validate_gohari_accuracy(str(self.csv), **options)
        self.assertEqual(result["n_splits"], 2)
        model = run_gohari_once(str(self.csv), group_size=2, n_init=1,
                                stepmix_max_iter=10, debug=False)["model"]
        self.assertIsNotNone(model.state_mappings)
        save_model_bundle(model, self.folder / "gohari.pkl")

    def test_kbins_cross_validation_both_methods(self):
        pd.DataFrame({"x": np.arange(40, dtype=float),
                      "y": np.arange(40, dtype=float) ** 2,
                      "class": [0] * 20 + [1] * 20}).to_csv(self.csv, index=False)
        common = dict(class_column="class", n_splits=2, discretization="kbins",
                      n_bins=2, debug=False)
        langseth = cross_validate_langseth_accuracy(
            str(self.csv), max_iter=0, **common)
        gohari = cross_validate_gohari_accuracy(
            str(self.csv), group_size=2, components_range=range(2, 3),
            n_init=1, stepmix_max_iter=100, **common)
        for result in (langseth, gohari):
            self.assertEqual(result["n_test_total"], 40)
            self.assertEqual(result["effective_bins_min"], 2)

    def test_gohari_batch_artifacts_roundtrip_and_resume(self):
        from run_batch import run_batch
        data = pd.DataFrame({"x": [0, 1, 0, 1] * 10,
                             "y": [0, 1, 1, 0] * 10,
                             "class": [0, 1, 0, 1] * 10})
        data.to_csv(self.csv, index=False)
        output = self.folder / "gohari_batch"
        options = dict(bases_dir=self.folder, output_dir=output, pattern="data.csv",
                       methods=("gohari",), bootstrap_repetitions=5,
                       gohari_group_size=2, components_start=2, components_end=3,
                       stepmix_n_init=1, stepmix_max_iter=100)
        self.assertEqual(run_batch(**options)["completed"], 1)
        self.assertEqual(run_batch(**options)["skipped"], 1)
        model = load_model_bundle(output / "data" / "modelo_final_gohari_data.pkl")
        self.assertEqual(len(predict_hnb_model(model, str(self.csv))[1]), len(data))

    def test_batch_artifacts_required_and_failure_does_not_mark_complete(self):
        from run_batch import run_batch, result_is_complete
        from HBNartifacts import experiment_id
        output = self.folder / "batch"
        options = dict(bases_dir=self.folder, output_dir=output, pattern="data.csv",
                       methods=("langseth",), langseth_max_iter=1, bootstrap_repetitions=5)
        self.assertEqual(run_batch(**options)["completed"], 1)
        self.assertEqual(run_batch(**options)["skipped"], 1)
        config = {"config_kappa": 6, "config_langseth_max_iter": 1,
                  "config_langseth_em_iter": 20}
        run_id = experiment_id(self.csv, method="langseth", test_size=.2,
                               bootstrap_repetitions=5, random_state=42, **config)
        target = output / "data"
        bundle = target / "modelo_final_langseth_data.pkl"
        bundle.unlink()
        self.assertFalse(result_is_complete(target, "langseth", "data", .2, 5, config, run_id))
        with patch("HBNreport.export_model_artifacts", side_effect=OSError("simulated export failure")):
            self.assertEqual(run_batch(**options)["failed"], 1)
        self.assertFalse(result_is_complete(target, "langseth", "data", .2, 5, config, run_id))


if __name__ == "__main__":
    unittest.main()
