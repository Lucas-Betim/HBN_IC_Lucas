"""Equivalencia do EM otimizado e regressao do fluxo interativo."""
import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from pgmpy.estimators import ExpectationMaximization
from pgmpy.factors.discrete import TabularCPD
from pgmpy.models import DiscreteBayesianNetwork
from HBNLearner import VectorizedExpectationMaximization


class EMAndMenuTests(unittest.TestCase):
    @staticmethod
    def with_cpds(engine, model, data):
        estimator = engine(model.copy(), data)
        # pgmpy 1.0.0 reconstrui a DAG no construtor e inicializa CPDs em get_parameters.
        # Para testar isoladamente a etapa E, instala as CPDs conhecidas explicitamente.
        estimator.model_copy.add_cpds(*(cpd.copy() for cpd in model.cpds))
        return estimator

    @staticmethod
    def example(two_latents=False):
        edges = [("class", "L"), ("L", "x"), ("L", "y")]
        model = DiscreteBayesianNetwork(edges, latents={"L"})
        model.add_cpds(TabularCPD("class", 2, [[.4], [.6]]),
            TabularCPD("L", 3, [[.1, .5], [.3, .5], [.6, 0]], evidence=["class"], evidence_card=[2]),
            TabularCPD("x", 2, [[1, .3, .8], [0, .7, .2]], evidence=["L"], evidence_card=[3]),
            TabularCPD("y", 2, [[.2, .5, .9], [.8, .5, .1]], evidence=["L"], evidence_card=[3]))
        if two_latents:
            model.add_edges_from([("class", "K"), ("K", "z")])
            model.latents.add("K")
            model.add_cpds(TabularCPD("K", 2, [[.8, .3], [.2, .7]], evidence=["class"], evidence_card=[2]),
                TabularCPD("z", 2, [[.1, .7], [.9, .3]], evidence=["K"], evidence_card=[2]))
        rng = np.random.default_rng(4)
        columns = ["class", "x", "y", *(["z"] if two_latents else [])]
        data = pd.DataFrame(rng.integers(0, 2, (24, len(columns))), columns=columns)
        data = pd.concat([data, data.iloc[:4]], ignore_index=True)
        return model, data

    def test_weights_match_reference_with_zeros_duplicates_batches_and_multiple_latents(self):
        for multiple in (False, True):
            model, data = self.example(multiple)
            cardinality = {"L": 3, **({"K": 2} if multiple else {})}
            for batch_size in (1, 7, 1000):
                old = self.with_cpds(ExpectationMaximization, model, data)._compute_weights(1, cardinality, batch_size)
                new = self.with_cpds(VectorizedExpectationMaximization, model, data)._compute_weights(1, cardinality, batch_size)
                pd.testing.assert_frame_equal(old.reset_index(drop=True), new.reset_index(drop=True),
                    check_exact=False, rtol=1e-12, atol=1e-12)
                self.assertAlmostEqual(new._weight.sum(), len(data), places=11)

    def test_full_em_cpds_match_reference(self):
        for multiple in (False, True):
            model, data = self.example(multiple)
            cardinality = {"L": 3, **({"K": 2} if multiple else {})}
            results = [engine(model.copy(), data).get_parameters(latent_card=cardinality,
                seed=7, max_iter=6, show_progress=False, batch_size=7)
                for engine in (ExpectationMaximization, VectorizedExpectationMaximization)]
            for cpd in results[0]:
                other = next(c for c in results[1] if c.variable == cpd.variable)
                self.assertEqual(cpd.variables, other.variables)
                np.testing.assert_allclose(cpd.values, other.values, rtol=1e-12, atol=1e-12)

    def test_parameter_learner_reference_backend_remains_available(self):
        from HBNLearner import ParameterLearner
        model, data = self.example()
        outputs = [ParameterLearner(debug=False).EM(None, model.copy(), ["L"], data=data,
                   max_iter=6, seed=7, em_backend=backend)[0] for backend in ("reference", "vectorized")]
        for cpd in outputs[0].cpds:
            np.testing.assert_allclose(cpd.values, outputs[1].get_cpds(cpd.variable).values, rtol=1e-12, atol=1e-12)
        with self.assertRaisesRegex(ValueError, "em_backend"):
            ParameterLearner(debug=False).EM(None, model.copy(), ["L"], data=data, em_backend="invalid")

    def test_weights_respect_named_and_noncontiguous_states(self):
        model, data = self.example()
        for column, names in {"class": ["negative", "positive"], "x": [10, 30], "y": ["a", "b"]}.items():
            data[column] = data[column].map(dict(enumerate(names)))
            for cpd in model.cpds:
                if column in cpd.variables:
                    cpd.state_names[column] = names
                    cpd.name_to_no[column] = {name: i for i, name in enumerate(names)}
                    cpd.no_to_name[column] = dict(enumerate(names))
        old, new = [self.with_cpds(engine, model, data)._compute_weights(1, {"L": 3}, 1000)
                    for engine in (ExpectationMaximization, VectorizedExpectationMaximization)]
        pd.testing.assert_frame_equal(old.reset_index(drop=True), new.reset_index(drop=True),
                                      check_exact=False, rtol=1e-12, atol=1e-12)

    def test_weights_stay_finite_when_joint_probabilities_underflow(self):
        children = [f"x{i}" for i in range(220)]
        model = DiscreteBayesianNetwork([("class", "L"), *[("L", x) for x in children]], latents={"L"})
        model.add_cpds(TabularCPD("class", 2, [[.5], [.5]]),
            TabularCPD("L", 2, [[.5, .5], [.5, .5]], evidence=["class"], evidence_card=[2]),
            *[TabularCPD(x, 2, [[.999, .998], [.001, .002]], evidence=["L"], evidence_card=[2]) for x in children])
        data = pd.DataFrame({"class": [0, 1, 0], **{x: [1, 1, 1] for x in children}})
        with np.errstate(invalid="ignore"):
            old = self.with_cpds(ExpectationMaximization, model, data)._compute_weights(1, {"L": 2}, 1000)
        self.assertTrue(old._weight.isna().any())
        new = self.with_cpds(VectorizedExpectationMaximization, model, data)._compute_weights(1, {"L": 2}, 1000)
        self.assertTrue(np.isfinite(new._weight).all())
        self.assertAlmostEqual(new._weight.sum(), 3)
        self.assertAlmostEqual(new.loc[new.L == 1, "_weight"].sum(), 3)

    def test_kbins_transform_preserves_metadata_index_and_column_order(self):
        from HBNdiscretization import fit_kbins_preprocessor, transform_dataframe_with_kbins
        data = pd.DataFrame({"path": ["p", "q", "r", "s"], "x": [.1, .8, 1.2, 3.],
            "target": ["a", "b", "a", "b"], "y": [1., 4., 8., 9.]}, index=[5, 2, 8, 0])
        preprocessor = fit_kbins_preprocessor(data, "target", n_bins=2)
        transformed = transform_dataframe_with_kbins(data, preprocessor)
        self.assertEqual(list(transformed.columns), list(data.columns))
        pd.testing.assert_series_equal(transformed.path, data.path)
        pd.testing.assert_series_equal(transformed.target, data.target)
        expected = preprocessor.pipeline.transform(data[["x", "y"]]).astype(int)
        np.testing.assert_array_equal(transformed[["x", "y"]].to_numpy(), expected)

    def test_nested_tree_inference_matches_variable_elimination_with_missing_and_zeros(self):
        from itertools import product
        from pgmpy.inference import VariableElimination
        from HBNpipeline import _predict_tree_class
        for zeros in (False, True):
            model = DiscreteBayesianNetwork([("class", "L"), ("L", "K"),
                ("K", "x"), ("K", "y"), ("L", "w"), ("class", "z")], latents={"L", "K"})
            cards = {node: 3 if node == "L" else 2 for node in model.nodes()}
            for i, node in enumerate(model.nodes()):
                model.add_cpds(TabularCPD.get_random(node, evidence=model.get_parents(node), cardinality=cards, seed=10+i))
            if zeros:
                for node in ("x", "y"):
                    model.get_cpds(node).values = np.array([[1., 0.], [0., 1.]])
            X = pd.DataFrame(list(product(range(2), repeat=4)), columns=["x", "y", "w", "z"], dtype=float)
            X.loc[0, "x"] = np.nan
            X.loc[1, :] = np.nan
            inference = VariableElimination(model)
            expected = []
            with np.errstate(invalid="ignore"):
                for row in X.to_dict("records"):
                    distribution = inference.query(["class"], evidence={k:int(v) for k,v in row.items() if pd.notna(v)}, show_progress=False)
                    expected.append(distribution.state_names["class"][int(np.argmax(distribution.values))])
                actual = _predict_tree_class(model, X, "class")
            self.assertEqual(actual, expected)

    def test_fast_tree_rejects_multiple_parents(self):
        from HBNpipeline import _predict_tree_class
        model = DiscreteBayesianNetwork([("class", "a"), ("class", "b"), ("a", "x"), ("b", "x")])
        self.assertIsNone(_predict_tree_class(model, pd.DataFrame({"x": [0]}), "class"))

    def test_em_large_block_preserves_order_and_weights(self):
        model, sample = self.example()
        data = sample.iloc[np.arange(22000) % len(sample)].reset_index(drop=True)
        data["id"] = np.arange(len(data))
        new = self.with_cpds(VectorizedExpectationMaximization, model, data)._compute_weights(1, {"L": 3}, 30000)
        np.testing.assert_array_equal(new.id.to_numpy(), np.repeat(np.arange(len(data)), 3))
        np.testing.assert_allclose(new.groupby("id")._weight.sum(), 1., atol=1e-12)

    def test_numeric_menu_retries_invalid_field_and_accepts_decimal_comma(self):
        from Main_menu import pedir_numero
        with patch("builtins.input", side_effect=["NaN", "1", "0,2"]), patch("builtins.print"):
            self.assertEqual(pedir_numero("Teste", .2, lambda v: 0 < v < 1), .2)

    def test_file_search_retries_selection_and_class_accepts_number(self):
        from HBNutils import escolher_csv_em_pasta, choose_class_column
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "alpha.csv").write_text("x,target\n1,0\n2,1\n")
            selected = folder / "beta.csv"
            selected.write_text("x,target\n1,0\n2,1\n")
            with patch("builtins.input", side_effect=[str(folder), "beta", "999", "1"]), patch("builtins.print"):
                self.assertEqual(Path(escolher_csv_em_pasta()), selected)
            with patch("builtins.input", side_effect=["invalid", "2"]), patch("builtins.print"):
                self.assertEqual(choose_class_column(str(selected)), "target")
            with patch("builtins.input", return_value=f'"{selected}"'):
                self.assertEqual(Path(escolher_csv_em_pasta()), selected)

    def test_menu_cancels_action_without_leaving_program(self):
        import Main_menu
        with patch("builtins.input", side_effect=["1", "v", "0"]), patch("builtins.print"):
            Main_menu.main()

    def test_result_modes_preserve_new_run_and_explicit_recalculation(self):
        from Main_menu import destino_resultados
        with tempfile.TemporaryDirectory() as directory, patch("builtins.print"):
            for choice, resumed in (("1", True), ("2", True), ("3", False)):
                with patch("builtins.input", return_value=choice):
                    output, resume = destino_resultados(directory)
                self.assertEqual(resume, resumed)
                self.assertTrue(Path(output).is_dir())
                self.assertEqual(Path(output) == Path(directory), choice != "2")


if __name__ == "__main__":
    unittest.main()
