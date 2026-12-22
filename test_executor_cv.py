import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import pandas as pd

from HBNgohari import stepmix_convergence_diagnostic


class ExecutorCVTests(unittest.TestCase):
    def test_best_initialization_at_limit_is_not_confirmed(self):
        at_limit = stepmix_convergence_diagnostic(SimpleNamespace(converged_=True, n_iter_=6000), "L", 6000)
        self.assertTrue(at_limit["converged"])
        self.assertFalse(at_limit["convergence_confirmed"])
        self.assertTrue(at_limit["best_at_limit"])
        done = stepmix_convergence_diagnostic(SimpleNamespace(converged_=True, n_iter_=2570), "L", 3000)
        self.assertTrue(done["convergence_confirmed"])

    def test_cv_cli_uses_requested_model_parameters(self):
        import run_cross_validation as cli
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            pd.DataFrame({"x": [0, 1]*10, "target": [0, 1]*10}).to_csv(folder / "input.csv", index=False)
            args = cli.build_parser().parse_args(["--bases-dir", str(folder), "--pattern", "input.csv",
                "--output-dir", str(folder / "output"), "--n-splits", "2", "--kappa", "6",
                "--langseth-max-iter", "3", "--langseth-em-iter", "7", "--gohari-group-size", "4",
                "--components-start", "3", "--components-end", "5", "--stepmix-n-init", "2", "--stepmix-max-iter", "6000"])
            result = dict(experiment_id="test", resumed=False, n_splits=2, accuracy_mean=.5,
                          accuracy_std=0., accuracy_pooled=.5, split_random_state=42)
            with patch.object(cli, "cross_validate_gohari_accuracy", return_value=result) as gohari, \
                 patch.object(cli, "cross_validate_langseth_accuracy", return_value=result) as langseth:
                self.assertEqual(cli.run(args)["completed"], 2)
            self.assertEqual(gohari.call_args.kwargs["stepmix_max_iter"], 6000)
            self.assertEqual(gohari.call_args.kwargs["group_size"], 4)
            self.assertEqual(list(gohari.call_args.kwargs["components_range"]), [3, 4])
            self.assertEqual(langseth.call_args.kwargs["kappa"], 6)
            self.assertEqual(langseth.call_args.kwargs["max_iter_em"], 7)

    @unittest.skipUnless(os.name == "nt", "Supervisor Windows")
    def test_supervisor_passes_iteration_limit_and_separate_output(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            script = folder / "executar_16_bases_e_desligar.ps1"
            shutil.copy2(Path(__file__).with_name(script.name), script)
            (folder / "bases").mkdir()
            for i in range(16):
                (folder / "bases" / f"Features_BIN_{i}.csv").touch()
            fake = folder / "fake.ps1"
            fake.write_text('param([Parameter(ValueFromRemainingArguments=$true)]$items)\n'
                'Set-Content -LiteralPath (Join-Path $PSScriptRoot received.txt) -Value $items\nexit 0\n')
            command = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script),
                       "-NoShutdown", "-PythonExe", str(fake)]
            first = subprocess.run(command, capture_output=True, text=True, timeout=30)
            self.assertEqual(first.returncode, 0, first.stderr)
            received = (folder / "received.txt").read_text().splitlines()
            self.assertEqual(received[received.index("--stepmix-max-iter")+1], "6000")
            self.assertIn("m6000", received[received.index("--output-dir")+1])
            custom = subprocess.run([*command, "-StepMixMaxIter", "7777", "-OutputDir", "nova saida"],
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(custom.returncode, 0, custom.stderr)
            received = (folder / "received.txt").read_text().splitlines()
            self.assertEqual(received[received.index("--stepmix-max-iter")+1], "7777")
            self.assertEqual(Path(received[received.index("--output-dir")+1]), folder / "nova saida")
            self.assertIn("--verify-only", received)


if __name__ == "__main__":
    unittest.main()
