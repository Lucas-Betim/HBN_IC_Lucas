"""Executa validação cruzada estratificada dos modelos HBN em todas as bases."""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path

import pandas as pd

from HBNutils import detect_class_column, Tee, list_dataset_files
from HBNartifacts import atomic_csv
from HBNvalidation import (
    cross_validate_gohari_accuracy,
    cross_validate_langseth_accuracy,
)


PROJECT_DIR = Path(__file__).resolve().parent
SUMMARY_COLUMNS = (
    "timestamp", "base", "method", "discretization", "n_bins",
    "bin_strategy", "quantile_method", "status", "accuracy_mean",
    "accuracy_std", "accuracy_pooled", "macro_f1_mean",
    "balanced_accuracy_mean", "effective_bins_min", "effective_bins_max",
    "n_splits", "split_seed", "duration_seconds", "message", "experiment_id"
)




def load_summary(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=SUMMARY_COLUMNS)
    summary = pd.read_csv(path, encoding="utf-8-sig")
    for column in SUMMARY_COLUMNS:
        if column not in summary:
            summary[column] = ""
    return summary.loc[:, SUMMARY_COLUMNS]


def append_summary(path: Path, row: dict) -> None:
    existing = load_summary(path)
    new_row = pd.DataFrame([
        {column: row.get(column, "") for column in SUMMARY_COLUMNS}
    ])
    atomic_csv(
        new_row if existing.empty else pd.concat([existing, new_row], ignore_index=True), path, encoding="utf-8-sig"
    )


def is_complete(
    summary: pd.DataFrame,
    base: str,
    method: str,
    n_splits: int,
    discretization: str,
    n_bins: int,
    bin_strategy: str,
    quantile_method: str,
    expected_experiment_id: str | None = None
) -> bool:
    if summary.empty or expected_experiment_id is None or "experiment_id" not in summary:
        return False
    discretization_values = summary["discretization"].fillna("").replace(
        "", "legacy"
    )
    matches = summary[
        (summary["base"] == base)
        & (summary["method"] == method)
        & (discretization_values == discretization)
        & (summary["status"] == "concluido")
        & (summary["experiment_id"] == expected_experiment_id)
        & (summary["n_splits"].astype(str) == str(n_splits))
    ]
    if discretization == "kbins":
        matches = matches[
            (pd.to_numeric(matches["n_bins"], errors="coerce") == n_bins)
            & (matches["bin_strategy"] == bin_strategy)
            & (matches["quantile_method"] == quantile_method)
        ]
    return not matches.empty


def resolve_bases_dir(args) -> Path:
    if args.bases_dir:
        return Path(args.bases_dir).resolve()
    default_name = "bases_raw" if args.discretization == "kbins" else "bases"
    return (PROJECT_DIR / default_name).resolve()


def resolve_output_dir(args) -> Path:
    if args.output_dir:
        return Path(args.output_dir).resolve()
    default_name = (
        "resultados_cv_kbins"
        if args.discretization == "kbins"
        else f"resultados_cv_{args.n_splits}fold"
    )
    return (PROJECT_DIR / default_name).resolve()


def run(args) -> dict:
    if args.n_splits < 2 or args.kappa < 2 or args.langseth_max_iter < 0 or args.langseth_em_iter < 1:
        raise ValueError("Folds >= 2, kappa >= 2, busca >= 0 e EM >= 1 sao obrigatorios.")
    if (args.gohari_group_size < 2 or args.components_start < 2 or args.components_end <= args.components_start
            or args.stepmix_n_init < 1 or args.stepmix_max_iter < 1):
        raise ValueError("Configuracao Gohari invalida: verifique grupos, componentes e iteracoes.")
    bases_dir = resolve_bases_dir(args)
    output_dir = resolve_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_file = output_dir / f"resumo_cv_{args.n_splits}fold.csv"
    pattern = args.pattern or (
        "Features_RAW_*.csv"
        if args.discretization == "kbins"
        else "Features_BIN_*.csv"
    )
    csv_files = list_dataset_files(bases_dir, pattern, args.include_numeric_variants)
    if not csv_files:
        raise ValueError(
            f"Nenhuma base encontrada em '{bases_dir}' com o padrao '{pattern}'."
        )

    totals = {"completed": 0, "skipped": 0, "failed": 0}
    jobs = [(csv_file, method) for method in args.methods for csv_file in csv_files]
    print(f"Bases: {len(csv_files)} | tarefas: {len(jobs)} | folds: {args.n_splits}")
    print(f"Saída: {output_dir}")

    for job_number, (csv_file, method) in enumerate(jobs, start=1):
        base_name = csv_file.stem
        print(f"\n[{job_number}/{len(jobs)}] {base_name} | {method.upper()}")
        # A autoridade para retomada sao os folds validados, nunca so o resumo.

        started = time.monotonic()
        try:
            raw_data = pd.read_csv(csv_file)
            raw_data.columns = raw_data.columns.str.strip()
            class_column = args.class_column or detect_class_column(raw_data)
            method_dir = output_dir / base_name
            method_dir.mkdir(parents=True, exist_ok=True)
            folds_filename = f"folds_{method}_{base_name}.csv"
            if args.discretization == "kbins":
                configuration = (
                    f"kbins_{args.bin_strategy}_{args.n_bins}bins_"
                    f"{args.quantile_method}"
                )
                folds_filename = (
                    f"folds_{method}_{configuration}_{base_name}.csv"
                )
            folds_file = method_dir / folds_filename

            if method == "gohari":
                result = cross_validate_gohari_accuracy(
                    csv_file=str(csv_file),
                    class_column=class_column,
                    n_splits=args.n_splits,
                    group_size=args.gohari_group_size,
                    components_range=range(args.components_start, args.components_end),
                    max_iter_em=10,
                    random_state=args.random_state,
                    n_init=args.stepmix_n_init,
                    stepmix_max_iter=args.stepmix_max_iter,
                    debug=True,
                    results_file=str(folds_file),
                    resume=not args.force,
                    discretization=args.discretization,
                    n_bins=args.n_bins,
                    bin_strategy=args.bin_strategy,
                    quantile_method=args.quantile_method
                )
            else:
                result = cross_validate_langseth_accuracy(
                    csv_file=str(csv_file),
                    class_column=class_column,
                    n_splits=args.n_splits,
                    kappa=args.kappa,
                    max_iter=args.langseth_max_iter,
                    max_iter_em=args.langseth_em_iter,
                    random_state=args.random_state,
                    debug=True,
                    results_file=str(folds_file),
                    resume=not args.force,
                    discretization=args.discretization,
                    n_bins=args.n_bins,
                    bin_strategy=args.bin_strategy,
                    quantile_method=args.quantile_method
                )

            duration = time.monotonic() - started
            append_summary(summary_file, {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "base": base_name,
                "method": method,
                "discretization": args.discretization,
                "n_bins": args.n_bins if args.discretization == "kbins" else "",
                "bin_strategy": args.bin_strategy if args.discretization == "kbins" else "",
                "quantile_method": args.quantile_method if args.discretization == "kbins" else "",
                "status": "concluido",
                "experiment_id": result["experiment_id"],
                "accuracy_mean": result["accuracy_mean"],
                "accuracy_std": result["accuracy_std"],
                "accuracy_pooled": result["accuracy_pooled"],
                "macro_f1_mean": result.get("macro_f1_mean", ""),
                "balanced_accuracy_mean": result.get(
                    "balanced_accuracy_mean", ""
                ),
                "effective_bins_min": result.get("effective_bins_min", ""),
                "effective_bins_max": result.get("effective_bins_max", ""),
                "n_splits": result["n_splits"],
                "split_seed": result["split_random_state"],
                "duration_seconds": f"{duration:.2f}"
            })
            totals["skipped" if result["resumed"] else "completed"] += 1
            print(
                f"Concluído: {result['accuracy_mean']:.6f} "
                f"(DP {result['accuracy_std']:.6f}) | {duration / 60:.1f} min"
            )
        except Exception as error:
            duration = time.monotonic() - started
            totals["failed"] += 1
            append_summary(summary_file, {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "base": base_name,
                "method": method,
                "discretization": args.discretization,
                "n_bins": args.n_bins if args.discretization == "kbins" else "",
                "bin_strategy": args.bin_strategy if args.discretization == "kbins" else "",
                "quantile_method": args.quantile_method if args.discretization == "kbins" else "",
                "status": "erro",
                "n_splits": args.n_splits,
                "duration_seconds": f"{duration:.2f}",
                "message": f"{type(error).__name__}: {error}"
            })
            print(f"ERRO: {error}")
            traceback.print_exc()

    print(f"\nTotais: {totals}")
    return totals


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bases-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--pattern")
    parser.add_argument("--methods", nargs="+", choices=("gohari", "langseth"), default=("gohari", "langseth"))
    parser.add_argument("--n-splits", type=int, default=10)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--kappa", type=int, default=5)
    parser.add_argument("--langseth-max-iter", type=int, default=5)
    parser.add_argument("--langseth-em-iter", type=int, default=20)
    parser.add_argument("--gohari-group-size", type=int, default=6)
    parser.add_argument("--components-start", type=int, default=2)
    parser.add_argument("--components-end", type=int, default=4)
    parser.add_argument("--stepmix-n-init", type=int, default=5)
    parser.add_argument("--stepmix-max-iter", type=int, default=6000)
    parser.add_argument(
        "--discretization",
        choices=("legacy", "kbins"),
        default="legacy"
    )
    parser.add_argument("--n-bins", type=int, default=3)
    parser.add_argument(
        "--bin-strategy",
        choices=("quantile", "uniform", "kmeans"),
        default="quantile"
    )
    parser.add_argument(
        "--quantile-method",
        choices=(
            "inverted_cdf",
            "averaged_inverted_cdf",
            "closest_observation",
            "interpolated_inverted_cdf",
            "hazen",
            "weibull",
            "linear",
            "median_unbiased",
            "normal_unbiased"
        ),
        default="linear"
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--class-column")
    parser.add_argument("--include-numeric-variants", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    output_dir = resolve_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file = output_dir / f"execucao_cv_{args.n_splits}fold.log"
    with log_file.open("a", encoding="utf-8") as log:
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            print(f"Início: {datetime.now().isoformat(timespec='seconds')}")
            totals = run(args)
            print(f"Fim: {datetime.now().isoformat(timespec='seconds')}")
    return 1 if totals["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
