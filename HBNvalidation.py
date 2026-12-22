import os

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from HBNBuilder import fit_state_mappings, load_training_data
from HBNartifacts import atomic_csv, experiment_id
from HBNdiscretization import (
    fit_kbins_preprocessor,
    transform_dataframe_with_kbins
)
from HBNgohari import gohari_elbow_accuracy
from HBNpipeline import (
    learn_hnb_classifier,
    predict_hnb_model
)


LANGSETH_BOOTSTRAP_VERSION = "6_fixed_split_marginalize_unknown"
GOHARI_BOOTSTRAP_VERSION = "5_fixed_split_marginalize_unknown"
LANGSETH_CV_VERSION = "3_fixed_split_marginalize_unknown"
GOHARI_CV_VERSION = "4_best_initialization_diagnostics"


def _standard_stratified_folds(
    df: pd.DataFrame,
    class_column: str,
    n_splits: int,
    random_state: int
) -> tuple[list[tuple[np.ndarray, np.ndarray]], int]:
    """Cria folds para dados continuos, estratificados apenas pela classe."""
    if n_splits < 2:
        raise ValueError("n_splits deve ser pelo menos 2.")

    smallest_class = int(df[class_column].value_counts().min())
    if smallest_class < n_splits:
        raise ValueError(
            f"Validacao cruzada com {n_splits} folds impossivel: "
            f"a menor classe possui {smallest_class} amostras."
        )

    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )
    return list(splitter.split(df, df[class_column])), random_state


def _prepare_cross_validation_fold(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    class_column: str,
    discretization: str,
    n_bins: int,
    bin_strategy: str,
    quantile_method: str,
    random_state: int
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Prepara um fold sem usar informacao do conjunto de teste no ajuste."""
    if discretization == "legacy":
        return train_df, test_df, {}
    if discretization != "kbins":
        raise ValueError("discretization deve ser 'legacy' ou 'kbins'.")

    preprocessor = fit_kbins_preprocessor(
        train_df=train_df,
        class_column=class_column,
        n_bins=n_bins,
        strategy=bin_strategy,
        quantile_method=quantile_method,
        random_state=random_state
    )
    return (
        transform_dataframe_with_kbins(train_df, preprocessor),
        transform_dataframe_with_kbins(test_df, preprocessor),
        preprocessor.effective_bins
    )


def _cross_validation_version(
    base_version: str,
    discretization: str,
    n_bins: int,
    bin_strategy: str,
    quantile_method: str
) -> str:
    if discretization == "legacy":
        return base_version
    return (
        f"{base_version}_kbins_v1_{bin_strategy}_{n_bins}_"
        f"{quantile_method}"
    )


def _state_safe_holdout(df, class_column, test_size, random_state, max_attempts=200):
    """Nome legado: divisao fixa estratificada; nao procura seeds no teste."""
    if not 0 < test_size < 1:
        raise ValueError("test_size deve estar entre 0 e 1.")
    train_idx, test_idx = train_test_split(
        np.arange(len(df)), test_size=test_size, stratify=df[class_column],
        random_state=random_state)
    return (df.iloc[train_idx].reset_index(drop=True),
            df.iloc[test_idx].reset_index(drop=True), random_state)


def _state_safe_stratified_folds(df, class_column, n_splits, random_state, max_attempts=200):
    """Nome legado: folds fixos; atributos ineditos sao marginalizados na inferencia."""
    return _standard_stratified_folds(df, class_column, n_splits, random_state)


def _summarize_cross_validation(
    fold_results: pd.DataFrame,
    evaluation_version: str,
    split_random_state: int
) -> dict:
    total_correct = int(fold_results["Correct"].sum())
    total_test = int(fold_results["NTest"].sum())
    summary = {
        "protocol": "stratified_kfold",
        "evaluation_version": evaluation_version,
        "accuracy_mean": float(fold_results["Accuracy"].mean()),
        "accuracy_std": float(fold_results["Accuracy"].std(ddof=1)),
        "accuracy_pooled": float(total_correct / total_test),
        "n_splits": int(len(fold_results)),
        "n_test_total": total_test,
        "split_random_state": int(split_random_state),
        "fold_results": fold_results
    }
    if "MacroF1" in fold_results:
        summary["macro_f1_mean"] = float(fold_results["MacroF1"].mean())
    if "BalancedAccuracy" in fold_results:
        summary["balanced_accuracy_mean"] = float(
            fold_results["BalancedAccuracy"].mean()
        )
    if "EffectiveBinsMin" in fold_results:
        effective_min = pd.to_numeric(
            fold_results["EffectiveBinsMin"], errors="coerce"
        ).dropna()
        effective_max = pd.to_numeric(
            fold_results["EffectiveBinsMax"], errors="coerce"
        ).dropna()
        if not effective_min.empty:
            summary["effective_bins_min"] = int(effective_min.min())
            summary["effective_bins_max"] = int(effective_max.max())
    return summary


def _load_partial_cv_results(
    results_file: str | None,
    evaluation_version: str,
    n_splits: int,
    split_random_state: int,
    expected_experiment_id: str,
    folds: list
) -> pd.DataFrame:
    if results_file is None or not os.path.exists(results_file):
        return pd.DataFrame()

    existing = pd.read_csv(results_file)
    required = {
        "EvaluationVersion", "SplitSeed", "NSplits", "Fold",
        "Accuracy", "Correct", "NTrain", "NTest", "ExperimentID",
        "TrainIndices", "TestIndices"
    }
    if evaluation_version.startswith(GOHARI_CV_VERSION):
        required.update({"SelectedConvergenceConfirmed", "SelectedBestIterationsMax", "AnyCandidateAtLimit", "StepMixMaxIter"})
    if not required.issubset(existing.columns):
        raise ValueError(f"Arquivo parcial incompatível: {results_file}")
    if not (
        (existing["EvaluationVersion"] == evaluation_version).all()
        and (existing["SplitSeed"] == split_random_state).all()
        and (existing["NSplits"] == n_splits).all()
        and (existing["ExperimentID"] == expected_experiment_id).all()
    ):
        raise ValueError(
            "O arquivo parcial pertence a outra configuração de validação: "
            f"{results_file}. Use --force ou outro arquivo de saida."
        )
    fold_numbers = pd.to_numeric(existing["Fold"], errors="coerce")
    if (fold_numbers.isna().any() or (fold_numbers % 1 != 0).any()
            or not fold_numbers.between(1, n_splits).all()
            or fold_numbers.duplicated().any()):
        raise ValueError(f"Indices de folds invalidos: {results_file}")
    for row in existing.to_dict("records"):
        if evaluation_version.startswith(GOHARI_CV_VERSION):
            if (str(row["SelectedConvergenceConfirmed"]) not in {"True", "False"}
                    or str(row["AnyCandidateAtLimit"]) not in {"True", "False"}
                    or not 0 <= float(row["SelectedBestIterationsMax"]) <= float(row["StepMixMaxIter"])):
                raise ValueError(f"Diagnostico StepMix invalido no arquivo: {results_file}")
        train_idx, test_idx = folds[int(row["Fold"]) - 1]
        accuracy = float(row["Accuracy"])
        correct = float(row["Correct"])
        if (not np.isfinite(accuracy) or not 0 <= accuracy <= 1
                or not np.isfinite(correct) or correct % 1 != 0
                or not 0 <= correct <= len(test_idx)
                or float(row["NTrain"]) != len(train_idx)
                or float(row["NTest"]) != len(test_idx)
                or str(row["TrainIndices"]) != " ".join(map(str, train_idx))
                or str(row["TestIndices"]) != " ".join(map(str, test_idx))
                or not np.isclose(accuracy, correct / len(test_idx))):
            raise ValueError(f"Fold inconsistente no arquivo: {results_file}")
        for metric in ("MacroF1", "BalancedAccuracy"):
            if metric in row and not 0 <= float(row[metric]) <= 1:
                raise ValueError(f"Metrica invalida no arquivo: {results_file}")
    return existing


def _save_partial_cv_results(
    rows: list[dict],
    results_file: str | None
) -> None:
    if results_file is None:
        return
    output_dir = os.path.dirname(os.path.abspath(results_file))
    os.makedirs(output_dir, exist_ok=True)
    atomic_csv(pd.DataFrame(rows).sort_values("Fold"), results_file)


def _paired_bootstrap_results(
    y_true: pd.Series,
    y_pred: pd.Series,
    n_bootstrap: int,
    random_state: int
) -> pd.DataFrame:
    """Reamostra, em conjunto, cada par (classe real, predição)."""
    if n_bootstrap < 2:
        raise ValueError("n_bootstrap deve ser pelo menos 2.")

    true_values = np.asarray(y_true)
    pred_values = np.asarray(y_pred)
    rng = np.random.default_rng(random_state)
    all_indices = np.arange(len(true_values))
    accuracies = np.empty(n_bootstrap, dtype=float)

    for repetition in range(n_bootstrap):
        sampled = rng.choice(
            all_indices, size=len(all_indices), replace=True
        )
        accuracies[repetition] = np.mean(
            true_values[sampled] == pred_values[sampled]
        )

    return pd.DataFrame({
        "Bootstrap": np.arange(1, n_bootstrap + 1),
        "Accuracy": accuracies
    })


def _summarize_bootstrap(
    y_true: pd.Series,
    y_pred: pd.Series,
    bootstrap_results: pd.DataFrame,
    evaluation_version: str,
    test_size: float,
    split_random_state: int
) -> dict:
    return {
        "protocol": "bootstrap_holdout",
        "evaluation_version": evaluation_version,
        "accuracy_holdout": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        "accuracy_mean": float(bootstrap_results["Accuracy"].mean()),
        "accuracy_std": float(bootstrap_results["Accuracy"].std(ddof=1)),
        "n_bootstrap": int(len(bootstrap_results)),
        "test_size": float(test_size),
        "n_test": int(len(y_true)),
        "split_random_state": int(split_random_state),
        "bootstrap_results": bootstrap_results
    }


def _load_and_validate_data(csv_file, class_column):
    df = load_training_data(csv_file, class_column)
    smallest_class = int(df[class_column].value_counts().min())
    if smallest_class < 2:
        raise ValueError("Avaliacao estratificada requer pelo menos duas amostras por classe.")
    return df


def bootstrap_langseth_accuracy(
    csv_file: str,
    class_column: str = "class",
    kappa: int = 5,
    max_iter: int | None = None,
    max_iter_em: int = 20,
    test_size: float = 0.20,
    n_bootstrap: int = 1000,
    random_state: int = 42,
    debug: bool = True
) -> dict:
    """Treina Langseth uma vez no holdout e reamostra suas predições."""
    if n_bootstrap < 2:
        raise ValueError("n_bootstrap deve ser pelo menos 2.")
    df = _load_and_validate_data(csv_file, class_column)
    train_df, test_df, split_seed = _state_safe_holdout(
        df, class_column, test_size, random_state
    )

    train_file = train_df
    test_file = test_df
    if debug:
        print(
            f"[Langseth-bootstrap] Treino={len(train_df)} | "
            f"teste={len(test_df)} | repetições={n_bootstrap}"
        )
    model, _, _, _ = learn_hnb_classifier(
        csv_file=train_file,
        class_node=class_column,
        kappa=kappa,
        max_iter=max_iter,
        max_iter_em=max_iter_em,
        random_state=random_state,
        debug=False,
        progress_label="Langseth-bootstrap" if debug else None
    )
    y_true, y_pred = predict_hnb_model(
        model=model,
        csv_file=test_file,
        class_node=class_column,
        state_mappings=fit_state_mappings(train_df),
        require_all_rows=True,
        unknown_states="marginalize"
    )

    results = _paired_bootstrap_results(
        y_true, y_pred, n_bootstrap, random_state
    )
    return _summarize_bootstrap(
        y_true, y_pred, results, LANGSETH_BOOTSTRAP_VERSION,
        test_size, split_seed
    )


def bootstrap_gohari_accuracy(
    csv_file: str,
    class_column: str = "class",
    group_size: int = 2,
    components_range=range(2, 7),
    measurement: str = "categorical",
    max_iter_em: int = 10,
    test_size: float = 0.20,
    n_bootstrap: int = 1000,
    random_state: int = 42,
    n_init: int = 1,
    stepmix_max_iter: int = 1000,
    debug: bool = True
) -> dict:
    """Treina Gohari uma vez no holdout e reamostra suas predições."""
    if n_bootstrap < 2:
        raise ValueError("n_bootstrap deve ser pelo menos 2.")
    df = _load_and_validate_data(csv_file, class_column)
    train_df, test_df, split_seed = _state_safe_holdout(
        df, class_column, test_size, random_state
    )

    train_file = train_df
    test_file = test_df
    if debug:
        print(
            f"[Gohari-bootstrap] Treino={len(train_df)} | "
            f"teste={len(test_df)} | repetições={n_bootstrap}"
        )
    _, best_result, _ = gohari_elbow_accuracy(
        csv_file=train_file,
        class_column=class_column,
        group_size=group_size,
        components_range=components_range,
        measurement=measurement,
        max_iter_em=max_iter_em,
        random_state=random_state,
        n_init=n_init,
        stepmix_max_iter=stepmix_max_iter,
        debug=False,
        save_elbow_csv=False, retain_models=False
    )
    y_true, y_pred = predict_hnb_model(
        model=best_result["model"],
        csv_file=test_file,
        class_node=class_column,
        state_mappings=fit_state_mappings(train_df),
        require_all_rows=True,
        unknown_states="marginalize"
    )

    results = _paired_bootstrap_results(
        y_true, y_pred, n_bootstrap, random_state
    )
    summary = _summarize_bootstrap(
        y_true, y_pred, results, GOHARI_BOOTSTRAP_VERSION,
        test_size, split_seed
    )
    summary.update({
        "selected_n_components": int(best_result["n_components"]),
        "group_size": int(group_size),
        "stepmix_n_init": int(n_init),
        "stepmix_max_iter": int(stepmix_max_iter)
    })
    return summary


def cross_validate_langseth_accuracy(
    csv_file: str,
    class_column: str = "class",
    n_splits: int = 10,
    kappa: int = 5,
    max_iter: int = 5,
    max_iter_em: int = 20,
    random_state: int = 42,
    debug: bool = True,
    results_file: str | None = None,
    discretization: str = "legacy",
    n_bins: int = 3,
    bin_strategy: str = "quantile",
    quantile_method: str = "linear",
    resume: bool = True
) -> dict:
    """Retreina e avalia Langseth em cada fold estratificado."""
    df = _load_and_validate_data(csv_file, class_column)
    if discretization == "kbins":
        folds, split_seed = _standard_stratified_folds(
            df, class_column, n_splits, random_state
        )
    else:
        folds, split_seed = _state_safe_stratified_folds(
            df, class_column, n_splits, random_state
        )
    evaluation_version = _cross_validation_version(
        LANGSETH_CV_VERSION,
        discretization,
        n_bins,
        bin_strategy,
        quantile_method
    )
    run_id = experiment_id(
        csv_file, method="langseth", class_column=class_column,
        evaluation_version=evaluation_version, n_splits=n_splits,
        random_state=random_state, kappa=kappa, max_iter=max_iter,
        max_iter_em=max_iter_em
    )
    existing = _load_partial_cv_results(
        results_file, evaluation_version, n_splits, split_seed, run_id, folds
    ) if resume else pd.DataFrame()
    rows = existing.to_dict("records")
    completed_folds = set(existing["Fold"].astype(int)) if not existing.empty else set()


    for fold_number, (train_idx, test_idx) in enumerate(folds, start=1):
        if fold_number in completed_folds:
            if debug:
                print(f"[Langseth-CV] Fold {fold_number}/{n_splits} já concluído.")
            continue

        train_df = df.iloc[train_idx].reset_index(drop=True)
        test_df = df.iloc[test_idx].reset_index(drop=True)
        train_df, test_df, effective_bins = _prepare_cross_validation_fold(
            train_df=train_df,
            test_df=test_df,
            class_column=class_column,
            discretization=discretization,
            n_bins=n_bins,
            bin_strategy=bin_strategy,
            quantile_method=quantile_method,
            random_state=random_state
        )
        train_file = train_df
        test_file = test_df
        if debug:
            print(
                f"[Langseth-CV] Fold {fold_number}/{n_splits} | "
                f"treino={len(train_df)} | teste={len(test_df)}"
            )

        model, _, _, _ = learn_hnb_classifier(
            csv_file=train_file,
            class_node=class_column,
            kappa=kappa,
            max_iter=max_iter,
            max_iter_em=max_iter_em,
            random_state=random_state + fold_number,
            debug=False,
            progress_label=(
                f"Langseth-CV fold {fold_number}" if debug else None
            )
        )
        y_true, y_pred = predict_hnb_model(
            model=model,
            csv_file=test_file,
            class_node=class_column,
            state_mappings=fit_state_mappings(train_df),
            require_all_rows=True,
            unknown_states="marginalize"
        )
        correct = int(np.sum(np.asarray(y_true) == np.asarray(y_pred)))
        rows.append({
            "ClassColumn": class_column,
            "ExperimentID": run_id,
            "EvaluationVersion": evaluation_version,
            "Protocol": "stratified_kfold",
            "Discretization": discretization,
            "NBinsRequested": n_bins if discretization == "kbins" else "",
            "BinStrategy": bin_strategy if discretization == "kbins" else "",
            "QuantileMethod": quantile_method if discretization == "kbins" else "",
            "PreprocessingSeed": random_state if discretization == "kbins" else "",
            "SplitSeed": split_seed,
            "NSplits": n_splits,
            "Fold": fold_number,
            "Accuracy": float(correct / len(y_true)),
            "MacroF1": float(f1_score(y_true, y_pred, average="macro")),
            "BalancedAccuracy": float(
                balanced_accuracy_score(y_true, y_pred)
            ),
            "EffectiveBinsMin": min(effective_bins.values()) if effective_bins else "",
            "EffectiveBinsMax": max(effective_bins.values()) if effective_bins else "",
            "Correct": correct,
            "NTrain": len(train_df),
            "NTest": len(test_df),
            "TrainIndices": " ".join(map(str, train_idx.tolist())),
            "TestIndices": " ".join(map(str, test_idx.tolist())),
            "Kappa": kappa,
            "MaxIter": max_iter,
            "EMIter": max_iter_em
        })
        _save_partial_cv_results(rows, results_file)

    fold_results = pd.DataFrame(rows).sort_values("Fold").reset_index(drop=True)
    if len(fold_results) != n_splits:
        raise ValueError(
            f"Esperava {n_splits} resultados Langseth, encontrei {len(fold_results)}."
        )
    summary = _summarize_cross_validation(
        fold_results, evaluation_version, split_seed
    )
    summary.update(experiment_id=run_id, resumed=len(existing) == n_splits)
    return summary


def cross_validate_gohari_accuracy(
    csv_file: str,
    class_column: str = "class",
    n_splits: int = 10,
    group_size: int = 6,
    components_range=range(2, 4),
    measurement: str = "categorical",
    max_iter_em: int = 10,
    random_state: int = 42,
    n_init: int = 5,
    stepmix_max_iter: int = 1000,
    debug: bool = True,
    results_file: str | None = None,
    discretization: str = "legacy",
    n_bins: int = 3,
    bin_strategy: str = "quantile",
    quantile_method: str = "linear",
    resume: bool = True
) -> dict:
    """Retreina e avalia Gohari em cada fold estratificado."""
    df = _load_and_validate_data(csv_file, class_column)
    if discretization == "kbins":
        folds, split_seed = _standard_stratified_folds(
            df, class_column, n_splits, random_state
        )
    else:
        folds, split_seed = _state_safe_stratified_folds(
            df, class_column, n_splits, random_state
        )
    evaluation_version = _cross_validation_version(
        GOHARI_CV_VERSION,
        discretization,
        n_bins,
        bin_strategy,
        quantile_method
    )
    components_range = tuple(components_range)
    run_id = experiment_id(
        csv_file, method="gohari", class_column=class_column,
        evaluation_version=evaluation_version, n_splits=n_splits,
        random_state=random_state, group_size=group_size,
        components_range=components_range, measurement=measurement,
        max_iter_em=max_iter_em, n_init=n_init, stepmix_max_iter=stepmix_max_iter
    )
    existing = _load_partial_cv_results(
        results_file, evaluation_version, n_splits, split_seed, run_id, folds
    ) if resume else pd.DataFrame()
    rows = existing.to_dict("records")
    completed_folds = set(existing["Fold"].astype(int)) if not existing.empty else set()


    for fold_number, (train_idx, test_idx) in enumerate(folds, start=1):
        if fold_number in completed_folds:
            if debug:
                print(f"[Gohari-CV] Fold {fold_number}/{n_splits} já concluído.")
            continue

        train_df = df.iloc[train_idx].reset_index(drop=True)
        test_df = df.iloc[test_idx].reset_index(drop=True)
        train_df, test_df, effective_bins = _prepare_cross_validation_fold(
            train_df=train_df,
            test_df=test_df,
            class_column=class_column,
            discretization=discretization,
            n_bins=n_bins,
            bin_strategy=bin_strategy,
            quantile_method=quantile_method,
            random_state=random_state
        )
        train_file = train_df
        test_file = test_df
        if debug:
            print(
                f"[Gohari-CV] Fold {fold_number}/{n_splits} | "
                f"treino={len(train_df)} | teste={len(test_df)}"
            )

        _, best_result, candidate_summary = gohari_elbow_accuracy(
            csv_file=train_file,
            class_column=class_column,
            group_size=group_size,
            components_range=components_range,
            measurement=measurement,
            max_iter_em=max_iter_em,
            random_state=random_state + fold_number,
            n_init=n_init,
            stepmix_max_iter=stepmix_max_iter,
            debug=False,
            save_elbow_csv=False, retain_models=False
        )
        y_true, y_pred = predict_hnb_model(
            model=best_result["model"],
            csv_file=test_file,
            class_node=class_column,
            state_mappings=fit_state_mappings(train_df),
            require_all_rows=True,
            unknown_states="marginalize"
        )
        correct = int(np.sum(np.asarray(y_true) == np.asarray(y_pred)))
        rows.append({
            "ClassColumn": class_column,
            "ExperimentID": run_id,
            "EvaluationVersion": evaluation_version,
            "Protocol": "stratified_kfold",
            "Discretization": discretization,
            "NBinsRequested": n_bins if discretization == "kbins" else "",
            "BinStrategy": bin_strategy if discretization == "kbins" else "",
            "QuantileMethod": quantile_method if discretization == "kbins" else "",
            "PreprocessingSeed": random_state if discretization == "kbins" else "",
            "SplitSeed": split_seed,
            "NSplits": n_splits,
            "Fold": fold_number,
            "Accuracy": float(correct / len(y_true)),
            "MacroF1": float(f1_score(y_true, y_pred, average="macro")),
            "BalancedAccuracy": float(
                balanced_accuracy_score(y_true, y_pred)
            ),
            "EffectiveBinsMin": min(effective_bins.values()) if effective_bins else "",
            "EffectiveBinsMax": max(effective_bins.values()) if effective_bins else "",
            "Correct": correct,
            "NTrain": len(train_df),
            "NTest": len(test_df),
            "TrainIndices": " ".join(map(str, train_idx.tolist())),
            "TestIndices": " ".join(map(str, test_idx.tolist())),
            "GroupSize": group_size,
            "ComponentsStart": min(components_range),
            "ComponentsEndExclusive": max(components_range) + 1,
            "SelectedNComponents": int(best_result["n_components"]),
            "SelectedConvergenceConfirmed": all(d["convergence_confirmed"] for d in best_result["stepmix_diagnostics"]),
            "SelectedBestIterationsMax": max((d["iterations"] for d in best_result["stepmix_diagnostics"]), default=0),
            "AnyCandidateAtLimit": bool(candidate_summary["best_at_limit"].fillna(False).any()),
            "EMIter": max_iter_em,
            "StepMixNInit": n_init,
            "StepMixMaxIter": stepmix_max_iter
        })
        _save_partial_cv_results(rows, results_file)

    fold_results = pd.DataFrame(rows).sort_values("Fold").reset_index(drop=True)
    if len(fold_results) != n_splits:
        raise ValueError(
            f"Esperava {n_splits} resultados Gohari, encontrei {len(fold_results)}."
        )
    summary = _summarize_cross_validation(
        fold_results, evaluation_version, split_seed
    )
    summary["selected_components_by_fold"] = fold_results[
        "SelectedNComponents"
    ].astype(int).tolist()
    summary.update(experiment_id=run_id, resumed=len(existing) == n_splits)
    return summary
