"""Discretizacao de atributos numericos para os modelos HBN."""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer

from HBNBuilder import drop_non_feature_columns


@dataclass
class FittedKBinsPreprocessor:
    """Pre-processador ajustado somente com os dados de treino."""

    feature_columns: tuple[str, ...]
    pipeline: Pipeline

    @property
    def effective_bins(self) -> dict[str, int]:
        discretizer = self.pipeline.named_steps["discretizer"]
        return {
            column: int(n_bins)
            for column, n_bins in zip(
                self.feature_columns,
                discretizer.n_bins_,
                strict=True
            )
        }

    @property
    def bin_edges(self) -> dict[str, list[float]]:
        discretizer = self.pipeline.named_steps["discretizer"]
        return {
            column: edges.tolist()
            for column, edges in zip(
                self.feature_columns,
                discretizer.bin_edges_,
                strict=True
            )
        }


def fit_kbins_preprocessor(
    train_df: pd.DataFrame,
    class_column: str,
    n_bins: int = 3,
    strategy: str = "quantile",
    quantile_method: str = "linear",
    random_state: int = 42
) -> FittedKBinsPreprocessor:
    """Ajusta imputacao e KBins usando exclusivamente o conjunto de treino."""
    if class_column not in train_df.columns:
        raise ValueError(f"Coluna de classe '{class_column}' nao encontrada.")
    if n_bins < 2:
        raise ValueError("n_bins deve ser pelo menos 2.")
    if strategy not in {"quantile", "uniform", "kmeans"}:
        raise ValueError(
            "strategy deve ser 'quantile', 'uniform' ou 'kmeans'."
        )

    usable = drop_non_feature_columns(train_df)
    feature_columns = tuple(
        column for column in usable.columns if column != class_column
    )
    if not feature_columns:
        raise ValueError("Nenhum atributo preditivo foi encontrado.")

    features = usable.loc[:, feature_columns]
    non_numeric = features.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        raise ValueError(
            "KBinsDiscretizer requer as features numericas originais. "
            "Colunas nao numericas encontradas: "
            f"{non_numeric}"
        )

    empty_columns = features.columns[features.notna().sum() == 0].tolist()
    if empty_columns:
        raise ValueError(
            "Nao e possivel discretizar colunas inteiramente vazias: "
            f"{empty_columns}"
        )

    finite_values = features.to_numpy(dtype=float, copy=True)
    if np.isinf(finite_values).any():
        raise ValueError("As features contem valores infinitos.")

    unique_counts = features.nunique(dropna=True)
    if bool((unique_counts <= n_bins).all()):
        warnings.warn(
            "Todas as features possuem poucos valores distintos e podem ja "
            "estar discretizadas. O KBins sera aplicado mesmo assim, pois "
            "a entrada e numerica. "
            f"todas as features possuem no maximo {n_bins} valores distintos. "
            "Considere essa caracteristica ao comparar os resultados.",
            RuntimeWarning,
            stacklevel=2
        )

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        (
            "discretizer",
            KBinsDiscretizer(
                n_bins=n_bins,
                encode="ordinal",
                strategy=strategy,
                quantile_method=quantile_method,
                subsample=None,
                random_state=random_state
            )
        )
    ])
    pipeline.fit(features)
    return FittedKBinsPreprocessor(feature_columns, pipeline)


def transform_dataframe_with_kbins(
    df: pd.DataFrame,
    preprocessor: FittedKBinsPreprocessor
) -> pd.DataFrame:
    """Aplica o pre-processador ajustado, preservando classe e identificadores."""
    missing_columns = [
        column
        for column in preprocessor.feature_columns
        if column not in df.columns
    ]
    if missing_columns:
        raise ValueError(
            "Colunas esperadas pelo discretizador nao foram encontradas: "
            f"{missing_columns}"
        )

    transformed = preprocessor.pipeline.transform(
        df.loc[:, preprocessor.feature_columns]
    ).astype(int)

    encoded = pd.DataFrame(transformed, index=df.index, columns=preprocessor.feature_columns)
    metadata = df.drop(columns=list(preprocessor.feature_columns))
    return pd.concat([metadata, encoded], axis=1).loc[:, df.columns]
