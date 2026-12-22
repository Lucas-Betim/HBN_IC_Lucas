import pandas as pd
import numpy as np
from itertools import product

from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import ExpectationMaximization

from HBNBuilder import encode_dataframe_for_pgmpy


class VectorizedExpectationMaximization(ExpectationMaximization):
    """Mesmo EM do pgmpy 1.0.0, com calculo vetorizado dos pesos da etapa E.

    Inicializacao, M-step, tolerancia, seed e convergencia continuam no pgmpy.
    O piso de 1e-10 por fator e a ordem das combinacoes preservam a referencia.
    """

    def _parallel_compute_weights(self, data_unique, latent_card, n_counts, offset, batch_size):
        combinations = np.array(list(product(*[range(card) for card in latent_card.values()])), dtype=int)
        count = len(combinations)
        # Limita os temporarios por bloco; o resultado completo ainda e o exigido pelo M-step.
        rows_per_block = max(1, 65536 // count)
        frames = []
        end = min(offset + batch_size, len(data_unique))
        for start in range(offset, end, rows_per_block):
            observed = data_unique.iloc[start:min(start + rows_per_block, end)]
            expanded = observed.iloc[np.repeat(np.arange(len(observed)), count)].reset_index(drop=True)
            for index, node in enumerate(latent_card):
                expanded[node] = np.tile(combinations[:, index], len(observed))
            likelihood = np.zeros(len(expanded))
            for cpd in self.model_copy.cpds:
                positions = []
                for node in cpd.variables:
                    mapped = expanded[node].map(cpd.name_to_no[node])
                    if mapped.isna().any():
                        # Preserva tambem a semantica alternativa de indices de get_value.
                        return super()._parallel_compute_weights(data_unique, latent_card, n_counts, offset, batch_size)
                    positions.append(mapped.to_numpy(dtype=int))
                likelihood += np.log(np.maximum(np.asarray(cpd.values)[tuple(positions)], 1e-10))
            scores = likelihood.reshape(len(observed), count)
            # A constante por observacao cancela na normalizacao e evita underflow.
            weights = np.exp(scores - scores.max(axis=1, keepdims=True))
            multiplicities = np.array([n_counts[tuple(row)] for row in observed.itertuples(index=False, name=None)])
            expanded["_weight"] = (weights / weights.sum(axis=1, keepdims=True) * multiplicities[:, None]).ravel()
            frames.append(expanded)
        return pd.concat(frames, copy=False)


# ============================================================
# classe ParameterLearner
# ============================================================


class ParameterLearner:
    """
    Implementa EM:
      - recebe um nome de arquivo CSV + uma rede bayesiana
      - faz uso da Parte 2 (carregar + encode)
      - executa Parte 5 (treinar CPDs via EM)
    """

    def __init__(self, debug: bool = True):
        self.debug = debug

    def EM(self, file: str, bn: DiscreteBayesianNetwork, latent_nodes: list[str],
           latent_cardinality: int = 2, fillna_mode: bool = True, data: pd.DataFrame | None = None, **kwargs):

        # Parte 2: carregar + encode
        if data is None:
            df_raw = pd.read_csv(file)
            df_raw.columns = df_raw.columns.str.strip()
            df_encoded = encode_dataframe_for_pgmpy(df_raw)
        else:
            df_encoded = data.copy()

        # Parte 5: tratamento de NaN
        if fillna_mode:
            for col in df_encoded.columns:
                if df_encoded[col].isnull().any():
                    mode_val = df_encoded[col].mode().iloc[0]
                    df_encoded[col] = df_encoded[col].fillna(mode_val)

        df_final = df_encoded.astype(int)
        

        if self.debug:
            print("[ParameterLearner] Rodando EM...")
            print("  Linhas:", len(df_final),
                  "| Colunas:", list(df_final.columns))

        # ``state_names`` pode incluir estados observados que não aparecem
        # no subconjunto atual, mas existem no treino completo da dobra.
        state_names = kwargs.pop("state_names", None)
        backend = kwargs.pop("em_backend", "vectorized")
        if backend not in {"vectorized", "reference"}:
            raise ValueError("em_backend deve ser 'vectorized' ou 'reference'.")
        estimator_class = VectorizedExpectationMaximization if backend == "vectorized" else ExpectationMaximization
        estimator = estimator_class(
            bn,
            df_final,
            state_names=state_names
        )

        # cardinalidades dos latentes
        latents = {}
        for node in sorted(latent_nodes):
            if node not in bn.nodes():
                raise ValueError(f"Nó latente '{node}' não existe na rede.")
            cpd_node = bn.get_cpds(node)
            if cpd_node is not None:
                latents[node] = int(cpd_node.variable_card)
            else:
                latents[node] = latent_cardinality

        params = {
            "latent_card": latents,
            "n_jobs": 1,
            "atol": 0.001,
            "max_iter": 20,
            "seed": 42,
            "show_progress": self.debug
        }
        params.update(kwargs)

        estimated_cpds = estimator.get_parameters(**params)

        # Atualiza CPDs do modelo
        bn.remove_cpds(*bn.cpds)
        bn.add_cpds(*estimated_cpds)

        if self.debug:
            print("[ParameterLearner] EM concluído.")
            print("  CPDs:", [cpd.variable for cpd in bn.cpds])

        return bn, df_final
