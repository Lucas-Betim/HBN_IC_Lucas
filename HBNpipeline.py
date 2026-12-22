import copy
import numpy as np
import pandas as pd
from pgmpy.inference import VariableElimination
from pgmpy.estimators import MaximumLikelihoodEstimator
from scipy.special import logsumexp

from HNB import HNB
from HBNLearner import ParameterLearner
from HBNalgorithm import (
    create_overlapping_subsets,
    select_candidate_latent_variable_v2,
    get_max_latent_cardinality
)
from HBNstatecollapse import (
    collapse_latent_states_by_mdl,
    infer_latent_state_indices
)
from HBNBuilder import (
    transform_dataframe_with_state_mappings
)


def _cpd_state_positions(cpd, variable: str) -> dict:
    """Mapeia os nomes de estado de uma CPD para seus indices internos."""
    state_names = getattr(cpd, "state_names", {}).get(variable)
    if state_names is None:
        state_names = range(int(cpd.get_cardinality([variable])[variable]))
    return {state: index for index, state in enumerate(state_names)}


def _predict_latent_tree_class(model, X: pd.DataFrame, class_node: str):
    """Prediz em HNBs classe -> latente -> atributos sem fator conjunto."""
    model_nodes = set(model.nodes())
    observed_nodes = set(X.columns)
    hidden_nodes = model_nodes - observed_nodes - {class_node}

    if model.get_parents(class_node):
        return None

    for hidden in hidden_nodes:
        if model.get_parents(hidden) != [class_node]:
            return None

    observed_parents = {}
    for observed in X.columns:
        parents = model.get_parents(observed)
        if len(parents) != 1 or parents[0] not in hidden_nodes | {class_node}:
            return None
        observed_parents[observed] = parents[0]

    class_cpd = model.get_cpds(class_node)
    if class_cpd is None:
        return None

    class_states = list(
        getattr(class_cpd, "state_names", {}).get(
            class_node,
            range(int(class_cpd.variable_card))
        )
    )
    class_probabilities = np.asarray(class_cpd.values, dtype=float).reshape(-1)
    if len(class_probabilities) != len(class_states):
        return None

    direct_attributes = [
        column
        for column, parent in observed_parents.items()
        if parent == class_node
    ]
    attributes_by_hidden = {
        hidden: [
            column
            for column, parent in observed_parents.items()
            if parent == hidden
        ]
        for hidden in sorted(hidden_nodes)
    }

    observed_cpds = {}
    observed_state_positions = {}
    for column in X.columns:
        cpd = model.get_cpds(column)
        if cpd is None or len(cpd.variables) != 2:
            return None
        observed_cpds[column] = np.asarray(cpd.values, dtype=float)
        observed_state_positions[column] = _cpd_state_positions(cpd, column)

    hidden_cpds = {}
    for hidden in hidden_nodes:
        cpd = model.get_cpds(hidden)
        if cpd is None or len(cpd.variables) != 2:
            return None
        hidden_cpds[hidden] = np.asarray(cpd.values, dtype=float)

    tiny = np.finfo(float).tiny
    with np.errstate(divide="ignore"):
        log_observed_cpds = {column: np.log(values) for column, values in observed_cpds.items()}
        log_hidden_cpds = {hidden: np.log(values) for hidden, values in hidden_cpds.items()}
    predictions = []
    cache = {}

    for row in X.itertuples(index=False, name=None):
        if row not in cache:
            values = dict(zip(X.columns, row, strict=True))
            log_scores = np.log(np.maximum(class_probabilities, tiny))

            for column in direct_attributes:
                state_index = observed_state_positions[column][values[column]]
                likelihood = observed_cpds[column][state_index, :]
                log_scores += np.log(np.maximum(likelihood, tiny))

            for hidden, columns in attributes_by_hidden.items():
                log_likelihood_by_hidden_state = np.zeros(
                    hidden_cpds[hidden].shape[0], dtype=float
                )
                for column in columns:
                    state_index = observed_state_positions[column][values[column]]
                    log_likelihood_by_hidden_state += log_observed_cpds[column][state_index, :]

                marginalized = logsumexp(
                    log_likelihood_by_hidden_state[:, None]
                    + log_hidden_cpds[hidden], axis=0
                )
                # Preserva a politica anterior para probabilidades exatamente zero;
                # probabilidades positivas muito pequenas permanecem em log.
                log_scores += np.where(np.isneginf(marginalized), np.log(tiny), marginalized)

            cache[row] = class_states[int(np.argmax(log_scores))]

        predictions.append(cache[row])

    return predictions

# =========================
# Setup comum
# =========================


def _predict_tree_class(model, X, class_node):
    """Sum-product em log para arvores enraizadas na classe, inclusive latentes aninhadas.

    Mantem a inferencia generica em DAGs com multiplos pais e em empates numericos.
    A rotina estrela anterior continua prioritaria, preservando sua politica de zeros.
    """
    nodes = list(model.nodes())
    if class_node not in nodes or model.get_parents(class_node):
        return None
    if any(len(model.get_parents(node)) != 1 for node in nodes if node != class_node):
        return None
    children = {node: list(model.get_children(node)) for node in nodes}
    order = [class_node]
    for node in order:
        order.extend(children[node])
    if len(order) != len(nodes):
        return None
    logs, positions, cards = {}, {}, {}
    with np.errstate(divide="ignore"):
        for node in nodes:
            cpd = model.get_cpds(node)
            expected = [node] + model.get_parents(node)
            if cpd is None or cpd.variables != expected:
                return None
            logs[node] = np.log(np.asarray(cpd.values, dtype=float).reshape(cpd.variable_card, -1))
            positions[node] = _cpd_state_positions(cpd, node)
            cards[node] = cpd.variable_card
    class_states = list(positions[class_node])
    cache, predictions = {}, []
    inference = None
    for row in X.itertuples(index=False, name=None):
        key = tuple(None if pd.isna(value) else value for value in row)
        if key not in cache:
            evidence = {node: value for node, value in zip(X.columns, key) if value is not None}
            messages = {}
            for node in reversed(order[1:]):
                if node in evidence and evidence[node] not in positions[node]:
                    return None
                if not children[node]:
                    messages[node] = (logs[node][positions[node][evidence[node]], :]
                                      if node in evidence else np.zeros(logs[node].shape[1]))
                    continue
                terms = np.zeros(cards[node])
                for child in children[node]:
                    terms += messages[child]
                if node in evidence:
                    state = positions[node][evidence[node]]
                    terms[np.arange(cards[node]) != state] = -np.inf
                messages[node] = logsumexp(logs[node] + terms[:, None], axis=0)
            scores = logs[class_node][:, 0].copy()
            for child in children[class_node]:
                scores += messages[child]
            # Reproduz a decisao da referencia em evidencias impossiveis ou quase empatadas.
            best = scores.max()
            if not np.isfinite(best) or np.count_nonzero(np.isclose(scores, best, rtol=0, atol=1e-12)) > 1:
                if inference is None:
                    inference = VariableElimination(model)
                distribution = inference.query(variables=[class_node], evidence=evidence, show_progress=False)
                cache[key] = distribution.state_names[class_node][int(np.argmax(distribution.values))]
            else:
                cache[key] = class_states[int(np.argmax(scores))]
        predictions.append(cache[key])
    return predictions


def build_and_train(csv_file: str):
    """
    Pipeline padrão:
      1) cria NB a partir do CSV
      2) insere latente HL1 entre class e [precip,temp,wind]
      3) treina parâmetros via EM
    """
    hnb = HNB()
    _df_encoded = hnb.create_network_topology_from_data(
        csv_file, class_column="class", debug=False)

    hnb.change_bn_topology(
        "class", ["precip", "temp", "wind"], "HL1", debug=False)

    learner = ParameterLearner(debug=False)
    hnb_trained, _df_final = learner.EM(
        csv_file, hnb, latent_nodes=["HL1"]
    )

    return hnb_trained, _df_final


def predict_hnb_model(
    model,
    csv_file: str,
    class_node: str = "class",
    state_mappings: dict | None = None,
    require_all_rows: bool = False,
    encoded: bool = False,
    unknown_states: str = "error"
) -> tuple[pd.Series, pd.Series]:
    """
    Retorna as classes reais e preditas nas linhas válidas do CSV.

    Versão robusta:
    - codifica o CSV;
    - remove colunas que não existem no modelo;
    - remove linhas com estados não vistos pelo modelo;
    - evita erro de índice do pgmpy em variáveis com muitos estados;
    - infere somente a classe, sem tentar prever todos os nós latentes.
    """

    if unknown_states not in {"error", "marginalize"}:
        raise ValueError("unknown_states deve ser 'error' ou 'marginalize'.")
    df_raw = csv_file.copy() if isinstance(csv_file, pd.DataFrame) else pd.read_csv(csv_file)
    df_raw.columns = df_raw.columns.str.strip()

    preprocessor = getattr(model, "preprocessor", None)
    if preprocessor is not None and not encoded:
        from HBNdiscretization import transform_dataframe_with_kbins
        df_raw = transform_dataframe_with_kbins(df_raw, preprocessor)
    if state_mappings is None and not encoded:
        state_mappings = getattr(model, "state_mappings", None)
    if state_mappings is None and not encoded:
        raise ValueError(
            "Informe os mapeamentos do treino ou carregue o bundle do modelo."
        )
    df_encoded = df_raw if encoded else transform_dataframe_with_state_mappings(df_raw, state_mappings)

    if class_node not in df_encoded.columns:
        raise ValueError(f"Coluna de classe '{class_node}' não encontrada.")

    X = df_encoded.drop(columns=[class_node])
    y_true = df_encoded[class_node]

    model_nodes = set(model.nodes())

    missing = model_nodes - set(getattr(model, "latents", set())) - {class_node} - set(X.columns)
    if missing:
        raise ValueError(f"Atributos esperados ausentes: {sorted(missing)}")
    X = X[
        [
            col for col in X.columns
            if col in model_nodes
        ]
    ]

    valid_mask = y_true.notnull()
    if unknown_states == "error":
        valid_mask &= X.notnull().all(axis=1)

    for col in X.columns:
        cpd = model.get_cpds(col)

        if cpd is None:
            continue

        max_valid_state = int(cpd.variable_card) - 1

        valid_mask &= X[col].between(0, max_valid_state) | (
            X[col].isna() if unknown_states == "marginalize" else False)

    X_valid = X[valid_mask].copy()
    y_valid = y_true[valid_mask].copy().astype(int)

    if len(X_valid) == 0:
        raise ValueError(
            "Nenhuma linha válida para predição. "
            "Possivelmente há estados no CSV que não aparecem no modelo treinado."
        )

    if require_all_rows and len(X_valid) < len(X):
        raise ValueError(
            f"A avaliação descartaria {len(X) - len(X_valid)} de "
            f"{len(X)} linhas por conter estados não vistos no treino. "
            "A acurácia não foi calculada para evitar um resultado enviesado."
        )

    predicted_values = None if X_valid.isna().any().any() else _predict_latent_tree_class(
        model=model,
        X=X_valid,
        class_node=class_node
    )

    if predicted_values is None:
        predicted_values = _predict_tree_class(model, X_valid, class_node)

    if predicted_values is None:
        inference = VariableElimination(model)
        prediction_cache = {}
        predicted_values = []

        for row in X_valid.itertuples(index=False, name=None):
            key = tuple(None if pd.isna(value) else int(value) for value in row)
            if key not in prediction_cache:
                evidence = {
                    column: int(value)
                    for column, value in zip(X_valid.columns, row, strict=True)
                    if pd.notna(value)
                }
                class_distribution = inference.query(
                    variables=[class_node],
                    evidence=evidence,
                    show_progress=False
                )
                class_states = class_distribution.state_names[class_node]
                prediction_cache[key] = class_states[
                    int(np.argmax(class_distribution.values))
                ]
            predicted_values.append(prediction_cache[key])

    y_pred = pd.Series(
        predicted_values,
        index=X_valid.index,
        name=class_node,
        dtype=y_valid.dtype
    )

    if len(X_valid) < len(X):
        print(
            f"[score] Aviso: {len(X) - len(X_valid)} linhas ignoradas "
            f"por conterem estados não vistos pelo modelo."
        )

    return (
        y_valid.reset_index(drop=True),
        y_pred.reset_index(drop=True)
    )


def score_hnb_model_accuracy(
    model,
    csv_file: str,
    class_node: str = "class",
    state_mappings: dict | None = None,
    require_all_rows: bool = False,
    encoded: bool = False
) -> float:
    """Calcula a acurácia usando as predições válidas do modelo."""

    y_true, y_pred = predict_hnb_model(
        model=model,
        csv_file=csv_file,
        class_node=class_node,
        state_mappings=state_mappings,
        require_all_rows=require_all_rows,
        encoded=encoded
    )
    return float((y_pred.values == y_true.values).mean())


def get_candidate_latents_from_original_nb(csv_file: str):
    """
    Roda:
      - 3.1: seleção de candidato
      - construção da latente com cardinalidade máxima
      - 3.2: colapso por Delta MDL
    """

    hnb = HNB()
    df_encoded = hnb.create_network_topology_from_data(
        csv_file,
        class_column="class",
        debug=False
    )

    subsets, subset_indices = create_overlapping_subsets(
        df_encoded.fillna(0).astype(int),
        kappa=5,
        random_state=42,
        debug=False
    )

    candidate_latents = []

    for i, subset in enumerate(subsets, start=1):
        cand = select_candidate_latent_variable_v2(
            hnb,
            subset,
            class_node="class",
            debug=False
        )

        if cand is None:
            continue

        (
            hbn_reduced,
            df_with_latent,
            initial_cardinality,
            final_cardinality,
            collapse_history
        ) = build_candidate_model_with_max_latent(
            current_model=hnb,
            csv_file=csv_file,
            candidate=cand,
            df_subset=subset,
            class_node="class"
        )

        score = score_hnb_model_accuracy(
            model=hbn_reduced,
            csv_file=csv_file,
            class_node="class"
        )

        cand["subset_id"] = i
        cand["initial_cardinality"] = int(initial_cardinality)
        cand["latent_cardinality"] = int(final_cardinality)
        cand["collapse_history"] = collapse_history
        cand["model"] = hbn_reduced
        cand["score"] = score

        candidate_latents.append(cand)

    if len(candidate_latents) == 0:
        return [], None

    best_candidate = max(
        candidate_latents,
        key=lambda cand: cand["score"]
    )

    return candidate_latents, best_candidate


def build_candidate_model_with_max_latent(
    current_model: HNB,
    csv_file: str,
    candidate: dict,
    df_subset,
    class_node: str = "class",
    max_iter_em: int = 20,
    observed_state_names: dict | None = None,
    latent_state_spaces: dict[str, list] | None = None,
    random_state: int = 42
):
    """
    Passo 3.a.iii do artigo:
    define H(i) incluindo L(i) no modelo atual Hk.

    Fluxo:
      1) recebe Hk
      2) copia Hk para formar H(i)
      3) calcula cardinalidade máxima inicial de L(i)
      4) insere L(i) em H(i)
      5) treina parâmetros via EM no subconjunto, preservando todos os
         estados observados no treino completo da dobra
      6) colapsa estados via Delta MDL
      7) retorna H(i) final
    """

    # H(i) começa como uma cópia de Hk
    h_i = copy.deepcopy(current_model)

    # Garante que as latentes já existentes em Hk sejam preservadas
    if hasattr(current_model, "latents"):
        h_i.latents = set(current_model.latents)

    pair = candidate["pair"]
    latent_name = candidate["latent_name"]

    if latent_state_spaces is None:
        latent_cardinality = get_max_latent_cardinality(
            df_subset=df_subset,
            child_vars=pair
        )
    else:
        latent_cardinality = 1
        for child in pair:
            latent_cardinality *= len(latent_state_spaces[child])

    # 3.a.iii: define H(i) incluindo L(i) em Hk
    h_i.change_bn_topology(
        fromnode=class_node,
        toList=list(pair),
        hnode=latent_name,
        hnode_cardinality=latent_cardinality,
        debug=False
    )

    learner = ParameterLearner(debug=False)

    all_latents = sorted(h_i.latents)

    h_i_trained, df_final = learner.EM(
        csv_file,
        h_i,
        latent_nodes=all_latents,
        latent_cardinality=latent_cardinality,
        data=df_subset,
        state_names=observed_state_names,
        max_iter=max_iter_em,
        seed=random_state
    )

    # Os indices da combinacao cartesiana nao sao os rotulos aprendidos pelo EM.
    df_with_latent = df_subset.copy()
    df_with_latent[latent_name] = infer_latent_state_indices(
        h_i_trained, df_subset, latent_name
    )

    h_i_reduced, collapse_history = collapse_latent_states_by_mdl(
        model=h_i_trained,
        df_with_latent=df_with_latent,
        latent_node=latent_name,
        class_var=class_node,
        debug=False
    )

    final_cardinality = h_i_reduced.get_cpds(
        latent_name
    ).variable_card

    return (
        h_i_reduced,
        df_with_latent,
        latent_cardinality,
        final_cardinality,
        collapse_history
    )


def learn_hnb_classifier(
    csv_file: str,
    class_node: str = "class",
    kappa: int = 5,
    max_iter: int | None = None,
    max_iter_em: int = 20,
    debug: bool = True,
    progress_label: str | None = None,
    random_state: int = 42
):
    """
    Implementa o loop principal do Algoritmo 3:

      H0 = NB inicial

      Para k:
        1) cria subsets D(i)
        2) gera candidatos H(i)
        3) escolhe H' = arg max Score(H(i) | DN)
        4) se Score(H') > Score(Hk), aceita H'
        5) senão, para

    Retorna:
      - melhor modelo final Hk
      - histórico das iterações
    """

    if kappa < 2 or max_iter_em < 1 or (max_iter is not None and max_iter < 0):
        raise ValueError("kappa >= 2, max_iter >= 0 e max_iter_em >= 1 sao obrigatorios.")
    # H0: modelo NB inicial
    current_model = HNB()
    df_encoded = current_model.create_network_topology_from_data(
        csv_file,
        class_column=class_node,
        debug=False
    )
    current_df = df_encoded.fillna(0).astype(int).copy()
    cpds = MaximumLikelihoodEstimator(current_model, df_encoded).get_parameters(n_jobs=1)
    current_model.remove_cpds(*current_model.cpds)
    current_model.add_cpds(*cpds)
    current_model.random_state = random_state
    observed_state_names = {
        col: sorted(df_encoded[col].dropna().unique().tolist())
        for col in df_encoded.columns
    }

    current_score = score_hnb_model_accuracy(
        model=current_model,
        csv_file=df_encoded,
        class_node=class_node,
        encoded=True
    )

    initial_score = current_score

    if max_iter is None:
        # no máximo n - 1 inserções, como no artigo
        max_iter = max(1, len(df_encoded.columns) - 2)

    history = []

    if debug:
        print("\n===== INÍCIO DO ALGORITMO HNB =====")
        print(f"Score H0: {current_score:.6f}")

    for k in range(max_iter):

        subsets, subset_indices = create_overlapping_subsets(
            current_df,
            kappa=kappa,
            random_state=random_state + k,
            debug=False
        )
        best_candidate = None

        for i, subset in enumerate(subsets, start=1):
            if progress_label is not None:
                print(
                    f"[{progress_label}] Iteração {k + 1}/{max_iter} | "
                    f"candidato {i}/{len(subsets)}"
                )

            cand = select_candidate_latent_variable_v2(
                current_model,
                subset,
                class_node=class_node,
                debug=False
            )

            if cand is None:
                continue

            latent_state_spaces = {
                child: sorted(current_df[child].dropna().unique().tolist())
                for child in cand["pair"]
            }

            (
                h_i_reduced,
                df_with_latent,
                initial_cardinality,
                final_cardinality,
                collapse_history
            ) = build_candidate_model_with_max_latent(
                current_model=current_model,
                csv_file=csv_file,
                candidate=cand,
                df_subset=subset,
                class_node=class_node,
                max_iter_em=max_iter_em,
                observed_state_names=observed_state_names,
                latent_state_spaces=latent_state_spaces,
                random_state=random_state + k * kappa + i
            )

            score = score_hnb_model_accuracy(
                model=h_i_reduced,
                csv_file=df_encoded,
                class_node=class_node,
                encoded=True
            )

            cand["iteration"] = k
            cand["subset_id"] = i
            cand["initial_cardinality"] = int(initial_cardinality)
            cand["latent_cardinality"] = int(final_cardinality)
            cand["collapse_history"] = collapse_history
            cand["model"] = h_i_reduced
            cand["score"] = float(score)
            if best_candidate is None or cand["score"] > best_candidate["score"]:
                best_candidate = cand

        if best_candidate is None:
            if debug:
                print(f"[Iteração {k}] Nenhum candidato encontrado. Parando.")
            break

        # Passo 3.b: H' = arg max Score(H(i) | DN)
        best_score = best_candidate["score"]

        if debug:
            print(f"\n[Iteração {k}] Melhor candidato:")
            print({
                "subset_id": best_candidate["subset_id"],
                "latent_name": best_candidate["latent_name"],
                "pair": best_candidate["pair"],
                "score": best_score,
                "current_score": current_score,
                "initial_cardinality": best_candidate["initial_cardinality"],
                "latent_cardinality": best_candidate["latent_cardinality"]
            })

        # Passo 3.c
        if best_score > current_score:
            current_model = best_candidate["model"]
            current_score = best_score
            # Mantém todas as linhas de D_N entre as iterações. O subconjunto
            # vencedor serve para construir o candidato, não para substituir
            # a base completa usada na iteração seguinte.
            current_df[best_candidate["latent_name"]] = infer_latent_state_indices(
                current_model, current_df, best_candidate["latent_name"]
            )

            history.append({
                "iteration": k,
                "accepted": True,
                "latent_name": best_candidate["latent_name"],
                "pair": best_candidate["pair"],
                "score": best_score,
                "initial_cardinality": best_candidate["initial_cardinality"],
                "latent_cardinality": best_candidate["latent_cardinality"],
                "collapse_history": best_candidate["collapse_history"]
            })

            if debug:
                print(
                    f"[Iteração {k}] H' aceito. "
                    f"Novo score: {current_score:.6f}"
                )

        else:
            history.append({
                "iteration": k,
                "accepted": False,
                "best_candidate_score": best_score,
                "current_score": current_score
            })

            if debug:
                print(
                    f"[Iteração {k}] H' rejeitado. "
                    f"Score candidato={best_score:.6f} <= score atual={current_score:.6f}"
                )

            break

    if debug:
        print("\n===== FIM DO ALGORITMO HNB =====")
        print(f"Score final: {current_score:.6f}")
        print("Latentes finais:", list(current_model.latents))

    return (
    current_model,
    initial_score,
    current_score,
    history
    )
