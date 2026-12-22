import pandas as pd
from stepmix.stepmix import StepMix
from HBNBuilder import encode_dataframe_for_pgmpy, fit_state_mappings, drop_non_feature_columns
from HBNBuilder import load_training_data
from HBNartifacts import atomic_csv
from HBNreport import export_model_artifacts, complete_report
import numpy as np
import warnings
from pgmpy.factors.discrete import TabularCPD
from pgmpy.estimators import MaximumLikelihoodEstimator
from HNB import HNB
from HBNpipeline import score_hnb_model_accuracy


def get_cardinality_from_data(df: pd.DataFrame, col: str) -> int:
    """
    Retorna cardinalidade usando max+1.
    Evita erro quando existem estados como:
    [0, 2] -> cardinalidade correta = 3
    """

    values = df[col].dropna().astype(int)

    if len(values) == 0:
        raise ValueError(
            f"Coluna '{col}' não possui valores válidos."
        )

    return int(values.max()) + 1


def split_attributes_into_groups(
    attributes: list[str],
    group_size: int
) -> list[list[str]]:
    """
    Divide os atributos observados em grupos sequenciais.

    Exemplo:
        atributos = [A, B, C, D, E]
        group_size = 2

        retorna:
        [[A, B], [C, D], [E]]
    """

    if group_size <= 0:
        raise ValueError("group_size deve ser maior que zero.")

    groups = []

    for i in range(0, len(attributes), group_size):
        group = attributes[i:i + group_size]

        if len(group) > 0:
            groups.append(group)

    return groups


def stepmix_convergence_diagnostic(stepmix, latent_name, limit):
    """converged_ pode vir de outra inicializacao; n_iter_ pertence a melhor."""
    converged = bool(getattr(stepmix, "converged_", False))
    iterations = int(getattr(stepmix, "n_iter_", 0))
    return {"latent": latent_name, "converged": converged, "iterations": iterations,
            "best_at_limit": iterations >= limit,
            "convergence_confirmed": converged and 0 < iterations < limit}


def create_gohari_latent_variables_with_stepmix(
    csv_file: str,
    class_column: str = "class",
    group_size: int = 2,
    n_components: int = 2,
    measurement: str = "categorical",
    random_state: int = 42,
    n_init: int = 1,
    stepmix_max_iter: int = 1000,
    debug: bool = True
):
    if group_size < 2 or n_components < 2 or n_init < 1 or stepmix_max_iter < 1:
        raise ValueError("group_size/componentes >= 2 e iteracoes/inicializacoes >= 1 sao obrigatorios.")
    df_raw = load_training_data(csv_file, class_column)

    if class_column not in df_raw.columns:
        raise ValueError(
            f"Coluna de classe '{class_column}' não encontrada no CSV."
        )

    df_encoded = encode_dataframe_for_pgmpy(df_raw)

    for col in df_encoded.columns:
        if df_encoded[col].isnull().any():
            mode_val = df_encoded[col].mode().iloc[0]
            df_encoded[col] = df_encoded[col].fillna(mode_val)

    df_encoded = df_encoded.astype(int)

    attributes = []

    for col in df_encoded.columns:
        if col == class_column:
            continue

        if df_encoded[col].nunique() < 2:
            if debug:
                print(f"[Gohari-StepMix] Ignorando atributo constante: {col}")
            continue

        attributes.append(col)

    groups = split_attributes_into_groups(
        attributes=attributes,
        group_size=group_size
    )

    df_with_latents = df_encoded.copy()
    df_with_latents.attrs["state_mappings"] = fit_state_mappings(drop_non_feature_columns(df_raw))
    latent_groups = {}
    diagnostics = []

    lv_count = 1

    for group in groups:
        if len(group) < 2:
            if debug:
                print(
                    f"[Gohari-StepMix] Grupo ignorado por ter apenas 1 atributo: {group}"
                )
            continue

        latent_name = f"LV_{lv_count}"
        lv_count += 1

        X_group = df_encoded[group].astype(int)

        stepmix = StepMix(
            n_components=n_components,
            measurement=measurement,
            random_state=random_state,
            n_init=n_init,
            max_iter=stepmix_max_iter,
            verbose=0
        )

        stepmix.fit(X_group)
        diagnostics.append(stepmix_convergence_diagnostic(stepmix, latent_name, stepmix_max_iter))

        latent_states = stepmix.predict(X_group)

        if debug:
            print(
                f"{latent_name} estados encontrados:",
                sorted(set(latent_states))
            )

        df_with_latents[latent_name] = latent_states.astype(int)
        latent_groups[latent_name] = group

        if debug:
            print(
                f"[Gohari-StepMix] {latent_name} criado "
                f"com grupo={group} | n_components={n_components}"
            )

    df_with_latents.attrs["stepmix_diagnostics"] = diagnostics
    return df_with_latents, latent_groups


def build_gohari_hnb_structure(
    df_with_latents: pd.DataFrame,
    latent_groups: dict,
    class_column: str = "class",
    debug: bool = True
):
    if class_column not in df_with_latents.columns:
        raise ValueError(
            f"Coluna de classe '{class_column}' não encontrada no dataframe."
        )

    hbn = HNB()
    hbn.state_mappings = df_with_latents.attrs.get("state_mappings")
    hbn.class_column = class_column

    latent_nodes = list(latent_groups.keys())

    observed_attributes = []

    for col in df_with_latents.columns:
        if col == class_column:
            continue

        if col in latent_nodes:
            continue

        if df_with_latents[col].nunique() < 2:
            if debug:
                print(f"[Gohari-HNB] Ignorando atributo constante: {col}")
            continue

        observed_attributes.append(col)

    hbn.add_node(class_column)

    for latent in latent_nodes:
        hbn.add_node(latent)
        hbn.latents.add(latent)

    for attr in observed_attributes:
        hbn.add_node(attr)

    grouped_attrs = set()

    for attrs in latent_groups.values():
        grouped_attrs.update(attrs)

    direct_attrs = [
        attr for attr in observed_attributes
        if attr not in grouped_attrs
    ]

    for latent, group_attrs in latent_groups.items():
        hbn.add_edge(class_column, latent)

        for attr in group_attrs:
            if attr in observed_attributes:
                hbn.add_edge(latent, attr)

    for attr in direct_attrs:
        hbn.add_edge(class_column, attr)

    class_card = get_cardinality_from_data(
        df_with_latents,
        class_column
    )

    cpd_class = TabularCPD(
        variable=class_column,
        variable_card=class_card,
        values=np.ones((class_card, 1)) / class_card
    )

    hbn.add_cpds(cpd_class)

    for latent in latent_nodes:
        latent_card = get_cardinality_from_data(
            df_with_latents,
            latent
        )

        values = np.ones((latent_card, class_card)) / latent_card

        cpd_latent = TabularCPD(
            variable=latent,
            variable_card=latent_card,
            values=values,
            evidence=[class_column],
            evidence_card=[class_card]
        )

        hbn.add_cpds(cpd_latent)

    for latent, group_attrs in latent_groups.items():
        latent_card = get_cardinality_from_data(
            df_with_latents,
            latent
        )

        for attr in group_attrs:
            if attr not in observed_attributes:
                continue

            attr_card = get_cardinality_from_data(
                df_with_latents,
                attr
            )

            values = np.ones((attr_card, latent_card)) / attr_card

            cpd_attr = TabularCPD(
                variable=attr,
                variable_card=attr_card,
                values=values,
                evidence=[latent],
                evidence_card=[latent_card]
            )

            hbn.add_cpds(cpd_attr)

    for attr in direct_attrs:
        attr_card = get_cardinality_from_data(
            df_with_latents,
            attr
        )

        values = np.ones((attr_card, class_card)) / attr_card

        cpd_attr = TabularCPD(
            variable=attr,
            variable_card=attr_card,
            values=values,
            evidence=[class_column],
            evidence_card=[class_card]
        )

        hbn.add_cpds(cpd_attr)

    if debug:
        print("\n[Gohari-HNB] Estrutura criada.")
        print("Nós:", list(hbn.nodes()))
        print("Arestas:", list(hbn.edges()))
        print("Latentes:", list(hbn.latents))

    hbn.check_model()

    return hbn, latent_nodes


def train_gohari_hnb_with_mle(
    hbn,
    df_with_latents: pd.DataFrame,
    latent_nodes: list[str],
    max_iter: int = 10,
    debug: bool = True
):
    """
    Treina os parametros da HBN Gohari.

    No método Gohari com StepMix, as variáveis LV_i já foram estimadas
    e estão presentes no dataframe. Então, durante o treinamento dos
    parâmetros, tratamos as LV_i como observadas. Assim, maxima
    verossimilhanca substitui o EM iterativo sem mudar a estimativa final.

    Depois do treinamento, restauramos hbn.latents para manter a semântica
    HNB do modelo.
    """

    _ = max_iter  # Mantido na assinatura por compatibilidade com os chamadores.

    # As latentes produzidas pelo StepMix ja sao colunas observadas. Nesse
    # caso, EM e desnecessario: maxima verossimilhanca fornece diretamente
    # as mesmas estimativas das tabelas condicionais.
    original_latents = set(hbn.latents)
    df_final = df_with_latents.copy()
    for column in df_final.columns:
        if df_final[column].isnull().any():
            df_final[column] = df_final[column].fillna(
                df_final[column].mode().iloc[0]
            )
    df_final = df_final.astype(int)

    hbn.latents = set()
    try:
        estimator = MaximumLikelihoodEstimator(hbn, df_final)
        estimated_cpds = estimator.get_parameters(n_jobs=1)
        hbn.remove_cpds(*hbn.cpds)
        hbn.add_cpds(*estimated_cpds)
    finally:
        hbn.latents = original_latents

    hbn_trained = hbn

    if debug:
        print("\n[Gohari-MLE] Treinamento concluído.")
        print("CPDs treinadas:", [cpd.variable for cpd in hbn_trained.cpds])
        print("Latentes restauradas:", list(hbn_trained.latents))

    return hbn_trained, df_final


# Compatibilidade de API: os rotulos StepMix sao fixos; nao e um novo EM oculto.
train_gohari_hnb_with_em = train_gohari_hnb_with_mle


def run_gohari_once(
    csv_file: str,
    class_column: str = "class",
    group_size: int = 2,
    n_components: int = 2,
    measurement: str = "categorical",
    max_iter_em: int = 10,
    random_state: int = 42,
    n_init: int = 1,
    stepmix_max_iter: int = 1000,
    debug: bool = True
):
    """
    Executa uma rodada completa do método Gohari:
      1) StepMix cria latentes
      2) HBN é montada
      3) HBN é treinada
      4) Acurácia é calculada
    """

    df_gohari, latent_groups = create_gohari_latent_variables_with_stepmix(
        csv_file=csv_file,
        class_column=class_column,
        group_size=group_size,
        n_components=n_components,
        measurement=measurement,
        random_state=random_state,
        n_init=n_init,
        stepmix_max_iter=stepmix_max_iter,
        debug=debug
    )

    hbn_gohari, latent_nodes = build_gohari_hnb_structure(
        df_with_latents=df_gohari,
        latent_groups=latent_groups,
        class_column=class_column,
        debug=debug
    )

    hbn_gohari_trained, df_final = train_gohari_hnb_with_mle(
        hbn=hbn_gohari,
        df_with_latents=df_gohari,
        latent_nodes=latent_nodes,
        max_iter=max_iter_em,
        debug=debug
    )
    hbn_gohari_trained.random_state = random_state

    score = score_hnb_model_accuracy(
        model=hbn_gohari_trained,
        csv_file=csv_file,
        class_node=class_column
    )

    result = {
        "n_components": n_components,
        "group_size": group_size,
        "stepmix_n_init": n_init,
        "stepmix_max_iter": stepmix_max_iter,
        "score": score,
        "num_latents": len(latent_nodes),
        "latent_nodes": latent_nodes,
        "latent_groups": latent_groups,
        "model": hbn_gohari_trained,
        "df_final": df_final
    }
    result["stepmix_diagnostics"] = df_gohari.attrs.get("stepmix_diagnostics", [])

    return result


def select_gohari_components(
    csv_file: str,
    class_column: str = "class",
    group_size: int = 2,
    components_range=range(2, 7),
    measurement: str = "categorical",
    max_iter_em: int = 10,
    random_state: int = 42,
    n_init: int = 1,
    stepmix_max_iter: int = 1000,
    debug: bool = True,
    save_elbow_csv: bool = True,
    retain_models: bool = True
):
    results = []
    failures = []
    best_result = None
    data = load_training_data(csv_file, class_column)
    components_range = tuple(components_range)
    if not components_range or min(components_range) < 2:
        raise ValueError("A faixa de componentes deve conter valores >= 2.")

    for n_components in components_range:
        if debug:
            print("\n" + "=" * 60)
            print(f"[GOHARI-ELBOW] Testando n_components={n_components}")
            print("=" * 60)

        try:
            result = run_gohari_once(
                csv_file=data,
                class_column=class_column,
                group_size=group_size,
                n_components=n_components,
                measurement=measurement,
                max_iter_em=max_iter_em,
                random_state=random_state,
                n_init=n_init,
                stepmix_max_iter=stepmix_max_iter,
                debug=debug
            )

            if best_result is None or result["score"] > best_result["score"]:
                best_result = result
            results.append(result if retain_models else
                           {key: value for key, value in result.items() if key not in {"model", "df_final"}})

            if debug:
                print(
                    f"[GOHARI-ELBOW] n_components={n_components} | "
                    f"score={result['score']:.6f}"
                )

        except ValueError as e:
            failures.append({"n_components": n_components, "group_size": group_size,
                             "status": "failed", "message": f"{type(e).__name__}: {e}"})
            warnings.warn(f"Candidato Gohari {n_components} falhou: {e}", RuntimeWarning)
            if debug:
                print(
                    f"[GOHARI-ELBOW] n_components={n_components} ignorado. "
                    f"Motivo: {e}"
                )
            continue

    if len(results) == 0:
        raise ValueError(
            "Nenhum modelo Gohari válido foi encontrado no elbow.")

    resumo = pd.DataFrame([
        {
            "n_components": r["n_components"],
            "group_size": r["group_size"],
            "score": r["score"],
            "num_latents": r["num_latents"],
            "status": "ok", "selection_metric": "training_accuracy",
            "training": "MLE_fixed_latent_labels",
            "converged": all(item["converged"] for item in r["stepmix_diagnostics"]),
            "convergence_confirmed": all(item["convergence_confirmed"] for item in r["stepmix_diagnostics"]),
            "best_at_limit": any(item["best_at_limit"] for item in r["stepmix_diagnostics"]),
            "best_iterations_max": max((item["iterations"] for item in r["stepmix_diagnostics"]), default=0),
            "message": ""
        }
        for r in results
    ])
    if failures:
        resumo = pd.concat([resumo, pd.DataFrame(failures)], ignore_index=True)

    if save_elbow_csv:
        resumo.to_csv("resultado_gohari_elbow.csv", index=False)

    return results, best_result, resumo


# Nome legado; o procedimento seleciona por acuracia de treino, nao por cotovelo.
gohari_elbow_accuracy = select_gohari_components

def gerar_relatorios_gohari(
    best_result: dict,
    resumo: pd.DataFrame,
    output_prefix: str = "gohari",
    bootstrap_result: dict | None = None,
    run_config: dict | None = None
):
    """
    Gera arquivos finais do método Gohari:
      - resultado_gohari.csv
      - historico_gohari_elbow.csv
      - modelo_final_gohari.bif
    """

    model = best_result["model"]

    resultado = {
        "class_column": getattr(model, "class_column", None),
        "melhor_n_components": best_result["n_components"],
        "group_size": best_result["group_size"],
        "score_final": best_result["score"],
        "numero_latentes": best_result["num_latents"],
        "latentes": "; ".join(best_result["latent_nodes"])
    }

    if bootstrap_result is not None:
        resultado.update({
            "versao_avaliacao": bootstrap_result["evaluation_version"],
            "protocolo_avaliacao": "holdout_bootstrap",
            "acuracia_holdout": bootstrap_result["accuracy_holdout"],
            "acuracia_media_bootstrap": bootstrap_result["accuracy_mean"],
            "desvio_padrao_acuracia_bootstrap": bootstrap_result["accuracy_std"],
            "numero_repeticoes_bootstrap": bootstrap_result["n_bootstrap"],
            "proporcao_teste": bootstrap_result["test_size"],
            "numero_amostras_teste": bootstrap_result["n_test"],
            "seed_divisao": bootstrap_result["split_random_state"]
        })

    if run_config is not None:
        resultado.update(run_config)

    df_resultado = pd.DataFrame([resultado])

    arquivo_resultado = f"resultado_{output_prefix}.csv"
    arquivo_historico = f"historico_{output_prefix}_elbow.csv"
    arquivo_bif = f"modelo_final_{output_prefix}.bif"

    atomic_csv(df_resultado, arquivo_resultado)
    atomic_csv(resumo, arquivo_historico)

    arquivo_bootstrap = None
    if bootstrap_result is not None:
        arquivo_bootstrap = f"bootstrap_{output_prefix}.csv"
        atomic_csv(bootstrap_result["bootstrap_results"], arquivo_bootstrap)

    arquivo_bif, arquivo_bundle = export_model_artifacts(model, output_prefix, run_config)
    files = [arquivo_resultado, arquivo_historico, arquivo_bif, arquivo_bundle]
    if arquivo_bootstrap:
        files.append(arquivo_bootstrap)
    manifest = complete_report(output_prefix, files, run_config)

    return {
        "resultado_csv": arquivo_resultado,
        "historico_csv": arquivo_historico,
        "bootstrap_csv": arquivo_bootstrap,
        "avaliacao_csv": arquivo_bootstrap,
        "modelo_bif": arquivo_bif,
        "modelo_bundle": arquivo_bundle,
        "manifesto": manifest
    }
