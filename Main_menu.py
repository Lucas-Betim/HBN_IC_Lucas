import os
from pathlib import Path
from datetime import datetime
from glob import escape
import math

import pandas as pd

from HBNBuilder import drop_non_feature_columns, load_training_data

from HBNutils import (
    choose_class_column,
    get_base_name,
    print_section,
    escolher_csv_em_pasta, MenuCancelled, list_dataset_files
)
from HBNvalidation import (
    cross_validate_gohari_accuracy,
    cross_validate_langseth_accuracy
)
from run_batch import run_batch

def pedir_numero(mensagem, padrao, validar=lambda value: value > 0):
    while True:
        resposta = input(mensagem.rstrip() + " (v = voltar): ").strip()
        if resposta.lower() == "v":
            raise MenuCancelled()
        try:
            value = type(padrao)(resposta.replace(",", ".") if isinstance(padrao, float) else resposta) if resposta else padrao
            if math.isfinite(value) and validar(value):
                return value
        except ValueError:
            pass
        print("Valor invalido ou fora do intervalo permitido. Tente novamente.")


def pedir_opcao(mensagem, padrao, opcoes):
    while True:
        resposta = input(mensagem.rstrip() + " (v = voltar): ").strip() or padrao
        if resposta.lower() == "v":
            raise MenuCancelled()
        if resposta in opcoes:
            return resposta
        print("Escolha uma das opcoes: " + ", ".join(sorted(opcoes)))


def destino_resultados(pasta):
    modo = pedir_opcao("Resultados: 1=retomar compativeis, 2=nova execucao, 3=recalcular [padrao 1]: ",
                       "1", {"1", "2", "3"})
    if modo == "2":
        pasta = os.path.join(pasta, datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    os.makedirs(pasta, exist_ok=True)
    print(f"Resultados: {os.path.abspath(pasta)}")
    return pasta, modo != "3"


def mostrar_plano(csv_file, class_column, protocolo, **config):
    data = load_training_data(csv_file, class_column)
    features = drop_non_feature_columns(data).drop(columns=[class_column])
    print_section("Resumo da execucao")
    print(f"Base: {Path(csv_file).name} | Amostras: {len(data)} | Atributos: {len(features.columns)}")
    print(f"Classe: {class_column} | Distribuicao: {data[class_column].value_counts().to_dict()}")
    print(f"Protocolo: {protocolo} | Seed: 42")
    for name, value in config.items():
        print(f"{name}: {value}")


def pedir_csv():
    return escolher_csv_em_pasta(default_folder="bases")




def carregar_base_numerica_kbins(csv_file, class_column, n_bins=3):
    """Valida e retorna uma base com atributos numericos para o KBins."""
    input_df = pd.read_csv(csv_file)
    input_df.columns = input_df.columns.str.strip()
    feature_df = drop_non_feature_columns(input_df).drop(
        columns=[class_column]
    )
    non_numeric_columns = feature_df.select_dtypes(
        exclude="number"
    ).columns.tolist()
    if not non_numeric_columns:
        unique_counts = feature_df.nunique(dropna=True)
        if bool((unique_counts <= n_bins).all()):
            print_section("Aviso sobre a base numerica")
            print(
                f"Todas as features possuem no maximo {n_bins} valores "
                "distintos e podem ja estar discretizadas."
            )
            print(
                "Como as colunas sao numericas, o KBins sera aplicado "
                "normalmente. Considere esse aviso ao comparar os resultados."
            )
        return input_df

    print_section("Base incompativel com KBinsDiscretizer")
    print(
        "A base selecionada ja esta discretizada ou contem atributos "
        "categoricos."
    )
    print(
        "Use o CSV anterior a discretizacao, com valores numericos "
        "continuos nas colunas de atributos."
    )
    print(f"Colunas nao numericas encontradas: {len(non_numeric_columns)}.")
    return None


def rodar_langseth():
    csv_file = pedir_csv()
    class_column = choose_class_column(csv_file)
    kappa = pedir_numero("kappa [padrao 5]: ", 5, lambda v: v >= 2)
    max_iter = pedir_numero("Iteracoes Langseth [padrao 5]: ", 5, lambda v: v >= 0)
    max_iter_em = pedir_numero("Iteracoes EM [padrao 20]: ", 20)
    test_size = pedir_numero("Proporcao de teste [padrao 0.20]: ", .20, lambda v: 0 < v < 1)
    n_bootstrap = pedir_numero("Repeticoes bootstrap [padrao 1000]: ", 1000, lambda v: v >= 2)
    mostrar_plano(csv_file, class_column, "holdout + bootstrap", kappa=kappa,
                  busca=max_iter, EM=max_iter_em, teste=test_size, bootstrap=n_bootstrap)
    output, resume = destino_resultados(os.path.join(os.path.dirname(__file__), "resultados_menu"))
    totals = run_batch(bases_dir=Path(csv_file).parent, pattern=escape(Path(csv_file).name),
        output_dir=output, methods=("langseth",), class_column=class_column,
        kappa=kappa, langseth_max_iter=max_iter, langseth_em_iter=max_iter_em,
        test_size=test_size, bootstrap_repetitions=n_bootstrap, resume=resume)
    if totals["failed"]:
        raise ValueError("Execucao incompleta. Consulte o erro e o log nos resultados.")


def rodar_gohari():
    csv_file = pedir_csv()
    class_column = choose_class_column(csv_file)

    escolha_discretizacao = pedir_opcao("Discretizacao: 1=base ja discretizada, 2=KBins [padrao 1]: ", "1", {"1", "2"})
    if escolha_discretizacao not in {"1", "2"}:
        raise ValueError("Escolha de discretizacao invalida.")

    discretization = "legacy"
    n_bins = 3
    bin_strategy = "quantile"
    if escolha_discretizacao == "2":
        discretization = "kbins"
        n_bins = pedir_numero("Numero de bins [padrao 3]: ", 3, lambda v: v >= 2)
        if carregar_base_numerica_kbins(
            csv_file, class_column, n_bins=n_bins
        ) is None:
            return
        escolha_estrategia = pedir_opcao("Estrategia: 1=quantile, 2=uniform, 3=kmeans [padrao 1]: ", "1", {"1", "2", "3"})
        strategy_by_choice = {
            "1": "quantile",
            "2": "uniform",
            "3": "kmeans"
        }
        if escolha_estrategia not in strategy_by_choice:
            raise ValueError("Escolha de estrategia invalida.")
        bin_strategy = strategy_by_choice[escolha_estrategia]

    group_size = pedir_numero("group_size [padrão 6]: ", 6, lambda v: v >= 2)
    comp_ini = pedir_numero("n_components inicial [padrão 2]: ", 2, lambda v: v >= 2)
    comp_fim = pedir_numero("n_components final exclusivo [padrão 4]: ", 4, lambda v: v > comp_ini)
    stepmix_n_init = pedir_numero("StepMix n_init [padrão 5]: ", 5)
    stepmix_max_iter = pedir_numero("StepMix max_iter [padrão 6000]: ", 6000)
    n_splits = pedir_numero("Numero de folds [padrao 10]: ", 10, lambda v: v >= 2)

    if group_size < 2:
        raise ValueError("group_size deve ser pelo menos 2 no metodo Gohari.")
    if comp_fim <= comp_ini:
        raise ValueError(
            "n_components final deve ser maior que o valor inicial."
        )
    if stepmix_n_init < 1 or stepmix_max_iter < 1:
        raise ValueError("n_init e max_iter do StepMix devem ser positivos.")
    if n_splits < 2:
        raise ValueError("Numero de folds deve ser pelo menos 2.")

    feature_count = len(
        drop_non_feature_columns(pd.read_csv(csv_file, nrows=1))
        .drop(columns=[class_column])
        .columns
    )
    complete_groups, remainder = divmod(feature_count, group_size)
    latent_groups = complete_groups + int(remainder >= 2)
    candidate_count = comp_fim - comp_ini
    stepmix_fits = latent_groups * candidate_count * n_splits
    initializations = stepmix_fits * stepmix_n_init
    print(
        "\nCusto estimado: "
        f"{feature_count} atributos, {latent_groups} latentes/modelo, "
        f"{stepmix_fits} ajustes StepMix "
        f"({initializations} inicializacoes)."
    )
    if initializations > 5000:
        print(
            "AVISO: esta configuracao e grande e pode levar muito tempo. "
            "Para um teste inicial, reduza folds, n_init ou a faixa de "
            "n_components."
        )
        if input("Continuar mesmo assim? [s/N]: ").strip().lower() != "s":
            print("Execucao cancelada antes do treinamento.")
            return

    base = get_base_name(csv_file)
    configuration = "legacy"
    if discretization == "kbins":
        configuration = f"kbins_{bin_strategy}_{n_bins}bins"
    output_dir = os.path.join(
        os.path.dirname(__file__),
        "resultados_cv_gohari",
        base
    )
    output_dir, resume = destino_resultados(output_dir)
    folds_file = os.path.join(
        output_dir,
        f"folds_gohari_{configuration}_{n_splits}folds_"
        f"g{group_size}_c{comp_ini}-{comp_fim}_i{stepmix_n_init}_"
        f"m{stepmix_max_iter}.csv"
    )

    mostrar_plano(csv_file, class_column, "validacao cruzada Gohari", folds=n_splits,
                  grupo=group_size, componentes=list(range(comp_ini, comp_fim)), discretizacao=discretization)
    print_section("Executando Gohari / NB-BLCA com validacao cruzada")
    result = cross_validate_gohari_accuracy(
        csv_file=csv_file,
        class_column=class_column,
        n_splits=n_splits,
        group_size=group_size,
        components_range=range(comp_ini, comp_fim),
        measurement="categorical",
        max_iter_em=10,
        random_state=42,
        n_init=stepmix_n_init,
        stepmix_max_iter=stepmix_max_iter,
        debug=True,
        results_file=folds_file,
        discretization=discretization,
        n_bins=n_bins,
        bin_strategy=bin_strategy,
        quantile_method="linear",
        resume=resume
    )

    print("\nGohari concluido")
    print(f"Base:                {base}")
    print(f"Classe:              {class_column}")
    print(f"Discretizacao:       {discretization}")
    print(f"Folds:               {result['n_splits']}")
    print(f"Acuracia media:      {result['accuracy_mean']:.6f}")
    print(f"Desvio-padrao:       {result['accuracy_std']:.6f}")
    print(f"Acuracia agrupada:   {result['accuracy_pooled']:.6f}")
    print(f"Acuracia balanceada: {result['balanced_accuracy_mean']:.6f}")
    print(f"Macro-F1:            {result['macro_f1_mean']:.6f}")
    if discretization == "kbins":
        print(
            f"Bins efetivos:       {result['effective_bins_min']} a "
            f"{result['effective_bins_max']}"
        )
    print(f"Resultados:          {folds_file}")


def rodar_bases_automaticamente():
    print_section("Execução automática em lote")
    escolha = pedir_opcao("Métodos: 1=ambos, 2=Langseth, 3=Gohari [padrão 1]: ", "1", {"1", "2", "3"})
    methods_by_choice = {
        "1": ("langseth", "gohari"),
        "2": ("langseth",),
        "3": ("gohari",)
    }
    if escolha not in methods_by_choice:
        raise ValueError("Escolha de métodos inválida.")

    stepmix_max_iter = (pedir_numero("StepMix max_iter [padrao 6000]: ", 6000)
                        if "gohari" in methods_by_choice[escolha] else 6000)
    test_size = pedir_numero("proporção para teste [padrão 0.20]: ", 0.2, lambda v: 0 < v < 1)
    n_bootstrap = pedir_numero("repetições bootstrap [padrão 1000]: ", 1000, lambda v: v >= 2)
    pattern = input(
        "Padrão das bases [padrão Features_BIN_*.csv]: "
    ).strip() or "Features_BIN_*.csv"

    bases_dir = os.path.join(os.path.dirname(__file__), "bases")
    files = list_dataset_files(bases_dir, pattern)
    if not files:
        raise ValueError("Nenhuma base corresponde ao padrao.")
    print(f"Bases selecionadas: {len(files)} | Metodos: {methods_by_choice[escolha]}")
    for file in files:
        print(f"- {file.name}")
    output, resume = destino_resultados(os.path.join(os.path.dirname(__file__), "resultados"))
    run_batch(
        bases_dir=bases_dir,
        output_dir=output,
        pattern=pattern,
        methods=methods_by_choice[escolha],
        stepmix_max_iter=stepmix_max_iter,
        test_size=test_size,
        bootstrap_repetitions=n_bootstrap,
        resume=resume
    )


def rodar_teste_kbins():
    print_section("Teste do KBinsDiscretizer")
    print(
        "Selecione um CSV com as features numericas originais; "
        "arquivos Features_BIN com estados a/b/m nao sao validos."
    )
    csv_file = escolher_csv_em_pasta(default_folder="bases")
    class_column = choose_class_column(csv_file)

    escolha_metodo = pedir_opcao("Metodo: 1=Gohari, 2=Langseth, 3=ambos [padrao 1]: ", "1", {"1", "2", "3"})
    methods_by_choice = {
        "1": ("gohari",),
        "2": ("langseth",),
        "3": ("gohari", "langseth")
    }
    if escolha_metodo not in methods_by_choice:
        raise ValueError("Escolha de metodo invalida.")

    n_splits = pedir_numero("Numero de folds [padrao 2]: ", 2, lambda v: v >= 2)
    n_bins = pedir_numero("Numero de bins [padrao 3]: ", 3, lambda v: v >= 2)
    input_df = carregar_base_numerica_kbins(
        csv_file, class_column, n_bins=n_bins
    )
    if input_df is None:
        return
    escolha_estrategia = pedir_opcao("Estrategia: 1=quantile, 2=uniform, 3=kmeans [padrao 1]: ", "1", {"1", "2", "3"})
    strategy_by_choice = {
        "1": "quantile",
        "2": "uniform",
        "3": "kmeans"
    }
    if escolha_estrategia not in strategy_by_choice:
        raise ValueError("Escolha de estrategia invalida.")
    bin_strategy = strategy_by_choice[escolha_estrategia]

    langseth_config = {}
    gohari_config = {}
    if "langseth" in methods_by_choice[escolha_metodo]:
        langseth_config = dict(
            kappa=pedir_numero("kappa [padrao 5]: ", 5, lambda v: v >= 2),
            max_iter=pedir_numero("Iteracoes Langseth, 0 = NB sem busca [padrao 5]: ", 5, lambda v: v >= 0),
            max_iter_em=pedir_numero("Iteracoes EM [padrao 20]: ", 20))
    if "gohari" in methods_by_choice[escolha_metodo]:
        group_size = pedir_numero("group_size [padrao 6]: ", 6, lambda v: v >= 2)
        comp_ini = pedir_numero("Componentes iniciais [padrao 2]: ", 2, lambda v: v >= 2)
        comp_fim = pedir_numero("Componentes finais, exclusivo [padrao 4]: ", 4, lambda v: v > comp_ini)
        gohari_config = dict(group_size=group_size, components_range=range(comp_ini, comp_fim),
            n_init=pedir_numero("StepMix n_init [padrao 5]: ", 5),
            stepmix_max_iter=pedir_numero("StepMix max_iter [padrao 6000]: ", 6000))

    base = get_base_name(csv_file)
    output_dir = os.path.join(
        os.path.dirname(__file__),
        "resultados_cv_kbins_smoke",
        base
    )
    mostrar_plano(csv_file, class_column, "validacao cruzada KBins", folds=n_splits, bins=n_bins,
        estrategia=bin_strategy, Langseth=langseth_config, Gohari=gohari_config)
    feature_count = len(drop_non_feature_columns(input_df).columns) - 1
    if langseth_config:
        print(f"Pares de atributos por subconjunto inicial: {feature_count * (feature_count - 1) // 2}.")
    output_dir, resume = destino_resultados(output_dir)

    for method in methods_by_choice[escolha_metodo]:
        print_section(
            f"KBins: {bin_strategy}, {n_bins} bins / {method.upper()}"
        )
        config_name = (f"g{gohari_config['group_size']}_c{comp_ini}-{comp_fim}_i{gohari_config['n_init']}_m{gohari_config['stepmix_max_iter']}"
                       if method == "gohari" else
                       f"k{langseth_config['kappa']}_b{langseth_config['max_iter']}_em{langseth_config['max_iter_em']}")
        folds_file = os.path.join(
            output_dir,
            f"folds_{method}_kbins_{bin_strategy}_{n_bins}bins_"
            f"{n_splits}folds_{config_name}.csv"
        )

        if method == "gohari":
            result = cross_validate_gohari_accuracy(
                csv_file=csv_file,
                class_column=class_column,
                n_splits=n_splits,
                max_iter_em=10,
                random_state=42,
                **gohari_config,
                debug=True,
                results_file=folds_file,
                discretization="kbins",
                n_bins=n_bins,
                bin_strategy=bin_strategy,
                quantile_method="linear",
                resume=resume
            )
        else:
            result = cross_validate_langseth_accuracy(
                csv_file=csv_file,
                class_column=class_column,
                n_splits=n_splits,
                **langseth_config,
                random_state=42,
                debug=True,
                results_file=folds_file,
                discretization="kbins",
                n_bins=n_bins,
                bin_strategy=bin_strategy,
                quantile_method="linear",
                resume=resume
            )

        print(f"\nKBins / {method.upper()} concluido")
        print(f"Base:                 {base}")
        print(f"Acuracia media:       {result['accuracy_mean']:.6f}")
        print(f"Desvio-padrao:        {result['accuracy_std']:.6f}")
        print(f"Acuracia balanceada:  {result['balanced_accuracy_mean']:.6f}")
        print(f"Macro-F1:             {result['macro_f1_mean']:.6f}")
        print(f"Bins efetivos:        {result['effective_bins_min']} a "
              f"{result['effective_bins_max']}")
        print(f"Resultados dos folds: {folds_file}")


def rodar_langseth_cv():
    csv_file = pedir_csv()
    class_column = choose_class_column(csv_file)
    n_splits = pedir_numero("Numero de folds [padrao 10]: ", 10, lambda v: v >= 2)
    kappa = pedir_numero("kappa [padrao 5]: ", 5, lambda v: v >= 2)
    iterations = pedir_numero("Iteracoes Langseth [padrao 5]: ", 5, lambda v: v >= 0)
    em_iterations = pedir_numero("Iteracoes EM [padrao 20]: ", 20)
    mostrar_plano(csv_file, class_column, "validacao cruzada Langseth", folds=n_splits,
                  kappa=kappa, busca=iterations, EM=em_iterations)
    output, resume = destino_resultados(os.path.join(os.path.dirname(__file__), "resultados_cv_langseth", get_base_name(csv_file)))
    folds_file = os.path.join(output, f"folds_{n_splits}_k{kappa}_b{iterations}_em{em_iterations}.csv")
    result = cross_validate_langseth_accuracy(csv_file, class_column=class_column,
        n_splits=n_splits, kappa=kappa, max_iter=iterations, max_iter_em=em_iterations,
        random_state=42, results_file=folds_file, resume=resume, debug=True)
    print(f"Acuracia media: {result['accuracy_mean']:.6f} | Macro-F1: {result['macro_f1_mean']:.6f}")
    print(f"Resultados: {folds_file}")


def main():
    actions = {"1": rodar_langseth, "2": rodar_gohari,
               "3": rodar_bases_automaticamente, "4": rodar_teste_kbins, "5": rodar_langseth_cv}
    while True:
        print("\n===== HBN IC Lucas =====")
        print("1 - Langseth / HNB (holdout + bootstrap)")
        print("2 - Gohari / NB-BLCA (validacao cruzada)")
        print("3 - Rodar todas as bases automaticamente")
        print("4 - Testar KBinsDiscretizer")
        print("5 - Langseth / HNB (validacao cruzada)")
        print("0 - Sair")
        try:
            option = input("Escolha uma opcao: ").strip()
            if option == "0":
                return
            if option not in actions:
                raise ValueError("Opcao invalida.")
            actions[option]()
        except MenuCancelled:
            print("Retornando ao menu.")
        except (ValueError, OSError) as error:
            print(f"Erro: {error}. Corrija a entrada e tente novamente.")
        except (EOFError, KeyboardInterrupt):
            return


if __name__ == "__main__":
    main()
