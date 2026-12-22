# Classificadores HBN: Langseth e Gohari

Implementação experimental de classificadores *Hierarchical Bayesian Network*
(HBN) desenvolvida em um projeto de iniciação científica. O repositório contém
duas estratégias para criação de variáveis latentes:

- **Langseth:** busca e seleção incremental de estruturas hierárquicas;
- **Gohari (NB-BLCA):** agrupamento de atributos e estimação das variáveis
  latentes categóricas com StepMix.

Os experimentos utilizam atributos extraídos por DenseNet121, EfficientNetB0,
MobileNetV2 e VGG16 em quatro conjuntos de imagens.

## Requisitos

- Python 3.11 ou superior;
- NumPy;
- pandas;
- SciPy;
- scikit-learn;
- pgmpy;
- StepMix.

Instalação sugerida no Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Dados de entrada

As bases devem estar em `bases/` e seguir, por padrão, o padrão de nome
`Features_BIN_*.csv`. Os arquivos incluídos no repositório já contêm atributos
discretizados. O código apenas recodifica os estados existentes para inteiros
consecutivos exigidos pelo pgmpy; ele não calcula os intervalos de
discretização.

A coluna-alvo é detectada pelo programa. A coluna `path`, quando presente, é
tratada apenas como identificador e removida dos atributos preditivos.

## Execução interativa

```powershell
python Main_menu.py
```

O menu permite executar Langseth, Gohari ou o processamento automático das
bases.

## Execução automática

Para processar todas as bases com as configurações padrão:

```powershell
python run_batch.py
```

Também é possível executar `rodar_todas_bases.bat` no Windows.

Configurações padrão do lote:

| Método | Parâmetros principais |
| --- | --- |
| Langseth | `kappa=6`, `max_iter=5`, `EM=20` |
| Gohari | `group_size=6`, componentes de 2 a 3, `n_init=5` |
| Avaliação | holdout estratificado 80/20 e 1.000 repetições bootstrap |

Exemplos:

```powershell
# Executar somente o Gohari
python run_batch.py --methods gohari

# Executar somente o Langseth
python run_batch.py --methods langseth --kappa 6 --langseth-max-iter 5 --langseth-em-iter 20

# Refazer resultados já existentes
python run_batch.py --force
```

Consulte todas as opções com:

```powershell
python run_batch.py --help
```

## Validação cruzada de 10 folds

A validação cruzada usada na comparação estatística pode ser executada com:

```powershell
python run_cross_validation.py
```

Por padrão, são usados 10 folds estratificados, semente 42 e os dois métodos.
Para executar apenas um deles:

```powershell
python run_cross_validation.py --methods gohari
python run_cross_validation.py --methods langseth
```

Cada fold preserva seus índices de treino e teste para permitir que outros
classificadores sejam avaliados exatamente nas mesmas divisões.

## Protocolos e métricas

### Holdout com bootstrap

O protocolo padrão divide os dados de forma estratificada em 80% para treino e
20% para teste. O modelo é treinado uma vez. Em seguida, os pares de classe real
e predição do conjunto de teste são reamostrados por bootstrap para calcular a
acurácia média e o desvio-padrão.

### Validação cruzada

No protocolo de 10 folds, cada modelo é treinado novamente em nove folds e
avaliado no fold restante. A média e o desvio-padrão são calculados a partir das
dez acurácias. Esse protocolo é o indicado para comparações pareadas entre os
classificadores e para os testes estatísticos do projeto.

### Score final

O `score_final` é calculado para o modelo ajustado com a base completa. Ele mede
o ajuste aos dados de treinamento e não deve ser interpretado como estimativa de
desempenho em dados novos. Por isso, pode ser maior que a acurácia de holdout ou
de validação cruzada.

## Arquivos principais

| Arquivo | Responsabilidade |
| --- | --- |
| `Main_menu.py` | Interface interativa |
| `run_batch.py` | Execução automática das bases |
| `run_cross_validation.py` | Validação cruzada estratificada |
| `HBNvalidation.py` | Holdout, bootstrap e validação cruzada |
| `HBNBuilder.py` | Leitura, limpeza e codificação dos estados |
| `HBNalgorithm.py` | Operações de construção das HBNs |
| `HBNpipeline.py` | Fluxo do método Langseth |
| `HBNgohari.py` | Fluxo do método Gohari com StepMix |
| `HBNLearner.py` | Estimação de parâmetros por EM |
| `HBNstatecollapse.py` | Colapso dos estados latentes |
| `HBNreport.py` | Geração dos relatórios e modelos finais |

## Resultados

As execuções criam diretórios como `resultados/` e
`resultados_cv_10fold/`. Eles podem conter CSVs, logs e modelos BIF. Esses
artefatos são reproduzíveis e estão ignorados pelo Git para evitar commits
grandes e alterações geradas automaticamente.

Antes de uma execução longa, desative temporariamente a suspensão automática
do Windows. A tela pode ser desligada sem interromper o processamento.

Os relatórios também exportam `modelo_final_*.pkl`, contendo o modelo e os
mapeamentos aprendidos no treino. Para recarregar um bundle local confiável,
use `HBNartifacts.load_model_bundle`; `predict_hnb_model` utiliza esses
mapeamentos automaticamente. Um modelo BIF carregado separadamente exige
`state_mappings` explícito. Não carregue pickle de fonte desconhecida.
`save_model_bundle(..., preprocessor=preprocessor_ajustado)` permite incluir
também o objeto KBins; a predição do bundle recebe então o CSV numérico original.

A retomada valida dados, configuração, código e versões das dependências.
Checkpoints de outra configuração são rejeitados: use outra saída ou
`--force` para recalcular. Na validação cruzada, `--force` refaz todos os folds.
O lote só reconhece conclusão quando `concluido_*.json` confere os hashes
de todos os artefatos. As versões da avaliação foram atualizadas após as
correções do NB inicial, MDL, inferência e seeds; resultados antigos precisam
ser recalculados para comparações com essa versão.

Regressões pequenas: `python -m unittest test_regressions -v`.

Melhorias adicionais: `python -m unittest test_regressions test_melhorias -v`.
As divisões de avaliação agora usam diretamente a seed solicitada. Estados
de atributos ausentes no treino são marginalizados na inferência; a classe
de teste nunca é imputada. Essa mudança de protocolo possui nova versão e
exige recalcular resultados para comparações com as versões anteriores.

O padrão `Features_BIN_*.csv` seleciona as bases originais e separa as cópias
`_NUM.csv`. Para incluí-las, use `--include-numeric-variants`; um padrão
específico como `*_NUM.csv` também permite executá-las separadamente.
Os executores aceitam `--class-column NOME`. No Gohari, a seleção continua
por acurácia de treino, identificada como tal no relatório; não é um método
de cotovelo. São registrados candidatos que falharam e a convergência do
StepMix. O parâmetro legado `--gohari-em-iter` não controla o ajuste MLE.

`run_batch.py --verify-only` verifica resultados existentes sem treinar.
O supervisor PowerShell permite `-ListOnly` para listar as 16 entradas,
`-NoShutdown` para executar sem desligar e `-PythonExe CAMINHO` para definir
o interpretador. Por padrão, supervisor e BAT preferem `.venv` do projeto.

## Menu interativo

Execute `python Main_menu.py`. As opcoes identificam o protocolo: Langseth
com holdout/bootstrap, Gohari com CV, lote, CV com KBins e Langseth com CV.
Para comparar os metodos, use o mesmo protocolo e a mesma configuracao de dados.

- Digite `v` nos campos para voltar ao menu. Valores invalidos sao corrigidos
  no proprio campo; proporcoes aceitam ponto ou virgula decimal.
- Na selecao de dados, informe uma pasta ou o caminho do CSV, inclusive entre
  aspas. Na lista, digite um filtro para pesquisar, ENTER para limpar, ou `0`
  para trocar a pasta. A classe pode ser escolhida pelo nome ou numero.
- Antes de treinar, confira base, numero de atributos, distribuicao das classes
  e parametros. Escolha retomar resultados compativeis, criar uma nova execucao
  em pasta separada ou recalcular explicitamente. Checkpoints antigos continuam
  sujeitos a validacao da identidade do experimento.
- A opcao KBins permite configurar tambem os modelos. Em arquivos com mais de
  mil atributos, a busca de pares do Langseth pode ser cara; `max_iter=0` avalia
  somente o NB inicial e deve ser identificado como tal nos resultados.

## EM e inferencia

O EM usa a inicializacao, o M-step e a convergencia do pgmpy, com a etapa E
vetorizada e normalizacao estavel em log. Mantem o piso de probabilidade de
`1e-10` por fator da referencia. A implementacao usa a API interna do
`pgmpy==1.0.0` fixado nas dependencias: execute os testes de equivalencia antes
de atualizar essa dependencia. Para diagnostico pela API, use
`ParameterLearner.EM(..., em_backend="reference")` para o motor original.

Arvores com latentes aninhadas usam sum-product em log; DAGs com multiplos
pais e empates numericos usam eliminacao de variaveis. O caminho anterior para
arvores estrela e sua politica para probabilidades zero foram preservados.

Suite completa: `python -m unittest test_regressions test_melhorias test_em_menu test_executor_cv -v`.
Os testes adicionais comparam pesos e CPDs com o EM original, inferencia com a
referencia exata, underflow, blocos grandes e navegacao do menu.

## Configuracao e diagnostico de convergencia

O menu e os executores de lote/CV usam teto de 6.000 iteracoes do StepMix.
O ajuste pode encerrar antes, sem alterar as tolerancias ou a selecao pela
acuracia de treino escolhida pelo professor. Os relatorios distinguem o sinal
de convergencia do StepMix da confirmacao da melhor inicializacao: atingir
exatamente o teto nao confirma sua convergencia.

O supervisor aceita `-StepMixMaxIter 6000` e `-OutputDir "nova saida"`.
Uma saida separada evita misturar configuracoes; checkpoints antigos continuam
sujeitos a verificacao de compatibilidade. Use `-NoShutdown` para testar sem
desligar o computador.

Para comparar os dois metodos com as mesmas cinco particoes:

```powershell
python run_cross_validation.py --methods langseth gohari --n-splits 5 --random-state 42 --kappa 6 --langseth-max-iter 5 --langseth-em-iter 20 --gohari-group-size 6 --components-start 2 --components-end 4 --stepmix-n-init 5 --stepmix-max-iter 6000 --output-dir resultados_cv_5fold_comparavel
```

`--components-end` e exclusivo: o exemplo avalia dois e tres componentes.
Os nomes do resumo e do log refletem o numero de folds solicitado.
As adaptacoes dos artigos e os limites da avaliacao estao em
[METODOLOGIA.md](METODOLOGIA.md).
