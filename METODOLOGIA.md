# Procedimentos e adaptações do projeto

Revisão de 05/12/2026. As implementações são adaptações baseadas nas referências abaixo. Os testes de equivalência numérica validam o código e as otimizações, mas não demonstram reprodução integral dos artigos.

## Gohari e a orientação do professor

Referência fornecida pelo autor do projeto: Gohari et al. (2023), *A Bayesian latent class extension of naive Bayesian classifier and its application to the classification of gastric cancer patients*, BMC Medical Research Methodology 23:190, [DOI](https://doi.org/10.1186/s12874-023-02013-4). PDF local consultado: `D:/IC/Gohari art.pdf`.

| Aspecto | Artigo | Implementação utilizada |
| --- | --- | --- |
| Estrutura | Classe como raiz, grupos de atributos abaixo de variáveis latentes, Fig. 1B, p. 6 | Mesma organização geral; grupos definidos pelo tamanho configurado, normalmente seis atributos |
| Atributos | BLCA descrita para indicadores binários, com discussão de generalização, p. 3 | Distribuição categórica do StepMix, incluindo atributos com três estados |
| Estimação | Priors Beta/Dirichlet e procedimentos iterativos EM ou Gibbs, pp. 4–7 | StepMix para cada grupo; rótulos estimados fixados para ajustar a rede final por máxima verossimilhança |
| Níveis das latentes | Sugestão de scree plot e AIC/BIC; DIC no caso Gibbs, p. 13 | Escolha pela maior acurácia de treino entre os componentes configurados |
| Predição | Informação das latentes na classificação, pp. 5–6 | Inferência na rede treinada, marginalizando as latentes; os dados de teste não ajustam os grupos |
| Avaliação | Validação cruzada de dez folds, p. 1 | Número de folds configurável; a rodada de dezembro usa cinco folds comuns aos dois métodos |

Por instrução explícita do autor em 05/12/2026, **o StepMix e o procedimento escolhido pelo professor foram mantidos**. Não foi introduzido Gibbs, EM bayesiano ou seleção por AIC/BIC. A função com nome legado `gohari_elbow_accuracy` permanece apenas por compatibilidade; o procedimento não calcula um cotovelo.

Não se deve afirmar que a variante atual reproduz o estimador bayesiano do artigo. As diferenças devem ser informadas ao apresentar os resultados. Alterar o critério de seleção ou a estimação demanda um experimento separado acordado com o professor.

## Convergência e limites de iteração

O teto passou a 6.000 nos executores e no menu. Isso permite os casos que chegaram ao teto anterior de 1.000; o algoritmo ainda encerra antes quando satisfaz o critério. Não houve relaxamento das tolerâncias.

O sinal `converged_` do StepMix pode se referir a outra inicialização. Registramos também as iterações da melhor inicialização, se atingiu o teto e se sua convergência foi confirmada. Terminar exatamente no teto é classificado conservadoramente como não confirmado, não como prova de divergência.

Um resultado completo e com arquivos íntegros pode ter convergência não confirmada. Examine esses diagnósticos antes da interpretação científica. Nenhum candidato foi excluído automaticamente da seleção pela acurácia.

## Langseth: limite da correspondência com a referência

Langseth e Nielsen (2006), [Classification using Hierarchical Naïve Bayes models](https://link.springer.com/content/pdf/10.1007/s10994-006-6136-2.pdf), pp. 144–146, descrevem estados inicialmente associados deterministicamente a combinações dos filhos e colapsos orientados por MDL preditivo aproximado. O código atual aprende parâmetros por EM e usa atribuições MAP para as contagens do colapso, com fusão ponderada pelas massas marginais. Essa escolha é uma adaptação, cuja equivalência ao procedimento determinístico original não foi demonstrada. Foram mantidos os cálculos atuais; a revisão do artigo não autoriza substituí-los silenciosamente.

## Avaliação e dados

Os métodos devem usar os mesmos índices de treino/teste, número de folds, dados e semente. Toda transformação ajustável deve ser estimada exclusivamente no treino de cada fold. O teste não escolhe componentes ou configurações. Resultados de protocolos ou versões diferentes devem ficar separados.

Os 16 CSVs `Features_BIN_*` disponíveis já estão discretizados. As variantes `_NUM` examinadas também têm poucos valores distintos. Não é possível recuperar os valores contínuos originais desses códigos. A busca em `D:/IC` encontrou outras cópias discretizadas, sem uma base contínua agrícola identificada.

Os testes com dados contínuos embarcados no scikit-learn verificam o funcionamento do KBins, não o ganho nas bases agrícolas. Para esse experimento agrícola, ainda são necessários os embeddings/atributos originais anteriores à discretização.

As quatro arquiteturas aplicadas ao mesmo conjunto de imagens não constituem quatro conjuntos independentes. Médias entre os 16 CSVs são descrições desse conjunto de experimentos; não substituem análise estatística que considere essa dependência. Uma rodada de cinco folds e uma semente também não comprova superioridade geral de um método.
