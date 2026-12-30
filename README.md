# Detecção de Fraude em Cartão de Crédito

Projeto completo de Machine Learning para detecção de fraude em transações reais de cartão de crédito, desenvolvido para o desafio prático da **DIO**. O notebook percorre todo o pipeline — da coleta direta via URL à explicação global e local com **SHAP** — tratando o desbalanceamento severo com foco nas métricas corretas (**Recall**, **Precisão**, **F1-Score** e **PR-AUC** da classe de fraude).

---

## Sumário

1. [O Problema e Por Que a Acurácia Engana](#1-o-problema-e-por-que-a-acurácia-engana)
2. [Estrutura do Repositório](#2-estrutura-do-repositório)
3. [Preparação dos Dados e Engenharia de Variáveis](#3-preparação-dos-dados-e-engenharia-de-variáveis)
4. [Comparação entre Modelos e Técnicas de Balanceamento](#4-comparação-entre-modelos-e-técnicas-de-balanceamento)
5. [Limiar de Decisão Escolhido e Explicabilidade com SHAP](#5-limiar-de-decisão-escolhido-e-explicabilidade-com-shap)
6. [O Que Mudou em Relação ao Que a Expert Fez](#6-o-que-mudou-em-relação-ao-que-a-expert-fez)
7. [Como Executar](#7-como-executar)
8. [Limitações e Próximos Passos](#8-limitações-e-próximos-passos)

---

## 1. O Problema e Por Que a Acurácia Engana

A base pública contém **284.807 transações** realizadas ao longo de dois dias, sendo:

- **284.315 transações normais (`Class = 0`)** — **99,8273%**
- **492 fraudes (`Class = 1`)** — **0,1727%** (razão de aproximadamente **577,9 : 1**)

As variáveis `V1` a `V28` foram anonimizadas via **PCA** para proteger a privacidade dos clientes; `Time` indica os segundos decorridos desde a primeira transação e `Amount` registra o valor monetário.

Nesse cenário de raridade extrema, **a acurácia engana**. No próprio notebook, um `DummyClassifier(strategy="most_frequent")` que responde *"não é fraude"* para todas as transações obteve:

- **Acurácia:** `99,8326%`
- **Recall (Fraude):** `0,0000` (0 de 95 fraudes detectadas)
- **Precisão (Fraude):** `0,0000`
- **F1-Score (Fraude):** `0,0000`
- **PR-AUC:** `0,0017`

Por isso, toda a avaliação foi conduzida na **classe de fraude (`Class = 1`)**:

- **Recall:** fração das fraudes reais capturadas pelo modelo (reduz prejuízo financeiro direto — *falso negativo*).
- **Precisão:** fração das transações sinalizadas que eram realmente fraude (evita bloquear clientes legítimos — *falso positivo*).
- **F1-Score:** média harmônica entre Precisão e Recall.
- **PR-AUC (Average Precision):** área sob a curva Precisão-Recall — a métrica agregada mais informativa em problemas altamente desbalanceados, ao contrário da curva ROC, que permanece otimista por causa do grande volume de verdadeiros negativos.

---

## 2. Estrutura do Repositório

```text
deteccao-fraude-cartao-credito/
├── deteccao_fraude_cartao_credito.ipynb   # Notebook completo com todas as saídas e 14 gráficos salvos
├── requirements.txt                       # Dependências Python para reprodução local
├── .gitignore                             # Ignora arquivos *.csv (dataset > 100 MB) e caches
└── README.md                              # Documentação do projeto e resultados
```

> **Nota sobre a base de dados:** o arquivo `creditcard.csv` ultrapassa o limite de 100 MB do GitHub e **não é versionado neste repositório**. O notebook o carrega diretamente em memória pela URL oficial:
> `https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`

---

## 3. Preparação dos Dados e Engenharia de Variáveis

1. **Verificação de integridade e limpeza de duplicatas:**
   - **0 valores ausentes** no dataset.
   - Foram identificadas e removidas **1.081 linhas duplicadas exatas** (`1.062` normais e `19` fraudes) *antes* da separação entre treino e teste, evitando vazamento de dados (cópias idênticas nos dois conjuntos inflariam as métricas).
   - Dataset limpo: **283.726 transações** (`99,8333%` normais e `0,1667%` fraudes).
2. **Transformação de valor:** aplicação de `np.log1p(Amount)` (`Amount_log`) para reduzir a forte assimetria à direita de `Amount`.
3. **Variáveis temporais/comportamentais (ideia de evolução):**
   - `Hour_sin` e `Hour_cos`: codificação cíclica da hora do dia extraída de `Time` (23h e 0h ficam próximas).
   - `Time_diff_log`: `np.log1p` do intervalo em segundos desde a transação imediatamente anterior (`Time.diff()`), capturando rajadas de atividade sem olhar para o futuro. *(Limitação: sem ID do cartão, o intervalo é global.)*
   - No teste comparativo com XGBoost, o conjunto com features temporais empatou em PR-AUC (`0,8117`), elevou ligeiramente a Precisão (`0,8636` → `0,8824`) e o F1 (`0,8306` → `0,8333`), reduzindo de `12` para `10` falsos positivos.
4. **Divisão estratificada (`stratify=y`, 80% / 20%):**
   - **Treino:** `226.980` amostras (`378` fraudes — `0,1665%`, `scale_pos_weight = 599,48`)
   - **Teste:** `56.746` amostras (`95` fraudes — `0,1674%`)
5. **Padronização sem *data leakage*:** o `StandardScaler` foi encapsulado dentro de `Pipeline` / `ImbPipeline`, sendo ajustado exclusivamente no treino (e em cada fold da validação cruzada).

---

## 4. Comparação entre Modelos e Técnicas de Balanceamento

### 4.1 Modelos com `Pipeline` e Ponderação de Classe (limiar = `0,50`)

Resultados avaliados no conjunto de teste (`56.746` transações, sendo `95` fraudes), ordenados por **PR-AUC**:

| Modelo | Acurácia | Precisão (1) | Recall (1) | F1 (1) | PR-AUC | ROC-AUC | VP | FP | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (`class_weight='balanced'`)** | 99,9507% | **0,9589** | 0,7368 | **0,8333** | **0,8118** | 0,9481 | 70 | 3 | 25 |
| **XGBoost (`scale_pos_weight`)** | 99,9471% | 0,8824 | 0,7895 | **0,8333** | 0,8117 | **0,9713** | 75 | 10 | 20 |
| HistGradientBoosting (`balanced`) | 99,6511% | 0,2980 | 0,8000 | 0,4343 | 0,7088 | 0,9659 | 76 | 179 | 19 |
| Regressão Logística (baseline) | 99,9172% | 0,8636 | 0,6000 | 0,7081 | 0,6998 | 0,9565 | 57 | 9 | 38 |
| Regressão Logística (`balanced`) | 97,3796% | 0,0527 | **0,8632** | 0,0993 | 0,6814 | 0,9671 | 82 | 1.474 | 13 |
| Dummy (sempre 0) | 99,8326% | 0,0000 | 0,0000 | 0,0000 | 0,0017 | 0,5000 | 0 | 0 | 95 |

### 4.2 Undersampling vs. Oversampling / SMOTE vs. Ponderação (`ImbPipeline`, limiar = `0,50`)

Todas as reamostragens foram executadas **exclusivamente dentro do treino** via `imblearn.pipeline.Pipeline`:

| Estratégia | Precisão (1) | Recall (1) | F1 (1) | PR-AUC | ROC-AUC | VP | FP | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LogReg + RandomUnderSampler | 0,0488 | **0,8737** | 0,0924 | 0,5672 | 0,9583 | 83 | 1.618 | 12 |
| LogReg + SMOTE | 0,0496 | **0,8737** | 0,0938 | 0,6878 | 0,9658 | 83 | 1.591 | 12 |
| RandomForest + RandomUnderSampler | 0,0854 | **0,8737** | 0,1556 | 0,6991 | 0,9750 | 83 | 889 | 12 |
| LogReg + RandomOverSampler | 0,0535 | 0,8632 | 0,1007 | 0,6810 | 0,9673 | 82 | 1.452 | 13 |
| XGBoost + RandomUnderSampler | 0,0491 | 0,8632 | 0,0929 | 0,6571 | 0,9774 | 82 | 1.589 | 13 |
| **Ref: XGBoost (`scale_pos_weight`)** | **0,8824** | 0,7895 | **0,8333** | **0,8117** | 0,9713 | 75 | 10 | 20 |
| **XGBoost + SMOTE (`sampling_strategy=0.1`)** | 0,8202 | 0,7684 | 0,7935 | 0,8107 | **0,9798** | 73 | 16 | 22 |
| **Ref: Random Forest (`balanced`)** | **0,9589** | 0,7368 | **0,8333** | **0,8118** | 0,9481 | 70 | 3 | 25 |

**Síntese:** o *undersampling* elevou o recall até `0,8737`, mas ao descartar quase todas as transações normais fez os falsos positivos saltarem para `889–1.618` (precisão abaixo de 9%). A ponderação nativa (`scale_pos_weight` / `class_weight`) e o `SMOTE` moderado preservaram o padrão das transações normais e entregaram o melhor equilíbrio geral (`PR-AUC ≈ 0,81`).

### 4.3 `GridSearchCV` com `StratifiedKFold(n_splits=3)` (foco em Recall)

| Modelo (limiar = `0,50`) | Melhores Hiperparâmetros | Recall CV | Precisão (1) | Recall (1) | F1 (1) | PR-AUC | VP | FP | FN |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LogReg (GridSearch - Recall) | `C=1.0`, `class_weight='balanced'` | 0,9127 | 0,0527 | 0,8632 | 0,0993 | 0,6814 | 82 | 1.474 | 13 |
| RandomForest (GridSearch - Recall) | `n_estimators=200`, `max_depth=8`, `min_samples_leaf=3`, `balanced` | 0,8360 | 0,6579 | 0,7895 | 0,7177 | 0,7694 | 75 | 39 | 20 |
| XGBoost (GridSearch - Recall) | `n_estimators=150`, `max_depth=3`, `lr=0.05`, `scale_pos_weight=599` | 0,8783 | 0,1351 | 0,8421 | 0,2329 | 0,7224 | 80 | 512 | 15 |
| **XGBoost (GridSearch - PR-AUC)** | `n_estimators=300`, `max_depth=5`, `lr=0.05`, `scale_pos_weight=149` | — | **0,8706** | 0,7789 | **0,8222** | **0,8057** | 74 | 11 | 21 |

Esse experimento evidenciou um risco real de otimizar o `GridSearchCV` **exclusivamente** por `recall`: o modelo vence ao aumentar agressivamente `scale_pos_weight`, derrubando a precisão para `0,1351` (512 falsos positivos). Olhando em conjunto para **PR-AUC** (`average_precision`), o XGBoost mantém 74 fraudes capturadas com apenas 11 alertas falsos.

---

## 5. Limiar de Decisão Escolhido e Explicabilidade com SHAP

### 5.1 Ajuste de Limiar (`0,50` → `0,30` e varredura de `0,05` a `0,95`)

| Modelo | Limiar | Precisão (1) | Recall (1) | F1 (1) | VP | FP | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| RandomForest (Pipeline GS) | 0,50 | 0,6579 | 0,7895 | 0,7177 | 75 | 39 | 20 |
| RandomForest (Pipeline GS) | **0,30** | 0,2678 | **0,8316** | 0,4051 | 79 | 216 | 16 |
| RandomForest (Pipeline GS) | 0,20 | 0,1053 | 0,8632 | 0,1876 | 82 | 697 | 13 |
| RandomForest (Pipeline GS) | 0,10 | 0,0268 | 0,9158 | 0,0521 | 87 | 3.156 | 8 |
| XGBoost (Pipeline PR-AUC) | 0,50 | 0,8706 | 0,7789 | 0,8222 | 74 | 11 | 21 |
| XGBoost (Pipeline PR-AUC) | 0,30 | 0,8043 | 0,7789 | 0,7914 | 74 | 18 | 21 |
| **XGBoost (Pipeline PR-AUC)** | **0,20** | **0,7835** | **0,8000** | **0,7917** | **76** | **21** | **19** |
| **XGBoost (Pipeline PR-AUC — ótimo F1)** | **0,81** | **0,9474** | 0,7579 | **0,8421** | 72 | 4 | 23 |

**Decisão e justificativa:**
- No **Random Forest em Pipeline**, reduzir o limiar de `0,50` para `0,30` cumpriu exatamente o objetivo de capturar mais fraudes (`75` → `79`, **Recall `0,8316`**), ao custo de elevar os falsos positivos de `39` para `216`.
- No **XGBoost (Pipeline PR-AUC)**, o teste mostrou que **`0,30` não adicionou nenhum verdadeiro positivo** em relação a `0,50` (`74` fraudes nos dois casos, apenas subindo FP de `11` para `18`). Já a varredura completa identificou dois pontos operacionais superiores:
  - **Limiar `0,20`** (recomendado quando a prioridade é captura de fraude): **Recall `0,8000` (76/95)** com **Precisão `0,7835`** (apenas **21 falsos positivos** em 56.746 transações).
  - **Limiar `0,81`** (máximo F1-Score): **F1 `0,8421`**, **Precisão `0,9474`** (apenas **4 falsos positivos**), mantendo Recall `0,7579` (72/95).

### 5.2 O Que o SHAP Mostrou

Usando `shap.TreeExplainer` no XGBoost ajustado (sobre todas as `95` fraudes reais do teste + `2.000` transações normais sorteadas), o notebook gerou explicações globais (*beeswarm* e barras) e locais (*waterfall* para um verdadeiro positivo, um falso negativo e um falso positivo).

As **10 variáveis mais influentes** pelo impacto médio absoluto (`|SHAP|`) foram:

| Posição | Variável | Média `\|SHAP\|` |
| :---: | :---: | :---: |
| 1 | `V14` | **1,9275** |
| 2 | `V4` | **0,9809** |
| 3 | `V12` | **0,7838** |
| 4 | `V10` | 0,5609 |
| 5 | `V11` | 0,5553 |
| 6 | `V8` | 0,4122 |
| 7 | `V19` | 0,2833 |
| 8 | `V3` | 0,2685 |
| 9 | `V5` | 0,2315 |
| 10 | `V1` | 0,2282 |

Esses achados confirmam a EDA: as mesmas componentes PCA mais correlacionadas com `Class` (`V14`, `V12`, `V10` negativas; `V11`, `V4` positivas) dominam as decisões do modelo, com `V14` exercendo sozinha quase o dobro do impacto médio da segunda colocada (`V4`). Nas análises *waterfall* individuais do notebook, é possível auditar exatamente quais componentes empurraram cada transação acima ou abaixo do limiar.

---

## 6. O Que Mudou em Relação ao Que a Expert Fez

Além de reproduzir integralmente o fluxo das aulas (`read_csv` direto pela URL, `log1p`, `StandardScaler`, `stratify`, Regressão Logística, Random Forest balanceado, XGBoost, curvas ROC/PR, `Pipeline`, ajuste de limiar, `GridSearchCV` e `SHAP`), este projeto implementou evoluções metodológicas e experimentais:

1. **Remoção de `1.081` duplicatas exatas antes do split:** evita que transações idênticas caiam no treino e no teste, eliminando vazamento de dados.
2. **`DummyClassifier` como prova empírica da armadilha da acurácia:** demonstra numericamente os `99,83%` de acurácia com `0%` de recall.
3. **Encapsulamento total em `Pipeline` / `ImbPipeline`:** nenhum `StandardScaler` nem reamostragem toca o conjunto de teste em nenhuma etapa ou fold.
4. **Engenharia de variáveis temporais/comportamentais (`Hour_sin`, `Hour_cos`, `Time_diff_log`):** testada e comparada diretamente contra o conjunto base (`Time`, `Amount_log`).
5. **Comparação adicional de modelo:** inclusão do `HistGradientBoostingClassifier(class_weight='balanced')`.
6. **Experimentos de balanceamento lado a lado:** `RandomUnderSampler`, `RandomOverSampler` e `SMOTE` (com LogReg, Random Forest e XGBoost) comparados contra ponderação nativa de classes (`class_weight` / `scale_pos_weight`).
7. **`GridSearchCV` ampliado (LogReg, Random Forest e XGBoost) com múltiplas métricas:** além de otimizar por `recall`, registrou `precision`, `f1` e `average_precision`, expondo o trade-off de otimizar exclusivamente por recall.
8. **Varredura completa de limiares (`0,05`–`0,95`) no Random Forest e no XGBoost:** comparando `0,50`, `0,30`, `0,20`, `0,10` e o limiar ótimo de F1 (`0,81`).
9. **Explicações locais `SHAP Waterfall` em três cenários:** verdadeiro positivo, caso limítrofe (falso negativo) e falso positivo, além da análise global (*beeswarm* + *bar*).

---

## 7. Como Executar

### No Google Colab
1. Faça upload de `deteccao_fraude_cartao_credito.ipynb` no Colab (ou abra diretamente pelo GitHub).
2. Se `xgboost`, `shap` ou `imbalanced-learn` não estiverem instalados, execute `!pip install -q xgboost shap imbalanced-learn` em uma célula inicial.
3. Clique em **Ambiente de execução → Executar tudo**.

### Localmente
```bash
git clone https://github.com/manuellathomazini/deteccao-fraude-cartao-credito
cd deteccao-fraude-cartao-credito
pip install -r requirements.txt
jupyter notebook deteccao_fraude_cartao_credito.ipynb
```

> **Requisito de rede:** o notebook precisa de acesso à internet na célula de coleta para ler o CSV direto pela URL oficial.

---

## 8. Limitações e Próximos Passos

- **Anonimização via PCA:** as variáveis `V1`–`V28` impedem traduzir diretamente o impacto do SHAP em regras de negócio legíveis (ex.: país, categoria do lojista ou canal de compra).
- **Janela temporal curta e sem ID de cartão:** os dados cobrem apenas 2 dias e não identificam o portador, limitando features comportamentais por cliente (como ticket médio dos últimos 7 dias ou velocidade de uso do cartão).
- **Custo financeiro real:** o próximo passo natural para produção é calibrar o limiar minimizando o custo esperado em reais (perda média de fraude não detectada vs. custo operacional e atrito de um falso bloqueio) e monitorar *data drift* continuamente.
