# Predição de Evasão de Clientes (Telco Customer Churn) — MVP Sistemas Inteligentes

Aplicação full stack de Machine Learning desenvolvida para prever a probabilidade de cancelamento (*churn*) de clientes de uma operadora de telecomunicações. O projeto abrange desde a análise, pré-processamento, treinamento e comparação de algoritmos clássicos no Google Colab até a disponibilização do modelo em uma API Flask com interface web e testes automatizados via PyTest.

---

## Sumário

1. [Visão Geral do Problema e Dataset](#1-visão-geral-do-problema-e-dataset)
2. [Arquitetura do Repositório](#2-arquitetura-do-repositório)
3. [Pipeline de Machine Learning e Resultados](#3-pipeline-de-machine-learning-e-resultados)
4. [Como Executar Localmente](#4-como-executar-localmente)
5. [Testes Automatizados com PyTest](#5-testes-automatizados-com-pytest)
6. [Boas Práticas de Desenvolvimento de Software Seguro](#6-boas-práticas-de-desenvolvimento-de-software-seguro)
7. [Demonstração em Vídeo](#7-demonstração-em-vídeo)

---

## 1. Visão Geral do Problema e Dataset

Antecipar quais clientes apresentam maior propensão à evasão (`Churn = Yes`) permite que equipes de retenção atuem proativamente com ofertas e suporte direcionado.

- **Dataset:** Telco Customer Churn (`dataset/Telco-Customer-Churn.csv`)
- **Dimensões:** 7.043 registros e 21 colunas originais (19 atributos preditivos após a remoção de `customerID` e separação do alvo `Churn`)
- **Variável alvo:** `Churn` (`No` -> `0`, `Yes` -> `1`), com proporção aproximada de 26,54% de casos positivos

---

## 2. Arquitetura do Repositório

```text
MVP-Sistemas-Inteligentes/
├── backend/
│   ├── model/
│   │   └── telco_churn_pipeline.joblib   # Pipeline completo (pré-processamento + modelo SVM)
│   ├── tests/
│   │   └── test_model.py                 # Testes automatizados de limiares com PyTest
│   └── app.py                            # Servidor Flask e endpoint /predict
├── dataset/
│   └── Telco-Customer-Churn.csv          # Base de dados utilizada no projeto
├── frontend/
│   └── index.html                        # Interface web para consulta de predições
├── notebook/
│   └── colab.ipynb                       # Notebook reprodutível de modelagem e avaliação
├── requirements.txt                      # Dependências do projeto
└── README.md                             # Documentação do projeto
```
---

## 3. Pipeline de Machine Learning e Resultados

O fluxo experimental no notebook (notebook/colab.ipynb) segue boas práticas para evitar data leakage:

1. Carga Reprodutível: leitura direta do CSV a partir da URL raw no GitHub.
2. Limpeza e Divisão Estratificada: remoção de customerID, conversão de TotalCharges para numérico (errors="coerce") e divisão estratificada em treino (80% — 5.634 amostras) e teste (20% — 1.409 amostras) com random_state=42.
3. Pré-processamento Encapsulado: ColumnTransformer e Pipeline com imputação pela mediana (SimpleImputer) e escalonamento (StandardScaler / MinMaxScaler) para variáveis numéricas, e imputação pela moda + OneHotEncoder(handle_unknown="ignore", sparse_output=False) para variáveis categóricas.
4. Modelagem e Otimização: comparação entre KNN, Árvore de Classificação (DecisionTreeClassifier), Naive Bayes (GaussianNB) e SVM (SVC) utilizando StratifiedKFold (5 folds) e GridSearchCV otimizado por F1-Score.

Desempenho no Conjunto de Teste (Holdout)

<img width="410" height="157" alt="image" src="https://github.com/user-attachments/assets/afc17788-60de-478d-ace4-66de107ddc00" />

- Matriz de Confusão do Modelo Vencedor (SVM): 768 Verdadeiros Negativos, 287 Verdadeiros Positivos, 267 Falsos Positivos e 87 Falsos Negativos.
- Exportação: o pipeline completo vencedor foi salvo em backend/model/telco_churn_pipeline.joblib via joblib, assegurando que as mesmas transformações do treino sejam aplicadas na inferência.

---

## 4. Como Executar Localmente

Pré-requisitos:
- Python 3.12 instalado

Passo a Passo:

1. Clone o repositório e acesse a pasta do projeto:
   
  git clone [https://github.com/laurabonilauri-lang/MVP-Sistemas-Inteligentes.git](https://github.com/laurabonilauri-lang/MVP-Sistemas-Inteligentes.git)
cd MVP-Sistemas-Inteligentes

2. Crie e ative um ambiente virtual:
   
   python -m venv .venv
.\.venv\Scripts\Activate.ps1

3. Instale as dependências:
   
   pip install -r requirements.txt
  
4. Inicie o servidor flask:
   
   python backend/app.py
   
5. Acesse a aplicação no navegador:
   
   Abra http://127.0.0.1:5000, preencha os atributos do cliente e clique em Prever Churn.


   ---

   ## 5. Testes Automatizados com PyTest

   O arquivo backend/tests/test_model.py carrega o pipeline exportado (telco_churn_pipeline.joblib), reconstrói o conjunto de teste estratificado e valida se o modelo atende aos limiares mínimos de desempenho definidos (Accuracy >= 0.72, F1-Score >= 0.60 e Recall >= 0.70).

Para executar a suíte de testes:

pytest -v

---

## 6. Boas Práticas de Desenvolvimento de Software Seguro

Durante o desenvolvimento da solução, foram considerados princípios de segurança e privacidade alinhados à proteção de dados e à confiabilidade de sistemas baseados em Machine Learning:

- Anonimização e Minimização de Dados: a coluna customerID foi descartada antes do treinamento para evitar o processamento desnecessário de identificadores únicos. Em um cenário produtivo de telecomunicações (em conformidade com a LGPD), dados pessoais identificáveis (nome, CPF, telefone ou endereço) devem ser anonimizados ou pseudonimizados antes da ingestão, trafegando apenas os atributos estritamente necessários para a inferência e sem persistência de dados sensíveis em logs de requisição.

- Validação e Sanitização de Entradas: o endpoint POST /predict verifica se o corpo da requisição é um JSON válido, valida a presença obrigatória das 19 features esperadas e realiza a conversão explícita de tipos (int, float e str normalizada) antes de repassar os dados ao pipeline, bloqueando payloads incompletos ou malformados com status HTTP 400.

- Integridade na Desserialização e Controle de Dependências: arquivos serializados com joblib/pickle podem representar vetor de execução arbitraria caso sejam adulterados; por isso, o carregamento é restrito ao artefato versionado internamente no repositório (backend/model/telco_churn_pipeline.joblib), mantendo versões fixadas no requirements.txt para evitar incompatibilidades entre treino e inferência.

- Tratamento Seguro de Erros: exceções internas inesperadas durante a predição são capturadas no back-end e respondidas com mensagem genérica (HTTP 500), evitando o vazamento de stack traces, caminhos de diretórios ou detalhes da infraestrutura para o cliente.

---

## 7. Demonstração em Vídeo

- Link para o vídeo:
  https://youtu.be/J1z7MQEwrIU

- Link para o notebook no Google Colab:
  https://colab.research.google.com/drive/1zjcvGR803jxkXlj5baotj39Hl9TvmIau?usp=sharing
