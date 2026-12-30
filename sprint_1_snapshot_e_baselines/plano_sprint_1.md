# Plano Detalhado — Sprint 1: Higienização da Base, Congelamento do *Snapshot* e Baselines em GPU

> **Objetivo da Sprint 1:** produzir uma base experimental **única, limpa, congelada e auditável** (`N ≈ 20.191` RICs reais) na qual **todos** os modelos (`mBERT`, `Legal-BERT ementa`, `keywords_ementa` e `Legal-BERT assunto`) cubram exatamente o **mesmo conjunto de IDs**, com equivalência numérica verificada e sem modificar o banco de produção.

---

## 1. Diagnóstico Real da Base Atual (`dbInfocoLocal`)

Auditoria realizada em 15/12/2026 diretamente sobre a base local antes de iniciar os experimentos:

| Item Auditado | Valor Atual | Diagnóstico e Ação na Sprint 1 |
| :--- | :---: | :--- |
| Total de registros em `api_requerimento` | `20.338` | `142` inativos (`flg_ativo = False`) excluídos na entrada |
| RICs ativos (`flg_ativo = True`) | `20.196` | Base de partida (0 sem `dsc_ementa`, 0 sem `embedding_assunto`) |
| **Registros sintéticos de DEV ativos** | **5** (`IDs 20182, 20183, 20184, 20185` + 1 com `ano 6767`; ementas `"a"`, `"asd"`) | **Excluir por regra objetiva** (`ano BETWEEN 2000 AND 2026` e `LENGTH(TRIM(dsc_ementa)) >= 15`) e registrar no funil de higienização do artigo |
| **Ativos sem `embedding_ementa`** | **`1.484`** | **Nivelar no *snapshot* em GPU** com `dominguesm/legal-bert-base-cased-ptbr` (validando equivalência `< 1e-5` em 100 docs contra o banco) |
| **Ativos sem `keywords_ementa`** | **`1.511`** (`1.484` não processados + **`27`** esvaziados pelas 80 *stop words*) | Gerar `keywords_ementa` para os `1.484` faltantes com exatamente o mesmo código de `KeywordsService` (`spaCy pt_core_news_md` + 80 *stop words* congeladas). **Preservar os 27 esvaziados** como achado real do método (não preencher manualmente!) |
| **Embeddings `mBERT` (`bert-base-multilingual-cased`)** | **`0`** | **Gerar em GPU** para 100% dos `N` docs sobre `dsc_ementa` com exatamente o mesmo pipeline (`SentenceTransformer`, 768d, *mean pooling*) |
| **Ativos sem `siorg_orgao_destinatario`** | **`2.163`** (10,7%) | Documentar explicitamente na Seção 4.1 (e comparar cobertura do SIORG vs. destinatário extraído por regex) |
| **Grupos manuais (`origem_grupo = 'manual'`)** | `20` grupos em DEV | **Decisão fechada (Opção A):** **ignorados como *ground truth*** por terem sido criados informalmente em DEV (e enviesados pela v1). Substituídos por ***TREC Pooling* + Adjudicação Cega** (2 avaliadores + $\kappa$ de Cohen) na Sprint 3 |

---

## 2. O que Entra (e o que NÃO Entra) no Artigo Final sobre a Sprint 1

### O que DEVE aparecer no artigo (Seção 3.1 / Seção 4.1)
1. **Funil de Elegibilidade do Corpus (*Data Filtering Funnel*):** tabela ou parágrafo objetivo mostrando cada corte (`20.338` registros brutos $\to$ `20.196` ativos $\to$ remoção de registros sintéticos de teste $\to$ `N = 20.191` RICs válidos congelados, com janela temporal real, data do *snapshot* e *hash* `SHA-256`).
2. **Tabela de Artefatos e Paridade Justa entre Modelos:** listar explicitamente os dois *encoders* (`bert-base-multilingual-cased` e `dominguesm/legal-bert-base-cased-ptbr`), confirmando paridade metodológica (mesmo `N`, mesmo *framework* `SentenceTransformer`, dimensão `768`, *mean pooling*, mesma normalização de entrada e verificação de erro máximo `< 1e-5` entre a geração em GPU e os vetores pré-existentes no PostgreSQL).
3. **Transparência sobre os 27 casos de `keywords_ementa` vazia:** relatar quantitativamente (ex.: `X` ementas incompletas na origem + `Y` ementas legítimas cujos *tokens* foram integralmente absorvidos pelas 80 *stop words* de entropia) como evidência empírica para a seção de limitações.

### O que NÃO precisa aparecer no artigo
- Histórico operacional de migrações Django, filas pendentes ou como os `1.484` registros ficaram sem processar no ambiente local.
- Detalhes de infraestrutura irrelevantes para a reprodutibilidade científica (nomes de branches, ajustes de CI/CD).

---

## 3. Passo a Passo de Execução da Sprint 1

### Passo 1.1 — Inspeção final de anomalias e aprovação do filtro de higienização
- Verificar todos os registros ativos que falhem em:
  - `ano_requerimento NOT BETWEEN 2000 AND 2026` ou `IS NULL`
  - `LENGTH(TRIM(dsc_ementa)) < 15`
  - URLs/padrões de teste (`http://`, `https://`, etc. como no Grupo `5`)
- Cravar a regra exata de exclusão no script de exportação (100% reproduzível por código, sem remoção manual ad-hoc).

### Passo 1.2 — Script 1: Exportação e Congelamento do *Snapshot* (`01_exportar_snapshot.py`)
- **Somente-leitura** contra `dbInfocoLocal` (não altera nenhuma tabela!).
- Gera em `sprint_1_snapshot_e_baselines/dados/`:
  - `snapshot_rics.parquet`: `id`, `ano_requerimento`, `siorg_orgao_destinatario`, `json_autor`, `dsc_ementa`, `dsc_prefixo`, `dsc_assunto`, `keywords_ementa` (já completando os `1.484` faltantes via `spaCy pt_core_news_md` + lista congelada das 80 *stop words*).
  - `emb_legal_ementa_banco.npy` + `emb_legal_ementa_mask.npy` (vetores já existentes no banco e máscara dos `1.484` a preencher).
  - `emb_legal_assunto.npy` (`N × 768`, `float32`, já 100% completo no banco).
  - `stopwords_entropia_80.json`: as 80 *stop words* oficiais exportadas de `api_configuracao`.
  - `manifesto_snapshot.json`: data UTC, contagem em cada passo do funil de higienização, `SEED = 19372`, e *hash* `SHA-256` dos arquivos.

### Passo 1.3 — Script 2: Geração em GPU (`02_gerar_embeddings_gpu.py` / Notebook Colab)
- Script autocontido (roda tanto em GPU local quanto no Google Colab enviando apenas `snapshot_rics.parquet`):
  1. **Validação de paridade (`Legal-BERT`):** calcula `legal-bert-base-cased-ptbr` sobre `100` documentos sorteados (`seed = 19372`) que já têm `embedding_ementa` no banco e exige `max_cosine_diff < 1e-4` (provando que o ambiente GPU reproduz fielmente o `service-nlp`).
  2. **Nivelamento de `v0/v1`:** gera `embedding_ementa` para os `1.484` registros faltantes e salva o tensor completo `emb_legal_ementa.npy` (`N × 768`, `float32`).
  3. **Baseline `mBERT`:** gera `emb_mbert_ementa.npy` (`N × 768`, `float32`) usando `bert-base-multilingual-cased` sobre `dsc_ementa` para todos os `N` documentos.
  4. Salva `ambiente_gpu.json` (modelo de GPU, versão PyTorch/CUDA/`sentence-transformers`, tempo total de codificação de cada modelo).

### Passo 1.4 — Script 3: Validação de Sanidade (`03_validar_snapshot.py`)
- Verifica automaticamente:
  - Shape idêntico `(N, 768)` em `emb_mbert_ementa.npy`, `emb_legal_ementa.npy` e `emb_legal_assunto.npy`.
  - Zero `NaN` / `Inf` e nenhuma norma vetorial nula (`||v|| > 0`).
  - Alinhamento exato da ordem de `id` entre `.parquet` e todos os `.npy`.
  - Relatório resumido (`resumo_sprint_1.md`) pronto para alimentar a **Tabela 1** do artigo!

---

## 4. Decisão Fechada sobre os Grupos Manuais (`Opção A`)

Os grupos manuais existentes em DEV (`origem_grupo = 'manual'`) serão **ignorados como *ground truth*** por risco de viés de seleção da v1 e origem informal de testes. Em seu lugar, o artigo adota o padrão ouro de avaliação em Recuperação de Informação:

- **Para Busca 1-N (Exp. 1B — *TREC Pooling* Cego):** sorteamos **25–30 consultas reais** (estratificadas por órgão/tema) e montamos um *pool* cego com o *top*-5 de cada sistema (`mBERT`, `v0`, `v1`, `v2-Lin`, `v2-RRF`) — após desduplicação (~250–300 pares), os 2 avaliadores julgam cegamente com rubrica 0/1/2, gerando **nDCG@10, MRR, MAP e Precisão@5 100% livres de viés da v1** + **$\kappa$ de Cohen**.
- **Para Agrupamento N-N (Exp. 3 e 4):** avaliação estrutural/topológica completa do grafo (curva do Penhasco do RRF, distribuição de tamanhos, cobertura, `TEMATICO_ESTOURADO`) combinada à **Precisão estratificada cega (100 pares novos)** + auditoria cega dos **18 grupos `COLISAO_FORMULA`** + avaliação A/B cega da **rotulagem v1 vs. v2.1 (40 clusters)**.

## 5. Formato Físico do *Snapshot* (sem criar colunas no banco para `mBERT`)

O banco `dbInfocoLocal` **não** recebe coluna nova para `mBERT` (zero migrations descartáveis). Os artefatos congelados vivem em `sprint_1_snapshot_e_baselines/dados/`:

- `snapshot_rics.parquet` e `snapshot_rics.csv` (~10 MB — apenas textos e metadados, sem vetores, fácil de inspecionar)
- `ids.npy` — vetor `int64` de tamanho `N` garantindo alinhamento posicional exato
- `emb_mbert_ementa.npy` — matriz `(N, 768)` `float32` (~62 MB, `bert-base-multilingual-cased` via `service-nlp`)
- `emb_legal_ementa.npy` — matriz `(N, 768)` `float32` (~62 MB, `dominguesm/legal-bert-base-cased-ptbr` em `dsc_ementa`)
- `emb_legal_assunto.npy` — matriz `(N, 768)` `float32` (~62 MB, `dominguesm/legal-bert-base-cased-ptbr` em `dsc_assunto`)
- `stopwords_entropia_80.json` e `manifesto_snapshot.json` (funil de higienização, `SEED = 19372`, versões e `SHA-256`)
