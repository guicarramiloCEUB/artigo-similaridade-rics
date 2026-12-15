# Diário de Execução dos Experimentos (Caderno de Laboratório)

> Registro cronológico, objetivo e auditável de todas as ações executadas na condução científica das Sprints 1 a 4 do artigo.  
> *(Para a história de desenvolvimento do sistema Infoco/service-nlp entre abril e dezembro/2026, ver [`historico_cronologico_projeto.md`](historico_cronologico_projeto.md).)*

---

## 2026-12-15 — Estruturação e Início da Sprint 1

### 1. Decisões Metodológicas Fechadas
- **Escopo experimental:** Pacote Essencial completo (`mBERT` → `Legal-BERT v0` → `v1` → `v2` na busca 1-N; ablação completa do grafo N-N + Penhasco do RRF + Louvain/Componentes; rotulagem `v1` vs. `v2.1`; engenharia/latência/memória).
- **Avaliação humana:** cega com **2 avaliadores** independentes (autor + colega/analista SSGP) e cálculo de **Kappa de Cohen ($\kappa$)**.
- **Grupos manuais de DEV (`Opção A`):** **ignorados como *ground truth*** por origem informal de DEV e viés de seleção da v1; substituídos por ***TREC Pooling* cego** (Exp. 1B) + **adjudicação estratificada cega** (Exp. 4).
- **Armazenamento do `mBERT`:** mantido **fora do banco** em arquivo NumPy binário (`emb_mbert_ementa.npy`, ~62 MB), evitando alterações de schema no `infoco`.
- **Estrutura criada:** `/home/guicarramilo/git/artigo-similaridade-rics/` com diretórios separados para `historico/`, `duvidas/`, `esqueletos_e_templates/`, `protocolo_experimental/` e `sprint_1` a `sprint_4`.

### 2. Auditoria Inicial de `dbInfocoLocal` (Antes da Drenagem da Fila)
- `api_requerimento` total: **`20.338`** (`20.196` ativos, `142` inativos).
- Ativos com `embedding_ementa`: **`18.712`** (`1.484` ausentes, dos quais `1.460` estavam com `flg_processar = TRUE`, `23` reais `IDs 19191–19213` com `flg_processar = FALSE`, e `1` sintético `ID 20356` `[TESTE]`).
- Ativos com `keywords_ementa` não vazia: **`18.685`** (`27` registros com `embedding_ementa` preenchido e `keywords_ementa` vazia).
- Ativos com `embedding_assunto`: **`20.196`** (100%).
- Registros sintéticos/anômalos identificados na base ativa: **`7`** (`ano NOT BETWEEN 2000 AND 2026`, `LENGTH(TRIM(dsc_ementa)) < 15`, URL `http(s)://` ou prefixo `[TESTE]`).

### 3. Nivelamento da Base Local (`cmd_processamento_similaridade`)
- **Ação executada pelo autor:** execução de `python manage.py cmd_processamento_similaridade` contra `dbInfocoLocal` utilizando o `service-nlp` local (`dominguesm/legal-bert-base-cased-ptbr` + `spaCy pt_core_news_md` + 80 *stop words* de entropia).
- **Resultado verificado imediatamente após a execução:**
  - `com_emb_ementa`: `18.712` $\to$ **`20.172`** (`+1.460` processados com sucesso).
  - `com_keywords` (não vazia): `18.685` $\to$ **`20.143`** (`+1.458`, mantendo o efeito real de esvaziamento em casos limítrofes de *stop words*).
  - Restantes `sem_emb_ementa`: **`24`** (`IDs 19191–19213` com `flg_processar = FALSE` + `ID 20356` `[TESTE]`).
- **Pendência para fechar o Passo 1.2:** confirmar se os `23` registros `19191–19213` também serão marcados com `flg_processar = TRUE` e processados, ou excluídos pelo critério explícito `embedding_ementa IS NOT NULL` no funil de elegibilidade.

### 4. Scripts da Sprint 1 Criados e Execução do Passo 1.2 (`01_exportar_snapshot.py`)
- Scripts criados (todos documentados função a função):
  - [`01_exportar_snapshot.py`](../sprint_1_snapshot_e_baselines/scripts/01_exportar_snapshot.py)
  - [`02_gerar_mbert.py`](../sprint_1_snapshot_e_baselines/scripts/02_gerar_mbert.py)
  - [`03_validar_snapshot.py`](../sprint_1_snapshot_e_baselines/scripts/03_validar_snapshot.py)
- **Execução de `01_exportar_snapshot.py` concluída em `2026-12-15T22:05:01Z` (somente-leitura em `localhost:5432/dbinfoco`):**
  - **Funil de elegibilidade oficial:** `20.338` brutos → `20.196` ativos → `-5` ano anômalo → `-1` ementa curta (`<15` chars) → `-1` URL/`[TESTE]` → `-23` sem `embedding_ementa` (`IDs 19191–19213` com `flg_processar=FALSE`) → **`20.166` RICs congelados (`2023–2026`)**.
  - **Estatísticas congeladas:** cobertura regex `95,92%` (`19.343/20.166`), `keywords_ementa` não vazia `20.139/20.166` (`27` vazias pós-entropia), `siorg` presente `18.033/20.166` (`2.133` ausentes); médias de caracteres: ementa `238,15`, prefixo `76,50`, assunto `153,70`, keywords `95,74`.
  - **Artefatos gerados em `sprint_1_snapshot_e_baselines/dados/`:**
    - `snapshot_rics.csv` (`12,69 MB`, SHA-256 `49ab5a05...`)
    - `snapshot_rics.jsonl` (`15,55 MB`, SHA-256 `792e1314...`)
    - `ids.npy` (`0,16 MB`, SHA-256 `2b78cdb7...`)
    - `emb_legal_ementa.npy` (`61,95 MB`, SHA-256 `34bc96f1...`)
    - `emb_legal_assunto.npy` (`61,95 MB`, SHA-256 `39d8eb07...`)
    - `stopwords_entropia_80.json` (`80` termos, SHA-256 `6f95c2bd...`)
    - `registros_excluidos_funil.json` (`30` registros auditados)
    - `manifesto_snapshot.json`
- **Próximo passo (Passo 1.3):** rodar `02_gerar_mbert.py` (GPU ou CPU local/`service-nlp`) para produzir `emb_mbert_ementa.npy` e validar tudo com `03_validar_snapshot.py`.

### 5. Fechamento Completo da Sprint 1 (Passos 1.3, 1.4 e 1.5 — `2026-12-15`)
- **Passo 1.3 (`02_gerar_mbert.py --checar-paridade-legal --batch-size 64`):**
  - Checagem de paridade `Legal-BERT` sobre `100` documentos sorteados (`SEED = 19372`): **`min_cos = 0.99999988`**, **`max |1 - cos| = 1.19e-07`** (equivalência numérica no limite de precisão `float32`).
  - Baseline `bert-base-multilingual-cased` gerado sobre todos os `20.166` RICs em `23m16s` (`4,42s/lote`, CPU via `.venv` do `service-nlp`), salvo em `emb_mbert_ementa.npy` (`[20166, 768]`, `61,95 MB`).
- **Passo 1.4 (`03_validar_snapshot.py`):**
  - Status: **`APROVADO (0 erros)`** — todos os hashes `SHA-256`, alinhamento de `ids.npy`, shapes `[20166, 768]`, ausência de `NaN`/`Inf` e normas positivas verificados nas 3 matrizes (`emb_legal_ementa.npy`, `emb_legal_assunto.npy`, `emb_mbert_ementa.npy`).
  - Relatório salvo em `sprint_1_snapshot_e_baselines/dados/resumo_sprint_1.md`.
- **Passo 1.5 (`04_exportar_bm25_paradedb.py` — Cache real do ParadeDB para uso 100% offline):**
  - `bm25_consultas_1n_completo.jsonl.gz`: **`0,32 MB`** (`0,6s`) — retorno completo do `ParadeDB` para as `30` consultas estratificadas congeladas do *TREC Pooling* (`consultas_trec_30.json`) + os `6` RICs diagnósticos (*Janja × Cozinha Solidária*).
  - `bm25_paradedb_top80.jsonl.gz`: **`6,88 MB`** (`227,2s`, `11,3 ms/nó efetivo`, `20` threads) — top-80 real do `ParadeDB` para todos os `20.166` RICs do *snapshot*.
  - Manifesto com `SHA-256` salvo em `manifesto_bm25_paradedb.json`.
- **Estado atual:** **Sprint 1 100% concluída.** Todos os experimentos de qualidade e ablação (Exps. 1, 2, 3 e 4 + Exp. 5B) estão liberados para execução **100% offline** em casa; apenas o benchmark de latência/Recall HNSW ao vivo (Exp. 5A/5C, ~2 min) dependerá do PostgreSQL no trabalho.
