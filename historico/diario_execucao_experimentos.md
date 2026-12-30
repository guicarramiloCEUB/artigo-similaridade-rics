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

---

## 2026-12-17 — Ambiente Independente e Conclusão do Degrau 1 (Sprint 2)

### 1. Ambiente Reprodutível Isolado (`artigo-similaridade-rics/.venv`)
- Criados `pyproject.toml`, `uv.lock`, `requirements.txt`, `.gitignore` e `.env.example` (Python 3.13.12 via `uv`, independente dos `.venv` do `infoco` e `service-nlp`).
- Pacotes validados: `numpy`, `scipy`, `scikit-learn`, `torch` (CPU), `sentence-transformers`, `spacy` + `pt_core_news_md`, `networkx`, `matplotlib`, `pandas`, `psycopg` e `python-dotenv`.

### 2. Degrau 1 — Baseline e Produção `v1` (`01_degrau1_baseline_e_v1.py` — `19:09 UTC`)
- **Anisotropia (`10.000` pares aleatórios, `SEED = 19372`, congelados em `pares_aleatorios_10k.npy`):**
  - `S0-mBERT`: média `0,8000` · `p50 = 0,7993` · `IQR = 0,0644` · `p95 = 0,8890`
  - `S0-Legal (v0)`: média `0,8380` · `p50 = 0,8431` · `IQR = 0,0660` · `p95 = 0,9206` (`Δ = +0,0380`, Wilcoxon `p < 1e-300`)
- **Entropia de Shannon (`80` *stop words*):** dos `27` RICs com `keywords_ementa` vazia no snapshot, `13` não possuíam marcador de assunto (*boilerplate* puro) e `14` possuíam assunto real totalmente apagado pelas *stop words*.
- **Caso Diagnóstico (*Janja × Cozinha Solidária*, consulta `ID 17252`):**
  - Margem `VP − FP`: `mBERT = +0,0129` → `v0 Legal-BERT = +0,0207`.
  - VP `13257` (*Viagem Janja a Roma*): `#678 (mBERT)` → `#133 (v0)` → **`#9 (v1)`**.
  - FP `5613` (*Cozinha Solidária*, mesmo ministro): `#13 (mBERT)` → `#10 (v0)` → `#26 (v1)` (ainda puxado por `BM25_norm = 0,4203` devido ao vazamento do nome do ministro).
- **30 Consultas TREC (`29` com SIORG) — Concentração de Mesmo Ministério `@10`:**
  - `S0-mBERT = 67,2%` · `S0-Legal (v0) = 65,2%` · `S1-Híbrido (v1) = 80,3%` (Wilcoxon `v0` vs. `v1`: `p = 0,0119`), evidenciando quantitativamente o vazamento de destinatários em `keywords_ementa` na v1.

### 3. Degrau 1 — Engenharia da `v1` (`02_degrau1_engenharia_v1.py` — `19:10 UTC`)
- **Exp. 5B (Memória da Entropia em subprocessos isolados):**
  - `N = 10.000` (`11.446` termos): modo denso `3.660,7 MB` RSS (`4,59s`, ~`4,1×` a matriz teórica de `873 MB`) vs. *chunks* de `1.000`: **`517,5 MB` RSS** (`2,92s`) — **`7,1×` menos RAM** e `1,6×` mais rápido.
  - `N = 20.166` (`17.260` termos): *chunks* rodou inteiro em **`694,2 MB` RSS** (`7,41s`), contra projeção de ~`10,8 GB` no modo denso (`2.655,5 MB` só a matriz base).
- **Exp. 5A (Latência 1-N, `100` consultas × `3` repetições):**
  - `v0` (`torch.stack` já em RAM, sem I/O ORM nem BM25): `p50 = 112,86 ms` · `p95 = 119,46 ms`.
  - `v1` PostgreSQL (`pgvector` + `ParadeDB` consulta SQL única completa com I/O + Dense + BM25): **`p50 = 69,63 ms`** (`1,6×` mais rápido na mediana) · `p95 = 123,62 ms`.

### 4. Degrau 2 — Evolução `v2`, Pool TREC 6 Sistemas e Fidelidade HNSW (`03_degrau2_evolucao_v2.py` — `23:10 UTC`)
- **Anisotropia completa nos mesmos `10.000` pares (`pares_aleatorios_10k.npy`):**
  - `S0-mBERT`: média `0,8000` · `IQR = 0,0644` · `p95 = 0,8890`
  - `S0-Legal v0`: média `0,8380` · `IQR = 0,0660` · `p95 = 0,9206`
  - **`S2-Assunto v2`**: média **`0,7621`** (`Δ = -0,0759` vs. `v0`, Wilcoxon `p < 1e-300`) · **`IQR = 0,1146`** (`+74%` de espalhamento!) · `p95 = 0,9032`.
- **Caso Diagnóstico (*Janja × Cozinha Solidária*, `ID 17252`, 6 sistemas):**
  - FP `5613`: `#13 (mBERT)` → `#10 (v0)` → `#26 (v1)` → `#13.744 (v2-Denso)` → `#112 (v2-Lin)` → **`fora` (`v2-RRF`)**.
  - VP `13257`: `#678 (mBERT)` → `#133 (v0)` → `#9 (v1)` → `#3.290 (v2-Denso)` → `#10 (v2-Lin)` → **`#13 (v2-RRF)`**.
  - Margem `VP − FP`: `mBERT = +0,0129` → `v0 = +0,0207` → **`v2 = +0,1422`** (**`6,87×`** sobre `v0` e **`11,02×`** sobre `mBERT`).
- **30 Consultas TREC (`29` com SIORG) — Concentração de Mesmo Ministério `@10`:**
  - `S0_mBERT = 67,2%` · `S0_Legal_v0 = 65,2%` · `S1_Hibrido_v1 = 80,3%` · **`S2_Assunto_Denso = 50,0%`** (`p = 0,0014` vs. `v0`) · `S2_Assunto_Lin = 77,6%` (`p = 0,0905` vs. `v1`) · **`S2_Assunto_RRF = 65,5%`** (`p = 0,0022` vs. `v1`).
  - Pool cego congelado em `pool_trec_30_6sistemas.json`: **`438` pares únicos** (`14,6` candidatos/consulta).
- **Exp. 5C — Fidelidade real do índice HNSW (`idx_hnsw_embedding_assunto`, `100` consultas):**
  - **Recall@20 médio = `97,35%`** · mediana **`100,00%`** (`78/100` consultas exatas) · `p05 = 85,00%` · latência HNSW puro `p50 = 8,55 ms` · `p95 = 41,28 ms`.

### 5. Degrau 3 — Decomposição Taxonômica Linear, Ablação do Grafo N-N e OVERFETCH (`04_degrau3_decomposicao_e_grafo_nn.py` — `23:26 UTC`)
- **Exp. 2 (Decomposição Linear $O(N)$ em `0,942s`):**
  - População reduzida de `20.166` → **`13.483` nós** (`-6.683` nós, **`-33,14%`**).
  - `FAMILIA`: `1.117` grupos (`7.800` vínculos, máx `2.375`); `SERIE_COESAO`: `23` grupos (`335` vínculos, até `38` membros); `COLISAO_FORMULA`: `18` grupos (`103` vínculos, máx `40`).
- **Exp. 3 — Curva do "Penhasco do RRF" (`assunto`, `mutua`, `Louvain`, `cos >= 0,90`):**
  - `piso ∈ [0,005; 0,010]`: `104.839` arestas pós-RRF (`47.376` finais), `37` estourados (`6.011` nós), maior bloco **`1.955`**, cobertura útil apenas `17,44%`.
  - **Platô exato (zona morta matemática entre $1/61=0{,}01639$ e $2/80=0{,}02500$):** para **`piso ∈ [0,017; 0,025]`**, resultado **100% invariante**: `13.915` arestas pós-RRF (`11.727` finais), **`1.259` clusters ativos (`5.344` nós = `39,64%`)**, apenas **`5` estourados (`370` nós, máx `85`)**.
  - `piso = 0,030`: `4.320` arestas, `0` estourados, mas cobertura cai para `31,67%`; `piso = 0,033`: `0` arestas.
- **Exp. 3 — Ablação Fatorial (cada componente removido degrada fortemente o grafo):**
  - Sem regex (`3A ementa`): estourados saltam `5 → 29` (`370 → 2.667` nós, máx `211`).
  - Sem BM25 (`3B denso puro`): `38` estourados (`5.672` nós, máx `1.616`), cobertura cai para `18,87%`.
  - Sem denso (`3B bm25 puro`): `42` estourados (`10.945` nós, máx `1.136`), cobertura cai para `15,17%`.
  - Sem reciprocidade (`3C unilateral`): `43` estourados (`3.872` nós, máx `224`), cobertura cai para `25,10%`.
  - Sem pré-colapso (`3F`, todos os `20.166` nós): arestas `+66%` (`19.450`), clusters ativos dobram artificialmente (`2.344`), estourados `5 → 9` (`731` nós).
  - `Componentes` vs. `Louvain` (`3E`): `Louvain` reduz maior bloco de `117 → 85` e estourados de `436 → 370` nós (`+66` nós recuperados para clusters ativos).
- **Exp. 5C (`OVERFETCH = 4` vs. `id = ANY(13.483 IDs)` no Postgres, `100` nós):**
  - `id = ANY`: `p50 = 85,74 ms` (`p95 = 129,75 ms`) vs. `OVERFETCH = 4`: **`p50 = 30,91 ms`** (`p95 = 36,31 ms`) — ganho real medido de **`2,8×`** (e `3,6×` no `p95`, corrigindo a estimativa informal antiga de `~25×` presente em comentário do código!).
- **Amostras congeladas para Degrau 4 e Sprint 3:** `clusters_tematico_v2.json`, `sprint3_colisao_formula.json` (`18` grupos) e `sprint3_pares_tematicos_100.json` (`100` pares estratificados em 5 faixas).

### 6. Degrau 4 — Rotulagem Automática `v1 → v2.1`, Viés de DF e Estabilidade Temporal (`05_degrau4_rotulagem_e_estabilidade.py` — `23:33 UTC`)
- **Viés de DF (`população colapsada = 13.483` vs. `acervo inteiro = 20.166`):**
  - Distorções massivas nos termos de campanhas PAA/CONAB/FUNAI: `repassou` **`525,65×`** (`+383,1%` IDF), `conab` **`133,39×`** (`+229,6%` IDF), `paa` **`110,04×`** (`+288,3%` IDF), `alimentos` **`37,14×`** (`+223,5%` IDF), `povos` **`19,87×`** (`+118,1%` IDF).
  - Corrigir o DF alterou o título `v1` de **`529/1.259` clusters (`42,02%`)**.
- **Rotulagem `v2.1` (`RotularService`, TF-IDF n-gramas `2–6` + POS `spaCy`):**
  - Fit global (`128.034` n-gramas sobre `20.166` assuntos) em `3,90s`; rotulagem de todos os `1.264` clusters (`1.259` ativos + `5` estourados) em `43,01s`.
  - Cobertura global com validação POS: **`1.258/1.259` (`99,92%`)** resolvidos direto no modelo global (`1` fallback local, `0` sem POS).
  - Comprimento médio: `v1 = 50,8` chars vs. `v2.1 = 49,4` chars.
  - Limitações observadas qualitativamente (úteis para Discussão): ausência de acentuação (`strip_accents='unicode'`), eco de 1 palavra entre Principal e Secundário (`|A ∩ B| <= 1`, ex.: `"Estados ibero / ibero americanos"`) e quebra de hífen (`"Wi-Fi"` → `"Fi ... / programas wi"`).
- **Estabilidade Temporal (perturbação de 1 membro na borda em 20% dos clusters `>= 4`, `n = 65`):**
  - Oscilação **sem** suavização: **`41,54%`** (`27/65`) vs. **com** suavização `v2`: **`15,38%`** (`10/65`) — **redução de `-63,0%`** no efeito "pisca-pisca".
- **Amostra congelada para Sprint 3 (Exp. 4B):** `sprint3_rotulagem_40_clusters.json` (`15` pequenos 2–4, `15` médios 5–15, `10` grandes 16–50).
- **Estado atual:** **Sprint 2 (Degraus 1 a 4) 100% concluída!** Todas as amostras da **Sprint 3 (Avaliação Humana Cega)** estão congeladas (`pool_trec_30_6sistemas.json`: 438 pares; `sprint3_pares_tematicos_100.json`: 100 pares; `sprint3_colisao_formula.json`: 18 grupos; `sprint3_rotulagem_40_clusters.json`: 40 clusters).

---

## Sprint 3 — Avaliação Humana Cega (Protocolo, Formulários HTML e Apurador)

### 1. Preparação do Pacote de Avaliação Cega (`2026-12-17`)
- **Plano criado:** `sprint_3_avaliacao_humana_cega/plano_sprint_3.md` definindo as rubricas operacionais das 4 tarefas, protocolo de cegamento (`SEED = 19372`), fluxo para 2 avaliadores independentes (Gui + 2º avaliador, ex.: colega da SSGP) e reconciliação pós-Kappa.
- **Scripts criados e validados (`py_compile` OK):**
  - `sprint_3_avaliacao_humana_cega/scripts/01_gerar_formularios_cegos.py`: embaralha todos os itens de forma determinística (`SEED = 19372`), sorteia o lado A/B nos 40 clusters de rotulagem, salva o mapa secreto apenas em `gabarito_cego_seed19372.json` e gera 4 formulários HTML autônomos/offline (sem dependências externas, salvamento automático em `localStorage`, atalhos de teclado, modo claro/escuro via `color-scheme` e exportação/importação JSON).
  - `sprint_3_avaliacao_humana_cega/scripts/02_apurar_avaliacao_humana.py`: cruza os JSONs exportados com o gabarito secreto e calcula Cohen's Kappa ($\kappa$ simples e quadrático ponderado), ICs de Wilson 95%, `nDCG@5`, `MRR@5`, `MAP@5`, `P@5` com testes pareados de Wilcoxon (`Exp. 1B`), precisão estratificada por faixa de cosseno (`Exp. 4A`), taxa de pureza de `COLISAO_FORMULA` (`Exp. 2`), preferência A/B + notas 1–5 com teste binomial/Wilcoxon (`Exp. 4B`) e relatório de divergências entre avaliadores.
- **Execução (`01_gerar_formularios_cegos.py`):** 4 formulários gerados em `sprint_3_avaliacao_humana_cega/formularios/`:
  - `01_trec_pooling_438_pares.html` (`438` pares — Exp. 1B)
  - `02_precisao_clusters_100_pares.html` (`100` pares — Exp. 4A)
  - `03_auditoria_colisao_18_grupos.html` (`18` grupos — Exp. 2)
  - `04_rotulagem_ab_40_clusters.html` (`40` clusters A/B — Exp. 4B)
  - `gabarito_cego_seed19372.json` (arquivo secreto — **não abrir antes do término das avaliações**)
- **Auditoria automatizada de cegamento:** **100% aprovada (`0` vazamentos)** — nenhum HTML contém nomes de modelos, versões, scores de cosseno/RRF, faixas ou origem de A/B; contagens de itens e payloads JSON validados (`438`, `100`, `18`, `40`).
- **Próximo passo:** Preenchimento independente dos 4 formulários por 2 avaliadores, gravação dos JSONs exportados em `sprint_3_avaliacao_humana_cega/resultados/` e execução de `02_apurar_avaliacao_humana.py`.

### 2. Apuração Preliminar — 1º Avaliador (`gui`, `596/596` itens — `2026-12-18`)
- **Arquivos validados em `sprint_3_avaliacao_humana_cega/resultados/`:** `resp_01_trec_pooling_gui.json` (`438/438`), `resp_02_precisao_100_gui.json` (`100/100`), `resp_03_colisao_18_gui.json` (`18/18`), `resp_04_rotulagem_40_gui.json` (`40/40`).
- **Execução (`02_apurar_avaliacao_humana.py`):** resultados salvos em `sprint3_apuracao_completa.json` (aguardando 2º avaliador para cálculo do Kappa de Cohen $\kappa$ e sessão de consenso).
- **Exp. 1B (*TREC Pooling*, 30 queries × top-5):**
  - `S0_mBERT`: `nDCG@5 = 0,7577` · `P@5 Est = 53,3%` · `P@5 Amp = 67,3%` · `MRR = 0,8650`
  - `S0_Legal_v0`: `nDCG@5 = 0,6549` (`p = 0,039` pior que mBERT!) · `P@5 Est = 50,0%` · `P@5 Amp = 60,0%` · `MRR = 0,7467`
  - `S1_Hibrido_v1`: `nDCG@5 = 0,7868` (`p = 0,0096` vs `v0`) · `P@5 Est = 58,0%` · `P@5 Amp = 72,7%` · `MRR = 0,8500`
  - `S2_Assunto_Denso`: `nDCG@5 = 0,6501` · `P@5 Est = 51,3%` · `P@5 Amp = 60,0%` · `MRR = 0,7444`
  - **`S2_Assunto_Lin` (vencedor global):** **`nDCG@5 = 0,8425`** · **`P@5 Est = 60,0%`** · **`P@5 Amp = 76,0%`** · **`MRR = 0,8778`** (`p = 0,0012` vs `v0`, `p = 0,0035` vs `v2-Denso`, `p = 0,0277` vs `v2-RRF`, `p = 0,0747` vs `mBERT`)
  - `S2_Assunto_RRF`: `nDCG@5 = 0,7416` · `P@5 Est = 54,7%` · `P@5 Amp = 69,3%` · `MRR = 0,8206`
- **Exp. 4A (Precisão Temática Estratificada, `n = 100`):**
  - Global estratificada: Estrita = **`71,0%`** (`IC95: [61,5%, 79,0%]`) · Ampla = **`81,0%`** (`IC95: [72,2%, 87,5%]`).
  - Curva monotônica por faixa de cosseno: F1 `[0,984–1,000]` `100%/100%` · F2 `[0,975–0,983]` `80%/95%` · F3 `[0,960–0,975]` `80%/85%` · F4 `[0,901–0,950]` `70%/75%` · F5 `[0,769–0,892]` `25%/50%`.
  - Arestas diretas (`n = 44`): **`84,1%`** estrita / **`88,6%`** ampla vs. pares transitivos (`n = 56`): `60,7%` / `75,0%`. Acima de `cos >= 0,90` (F1–F4, `n = 80`): **`82,5%`** estrita / **`88,8%`** ampla.
- **Exp. 2 (Auditoria `COLISAO_FORMULA`, `n = 18/18`):** `13/18` (`72,2%`, `IC95: [49,1%, 87,5%]`) colisão confirmada, `4/18` (`22,2%`) misto/parcial, `1/18` (`5,6%`) grupo válido (falso positivo puro).
- **Exp. 4B (Rotulagem A/B `v1` vs `v2.1`, `n = 40`):**
  - Preferência cega: **`v2.1` `26/40` (`65,0%`)** vs. `v1` `5/40` (`12,5%`) vs. empate `9/40` (`22,5%`) — sem empates: `26 vs 5` (`83,9%`, binomial exato **`p = 0,00019`**).
  - Legibilidade (1–5): `v1 = 1,90` → **`v2.1 = 2,75`** (`+0,85`, Wilcoxon **`p = 1,34 × 10⁻⁶`**).
  - Fidelidade (1–5): `v1 = 3,08` → **`v2.1 = 3,25`** (`+0,17`, Wilcoxon `p = 0,283`).

---

## Sprint 4 — Figuras Científicas e Redação Final (LASDiGov 2027 / SBC)

### 1. Geração das 6 Figuras em Alta Resolução (`01_gerar_figuras.py` — `2026-12-18`)
- **Script criado:** `sprint_4_figuras_e_artigo_final/scripts/01_gerar_figuras.py` (paleta Okabe-Ito amigável a daltônicos, leitura direta dos JSONs/arrays congelados, saída dupla `.png` 300 DPI + `.pdf` vetorial para LaTeX SBC).
- **Figuras geradas e inspecionadas visualmente em `sprint_4_figuras_e_artigo_final/figuras/`:**
  1. `fig1_anisotropia_kde` (`.png` / `.pdf`) — KDE de cosseno em `10.000` pares aleatórios (`mBERT` vs. `v0` vs. `v2`).
  2. `fig2_trec_1n_sistemas` (`.png` / `.pdf`) — Exp. 1B (*TREC Pooling*, 6 sistemas: `nDCG@5`, `P@5 Ampla`, `P@5 Estrita`).
  3. `fig3_penhasco_rrf` (`.png` / `.pdf`) — Exp. 3 (Transição de fase do "Penhasco do RRF" e zona morta invariante `(1/61, 2/80]`).
  4. `fig4_precisao_faixas_cosseno` (`.png` / `.pdf`) — Exp. 4A (Precisão estrita/ampla ± IC 95% de Wilson nas 5 faixas de cosseno).
  5. `fig5_rotulagem_ab_e_estabilidade` (`.png` / `.pdf`) — Exp. 4B & Degrau 4 (Preferência A/B, Legibilidade/Fidelidade e Estabilidade temporal `-63%`).
  6. `fig6_escalabilidade_entropia_ram` (`.png` / `.pdf`) — Exp. 5B (Pico de RAM RSS: Matriz densa vs. Streaming por chunks de `1.000`).
- **Nota:** Figuras 2, 4 e 5 serão regeneradas automaticamente com 1 comando após a entrada do 2º avaliador (consenso + Kappa).

---

## Migração para Fonte 100% Pública (`dbstage.dadosric.ric_processados` — `2026-12-30`)

- **Motivação (governança / último dia de estágio):** substituição do snapshot anterior (`dbInfocoLocal`, que continha `72` registros de `origem_cadastro = 'MAN'`) pela tabela pública `dadosric.ric_processados` do `dbstage` (100% oriunda das APIs públicas da Câmara dos Deputados e do Senado Federal), garantindo portabilidade e conformidade fora do órgão.
- **Exportação somente leitura (`00_exportar_ric_processados_dbstage.py`):**
  - Salvo em `sprint_1_snapshot_e_baselines/dados_publicos_dbstage/`: `ric_processados_bruto.jsonl.gz` (`17.394` registros brutos), `ric_processados_validos.jsonl`/`.csv` (`17.384` válidos após `_ric_valido`; `10` excluídos por `descricao_situacao = NULL`, `0` duplicatas, `0` ementas vazias ou `< 15` chars; anos `2023–fev/2026`: `2023=3.529`, `2024=5.001`, `2025=8.615`, `2026=239`).
- **Reprodução autocontida do pipeline NLP (`pipeline_nlp_publico.py` + `01_reproduzir_base_publica.py`):**
  - Paridade **100% bit-a-bit** verificada em 300 ementas reais contra `infoco/backend/api/services/prefixo_assunto.py` (`0` divergências) e `service-nlp/app/services/keywords.py` (`0` divergências).
  - Execução textual completa sobre os `17.384` RICs públicos em **`8,44s`**:
    - Cobertura `dsc_prefixo`: **`95,91%`** (`16.673/17.384`)
    - Cobertura `destinatario_norm`: **`93,31%`** (`16.221/17.384`)
    - Stopwords por entropia (`percentil = 99,5`, chunks de `1.000`): **`76` termos** em vocabulário de `15.181` (limiar `75,6734`); `26` `keywords_ementa` vazias.
  - Geração dos 3 embeddings (`emb_legal_ementa.npy`, `emb_legal_assunto.npy`, `emb_mbert_ementa.npy`) integrada ao mesmo script via `--gerar-embeddings` (executável localmente ou no Colab com GPU).
