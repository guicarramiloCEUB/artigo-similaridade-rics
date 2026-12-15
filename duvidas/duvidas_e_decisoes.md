# Dúvidas e Decisões do Artigo (Log Vivo)

> Registro organizado de todas as dúvidas metodológicas, técnicas e de engenharia levantadas durante o planejamento e a execução do artigo — atualizado continuamente para consulta rápida.

---

### D01 — Preciso mostrar no artigo final como cheguei na base de dados atual com os dois modelos?
- **Resposta:** **Sim, de forma enxuta e reproduzível — mas sem virar "diário de engenharia".**
- **O que DEVE entrar (Seções 3 e 4):**
  1. **Funil de elegibilidade (*Data Filtering Funnel*):** origem dos RICs (Câmara → Infoco/Casa Civil), período real, `20.338` brutos → `20.196` ativos → exclusão objetiva de registros sintéticos de teste → `N` final congelado com data e `SHA-256`.
  2. **Tabela de artefatos e paridade justa entre os modelos:** explicitar que `bert-base-multilingual-cased` (`mBERT`) e `dominguesm/legal-bert-base-cased-ptbr` (`Legal-BERT`) foram codificados sob exatamente as mesmas condições (`SentenceTransformer`, 768d, *mean pooling*, mesmo `N` de documentos), deixando claro que o `mBERT` foi rodado *offline* apenas para o experimento comparativo.
  3. **Origem dos campos derivados:** `dsc_ementa` → `keywords_ementa` (`spaCy pt_core_news_md` + entropia p99,5) → `dsc_prefixo`/`dsc_assunto` (9 marcadores regex).
- **O que NÃO precisa entrar:** migrações Django, nomes de branches, bugs de Dockerfile ou filas atrasadas em DEV. Só entram lições de engenharia que afetam qualidade, escala ou reprodutibilidade (*chunks* de 1.000 na entropia, `OVERFETCH=4`, *build* único do HNSW).

---

### D02 — Os grupos manuais (`origem_grupo = 'manual'`) existentes em DEV podem ser ignorados?
- **Resposta:** **Sim — e cientificamente isso fortalece o artigo (Opção A adotada).**
- **Por quê:** os grupos manuais em DEV foram criados informalmente durante testes (incluindo lixo de teste como o Grupo `5` com URL `ant.design`) e sofrem **viés de seleção da v1** (os usuários agrupavam o que a busca v1 sugeria).
- **O que entra no lugar (padrão ouro de IR):**
  - **Busca 1-N (Exp. 1B):** ***TREC Pooling* cego** — 25–30 consultas reais, coletando o *top*-5 de cada sistema (`mBERT`, `v0`, `v1`, `v2-Lin`, `v2-RRF`), desduplicando e avaliando cegamente com **2 avaliadores** (gerando `nDCG@10`, `MRR`, `MAP`, `Precisão@5` livres de viés + **Kappa de Cohen $\kappa$**).
  - **Agrupamento N-N (Exps. 3 e 4):** métricas topológicas/curva do *Penhasco do RRF* + **adjudicação cega estratificada de 100 pares novos** + auditoria dos **18 grupos `COLISAO_FORMULA`** + avaliação A/B cega da **rotulagem v1 vs. v2.1 (40 clusters)**.

---

### D03 — Preciso criar um campo adicional no banco de dados para salvar os embeddings do modelo multilingual (`mBERT`)?
- **Resposta:** **Não! É muito melhor NÃO alterar o schema do banco.**
- **Por quê:**
  - `20.191 × 768` floats (`float32`) ocupam apenas **`~62 MB`** em um arquivo binário NumPy (`.npy`), que carrega em `~0,05s` e calcula similaridade de cosseno exata contra toda a base em milissegundos.
  - Evita migrations descartáveis no repositório `infoco`, não suja o banco e mantém os experimentos 100% autocontidos e reproduzíveis.
- **Sobre rodar com `service-nlp` localmente:** ótimo porque garante paridade com o código real (`EmbeddingsService`). Por velocidade, podemos chamar o `service-nlp` via HTTP ou importar o próprio `SentenceTransformer('bert-base-multilingual-cased')` dentro do `.venv` do `service-nlp` com `batch_size=64` (mesmo método `encode`, ~15× mais rápido).
- **Atenção apenas ao `ParadeDB` (BM25):** para os `1.484` RICs sem `embedding_ementa`/`keywords_ementa` na `dbInfocoLocal` (dos quais `1.460` já estão com `flg_processar = TRUE`), se quisermos que o `ParadeDB` real do Postgres cubra 100% dos `~20.191` RICs na Sprint 2, basta drenar a fila local `cmd_processamento_similaridade` antes de congelar o *snapshot* (sem alterar nenhuma tabela ou criar coluna nova).

---

### D04 — O *snapshot* vai ser salvo em um arquivo CSV?
- **Resposta:** **Textos e metadados sim (`.parquet` + `.csv`), mas os vetores 768d vão em arquivos `.npy` separados.**
- **Por quê:** salvar 768 números por linha dentro de um `.csv` gera arquivos gigantes (~400 MB por modelo), lentos de ler e sujeitos a truncamento decimal.
- **Estrutura limpa em `sprint_1_snapshot_e_baselines/dados/`:**
  - `snapshot_rics.parquet` + `snapshot_rics.csv` (~10 MB — só textos/metadados; `.csv` para inspeção humana rápida e `.parquet` para os scripts).
  - `ids.npy` — vetor `int64` que trava o alinhamento exato linha-a-linha entre tabelas e matrizes.
  - `emb_mbert_ementa.npy`, `emb_legal_ementa.npy`, `emb_legal_assunto.npy` (~62 MB cada, `float32`, shape `(N, 768)`).
  - `stopwords_entropia_80.json` e `manifesto_snapshot.json` (data, funil de higienização, `SEED = 19372` e `SHA-256`).

---

### D05 — O que são os 27 registros com `embedding_ementa` preenchido mas `keywords_ementa` vazia?
- **Resposta:** **Achado empírico real — NÃO preencher manualmente nem esconder.**
- **Diagnóstico:** parte são ementas incompletas na origem (*"Requer informações ao Ministro de Estado da Saúde."* — 100% *boilerplate*), mas outra parte são RICs legítimos (ex.: Pontos de Cultura, FUNAI/PAA) cujos termos foram **100% removidos** pelas 80 *stop words* de entropia.
- **Uso no artigo:** entra como evidência concreta na Seção de Limitações (mostrando o viés de campanhas massivas sobre a entropia de corpus e motivando como trabalho futuro recalcular a entropia sobre representantes desduplicados de `dsc_assunto`).

---

### D06 — Sumarização de inteiro teor com LLM (`sumarize_text.py`, `19238-langchain`) entra no artigo?
- **Resposta:** **Não — fora de escopo.**
- **Por quê:** a sumarização do inteiro teor é outra funcionalidade independente baseada em LLM; mantê-la fora preserva o foco e a tese central do artigo (recuperação híbrida, agrupamento temático e rotulagem explicável **sem LLM**).

---

### D07 — Tendo os arquivos `.npy` e o *snapshot* gerados pelos scripts, não vou precisar mais da base de dados?
- **Resposta:** **Para quase tudo, não — os experimentos ficam 100% offline**, com apenas **dois** pontos em que o `dbInfocoLocal` entra pontualmente:
  1. **100% offline só com o *snapshot* (`.jsonl`/`.csv` + `.npy`):** anisotropia (Exp. 1A), busca 1-N densa (Exp. 1B/1C), decomposição taxonômica linear $O(N)$ (`FAMILIA`/`SERIE_COESAO`/`COLISAO_FORMULA` — Exp. 2), memória da entropia (Exp. 5B), geração dos HTMLs cegos e rotulagem `v1` vs. `v2.1` (Exp. 4).
  2. **Ponto 1 onde o banco entra uma única vez (`ParadeDB BM25`):** como em produção o BM25 roda no `ParadeDB` (`Tokenizer.unicode_words()`), na abertura da Sprint 2 consultamos o `ParadeDB` **uma única vez** (somente-leitura) para salvar um cache `bm25_paradedb_top80.jsonl` com os candidatos léxicos e scores de cada RIC. A partir daí, **toda a ablação do grafo N-N (Exp. 3 — curva do Penhasco do RRF, `ementa` vs. `assunto`, `Louvain` vs. `Componentes`, com/sem pré-colapso) roda 100% offline em segundos**, com fidelidade exata ao `ParadeDB` e sem precisar do Postgres novamente!
  3. **Ponto 2 (por definição exige o banco):** o benchmark de **latência real em SQL** (Exp. 5A/5C — `pgvector` + `ParadeDB`, `OVERFETCH = 4` vs. `id__in`, `REINDEX` HNSW), que roda uma única vez em ~2 minutos e salva os resultados em JSON.

---

### D08 — O `RequerimentoSimilarService.buscar_similares` usa o banco de dados; devo rodar ele diretamente para fazer os experimentos?
- **Resposta:** **Só no benchmark de latência (Exp. 5A). Para todos os experimentos de qualidade/ablação (Exp. 1 e Exp. 3), não precisa ficar rodando contra o banco!**
- **Por quê:** matematicamente, [`buscar_similares`](file:///home/guicarramilo/git/infoco/backend/api/services/requerimentos_similares.py#L59-L93) faz apenas:
  1. `score_embedding = (1 - CosineDistance) * 100` → reproduzido com precisão exata 100% offline em NumPy sobre `emb_legal_ementa.npy` / `emb_legal_assunto.npy`;
  2. `score_bm25 = (Score / Max(Score)) * 100` via `ParadeDB` → capturado **uma única vez** no trabalho num arquivo de cache `bm25_paradedb_top80.jsonl` (ou para as 30 consultas do *TREC pooling* + grafo N-N);
  3. `score_final = 0.6 * score_embedding + 0.4 * score_bm25`.
- **Fluxo prático:**
  - **Em casa (sem banco):** roda tudo que é denso (`mBERT` vs. `v0` vs. `v2-denso`), decomposição taxonômica linear (Exp. 2), memória da entropia (Exp. 5B) e rotulagem.
  - **No trabalho (com banco, 1 única vez):** (a) exporta o cache `bm25_paradedb_top80.jsonl` para liberar as ablações híbridas/RRF offline, e (b) chama o `buscar_similares` real em 100 consultas só para medir latência (`p50`/`p95`/`p99`) no Exp. 5A.

---

### D09 — Como `pgvector` e `ParadeDB` rodam no Postgres (C/Rust), fazer os cálculos offline em Python não pode gerar nuances divergentes?
- **Resposta:** **Excelente preocupação — e os dois casos têm comportamentos bem diferentes:**
  1. **`ParadeDB` (BM25, em Rust / Tantivy) — SIM, haveria divergência se reimplementássemos em Python!**
     - O Tantivy usa `Tokenizer.unicode_words()`, quantização própria de *fieldnorm* em 1 byte e regras próprias de desempate; bibliotecas Python (`rank_bm25`, `bm25s`) **não** produzem exatamente os mesmos scores nem o mesmo *top-k*.
     - **Solução rigorosa adotada:** **não reimplementamos BM25 em Python!** Exportamos do próprio Postgres um cache (`bm25_paradedb_top80.jsonl`) contendo os scores e rankings reais retornados pelo `ParadeDB`. Assim, mesmo rodando as ablações offline, os números léxicos são **100% oriundos do `ParadeDB` real**.
  2. **`pgvector` (Cosseno, em C) — o cálculo exato é idêntico; a única nuance é o HNSW ser aproximado (ANN):**
     - A fórmula de distância de cosseno em `float32` no `pgvector` e no `NumPy` difere apenas em erro de arredondamento de máquina (`~1e-7`).
     - A única diferença real é que o índice **HNSW** é aproximado (`ef_search=40`, recall típico de 97–99%), enquanto o `NumPy` faz busca **exata** (100%).
     - **Como garantir 100% de rigor no artigo:**
       - Na comparação entre modelos (`mBERT` vs. `Legal-BERT`, Exp. 1), busca **exata** em `NumPy` é até **mais justa** (evita que ruído de ANN distorça a comparação entre um modelo com índice e outro sem).
       - No **Exp. 5 (Engenharia)**, medimos explicitamente o **Recall@20 do `idx_hnsw_embedding_assunto` (build único) contra a busca exata** — provando numericamente aos revisores que o índice de produção reproduz o ranking exato com fidelidade medida (e justificando o `REINDEX` em build único).

---

### D10 — Os testes feitos offline (sem `pgvector` e `ParadeDB` rodando ao vivo) podem ser considerados cientificamente corretos?
- **Resposta:** **Sim — 100% corretos e defensáveis perante qualquer revisor**, porque **não substituímos nenhuma extensão por uma biblioteca diferente**:
  1. **Etapas que já são 100% Python puro em produção (zero extensão do Postgres):**
     - **Exp. 1A (Anisotropia)** e comparação densa (`mBERT` vs. `Legal-BERT`): cosseno exato em `float32` (equivalente ao `<=>` do `pgvector` até `~1e-7`, sem ruído de aproximação ANN).
     - **Exp. 2 (Decomposição Taxonômica — Etapa 4):** `nlp_familias.py` já é 100% Python puro (SHA-1 + Jaccard).
     - **Exp. 4 (Rotulagem `v1` vs. `v2.1` + adjudicação cega + $\kappa$):** `RotularService` e `nlp_nomeacao.py` já são 100% Python (`scikit-learn` + `spaCy`).
     - **Exp. 5B (Memória da Entropia):** `KeywordsService` já é 100% Python (`CountVectorizer` + `NumPy`).
  2. **Etapas que usam `ParadeDB` (Exps. 1B híbrido e 3 — Grafo RRF + Louvain):**
     - **Não** rodamos outra biblioteca de BM25 em casa. Extraímos os scores e rankings diretamente do **`ParadeDB` real** no trabalho (1 única passada, salvos em `bm25_paradedb_top80.jsonl`).
     - A partir daí, executar a fusão linear, o RRF mútuo e o Louvain offline produz **exatamente os mesmos números da produção** (já que RRF e Louvain em `cmd_gerar_grupos_similares.py` também rodam em Python/`networkx` na produção!).
  3. **Etapa que mede as extensões ao vivo (Exp. 5A/5C — Latência e Recall@20 do HNSW):**
     - Roda **diretamente contra o PostgreSQL** no trabalho (1 única vez, ~2 min) e grava os resultados em JSON.

---

### D11 — O que é esse arquivo `bm25_paradedb_top80.jsonl`? É o top-80 para cada RIC?
- **Resposta:** **Exatamente isso — é o top-80 candidatos retornados pelo `ParadeDB` para cada um dos `20.166` RICs do *snapshot*, guardando `(id_candidato, score_bm25)`!**
- **Por que justamente 80?**
  - Porque na produção ([`cmd_gerar_grupos_similares.py`](file:///home/guicarramilo/git/infoco/backend/api/management/commands/cmd_gerar_grupos_similares.py#L77) e [`_candidatos_bm25`](file:///home/guicarramilo/git/infoco/backend/api/management/commands/cmd_gerar_grupos_similares.py#L348-L363)), o código pede `top_k = 20` com `OVERFETCH = 4` → **`20 × 4 = 80`**.
  - Guardar 80 (em vez de só 20) garante que, mesmo depois de filtrar os membros colapsados de `FAMILIA` em Python, ainda sobrem os 20 candidatos válidos da `populacao` — e ainda permite rodar a ablação **com** vs. **sem** colapso de `FAMILIA` (Exp. 3F) usando exatamente o mesmo arquivo!
- **Tamanho e tempo:** `20.166 × 80` pares compactados em `.jsonl.gz` ocupam apenas **~12–15 MB**, e a exportação no trabalho (com a mesma concorrência `32x` do `cmd_gerar_grupos_similares.py`, `~4 ms/nó`) leva só **~1 a 2 minutos**.
- **E para as 25–30 consultas da Busca 1-N (Exp. 1B — *TREC Pooling*):** como são apenas ~30 consultas, salvamos um segundo arquivo minúsculo com o retorno completo (ou top-500) do `ParadeDB` para elas, garantindo 100% de fidelidade também no `buscar_similares`.
