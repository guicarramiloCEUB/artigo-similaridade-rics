# Plano Detalhado — Sprint 2: Experimentos Automáticos em Ordem Linear (Evolução Histórica)

> **Princípio organizador:** conduzir os experimentos seguindo exatamente a **ordem cronológica da evolução do sistema** (`mBERT → v0 → v1 → v2 → Decomposição Linear + Grafo N-N → Rotulagem`), sobre o mesmo *snapshot* congelado da Sprint 1 (`N = 20.166`, `SEED = 19372`).  
> Cada degrau gera um relatório objetivo mostrando **(a) o que melhorou** e **(b) qual limitação remanescente motivou o degrau seguinte**.  
> *(Regra de cegamento — D12: os pools humanos só serão abertos na Sprint 3, após reunir todas as versões de forma cega e embaralhada.)*

---

## Degrau 1 — Baseline e Produção **v1** (Abril–Junho/2026)
**Escopo:** `S0-mBERT` (`bert-base-multilingual-cased` em `dsc_ementa`) $\to$ `S0-Legal` (**v0**, `legal-bert-base-cased-ptbr` em `dsc_ementa`) $\to$ `S1-Híbrido` (**v1**, `0,6 * cos(ementa) + 0,4 * bm25_norm(keywords_ementa)`).

### Script `01_degrau1_baseline_e_v1.py` (100% offline sobre o *snapshot*)
1. **Anisotropia (`mBERT` vs. `v0`):**
   - `10.000` pares aleatórios fixos (`SEED = 19372`) comparando média, mediana (`p50`), `p90`, `p95`, desvio-padrão e IQR + teste pareado de **Wilcoxon**.
2. **Auditoria da Entropia de Shannon (80 *stop words*):**
   - Classificação das 80 *stop words* congeladas (fórmulas protocolares puras vs. termos de campanhas massivas como `conab`/`paa`/`indígenas` vs. anos/topônimos) + análise dos `27` RICs com `keywords_ementa` vazia.
3. **Caso Diagnóstico (*Janja × Cozinha Solidária* — `ID 17252`):**
   - Comparação lado a lado de `S0-mBERT`, `S0-Legal (v0)` e `S1-Híbrido (v1)` (scores, *ranks*, margem VP − FP e evidência do vazamento de `"wellington dias assistência família fome"` em `keywords_ementa`).
4. **Comportamento nas 30 Consultas TREC (`consultas_trec_30.json`):**
   - Salva *top*-20 de `S0-mBERT`, `S0-Legal (v0)` e `S1-Híbrido (v1)` para composição posterior do *pool* cego.
   - Mede automaticamente a **Taxa de Mesma Pasta (*Same-Ministry Concentration@10*)**: fração dos *top*-10 resultados pertencentes ao mesmo `siorg_orgao_destinatario` da consulta (indicador objetivo de atração por *boilerplate* de destinatário!).

### Script `02_degrau1_engenharia_v1.py` (Memória da Entropia + Latência 1-N real)
1. **Pico de Memória da Entropia (Exp. 5B — offline):**
   - Compara `fit_transform().toarray()` (matriz densa única) vs. processamento em *chunks* de `1.000` documentos em subconjuntos de `2.000`, `5.000`, `10.000` e `20.166` RICs, medindo pico de RAM (`tracemalloc`/RSS) e tempo.
2. **Latência Real da Busca 1-N (Exp. 5A — `dbInfocoLocal` somente-leitura):**
   - `100` consultas fixas (`SEED = 19372`), `3` repetições (`p50`, `p95`, `p99` em ms):
     - `v0-memória`: `torch.stack` + `util.semantic_search` sobre `emb_legal_ementa.npy` em Python;
     - `v1-Postgres`: query real do [`buscar_similares`](file:///home/guicarramilo/git/infoco/backend/api/services/requerimentos_similares.py#L63-L93) (`pgvector` + `ParadeDB`) no `dbInfocoLocal`.

---

## Degrau 2 — Evolução para **v2**: Isolamento de Assunto por Regex (Agosto/2026)
**Escopo:** `S2-Assunto-Denso` (`embedding_assunto`), `S2-Assunto-Lin` (`0,6 * cos(assunto) + 0,4 * bm25_norm`) e `S2-Assunto-RRF` (fusão RRF $k=60$).

### Script `03_degrau2_evolucao_v2.py`
1. **Anisotropia completa (`mBERT` × `v0 ementa` × `v2 assunto`)** nos mesmos `10.000` pares aleatórios + Wilcoxon pareado (comprovando a queda de ~7,6 pp no cosseno aleatório).
2. **Caso Diagnóstico completo (`mBERT` → `v0` → `v1` → `v2-Denso` → `v2-Lin` → `v2-RRF`)**: demonstração do salto de separabilidade VP − FP e da complementaridade denso + BM25.
3. **Fechamento do *Pool* TREC (30 consultas × 6 sistemas):**
   - Compara *Same-Ministry Concentration@10* entre todos os 6 sistemas e gera o arquivo congelado `pool_trec_30_6sistemas.json` (desduplicado e pronto para o gerador de HTML cego da Sprint 3!).
4. **Fidelidade do Índice HNSW (Exp. 5C — `dbInfocoLocal` somente-leitura):**
   - Mede o **Recall@20 real** do `idx_hnsw_embedding_assunto` (build único) contra a busca exata `float32` em `100` consultas fixas (respondendo formalmente à D09!).

---

## Degrau 3 — Decomposição Taxonômica Linear ($O(N)$) e Grafo Temático N-N (Agosto/2026)
**Escopo:** Etapa 4 (`nlp_familias.py`) + Etapa 6 (`RRF` mútuo + cosseno exato + `Louvain` vs. `Componentes` + `TEMATICO_ESTOURADO`).

### Script `04_degrau3_decomposicao_e_grafo_nn.py`
1. **Exp. 2 — Decomposição Taxonômica Linear $O(N)$ (offline):**
   - Executa as funções puras de [`nlp_familias.py`](file:///home/guicarramilo/git/infoco/backend/api/services/nlp_familias.py) no *snapshot* (`N = 20.166`): contagens, distribuições, tempo $O(N)$, redução `−ΔN` de nós e exportação dos grupos `COLISAO_FORMULA` para a Sprint 3.
2. **Exp. 3 — Ablação Fatorial do Grafo N-N (offline via `.npy` + `bm25_paradedb_top80.jsonl.gz`):**
   - `ementa` vs. `assunto`; `denso` vs. `bm25` vs. `uniao (RRF)`; `aresta união` vs. `mútua`; **Curva do Penhasco do RRF** (`0,005` a `0,033`); `Componentes` vs. `Louvain`; **com** vs. **sem** pré-colapso da Etapa 4.
   - Congela os `100` pares estratificados em 5 faixas de cosseno para a adjudicação cega de Precisão (Sprint 3).
3. **Exp. 5C — Benchmark `OVERFETCH = 4` vs. `id__in` (SQL no `dbInfocoLocal`):**
   - Comprova em `100` consultas fixas o ganho de latência (`ms/nó`) do filtro em Python sobre a lista `populacao_ids`.

---

## Degrau 4 — Rotulagem Automática (`v1 unigrama` → `v2.1 n-gramas 2–6 + POS`) (Ago–Nov/2026)
**Escopo:** [`nlp_nomeacao.py`](file:///home/guicarramilo/git/infoco/backend/api/services/nlp_nomeacao.py) vs. [`RotularService`](file:///home/guicarramilo/git/service-nlp/app/services/rotular.py).

### Script `05_degrau4_rotulagem_e_estabilidade.py`
1. **Quantificação do Viés de DF (`população colapsada` vs. `acervo ativo integral`):** reproduz a tabela exata de inflação de IDF no *snapshot* congelado.
2. **Geração pareada `v1` vs. `v2.1`** para todos os clusters `TEMATICO` do Degrau 3 (usando o código real de `nlp_nomeacao.py` e `RotularService`).
3. **Amostragem estratificada dos `40` clusters** (`15` pequenos, `15` médios, `10` grandes) salva para o formulário HTML cego A/B da Sprint 3.
4. **Estabilidade Temporal:** mede taxa de troca de rótulos entre execuções consecutivas com ruído controlado de empates BM25, comparando *sem* vs. *com* suavização temporal (`Jaccard >= 0,75`).
