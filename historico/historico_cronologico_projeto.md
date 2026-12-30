# Histórico Cronológico do Projeto — Similaridade, Agrupamento e Rotulagem de RICs (Abril – Dezembro/2026)

> **Fontes consolidadas:** histórico Git dos repositórios [`infoco`](file:///home/guicarramilo/git/infoco) e [`service-nlp`](file:///home/guicarramilo/git/service-nlp), conversa no Claude (174 mensagens, 23/04–14/12/2026), sessão no ChatGPT (22/05/2026) e validação direta do autor (Guilherme Carramilo).  
> **Fora de escopo deste artigo:** funcionalidades de sumarização/extração de inteiro teor via LLM (`sumarize_text.py`, branches `19238-langchain` e `19408-inteiroTeor`), que constituem outra frente do sistema.

---

## Linha do Tempo por Fases

### Fase 0 — Problema de Negócio (Contexto Inicial)
- **Cenário:** a Casa Civil da Presidência da República coordena Requerimentos de Informação (RICs) recebidos do Congresso Nacional e encaminhados simultaneamente a múltiplos ministérios.
- **Dor central:** demandas idênticas ou muito próximas respondidas isoladamente por órgãos distintos geram respostas governamentais divergentes.
- **Objetivo inicial:** criar uma busca de similaridade para sinalizar RICs correlatos durante a análise (busca interativa **1-N**).

---

### Fase 1 — Prova de Conceito Densa e Diagnóstico do *Boilerplate* (22–23/04/2026 · `#18777`)
- **22/04 (`2e0287d`):** primeira prova de conceito utilizando o modelo multilíngue **`bert-base-multilingual-cased`** (*mBERT*) com busca vetorial em memória (`SentenceTransformer` + `util.semantic_search`, similaridade de cosseno).
- **23/04 (`e17425f`):** troca do encoder para o modelo jurídico brasileiro **`dominguesm/legal-bert-base-cased-ptbr`**, sob a hipótese de que especialização no domínio jurídico em português elevaria a qualidade semântica.
- **Dor #1 (Falsos Positivos por *Boilerplate*):** mesmo com o modelo jurídico, dois RICs endereçados ao mesmo ministro (Wellington Dias — MDS) com temas completamente distintos (*"viagens da Primeira-Dama Janja"* vs. *"projeto Cozinha Solidária"*) retornaram **>92% de similaridade**.
- **Diagnóstico:** o cabeçalho protocolar compartilhado (*"Requer informações ao Senhor..., Ministro de Estado..."*) domina o *mean pooling* do BERT. Opções inicialmente consideradas: (A) regex para extrair o trecho após *"sobre"* (adiada inicialmente pela heterogeneidade das ementas), (B) busca híbrida denso + BM25 (**adotada**), (C) extração via LLM (descartada por custo/dependência), (D) *fine-tuning* com *hard negatives* (descartada por ausência de pares anotados).

---

### Fase 2 — Entropia de Shannon, `keywords_ementa` e Agrupamento Manual (24–30/04/2026 · `#18777`)
- **24–27/04 (`2b3c040`):** desenvolvimento da limpeza em camadas (`spaCy` removendo conectivos/pontuação + **Entropia de Shannon** via `CountVectorizer` para descoberta não supervisionada de *stop words* de domínio por percentil 99,5). O resíduo da remoção gera o campo **`keywords_ementa`**.
- **28–29/04 (`2774e9e`):** primeiras comparações combinando embedding denso da ementa completa + BM25 sobre `keywords_ementa` (busca híbrida com peso linear `ALPHA`), além de testes de ajuste interativo de `ALPHA`.
- **29–30/04 — Dor #2 (Falsa Transitividade no Agrupamento Manual):** ao introduzir a marcação manual de similares, identificou-se que vínculos par-a-par (`1—2` e `2—3`) quebram quando `1` não é similar a `3`. Solução: modelagem explícita de grupos (`GrupoSimilares` + `RequerimentoGrupo`).

---

### Fase 3 — Performance, `pgvector`, Memória e Sessão Conceitual no ChatGPT (08–22/05/2026 · `#18830`)
- **08/05 — Dor #3 (Latência de 3–4s):** causada por `torch.stack` em memória sobre ~17 mil embeddings a cada requisição.
- **11–16/05:** implementação da visualização de grupos em cards no frontend e primeira tentativa de rascunhar uma formalização em formato de paper.
- **19–21/05 — Dor #4 (Estouro de Memória na Entropia):** `CountVectorizer.fit_transform().toarray()` gerava matriz densa ~18k × ~15k. Solução: separar `fit` de `transform` e acumular a entropia em **lotes (*chunks*) de 1.000 documentos** com liberação explícita de memória.
- **20/05 (`d3fcbbe`):** implementação da busca híbrida com **`pgvector`** (`CosineDistance`) no PostgreSQL, mantendo ainda `BM25Okapi` em Python.
- **22/05 (Sessão no ChatGPT — *"Melhorias em Similaridade"*):** diagnóstico formal de **anisotropia semântica** (explicando por que cossenos altos como `0,89` ocorrem em pares distintos), explicitação do dilema *"remover boilerplate melhora o BM25, mas degrada a sintaxe exigida pelo BERT"*, introdução conceitual da **representação tripartida** (`original` / `keywords` / `semântico`) e do **RRF**, além de alternativas registradas como referência teórica (`bge-m3`, `multilingual-e5`, *Cross-Encoder* `bge-reranker-v2-m3`, *ColBERT*), **não testadas** naquele momento.

---

### Fase 4 — Microserviço `service-nlp` e `ParadeDB`: Fechamento da **v1** (28/05–26/06/2026 · `#18830` / `#19041`)
- **28/05–01/06 (`7aa1b00`, `22cab6b`, `5a26ab9`):** desacoplamento da inferência NLP (PyTorch/BERT/`spaCy`) em um microserviço dedicado (**`service-nlp`** em FastAPI), estruturado e containerizado com a equipe (Tiago, Hercules, Jonatas — modelo `spaCy` ajustado para `pt_core_news_md` em 10/06).
- **08–11/06 (`2dee3c2`, `487e4dd`):** paginação, filtros e agrupamento em lote na tela de similares.
- **18/06 (`5c27df9`):** migração do BM25 de Python para **ParadeDB** no PostgreSQL (`BM25Index`, `MatchAny`, `Score`, `Window(Max)`), consolidando toda a busca híbrida **1-N** em uma única query ORM (`0,6 * cos(embedding_ementa) + 0,4 * bm25_norm(keywords_ementa)`).
- **24–26/06 (`1424dfd`, `63571af`, `40d850f`):** merge da **v1 funcional** na `develop`, criação do índice BM25 e processamento assíncrono de embeddings/keywords em fila.

> **Marco da v1 (Junho/2026):** `service-nlp` + `buscar_similares` (1-N) com `embedding_ementa` (`pgvector`) + `BM25(keywords_ementa)` (`ParadeDB`).

---

### Fase 5 — Virada para Agrupamento Automático N-N e Assimetria do BM25 (29–30/07/2026)
- **Motivação:** com a v1 estável, surge a demanda de descobrir **clusters automaticamente** sobre todo o acervo para cruzamento de dados.
- **Dores #5, #6 e #7 identificadas (Claude, 29–30/07):**
  - Conflitos de fronteira e transitividade ao tentar automatizar a lógica `toggle_agrupamento` 1-N.
  - Escala quadrática ($20\text{k} \times 20\text{k} \approx 400\text{M}$ pares) → necessidade de grafo *k-NN* esparso.
  - **Assimetria do BM25:** $\text{BM25}(a \to b) \neq \text{BM25}(b \to a)$ mesmo após normalização, impedindo o uso direto como peso de aresta não direcionada.
- **Contexto institucional paralelo (`motor_ric`):** a área demandante (**SSGP**) desenvolveu um protótipo via LLM (`motor_ric`) demonstrando o comportamento desejado de agrupamento e nomenclatura dos grupos, que serviu de referência de produto (e posteriormente de comparação de *fidelidade*, separada de *correção*).

---

### Fase 6 — Arquitetura **v2**, Decomposição Taxonômica, Grafo RRF + Louvain e Nomeação v1 (07–25/08/2026 · `#19372` / `#19478` / `#19529`)
Fase executada em conjunto com a equipe (com forte implementação de engenharia de backend/avaliação por Kennedy Carvalho e visualizações de Agrupamentos por Matheus Araújo, mantendo alinhamento arquitetural de ponta a ponta):
- **Congelamento da referência (`etapa 0`, 07/08):** exportação congelada dos 15 grupos curados manualmente (137 RICs, excluído grupo 5 de lixo de teste) e separação metodológica entre *Correção* e *Fidelidade ao protótipo*.
- **Isolamento por Regex — v2 (`etapa 3`):** resgate e formalização do regex em [`prefixo_assunto.py`](file:///home/guicarramilo/git/infoco/backend/api/services/prefixo_assunto.py) (9 marcadores, `TAMANHO_MINIMO_PREFIXO = 15`), separando `dsc_prefixo` (+ órgão destinatário) e `dsc_assunto`, e gerando **`embedding_assunto`** com índice HNSW dedicado (build único via `REINDEX` com `max_parallel_maintenance_workers = 0` em `#19548`). A perna léxica permaneceu sobre `keywords_ementa`.
- **Decomposição Taxonômica Linear $O(N)$ (`etapa 4`, 07/08):** hashing SHA-1 dos 15 primeiros *tokens* de `dsc_assunto` (sem dígitos) + Jaccard determinístico separando `FAMILIA` (colapsada no `min(id)`), `SERIE_COESAO` ($\ge 5$ órgãos, nunca colapsada) e `COLISAO_FORMULA` (inativa para auditoria).
- **Grafo Temático N-N e Avaliação (`etapas 5–7`, 07–14/08):** recuperação híbrida concorrente (`OVERFETCH = 4`), **RRF direcional + reciprocidade mútua** (`k_rrf = 60`, `piso_rrf = 0,02` — descoberta do *Penhasco do RRF*), cosseno exato $\ge 0{,}90$, **Louvain** (`seed = 19372`) e disjuntor de 50 nós (`TEMATICO_ESTOURADO` inativo). Descoberta da inversão de *ranking* (`79,7%` aparente → `19,9%` real com `piso_rrf = 0,01` vs. `63,4%` real com `0,02`).
- **Nomeação v1 (`#19529`, 21/08):** títulos por top-5 unigramas TF-IDF separados por `' · '`, com correção do denominador DF da população colapsada para o acervo ativo integral (eliminando inflação de até 31,4×) e suavização temporal entre rodadas (`Jaccard >= 0,75`).

---

### Fase 7 — Rotulagem v2.1 por N-gramas e Validação POS (27/10–02/12/2026 · `#21311`)
- **Dor #8 (Baixa legibilidade dos títulos v1):** feedback da **SSGP** apontando que os títulos por unigramas (`"fornecidas · respostas · maiores · oficio · necessidade"`) funcionavam como lista solta de palavras-chave, sem expressar sentido frasal claro.
- **27/10 (`ANALISE_NOMEACAO_GRUPOS_RICS.md`):** análise lógica comparando a nomeação do `Infoco` com a do protótipo `motor_ric`.
- **Experimentos de n-gramas:** testes informais com `4–6` n-gramas e comparação em HTML das rotulações antigas (v1) contra **`2–6` n-gramas**.
- **16–19/11 (`d795c42`, `c663ad8`, `c3163b9`):** Guilherme implementa o [`RotularService`](file:///home/guicarramilo/git/service-nlp/app/services/rotular.py) no `service-nlp` (TF-IDF global `ngram_range=(2, 6)`, `min_df=2`, `max_df=0,30`, limpeza toponímica, validação gramatical POS via `spaCy` e composição não redundante `A / B`), integra ao pipeline com versionamento (`tematico-v2.1`) e suavização adaptada (`mesmo_termo_principal_v2`).
- **27/11–02/12 (`044f92f`, `4eec1d4`):** adição de reescrita auditável de nomes por relatório JSON assinado (`SHA-256`) e documentação operacional.

---

### Fase 8 — Estruturação Científica e Planejamento de Experimentos (08–15/12/2026)
- Organização da narrativa científica em formato IMRaD/SBC, reconstrução verificada da linha do tempo e planejamento do protocolo de reexecução controlada dos experimentos com rigor científico.
