# Roteiro de Artigo Científico — Busca Híbrida, Agrupamento Temático e Rotulagem de Requerimentos de Informação (RICs)

> [!NOTE]
> Este roteiro consolida três fontes: (1) o histórico evolutivo principal da conversa no Claude (174 mensagens, abril–dezembro/2026), (2) a sessão técnica complementar no ChatGPT (*"Melhorias em Similaridade"*, 22/05/2026, 8 mensagens) e (3) a auditoria direta do código em produção nos repositórios [`infoco`](file:///home/guicarramilo/git/infoco) e [`service-nlp`](file:///home/guicarramilo/git/service-nlp).

---

## 1. Posicionamento Científico, Título e Público-Alvo

### Sugestões de Título (PT-BR)
1. **Foco abrangente (recomendado):** *Da Recuperação Densa ao Agrupamento Temático em Grafos: Mitigação de Boilerplate, Fusão Híbrida (RRF) e Rotulagem Automática de Requerimentos de Informação no Executivo Federal*
2. **Foco em NLP/IR:** *Recuperação Híbrida e Detecção de Comunidades em Textos Legislativos Formulaicos: Um Estudo de Caso sobre Requerimentos de Informação da Casa Civil*
3. **Foco em Engenharia + Ciência de Dados:** *Arquitetura de Recuperação Híbrida e Agrupamento Multiestágio em PostgreSQL para Coesão Interministerial de Requerimentos de Informação*

### Tese Central
Em acervos jurídico-legislativos altamente formulaicos, **modelos densos baseados em Transformers sofrem colapso semântico causado por *boilerplate* institucional** (~30% a 80% de tokens protocolares compartilhados), gerando falsos positivos severos e componentes gigantes em grafos de similaridade. Demonstramos que a solução eficaz não é um único modelo monolítico, mas um **pipeline híbrido multiestágio** que combina: (i) isolamento estrutural do núcleo material (`dsc_assunto`) e extração de *stop words* de domínio via **Entropia de Shannon**; (ii) **decomposição taxonômica linear ($O(N)$)** antes da clusterização em grafo; (iii) **fusão por *Reciprocal Rank Fusion* (RRF) mútua** integrada a **pgvector + ParadeDB** com detecção de comunidades (**Louvain**); e (iv) **rotulagem estatístico-linguística** com suavização temporal.

### Contribuições Científicas Defensáveis
1. **Caracterização empírica do problema do *boilerplate* institucional** e comparação controlada da evolução **Baseline (v0) → Híbrido Léxico-Entropia (v1) → Isolamento de Assunto por Regex + Híbrido (v2)**.
2. **Decomposição taxonômica pré-grafo em tempo linear ($O(N)$)** que separa fenômenos textualmente parecidos com semânticas operacionais opostas: `FAMILIA` (produção em massa → colapsar), `SERIE_COESAO` (mesmo assunto para múltiplos órgãos → destacar, nunca colapsar) e `COLISAO_FORMULA` (colisão regimental → isolar inativo para auditoria).
3. **Caracterização empírica do "Penhasco do RRF" (*RRF Cliff*)**: demonstração de que o limiar de RRF mútuo atua como um interruptor discreto de corroboração bilateral (e não como hiperparâmetro contínuo), contendo o colapso em componentes gigantes.
4. **Protocolo metodológico rigoroso para avaliação de agrupamento em dados reais desbalanceados**: separação estrita entre *Correção* (macro por grupo manual + negativos rotulados por humanos) e *Fidelidade*, além da regra **"medir apenas o que é persistido"** (que evitou uma inversão de ranking de 79,7% aparentes para 19,9% reais).
5. **Rotulagem automática explicável sem LLM** baseada em TF-IDF global de n-gramas com validação morfossintática (POS-tagging), correção do viés de frequência documental sobre populações colapsadas e suavização temporal entre execuções.

### Venues Aderentes (referência de extensão e estilo)
| Venue / Formato | Extensão típica | Ênfase principal |
| :--- | :--- | :--- |
| **STIL (SBC)** — *Symposium in Information and Human Language Technology* | 8–10 páginas (SBC) | NLP em português, *boilerplate*, entropia, RRF, rotulagem POS |
| **SBBD (SBC)** — *Simpósio Brasileiro de Banco de Dados* (Trilha Aplicações/Indústria) | 6–12 páginas (SBC) | `pgvector` (HNSW build único), `ParadeDB` (BM25), execução concorrente em SQL |
| **BRACIS / ENIAC (SBC)** | 12–15 páginas (Springer/SBC) | Aprendizado/grafos (Louvain), avaliação experimental e ablação |
| **Periódicos (iSys / RITA / JBCS)** ou **TCC / Dissertação** | 14–25 páginas | Narrativa completa ponta a ponta + análise de ameaças à validade |

---

## 2. Alinhamento Factual: Histórico da Conversa × Código Atual

A auditoria direta do código respondeu à pergunta aberta deixada ao final da conversa compartilhada (msg 174) e revelou **achados adicionais valiosos** já implementados em produção:

| Ponto | Estado no Código Real | Referência |
| :--- | :--- | :--- |
| **Modelo Denso** | `dominguesm/legal-bert-base-cased-ptbr` (768 dimensões) servido via FastAPI em `service-nlp` | [`embedding.py`](file:///home/guicarramilo/git/service-nlp/app/services/embedding.py#L9-L60) |
| **Origem de `keywords_ementa` (fecha dúvida da msg 174)** | Permanece extraída de **`dsc_ementa`** (`spaCy pt_core_news_md` + Entropia de Shannon no percentil **99,5** em lotes de 1.000 docs) e indexada por `BM25Index(Tokenizer.unicode_words())` no ParadeDB. Na v2, **apenas a perna densa** troca de `embedding_ementa` para `embedding_assunto`. | [`keywords.py`](file:///home/guicarramilo/git/service-nlp/app/services/keywords.py#L9-L147), [`cmd_processamento_similaridade.py`](file:///home/guicarramilo/git/infoco/backend/api/management/commands/cmd_processamento_similaridade.py#L29-L51), [`cmd_gerar_grupos_similares.py`](file:///home/guicarramilo/git/infoco/backend/api/management/commands/cmd_gerar_grupos_similares.py#L11-L13) |
| **Extração Prefixo/Assunto (v2)** | 9 marcadores regex (`sobre`, `acerca de`, `a respeito de`, `quanto a`, `referente a`, `relativo a`, etc.), `TAMANHO_MINIMO_PREFIXO = 15`, fallback seguro (`dsc_assunto = dsc_ementa` quando não casa) + extração normalizada do órgão destinatário. | [`prefixo_assunto.py`](file:///home/guicarramilo/git/infoco/backend/api/services/prefixo_assunto.py#L19-L160) |
| **Decomposição Linear Pré-Grafo (Etapa 4)** | Hash SHA-1 dos **15 primeiros tokens** de `dsc_assunto` (sem dígitos) + Jaccard determinístico (`jaccard_mediano`, `jaccard_p05`, semente `19372`) classificando `FAMILIA`, `SERIE_COESAO` ($\ge 5$ órgãos) e `COLISAO_FORMULA` (`p05 < 0.40` e `mediano < 0.75`). | [`nlp_familias.py`](file:///home/guicarramilo/git/infoco/backend/api/services/nlp_familias.py#L36-L209), [`cmd_detectar_familias.py`](file:///home/guicarramilo/git/infoco/backend/api/management/commands/cmd_detectar_familias.py#L48-L120) |
| **Grafo N-N (Etapa 6)** | População = `representantes(FAMILIA) ∪ fora_de_familia` (`SERIE_COESAO` permanece individual). `top_k = 20` (com `OVERFETCH = 4` para evitar filtro `id__in` 25× mais lento no Postgres), `k_rrf = 60`, aresta mútua (`min(rrf_ab, rrf_ba) >= 0.02`), `piso_cosseno = 0.90`, Louvain (`seed = 19372`), disjuntor `tamanho_max_grupo = 50` (`TEMATICO` vs. `TEMATICO_ESTOURADO` inativo). | [`cmd_gerar_grupos_similares.py`](file:///home/guicarramilo/git/infoco/backend/api/management/commands/cmd_gerar_grupos_similares.py#L98-L491) |
| **HNSW Build Único** | `REINDEX INDEX idx_hnsw_embedding_assunto` após carga em lote com `max_parallel_maintenance_workers = 0` (evita erro `DiskFull` no `/dev/shm` de 64 MB em contêiner e melhora a qualidade do grafo HNSW). | [`cmd_bootstrap_similaridade.py`](file:///home/guicarramilo/git/infoco/backend/api/management/commands/cmd_bootstrap_similaridade.py#L325-L346) |
| **Avaliação e Anti-Viés** | Conjunto congelado de **15 grupos manuais curados** (137 RICs, excluído grupo 5 de lixo de teste) + negativos derivados de vínculos desativados por humanos + regra obrigatória de `tamanho_max_grupo` na medição + CSV estratificado em 5 faixas de cosseno para adjudicação. | [`nlp_avaliacao.py`](file:///home/guicarramilo/git/infoco/backend/api/services/nlp_avaliacao.py#L1-L179), [`cmd_avaliar_agrupamento.py`](file:///home/guicarramilo/git/infoco/backend/api/management/commands/cmd_avaliar_agrupamento.py#L44-L383) |
| **Rotulagem Automática (v1 → v2.1)** | Evoluiu de unigramas TF-IDF com correção de DF sobre o acervo ativo inteiro para `RotularService`: TF-IDF global **n-gramas `(2, 6)`** (`max_df = 0.30`, `min_df = 2`), remoção de topônimos/UFs, validação POS (`spaCy`) e composição não redundante `A / B` + suavização temporal entre rodadas (Jaccard membros $\ge 0.75$, título $\ge 0.50$). | [`rotular.py`](file:///home/guicarramilo/git/service-nlp/app/services/rotular.py#L24-L236), [`nlp_nomeacao.py`](file:///home/guicarramilo/git/infoco/backend/api/services/nlp_nomeacao.py#L27-L167), [`ANALISE_NOMEACAO_GRUPOS_RICS.md`](file:///home/guicarramilo/git/infoco/ANALISE_NOMEACAO_GRUPOS_RICS.md#L71-L127) |

> [!IMPORTANT]
> **Dois detalhes técnicos no código que precisamos confirmar antes de redigir:**
> 1. **Busca 1-N (online) vs. Agrupamento N-N (batch):** em [`requerimentos_similares.py`](file:///home/guicarramilo/git/infoco/backend/api/services/requerimentos_similares.py#L63-L93), a busca online `buscar_similares` ainda usa `embedding_ementa` + combinação linear (`ALPHA = 0.6`), enquanto o agrupamento N-N usa `embedding_assunto` + RRF. No artigo, devemos retratar essa coexistência explicitamente (busca interativa 1-N vs. descoberta batch N-N) ou há planos de migrar a 1-N para `embedding_assunto` também?
> 2. **Faixa de n-gramas na rotulagem:** na conversa (msg 169) você mencionou **4–6 n-gramas**, mas no código atual (`PARAMETROS_NOMEACAO` em [`nlp_nomeacao.py`](file:///home/guicarramilo/git/infoco/backend/api/services/nlp_nomeacao.py#L28) e [`rotular.py`](file:///home/guicarramilo/git/service-nlp/app/services/rotular.py#L32)) está **`ngram_range = (2, 6)`**. Confirmamos `(2, 6)` como a configuração final (e mencionamos testes com 4–6 se houve)?

---

## 3. Diagrama da Arquitetura e Evolução do Pipeline

```mermaid
flowchart TD
    E0["Ementa bruta (dsc_ementa)<br/>~19,7 mil RICs ativos"]

    subgraph V1["Perna Léxica (v1 — preservada na v2)"]
        L1["spaCy pt_core_news_md<br/>(remove stopwords PT + pontuação)"]
        L2["Entropia de Shannon em chunks de 1.000<br/>(percentil 99,5 → stopwords de domínio)"]
        L3["Resíduo: keywords_ementa<br/>ParadeDB BM25Index (unicode_words)"]
        L1 --> L2 --> L3
    end

    subgraph V2["Perna Densa e Estrutural (v2)"]
        D1["Regex de corte (9 marcadores, min 15 chars)<br/>dsc_prefixo + orgao | dsc_assunto"]
        D2["Legal-BERT-PTBR (768d)<br/>embedding_assunto + pgvector HNSW (build único)"]
        D1 --> D2
    end

    subgraph TAX["Decomposição Taxonômica Linear O(N)"]
        T1["Esqueleto SHA-1 (15 tokens s/ dígitos)<br/>+ Jaccard determinístico (mediano e p05)"]
        T2["COLISAO_FORMULA<br/>(inativo p/ auditoria)"]
        T3["SERIE_COESAO (>=5 órgãos)<br/>(ativo, não colapsado)"]
        T4["FAMILIA (1–4 órgãos)<br/>(colapsado no min id)"]
        T1 --> T2
        T1 --> T3
        T1 --> T4
    end

    subgraph GRAFO["Agrupamento Temático N-N"]
        G1["População: representantes(FAMILIA) ∪ livres ∪ SERIE_COESAO"]
        G2["Top-20 Denso (cosseno) ∪ Top-20 BM25<br/>(concorrência 32x, OVERFETCH=4)"]
        G3["RRF direcional (k=60) → Aresta Mútua (>=0,02)<br/>+ Cosseno exato em SQL (>=0,90)"]
        G4["Louvain (seed=19372) + Disjuntor (<=50 nós)"]
        G5["TEMATICO (ativo) / TEMATICO_ESTOURADO (inativo)"]
        G1 --> G2 --> G3 --> G4 --> G5
    end

    subgraph ROT["Rotulagem Automática v2.1"]
        R1["TF-IDF global sobre dsc_assunto (n-gramas 2–6)<br/>+ remoção de topônimos + validação POS (spaCy)"]
        R2["Composição não redundante (A / B)<br/>+ Suavização temporal (Jaccard >=0,75)"]
        R1 --> R2
    end

    E0 --> L1
    E0 --> D1
    D1 --> T1
    T3 --> G1
    T4 --> G1
    L3 --> G2
    D2 --> G2
    G5 --> R1
```

---

## 4. Estrutura Detalhada do Artigo (Formato IMRaD / SBC)

### Resumo e *Abstract* (~150–250 palavras)
- Contexto institucional (Casa Civil / RICs e risco de respostas divergentes entre ministérios).
- Problema técnico (*boilerplate* protocolar diluindo embeddings densos + colapso em componentes gigantes no agrupamento N-N).
- Método (evolução v0 → v1 → v2, decomposição taxonômica linear, recuperação híbrida em PostgreSQL com RRF mútuo + Louvain e rotulagem TF-IDF/POS).
- Principais achados quantitativos (redução de falsos positivos, contenção de colapso no "penhasco do RRF" com retenção real de 63,4% vs. 19,9%, latência em banco e estabilidade de rótulos).
- **Palavras-chave:** Recuperação de Informação Híbrida; Processamento de Linguagem Natural; *Reciprocal Rank Fusion*; Detecção de Comunidades; Textos Legislativos; *pgvector*.

---

### Seção 1 — Introdução
- **1.1 Contexto e Motivação Institucional:** papel da Casa Civil na coordenação de Requerimentos de Informação (RICs) oriundos do Congresso Nacional; volume do acervo (~19,7 mil RICs ativos) e a necessidade de distinguir *redundância* (produção em massa ao mesmo ministério) de *coesão interministerial* (mesma demanda enviada a múltiplos ministérios).
- **1.2 Caracterização do Problema:** por que busca semântica densa "de prateleira" falha em textos jurídico-legislativos altamente formulaicos (estudo motivador: *"viagens da Primeira-Dama"* vs. *"Cozinha Solidária"* com **92%** de similaridade cosseno).
- **1.3 Questões de Pesquisa (RQs):**
  - **RQ1:** Como isolar o sinal temático de ementas legislativas formulaicas sem depender de LLMs proprietários ou conjuntos massivos anotados?
  - **RQ2:** Como construir um grafo de similaridade temático N-N em escala (~20 mil documentos) sobre PostgreSQL evitando tanto a assimetria léxica do BM25 quanto o colapso por transitividade em componentes gigantes?
  - **RQ3:** Como avaliar e rotular automaticamente os agrupamentos resultantes com rigor metodológico e estabilidade temporal em produção?
- **1.4 Resumo das Contribuições e Organização do Artigo.**

---

### Seção 2 — Fundamentação Teórica e Trabalhos Relacionados
- **2.1 Representações Densas, *Mean Pooling* e Anisotropia Semântica em Domínio Jurídico:** Transformers (Vaswani et al., 2017), BERT (Devlin et al., 2019), BERTimbau (Souza et al., 2020) e Legal-BERT-PTBR (Domingues, 2022); **anisotropia semântica** em modelos MLM (Ethayarajh, 2019), em que o espaço vetorial concentra documentos de mesmo estilo institucional numa faixa estreita de cosseno (ex.: `0,89` para temas distintos vs. `0,96` para mesmo tema), invalidando a interpretação ingênua da similaridade de cosseno como "percentual de confiança".
- **2.2 Recuperação Esparsa, Entropia de Informação e Busca Híbrida:** BM25 (Robertson & Zaragoza, 2009), Entropia de Shannon (Shannon, 1948) para identificação não supervisionada de *stop words* de domínio, e **Hybrid Retrieval** (esclarecendo a distinção em relação a RAG, por não haver geração neural). Contraste com arquiteturas de **interação tardia** (*Late Interaction* / ColBERT — Khattab & Zaharia, 2020) e **reranking por Cross-Encoder** (ex.: `BAAI/bge-reranker-v2-m3`), discutindo seus trade-offs de latência/CPU no cenário institucional.
- **2.3 Fusão de Rankings e Agrupamento em Grafos:** limites da normalização min-max / z-score e combinação linear frente ao *Reciprocal Rank Fusion* — RRF (Cormack et al., 2009); grafos *k-NN* esparsos; indexação ANN com HNSW (Malkov & Yashunin, 2018); Componentes Conexos (*Union-Find*) vs. Detecção de Comunidades por Modularidade — Louvain (Blondel et al., 2008).
- **2.4 Rotulagem Automática de Clusters e Trabalhos Relacionados em NLP Legislativo/Jurídico Brasileiro:** posicionamento frente a abordagens com LLMs, BERTopic/c-TF-IDF (Grootendorst, 2022) e sistemas de agrupamento legislativo.

---

### Seção 3 — Metodologia e Arquitetura do Sistema
Estruturada seguindo a progressão científica **dor → diagnóstico → formulação matemática → decisão de arquitetura**:

- **3.1 Caracterização do Corpus e Arquitetura de Dados (PostgreSQL + `service-nlp`):**
  - Separação entre microserviço *stateless* de NLP (`FastAPI`, CPU PyTorch, `spaCy`, `SentenceTransformer`) e banco transacional/analítico unificado em PostgreSQL (`pgvector` HNSW + `ParadeDB` BM25) — eliminando riscos de desalinhamento de ordenação entre consultas separadas (como ocorria na etapa intermediária com `BM25Okapi` em Python).
  - Decisões de engenharia de banco: build único (`REINDEX` com `max_parallel_maintenance_workers = 0`) vs. inserção incremental no HNSW, e estratégia `OVERFETCH = 4` para evitar degradação de 25× em filtros `id__in`.
- **3.2 Evolução da Representação Textual e o Paradigma da Representação Tripartida (v0 → v1 → v2):**
  - **v0 (Baseline):** `embedding_ementa` puro + busca em memória (`torch.stack`, latência 3–4s) e posterior migração para `pgvector` (`CosineDistance`).
  - **v1 (Híbrido Léxico com Entropia de Shannon):** formalização da entropia por termo acumulada em *chunks* de 1.000 documentos para evitar estouro de memória:
    $$H(t) = -\sum_{d=1}^{N} p(t \mid d)\,\ln\big(p(t \mid d) + \varepsilon\big), \quad p(t \mid d) = \frac{f_{t,d}}{\sum_{t'} f_{t',d}}$$
    remoção acima do percentil 99,5 → geração de `keywords_ementa` indexada no ParadeDB BM25; busca 1-N com combinação linear ($\alpha = 0{,}6$). *(Nota científica importante: comentar explicitamente que $p(t \mid d)$ usa normalização por linha/documento acumulada no corpus, distinguindo-a da entropia clássica normalizada por coluna $P(d \mid t)$ — transparência matemática essencial para revisores!)*
  - **O Dilema Sintaxe vs. *Boilerplate* e a Representação Tripartida (v2):** remover o *boilerplate* via entropia elevou drasticamente a precisão do BM25, porém alimentar o encoder BERT apenas com *keywords* soltas degrada sua representação semântica (modelos MLM exigem estrutura sintática natural). Após avaliar alternativas intermediárias (tokens *placeholder* para *boilerplate* e média ponderada $E = 0{,}2E_{\text{boilerplate}} + 0{,}8E_{\text{conteudo}}$), consolidou-se a **representação tripartida**:
    1. `dsc_ementa`: texto original integral (auditoria e exibição);
    2. `keywords_ementa`: resíduo léxico pós-entropia (ramo esparso BM25);
    3. `dsc_assunto`: núcleo material isolado por 9 marcadores regex (`TAMANHO_MINIMO_PREFIXO = 15`, fallback sem perda para casos não cobertos), preservando linguagem natural para `embedding_assunto` (ramo denso) e permitindo a extração normalizada do órgão destinatário.
- **3.3 Decomposição Taxonômica Pré-Grafo em Tempo Linear ($O(N)$):**
  - Hashing de esqueleto (SHA-1 dos 15 primeiros tokens normalizados sem dígitos de `dsc_assunto`).
  - Validação intra-grupo por Jaccard determinístico (`mediano` e `p05`) e regras de classificação (`COLISAO_FORMULA`, `SERIE_COESAO`, `FAMILIA`), com colapso seletivo apenas de `FAMILIA` no representante `min(id)`.
- **3.4 Grafo de Similaridade N-N, Fusão RRF Mútua e Clusterização:**
  - Resolução da assimetria do BM25 ($\text{BM25}(a \to b) \neq \text{BM25}(b \to a)$) via **RRF direcional + reciprocidade mútua**:
    $$\text{RRF}(a \to b) = \sum_{r \in \{\text{denso},\,\text{bm25}\}} \frac{\mathbb{I}(b \in \text{top-}k_r(a))}{k_{\text{rrf}} + \text{rank}_r(a, b)}, \qquad w(a, b) = \min\!\big(\text{RRF}(a \to b),\,\text{RRF}(b \to a)\big)$$
  - Duplo filtro de qualidade: $w(a,b) \ge \tau_{\text{rrf}}$ (`0,02`, explicando analiticamente o *Penhasco do RRF*) **e** cosseno exato $\cos(\mathbf{e}_a, \mathbf{e}_b) \ge 0{,}90$ (acima do `p95` de pares aleatórios).
  - Clusterização com Louvain (`seed = 19372`) vs. Componentes Conexos + disjuntor `tamanho_max_grupo = 50` preservando `TEMATICO_ESTOURADO` inativo para adjudicação.
- **3.5 Rotulagem Automática e Estabilidade Temporal:**
  - Evolução da v1 (unigramas TF-IDF + correção do denominador DF sobre o acervo ativo inteiro em vez da população colapsada) para a v2.1 (`RotularService`: n-gramas `(2, 6)`, limpeza toponímica, filtro morfossintático POS via `spaCy`, seleção de sintagma principal + secundário não redundante).
  - Suavização temporal entre execuções diárias (`Jaccard(membros) >= 0,75` e similaridade do termo principal `>= 0,50`) para neutralizar oscilações de empates concorrentes no BM25.

---

### Seção 4 — Desenho Experimental e Protocolo de Avaliação
- **4.1 Conjunto de Dados e Referências Congeladas:** descrição quantitativa do acervo (~19,7 mil RICs ativos), conjunto de referência manual congelado (`consultas_congeladas_19372.json`: **15 grupos**, **137 RICs**, exclusão documentada do grupo 5 de dados sintéticos de teste) e conjunto de **negativos rotulados** (pares removidos manualmente por analistas).
- **4.2 Métricas e Salvaguardas Metodológicas:**
  - **Retenção macro por grupo** (evitando dominância do grupo 1, que concentra ~75% dos pares do conjunto manual).
  - **Taxa de reincidência em negativos humanos** (falsos positivos verificados).
  - **Regra da persistência efetiva:** exclusão obrigatória de clusters acima de `tamanho_max_grupo` durante a avaliação.
  - **Amostragem estratificada** (5 faixas de cosseno, até 300 pares novos) e adjudicação por grupo para `COLISAO_FORMULA` (evitando circularidade avaliativa).
- **4.3 Matriz de Experimentos e Ablações:**
  - Experimento A: Evolução da busca 1-N (v0 vs. v1 vs. v2) em pares diagnósticos e consultas de referência.
  - Experimento B: Estudo de ablação do agrupamento N-N (`ementa` vs. `assunto`; `denso` vs. `bm25` vs. `uniao`; `piso_rrf` $\in \{0{,}01; 0{,}015; 0{,}02; 0{,}025\}$; `componentes` vs. `louvain`).
  - Experimento C: Desempenho computacional e escalabilidade (memória da entropia, latência de busca 1-N e tempo total do pipeline batch).
  - Experimento D: Qualidade e estabilidade da rotulagem automática (efeito da correção de DF, comparação v1 unigrama vs. v2.1 n-gramas+POS e taxa de "pisca-pisca" com/sem suavização).

---

### Seção 5 — Resultados e Discussão
- **5.1 Impacto na Mitigação de *Boilerplate* (v0 → v1 → v2):** tabela comparativa de similaridade nos pares de falso positivo (incluindo *"Janja vs. Cozinha Solidária"*) e distribuição de cosseno de pares aleatórios (`embedding_ementa` vs. `embedding_assunto`).
- **5.2 Decomposição Taxonômica:** distribuição quantitativa de `FAMILIA`, `SERIE_COESAO` e `COLISAO_FORMULA`, e redução do número de nós enviados ao grafo N-N (~19,8 mil → ~13,1 mil).
- **5.3 O "Penhasco do RRF" e Ablação do Agrupamento N-N:** tabela + gráfico mostrando a transição abrupta de arestas (`92.849` → `11.223`), a inversão de ranking por clusters estourados (`79,7%` aparente → `19,9%` real com `piso_rrf = 0,01` vs. **`63,4%` real** com `piso_rrf = 0,02`) e a análise do empate entre Louvain e Componentes Conexos (63,4%) + trade-off de reprodutibilidade vs. repartição de estourados.
- **5.4 Desempenho em Banco e Lições de Engenharia:** ganho de latência (3–4s Python → ms em `pgvector`/`ParadeDB`), ganho de 25× do `OVERFETCH` (100 ms/nó → 4 ms/nó), consumo de memória em *chunks* e tempo de execução concorrente.
- **5.5 Avaliação da Rotulagem Automática:** impacto quantitativo da correção do DF (ex.: `povos` 31,4×, `indigenas` 11,6×), exemplos qualitativos comparativos (v1 unigrama vs. v2.1 n-gramas+POS) e redução de instabilidade entre rodadas.

---

### Seção 6 — Ameaças à Validade e Limitações
*(Seção muito valorizada por revisores de conferências SBC/IEEE — e o seu código já tem diagnósticos excelentes para ela!)*
- **Validade de Construto:** as referências manuais são **partições** (cada RIC em no máximo um grupo), impossibilitando validar automaticamente nós-ponte interdisciplinares; amostra manual relativamente pequena ($n = 15$ grupos).
- **Validade Interna:** `keywords_ementa` ainda nasce de `dsc_ementa` (e não de `dsc_assunto`), gerando assimetria de entrada entre perna densa e esparsa; não-determinismo leve sob concorrência no BM25 (~15,5% de variação em empates de borda) e dependência de versão/semente no Louvain; cobertura parcial dos marcadores regex e ruído de truncamento em nomes longos de ministérios.
- **Validade Externa:** generalização para outros órgãos/esferas legislativas (Senado, Assembleias Estaduais, tribunais) depende da estrutura formulaica das ementas.

---

### Seção 7 — Conclusão e Trabalhos Futuros
- Síntese das respostas a **RQ1–RQ3**.
- Trabalhos futuros concretos: (i) indexar `BM25Index` também sobre `keywords_assunto` e unificar v2 na busca 1-N; (ii) repartição recursiva de `TEMATICO_ESTOURADO` com Louvain/Leiden; (iii) ampliação da adjudicação humana sobre os CSVs estratificados e de `COLISAO_FORMULA`; (iv) avaliação comparativa controlada de *rerankers* neurais (*Cross-Encoder* como `BAAI/bge-reranker-v2-m3` sobre top-30), interação tardia (*ColBERT*) e encoders densos multilíngues recentes (`bge-m3`, `multilingual-e5-large`) frente ao `legal-bert-base-cased-ptbr`.

---

## 5. Checklist de Dados e Experimentos: O que Já Temos × O que Precisamos Coletar

### Já disponível no código e documentação
- [x] Universo aproximado: **19.699 RICs ativos** e contagens dos principais marcadores de corte (`sobre`: 7.052; `acerca`: 6.079; `a respeito`: 1.576; `referente`: 793).
- [x] Referência manual congelada (`n = 15` grupos, 137 RICs, grupo 5 excluído).
- [x] `p95` de cosseno para pares aleatórios em `embedding_assunto`: **0,9084**.
- [x] Curva do Penhasco do RRF: `piso_rrf` 0,005–0,010 = **92.849 pares** (blocos até 8.977 nós; retenção aparente 79,7% → **19,9% real**); `piso_rrf = 0,02` = **11.223 pares** (**63,4% retenção real**); `piso_rrf >= 0,033` zera.
- [x] Comparação `componentes` vs. `louvain`: empate exato em **63,4%** de retenção real (Louvain cobre +47 RICs).
- [x] Ganho de `OVERFETCH` no BM25: **100 ms/nó → 4 ms/nó** (~25×).
- [x] Viés do IDF na população colapsada: inflação de **31,4×** (`povos`), **19,7×** (`aquisicao`) e **11,6×** (`indigenas`).
- [x] Distribuição bimodal de sobreposição entre rodadas consecutivas (2.161 comparações): >98% $\ge 0{,}95$, vazio total entre `0,66` e `0,85` → limiar `0,75`.

### Lacunas a coletar para fechar as tabelas do artigo
| # | Experimento / Dado Faltante | Por que é crítico para o artigo | Como obter |
| :--- | :--- | :--- | :--- |
| **E1** | **Benchmark pareado v0 → v1 → v2** (*"Janja vs. Cozinha Solidária"* + 4–6 pares de falso positivo e verdadeiro positivo) | Prova visual/numérica mais forte da evolução do pipeline na Seção 5.1 | Consulta somente-leitura no Postgres (`dbInfocoLocal` / `dbInfoco`) comparando `embedding_ementa`, score v1 e `embedding_assunto`/v2 |
| **E2** | **Cobertura exata do Regex e do Destinatário** (% de ementas com `dsc_prefixo` preenchido, redução média de tokens/caracteres em `dsc_assunto`) | Fundamenta a Seção 3.2 e a discussão de limitações (casos em fallback) | Query agregada simples em `api_requerimentonlp` |
| **E3** | **Tabela completa da Decomposição Taxonômica (Etapa 4)** (contagens de `FAMILIA`, `SERIE_COESAO`, `COLISAO_FORMULA`, distribuição de tamanhos e redução de nós) | Fundamenta a Seção 5.2 com precisão exata | Query em `api_gruposimilares` + saída de `cmd_detectar_familias --dry-run` |
| **E4** | **Matriz completa de ablação da Etapa 6** (`ementa` vs. `assunto`, `bm25` vs. `denso` vs. `uniao`, taxa de negativos reincidentes, mediana/p90/máximo dos clusters, nº de `TEMATICO_ESTOURADO`) | Forma a tabela central de resultados científicos da Seção 5.3 | Rodadas `--dry-run` de `cmd_gerar_grupos_similares` + `cmd_avaliar_agrupamento` (ou resgatar números caso você já tenha os relatórios `etapa-6.md` salvos em outro local) |
| **E5** | **Métricas de latência 1-N e tempo total do pipeline batch** (p50/p95 em ms para busca 1-N; tempo por etapa do `cmd_bootstrap_similaridade`) | Comprova viabilidade operacional na Seção 5.4 | Benchmark rápido com 100 consultas + logs do `bootstrap` |
| **E6** | **Avaliação qualitativa / humana (adjudicação)** de amostra dos pares novos (ex.: 50–100 pares estratificados), dos ~15 grupos `COLISAO_FORMULA` e de 20–30 rótulos (v1 vs. v2.1) | Permite reportar **Precisão estimada** (não apenas retenção/recall) e validar a rotulagem | Preenchimento dos CSVs gerados por `cmd_avaliar_agrupamento` + amostra de nomes v1 vs. v2.1 |
| **E7** | **Detalhes do corpus e vocabulário de entropia** (tamanho do vocabulário, quantas *stop words* foram geradas no percentil 99,5 e exemplos das top-20 palavras removidas) | Ilustra concretamente a Seção 3.2 (Entropia de Shannon) | Leitura de `Configuracao(nom_alias='stopwords')` no banco |

---

## 6. Próximos Passos Sugeridos

1. **Alinhar o alvo do artigo:** definir se é para uma conferência específica (ex.: SBC/STIL, SBBD, ENIAC), revista ou TCC/pós-graduação, e a extensão desejada.
2. **Confirmar os 2 detalhes técnicos** destacados na Seção 2 (`buscar_similares` 1-N e `ngram_range (2,6)` vs `(4,6)`).
3. **Coletar os dados das lacunas E1–E7** (posso consultar a base local somente-leitura ou verificar se você já possui os documentos `docs/19372-similaridade/` em outra branch/pasta com a tabela de ablação pronta!).
4. **Redigir iterativamente** (em Markdown ou LaTeX no template da SBC/IEEE), seção por seção, com revisão crítica de rigor científico e citações verificadas.
