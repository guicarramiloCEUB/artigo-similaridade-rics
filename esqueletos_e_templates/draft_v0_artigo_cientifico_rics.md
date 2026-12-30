# Da Recuperação Densa ao Agrupamento Temático em Grafos: Mitigação de *Boilerplate*, Fusão Híbrida (RRF) e Rotulagem Automática de Requerimentos de Informação no Executivo Federal

> **Formato:** Artigo Científico (estrutura IMRaD / padrão SBC) — **Idioma:** Português (PT-BR)  
> **Base empírica:** Acervo real de 20.196 Requerimentos de Informação (RICs) ativos analisados diretamente na base local do sistema **Infoco** e no microserviço **service-nlp**.

---

## Resumo

A coordenação de Requerimentos de Informação (RICs) oriundos do Congresso Nacional exige que órgãos centrais do Poder Executivo, como a Casa Civil da Presidência da República, identifiquem demandas similares enviadas simultaneamente a diferentes ministérios para evitar respostas governamentais divergentes. Contudo, ementas legislativas são textos altamente formulaicos: cerca de um terço de cada documento corresponde a prefixos protocolares quase idênticos (saudação, cargo e órgão destinatário). Neste artigo, demonstramos empiricamente que a recuperação densa baseada em *Transformers* pré-treinados no domínio jurídico brasileiro (`legal-bert-base-cased-ptbr`) sofre severa anisotropia semântica e diluição por *mean pooling*, produzindo falsos positivos acima de `0,93` de similaridade de cosseno entre temas completamente distintos direcionados ao mesmo ministro. Propomos e avaliamos uma arquitetura híbrida multiestágio integralmente ancorada em PostgreSQL (`pgvector` e `ParadeDB`) composta por quatro camadas: (i) **representação tripartida** do texto, combinando extração de *stop words* de domínio via Entropia de Shannon (ramo léxico BM25) com isolamento estrutural do núcleo material (`dsc_assunto`) por expressões regulares (cobertura de 95,80% do acervo); (ii) **decomposição taxonômica linear $O(N)$** por *hashing* de esqueleto e coeficiente de Jaccard determinístico, separando famílias de produção em massa (`FAMILIA`, colapsando 33,2% do acervo), demandas interministeriais (`SERIE_COESAO`, preservadas intactas) e colisões regimentais (`COLISAO_FORMULA`); (iii) **agrupamento temático N-N** em grafo *k-NN* esparso via *Reciprocal Rank Fusion* (RRF) mútua e comunidades de Louvain; e (iv) **rotulagem automática estatístico-linguística** (TF-IDF global de n-gramas com validação morfossintática POS e suavização temporal). Em um estudo empírico sobre 20.196 RICs ativos, o isolamento do assunto reduziu a similaridade cosseno média de pares aleatórios de `0,8399` para `0,7639`, rebaixou um falso positivo icônico do *rank* `#10` (`0,9381`) para o `#999` (`0,7584`) e ampliou em `6,9×` a margem de separabilidade entre pares verdadeiros e falsos positivos do mesmo ministério. Além disso, caracterizamos o fenômeno do **"Penhasco do RRF"** — uma transição discreta de corroboração bilateral que reduz o grafo de 92.849 para 11.223 arestas e eleva a retenção real sobre 15 grupos curados manualmente de `19,9%` para `63,4%`, evidenciando também uma inversão de *ranking* evitada pela regra metodológica de avaliar exclusivamente clusters efetivamente persistidos.

**Palavras-chave:** Recuperação de Informação Híbrida; Processamento de Linguagem Natural; *Reciprocal Rank Fusion*; Detecção de Comunidades; Textos Legislativos; *pgvector*.

---

## Abstract

*Coordinating parliamentary Information Requests (Requerimentos de Informação — RICs) requires central Executive bodies, such as Brazil's Office of the Chief of Staff (Casa Civil), to detect similar requests simultaneously addressed to multiple ministries in order to prevent inconsistent governmental responses. However, legislative summaries are highly formulaic: roughly one-third of each document consists of nearly identical institutional boilerplate (salutations, titles, and addressee ministries). In this paper, we empirically demonstrate that pure dense retrieval using a Brazilian legal Transformer (`legal-bert-base-cased-ptbr`) suffers from severe semantic anisotropy and mean-pooling dilution, yielding false positives above `0.93` cosine similarity between completely unrelated topics addressed to the same minister. We propose and evaluate a multi-stage hybrid architecture built natively on PostgreSQL (`pgvector` and `ParadeDB`) comprising four layers: (i) a **tripartite text representation** combining domain stop-word discovery via Shannon Entropy (sparse BM25 branch) with regex-based extraction of the substantive subject (`dsc_assunto`, covering 95.80% of the corpus); (ii) a **linear-time $O(N)$ taxonomic decomposition** via skeleton hashing and deterministic Jaccard similarity that separates mass-produced templates (`FAMILIA`, collapsing 33.2% of nodes), inter-ministerial cohesion series (`SERIE_COESAO`, never collapsed), and boilerplate collisions (`COLISAO_FORMULA`); (iii) **N-N thematic graph clustering** via mutual Reciprocal Rank Fusion (RRF) and Louvain community detection; and (iv) **explainable statistical-linguistic cluster labeling** using global n-gram TF-IDF with spaCy POS validation and temporal smoothing. Across 20,196 active RICs, subject isolation lowered mean random-pair cosine similarity from `0.8399` to `0.7639`, demoted a flagship false positive from rank `#10` (`0.9381`) to `#999` (`0.7584`), and increased the true-vs-false positive separability gap by `6.9×`. We further characterize the **"RRF Cliff"** — a discrete bilateral corroboration transition that prunes graph edges from 92,849 to 11,223 and raises real macro retention on 15 human-curated reference groups from `19.9%` to `63.4%`, while exposing a ranking inversion prevented by strictly evaluating only persisted clusters.*

**Keywords:** Hybrid Information Retrieval; Natural Language Processing; Reciprocal Rank Fusion; Community Detection; Legislative Texts; pgvector.

---

## 1. Introdução

### 1.1 Contexto e Motivação Institucional

No sistema político brasileiro, o art. 50, § 2º, da Constituição Federal assegura à Câmara dos Deputados e ao Senado Federal a prerrogativa de encaminhar pedidos escritos de informação a Ministros de Estado — os chamados **Requerimentos de Informação (RICs)**. No âmbito do Poder Executivo Federal, a Casa Civil da Presidência da República atua na coordenação e no monitoramento dessas demandas por meio do sistema **Infoco**, cujo acervo analisado neste trabalho soma **20.196 RICs ativos**.

Um desafio operacional crítico emerge quando parlamentares submetem requerimentos tematicamente idênticos ou correlatos a múltiplos ministérios simultaneamente. Caso cada pasta elabore sua resposta de forma isolada, o governo incorre no risco de emitir posicionamentos técnicos, dados orçamentários ou interpretações jurídicas divergentes sobre um mesmo fato. Por outro lado, o acervo apresenta também um fenômeno operacionalmente oposto: **campanhas legislativas em massa**, em que um mesmo modelo de ementa é replicado centenas ou milhares de vezes para um único ministério, variando apenas o nome do município ou o código de convênio. Identificar automaticamente similaridades em larga escala requer, portanto, distinguir **redundância** (mesmo assunto enviado repetidamente ao mesmo órgão) de **coesão interministerial** (mesmo assunto distribuído a múltiplos órgãos).

### 1.2 Caracterização do Problema

A abordagem intuitiva contemporânea para busca semântica consiste em codificar cada ementa com um modelo neural baseado em *Transformers* pré-treinado no domínio jurídico — no caso brasileiro, o `dominguesm/legal-bert-base-cased-ptbr` (Domingues, 2022) — e ordenar documentos pela similaridade de cosseno. Na prática, entretanto, essa linha de base (*baseline*) falhou de forma aguda sobre ementas legislativas.

Um caso diagnóstico real ilustra o problema: dois requerimentos dirigidos ao mesmo titular (Ministro Wellington Dias, do Ministério do Desenvolvimento e Assistência Social, Família e Combate à Fome) — um questionando *"as viagens realizadas pela Primeira-Dama da República (Janja)"* (`ID 17252`) e outro tratando sobre *"o projeto Cozinha Solidária, do Governo Federal"* (`ID 5613`) — apresentaram **similaridade de cosseno de `0,9381`**, posicionando o falso positivo no **10º lugar** do *ranking* denso.

O diagnóstico revelou duas causas sobrepostas: (i) **diluição por *boilerplate* institucional**, pois o cabeçalho protocolar (*"Requer informações ao Ministro de Estado do..."*) consome em média `32,2%` dos caracteres da ementa (chegando a mais de 70% em pedidos curtos) e domina o *mean pooling* dos *tokens*; e (ii) **anisotropia semântica** (Ethayarajh, 2019), fenômeno pelo qual representações derivadas de *Masked Language Modeling* (MLM) concentram textos de mesmo estilo institucional em um cone estreito do espaço vetorial. Quando se tenta automatizar o agrupamento N-N sobre essas similaridades pareadas, o problema se agrava: o fechamento transitivo colapsa temas distintos em componentes gigantes (observados em protótipos anteriores com até 1.955 membros em um único bloco).

### 1.3 Questões de Pesquisa e Contribuições

Este trabalho investiga três questões de pesquisa aplicadas à engenharia de sistemas de recuperação de informação no setor público:

- **RQ1 (Representação e Mitigação de *Boilerplate*):** Como isolar o sinal temático de ementas legislativas formulaicas combinando sinais densos e esparsos, sem degradar a estrutura sintática exigida por modelos BERT e sem recorrer a *Large Language Models* (LLMs) proprietários ou a grandes bases anotadas?
- **RQ2 (Agrupamento N-N Escalável e Simétrico):** Como construir e particionar um grafo de similaridade temático sobre ~20 mil documentos nativamente em PostgreSQL, contornando a assimetria léxica do BM25, a explosão quadrática de pares e o colapso por transitividade?
- **RQ3 (Avaliação Rigorosa e Rotulagem Explicável):** Como avaliar a qualidade de agrupamentos temáticos com referências parciais e altamente desbalanceadas e gerar rótulos legíveis e temporalmente estáveis entre execuções diárias?

As principais contribuições deste artigo são:
1. A formalização e avaliação empírica de uma **representação tripartida** (`dsc_ementa`, `keywords_ementa` e `dsc_assunto`) evoluída ao longo de três gerações do pipeline (**v0 → v1 → v2**), demonstrando redução de `7,60` pontos percentuais na similaridade cosseno aleatória e ganho de `6,9×` na separabilidade entre verdadeiros e falsos positivos do mesmo ministério.
2. Uma etapa de **decomposição taxonômica linear $O(N)$** pré-grafo que separa formalmente `FAMILIA`, `SERIE_COESAO` e `COLISAO_FORMULA`, reduzindo em `33,2%` o número de nós submetidos ao agrupamento N-N sem suprimir demandas interministeriais.
3. A caracterização analítica e empírica do **"Penhasco do RRF"** (*RRF Cliff*), demonstrando o comportamento de interruptor discreto do limiar de RRF mútuo na contenção de componentes gigantes.
4. Um **protocolo de avaliação anti-viés** que separa *Correção* de *Fidelidade* e impõe a regra de **persistência efetiva** (evitando uma inversão de *ranking* de `79,7%` aparentes para `19,9%` reais), acompanhado de um rotulador estatístico-linguístico livre de LLMs com correção de viés de frequência documental e suavização temporal.

---

## 2. Fundamentação Teórica e Trabalhos Relacionados

### 2.1 Representações Densas, *Mean Pooling* e Anisotropia Semântica

A arquitetura *Transformer* (Vaswani et al., 2017) e o pré-treinamento bidirecional por modelagem de linguagem mascarada do BERT (Devlin et al., 2019) consolidaram-se como a base da recuperação densa moderna, posteriormente adaptada para representações de sentenças via redes siamesas e *pooling* no *Sentence-BERT* (Reimers e Gurevych, 2019). Para o português brasileiro, o BERTimbau (Souza, Nogueira e Lotufo, 2020) forneceu a espinha dorsal sobre a qual modelos especializados de domínio foram construídos, como o `legal-bert-base-cased-ptbr` (Domingues, 2022), obtido por pré-treinamento continuado com objetivo MLM sobre textos jurídicos em português.

Entretanto, Ethayarajh (2019) demonstrou que camadas contextuais de modelos pré-treinados por MLM exibem acentuada **anisotropia**: vetores de palavras e sentenças arbitrárias não ocupam isotropicamente a hiperesfera unitária, concentrando-se em um cone estreito de alta similaridade de cosseno média. Em domínios jurídico-legislativos, esse fenômeno soma-se à diluição do *mean pooling*: quando uma fração substancial dos *tokens* de entrada corresponde a fórmulas protocolares idênticas, o vetor resultante codifica fortemente o *estilo institucional e o destinatário*, comprimindo pares de assuntos distintos e pares tematicamente idênticos numa mesma faixa estreita (ex.: `0,89` vs. `0,96`). Como consequência prática, `1 - CosineDistance` não pode ser interpretado como probabilidade ou "percentual de confiança" sem calibração contra a distribuição de fundo do corpus.

### 2.2 Recuperação Esparsa, Entropia de Informação e *Hybrid Retrieval*

Modelos probabilísticos léxicos, em especial o **Okapi BM25** (Robertson e Zaragoza, 2009), complementam a recuperação densa ao penalizar ausências de termos exatos e ponderar a raridade documental via frequência inversa de documentos (IDF). Contudo, em acervos especializados, fórmulas recorrentes próprias do domínio ainda contaminam o vocabulário léxico. Inspirando-se na teoria da informação de Shannon (1948), a dispersão estatística de um termo ao longo do corpus permite identificar *stop words* de domínio de forma não supervisionada, separando vocabulário estrutural ubíquo de termos tematicamente discriminativos.

A combinação de recuperadores densos e esparsos configura uma arquitetura de **Recuperação Híbrida (*Hybrid Retrieval*)** — distinta de sistemas *Retrieval-Augmented Generation* (RAG) por não envolver geração neural de texto. Outras famílias arquiteturais foram avaliadas durante o desenho do sistema como contraponto teórico: (i) modelos de **interação tardia (*Late Interaction*)**, como o ColBERT (Khattab e Zaharia, 2020), que preservam vetores por *token* e mitigam a diluição do *mean pooling* ao custo de maior volume de armazenamento e complexidade de indexação; e (ii) **reranking por *Cross-Encoder*** (como `BAAI/bge-reranker-v2-m3`), que processam o par `(consulta, candidato)` conjuntamente com atenção cruzada completa, porém impõem latência proibitiva em infraestrutura baseada exclusivamente em CPU quando aplicados a grafos N-N de dezenas de milhares de documentos.

### 2.3 Fusão de Rankings, Indexação ANN e Detecção de Comunidades

Combinar pontuações brutas de BM25 (escala ilimitada e dependente da consulta) com similaridades de cosseno (limitadas e anisotrópicas) por soma ponderada linear ou normalização *min-max* sofre de sensibilidade a *outliers* e falta de comparabilidade entre consultas. Para superar essa limitação, Cormack, Clarke e Büttcher (2009) propuseram o ***Reciprocal Rank Fusion* (RRF)**, método não paramétrico baseado exclusivamente nas posições ordinais de cada recuperador.

Na camada de persistência e busca vetorial em escala, grafos navegáveis hierárquicos de mundo pequeno (**HNSW** — Malkov e Yashunin, 2020) permitem busca aproximada de vizinhos mais próximos (ANN) em tempo sublinear, hoje disponíveis diretamente no PostgreSQL via extensão `pgvector`, em paralelo à indexação BM25 nativa oferecida pelo `ParadeDB`. Para transformar vizinhanças *k-NN* em grupos temáticos sem incorrer no colapso transitivo típico de componentes conexos (*Union-Find*), recorre-se à detecção de comunidades por otimização de modularidade, em particular o **algoritmo de Louvain** (Blondel et al., 2008).

### 2.4 Rotulagem Automática de Clusters

A nomeação automática de agrupamentos temáticos sem dependência de LLMs recorre tradicionalmente à extração estatística de descritores por TF-IDF (Salton e Buckley, 1988) ou sua variante orientada a classes (*c-TF-IDF*), popularizada pelo BERTopic (Grootendorst, 2022). No domínio legislativo brasileiro, entretanto, unigramas puros frequentemente produzem rótulos fragmentados e sensíveis a nomes de municípios e unidades da federação, motivando a combinação de n-gramas globais, filtragem toponímica e validação morfossintática (*Part-of-Speech tagging*).

---

## 3. Metodologia e Arquitetura do Sistema

### 3.1 Arquitetura Geral e Engenharia em PostgreSQL

O sistema adota uma separação clara entre inferência estatística/neural e persistência/recuperação:

- **Microserviço `service-nlp` (FastAPI, Python 3.13, PyTorch CPU):** encapsula modelos carregados em cache *thread-safe*: [`EmbeddingsService`](file:///home/guicarramilo/git/service-nlp/app/services/embedding.py#L9-L60) (`dominguesm/legal-bert-base-cased-ptbr`, 768 dimensões), [`KeywordsService`](file:///home/guicarramilo/git/service-nlp/app/services/keywords.py#L9-L147) (`spaCy pt_core_news_md` + cálculo de entropia em lotes) e [`RotularService`](file:///home/guicarramilo/git/service-nlp/app/services/rotular.py#L24-L236) (TF-IDF global + validação POS).
- **Backend `Infoco` (Django + PostgreSQL):** unifica dados relacionais, busca vetorial (`pgvector` com `VectorField(dimensions=768)` e `HnswIndex`) e busca léxica (`ParadeDB` com `BM25Index` e `Tokenizer.unicode_words()`), orquestrados diariamente pelo comando [`cmd_bootstrap_similaridade.py`](file:///home/guicarramilo/git/infoco/backend/api/management/commands/cmd_bootstrap_similaridade.py#L59-L64).

```mermaid
flowchart TD
    E0["Ementa bruta (dsc_ementa)<br/>20.196 RICs ativos"]

    subgraph V1["Perna Léxica (v1 — preservada na v2)"]
        L1["spaCy pt_core_news_md<br/>(remove stopwords PT + pontuação)"]
        L2["Entropia de Shannon em chunks de 1.000<br/>(percentil 99,5 → 80 stopwords de domínio)"]
        L3["Resíduo: keywords_ementa<br/>ParadeDB BM25Index (unicode_words)"]
        L1 --> L2 --> L3
    end

    subgraph V2["Perna Densa e Estrutural (v2)"]
        D1["Regex de corte (9 marcadores, min 15 chars)<br/>dsc_prefixo + orgao | dsc_assunto (95,8% cobertura)"]
        D2["Legal-BERT-PTBR (768d)<br/>embedding_assunto + pgvector HNSW (build único)"]
        D1 --> D2
    end

    subgraph TAX["Decomposição Taxonômica Linear O(N)"]
        T1["Esqueleto SHA-1 (15 tokens s/ dígitos)<br/>+ Jaccard determinístico (mediano e p05)"]
        T2["COLISAO_FORMULA (inativo)<br/>18 grupos · 103 vínculos"]
        T3["SERIE_COESAO (>=5 órgãos)<br/>23 grupos · 335 vínculos (não colapsado)"]
        T4["FAMILIA (1–4 órgãos)<br/>1.128 grupos · 7.824 vínculos (colapsado em min id)"]
        T1 --> T2
        T1 --> T3
        T1 --> T4
    end

    subgraph GRAFO["Agrupamento Temático N-N"]
        G1["População: representantes(FAMILIA) ∪ livres ∪ SERIE_COESAO"]
        G2["Top-20 Denso (cosseno) ∪ Top-20 BM25<br/>(concorrência 32x, OVERFETCH=4)"]
        G3["RRF direcional (k=60) → Aresta Mútua (>=0,02)<br/>+ Cosseno exato em SQL (>=0,90)"]
        G4["Louvain (seed=19372) + Disjuntor (<=50 nós)"]
        G5["TEMATICO: 1.070 grupos (4.533 vínculos)<br/>TEMATICO_ESTOURADO: 3 grupos inativos (205)"]
        G1 --> G2 --> G3 --> G4 --> G5
    end

    subgraph ROT["Rotulagem Automática v2.1"]
        R1["TF-IDF global sobre dsc_assunto (n-gramas 2–6)<br/>+ limpeza toponímica + validação POS (spaCy)"]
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

Três decisões de engenharia em banco de dados mostraram-se determinantes para viabilidade operacional:
1. **Unificação em consulta única:** versões intermediárias executavam `pgvector` e `BM25Okapi` em Python em consultas separadas, abrindo risco de desalinhamento de ordenação em empates; a migração do BM25 para `ParadeDB` eliminou esse risco e reduziu a latência da busca online de 3–4 segundos (devido a `torch.stack` em memória sobre ~17 mil vetores) para a casa de milissegundos.
2. **Build único do índice HNSW:** após a geração em lote de `embedding_assunto`, executa-se `REINDEX INDEX idx_hnsw_embedding_assunto` com `SET max_parallel_maintenance_workers = 0` ([`cmd_bootstrap_similaridade.py`](file:///home/guicarramilo/git/infoco/backend/api/management/commands/cmd_bootstrap_similaridade.py#L325-L346)). A construção em passo único produz um grafo HNSW de melhor qualidade que inserções incrementais sucessivas, enquanto desabilitar *workers* paralelos evita falhas enganosas de `DiskFull` causadas pelo limite padrão de 64 MB em `/dev/shm` de contêineres.
3. **Estratégia `OVERFETCH = 4`:** na recuperação *k-NN* em lote, restringir `id__in=populacao_ids` (~13 mil IDs) dentro do SQL multiplicava o custo por ~25× (`100 ms/nó` vs. `4 ms/nó`). Recuperar `top_k * 4` candidatos sem o filtro de lista e filtrar em Python sobre um `set` em memória ($O(1)$) resolveu o gargalo.

### 3.2 Evolução da Representação Textual e Representação Tripartida (v0 → v1 → v2)

O tratamento textual evoluiu em três gerações motivadas por falhas empíricas observadas em produção:

- **Geração v0 (Baseline Denso):** codificação direta de `dsc_ementa` com `legal-bert-base-cased-ptbr` (`embedding_ementa`) e ordenação por similaridade de cosseno. Sofria severamente com falsos positivos de *boilerplate*.
- **Geração v1 (Híbrido Léxico via Entropia de Shannon):** para atacar o *boilerplate* pelo lado léxico sem perder a sintaxe natural da ementa no vetor denso, introduziu-se o [`KeywordsService`](file:///home/guicarramilo/git/service-nlp/app/services/keywords.py#L9-L147). Após remover conectivos, pontuações e *stop words* padrão do português via `spaCy` (`pt_core_news_md`), calcula-se um índice de dispersão inspirado na entropia de Shannon sobre o vocabulário extraído por `CountVectorizer`. Para evitar o estouro de memória causado pela materialização densa de matrizes ~18k × ~15k (`fit_transform().toarray()`), o ajuste (`fit`) foi separado da transformação (`transform`), processada em *chunks* de 1.000 documentos com liberação explícita de memória:

$$p(t \mid d) = \frac{f_{t,d}}{\sum_{t'} f_{t',d}}, \qquad H(t) = -\sum_{d=1}^{N} p(t \mid d)\,\ln\!\big(p(t \mid d) + \varepsilon\big), \quad \varepsilon = 10^{-9}$$

  *(Nota metodológica: como $p(t \mid d)$ normaliza por documento e soma as contribuições sobre todo o corpus $d=1,\dots,N$, termos simultaneamente frequentes e dispersos em muitos documentos atingem os maiores valores de $H(t)$; embora operacionalmente eficaz para o corte por percentil, essa formulação difere da entropia condicional clássica normalizada por termo $P(d \mid t)$, transparência que discutimos na Seção 6.)* Os termos acima do **percentil 99,5** de $H(t)$ constituem a lista versionada de **80 *stop words* de domínio**, cuja remoção da ementa tratada produz o resíduo `keywords_ementa`, indexado no ParadeDB. Na busca interativa 1-N ([`requerimentos_similares.py`](file:///home/guicarramilo/git/infoco/backend/api/services/requerimentos_similares.py#L59-L92)), os dois sinais são combinados linearmente com $\alpha = 0{,}6$:

$$S_{\text{v1}}(q, d) = 0{,}6 \cdot \big(1 - d_{\cos}(\mathbf{e}_q^{\text{em}}, \mathbf{e}_d^{\text{em}})\big) + 0{,}4 \cdot \frac{\text{BM25}(q, d)}{\max_{d'} \text{BM25}(q, d')}$$

- **Geração v2 (Dilema Sintaxe × *Boilerplate* e Representação Tripartida):** embora a v1 tenha mitigado parte dos falsos positivos via BM25, o vetor denso `embedding_ementa` continuava contaminado pelo cabeçalho protocolar. Alimentar o BERT diretamente com `keywords_ementa` tampouco era viável, pois modelos MLM perdem coesão semântica diante de listas telegráficas sem sintaxe natural. Após avaliar alternativas intermediárias — como *tokens placeholder* para *boilerplate* e combinação ponderada $E = 0{,}2E_{\text{boilerplate}} + 0{,}8E_{\text{conteudo}}$ — consolidou-se uma **representação tripartida**:
  1. `dsc_ementa`: texto integral preservado para exibição e auditoria;
  2. `keywords_ementa`: resíduo léxico pós-entropia para o índice esparso `BM25Index` (mantido sobre a ementa no estágio atual);
  3. `dsc_assunto`: núcleo material isolado em [`prefixo_assunto.py`](file:///home/guicarramilo/git/infoco/backend/api/services/prefixo_assunto.py#L19-L160) por 9 marcadores regulares de corte (`acerca de`, `sobre`, `a respeito de`, `quanto a`, `referente a`, `relativo a`, `de quanto que`, `com relação a`, `em relação a`), exigindo prefixo mínimo de `15` caracteres (`TAMANHO_MINIMO_PREFIXO = 15`). Quando nenhum marcador casa, aplica-se *fallback* sem perda (`dsc_prefixo = None`, `dsc_assunto = dsc_ementa`). Sobre `dsc_assunto` — que preserva integralmente a sintaxe natural em português — gera-se `embedding_assunto`, enquanto `dsc_prefixo` alimenta a extração normalizada do órgão destinatário.

### 3.3 Decomposição Taxonômica Pré-Grafo em Tempo Linear ($O(N)$)

Antes de construir o grafo N-N, o estágio [`cmd_detectar_familias.py`](file:///home/guicarramilo/git/infoco/backend/api/management/commands/cmd_detectar_familias.py#L48-L120) ([`nlp_familias.py`](file:///home/guicarramilo/git/infoco/backend/api/services/nlp_familias.py#L36-L209)) executa uma partição linear em passagem única sobre `dsc_assunto` (jamais sobre `dsc_ementa`, onde o prefixo consumiria ~13 dos 15 *tokens* e impediria a detecção de séries interministeriais):

1. **Esqueleto linear:** normaliza-se `dsc_assunto` (NFKD, minúsculas, sem acentos, sem pontuação e sem dígitos `\d+`) e calcula-se o *hash* SHA-1 dos **15 primeiros *tokens***. Remover dígitos permite agrupar modelos replicados que diferem apenas por ano, número de lei ou código de programa.
2. **Validação determinística por Jaccard:** sobre os conjuntos de *tokens* com comprimento $\ge 3$ (`tokens_jaccard`), computam-se a mediana ($J_{\text{med}}$) e o percentil 5 ($J_{p05}$) do coeficiente de Jaccard par a par (exaustivo até 100 membros; amostra determinística de 50 membros com semente fixa `19372` acima disso).
3. **Classificação em três fenômenos operacionais:**
   - **`COLISAO_FORMULA`:** $J_{p05} < 0{,}40 \;\land\; J_{\text{med}} < 0{,}75$. Indica início genérico compartilhado por assuntos distintos; gravado com `flg_ativo = False` para auditoria sem poluir o sistema.
   - **`SERIE_COESAO`:** $\ge 5$ órgãos destinatários distintos (`siorg_orgao_destinatario`). Representa exatamente a demanda interministerial crítica para a Casa Civil; gravada ativa e **nunca colapsada** antes do grafo temático.
   - **`FAMILIA`:** demais grupos (1–4 destinatários). Representam produção legislativa em massa e são **colapsados** no representante determinístico `min(ids)` antes da etapa N-N, eliminando custo quadrático interno.

### 3.4 Grafo Temático N-N, RRF Mútuo e Comunidades de Louvain

Sobre a população reduzida $\mathcal{P} = \text{Representantes}(\text{FAMILIA}) \cup \text{ForaDeFamilia}$ (na qual membros de `SERIE_COESAO` permanecem individuais), [`cmd_gerar_grupos_similares.py`](file:///home/guicarramilo/git/infoco/backend/api/management/commands/cmd_gerar_grupos_similares.py#L98-L491) recupera concorrentemente (`MAX_CONCURRENCY = 32`) os `top_k = 20` candidatos mais próximos em cada ramo — denso (`CosineDistance` em `embedding_assunto`) e esparso (`ParadeDB BM25` em `keywords_ementa`).

Uma barreira teórica importante na clusterização híbrida é a **assimetria do BM25**: devido à normalização pelo comprimento do documento-alvo e à saturação de frequência de termo (TF), $\text{BM25}(a \to b) \neq \text{BM25}(b \to a)$ mesmo após normalização *min-max*. Para obter arestas não direcionadas e robustas a escalas heterogêneas, adota-se o **RRF direcional seguido de reciprocidade mútua** ($k_{\text{rrf}} = 60$):

$$\text{RRF}(a \to b) = \sum_{r \in \{\text{denso},\,\text{bm25}\}} \frac{\mathbb{I}\big(b \in \text{top-}k_r(a)\big)}{k_{\text{rrf}} + \text{rank}_r(a, b)}, \qquad w_{\text{RRF}}(a, b) = \min\!\big(\text{RRF}(a \to b),\,\text{RRF}(b \to a)\big)$$

Uma aresta não direcionada $\{a, b\}$ só sobrevive se satisfizer simultaneamente dois pisos calibrados empiricamente:
1. **Piso de corroboração mútua ($w_{\text{RRF}}(a, b) \ge 0{,}02$):** com $k_{\text{rrf}} = 60$, um par que aparece em apenas um dos ramos em uma direção atinge no máximo $1/(60+1) = 0{,}0164 < 0{,}02$. Consequentemente, o limiar `0,02` funciona como um **interruptor binário de corroboração bilateral**: somente pares corroborados simultaneamente pelos ramos denso **e** esparso, nas **duas** direções, alcançam a faixa `[0,025; 0,033]` e sobrevivem — fenômeno aqui denominado **Penhasco do RRF**.
2. **Piso de cosseno exato ($\cos(\mathbf{e}_a^{\text{ass}}, \mathbf{e}_b^{\text{ass}}) \ge 0{,}90$):** recalculado em SQL exato sobre `embedding_assunto` após o filtro de RRF, posicionado na vizinhança do `p95` de pares aleatórios (`0,9077`–`0,9084`).

O grafo ponderado por $w_{\text{RRF}}$ é particionado pelo algoritmo de **Louvain** (`networkx.community.louvain_communities`, `seed = 19372`), comparado experimentalmente a componentes conexos (`UniaoBusca`). Para proteger a aplicação de super-clusters residuais sem descartar silenciosamente grandes temas legítimos, aplica-se um disjuntor de `tamanho_max_grupo = 50`: comunidades com $2 \le |C| \le 50$ são gravadas como `TEMATICO` (`flg_ativo = True`), enquanto comunidades com $|C| > 50$ são gravadas como `TEMATICO_ESTOURADO` (`flg_ativo = False`) com CSV dedicado para adjudicação humana.

### 3.5 Rotulagem Automática e Estabilidade Temporal

Cada categoria de grupo adota estratégia de nomeação proporcional à sua coesão interna ([`nlp_nomeacao.py`](file:///home/guicarramilo/git/infoco/backend/api/services/nlp_nomeacao.py#L1-L167), [`rotular.py`](file:///home/guicarramilo/git/service-nlp/app/services/rotular.py#L24-L236)):
- **`FAMILIA` e `COLISAO_FORMULA`:** utilizam o `dsc_assunto` do representante `min(id)` truncado sem quebrar palavras (`limite = 100` caracteres). **`SERIE_COESAO`** acrescenta o sufixo `({N} órgãos)` para explicitar a dispersão interministerial.
- **`TEMATICO` e `TEMATICO_ESTOURADO`:** evoluíram em duas gerações:
  - *Rotulagem v1 (unigrama):* TF-IDF documental sobre `tokens_jaccard(dsc_assunto)`, no qual se descobriu um viés matemático crítico: calcular o denominador DF apenas sobre a população reduzida $\mathcal{P}$ (que colapsava famílias massivas em um único nó) inflava artificialmente o IDF de vocabulário típico de grandes campanhas (ex.: `povos` em **31,4×**, `aquisicao` em **19,7×** e `indigenas` em **11,6×**), contaminando nomes de clusters não relacionados. A correção exigiu computar DF sobre o acervo ativo integral.
  - *Rotulagem v2.1 (`RotularService`):* ajusta um `TfidfVectorizer` global sobre todo o acervo ativo com **`ngram_range = (2, 6)`**, `min_df = 2`, `max_df = 0,30`, após limpeza de topônimos e nomes de estados brasileiros (`RE_TOPONIMO`, `UFS_EXTENSO`). Cada n-grama candidato passa por **validação morfossintática via `spaCy`**: deve iniciar com classe forte (`NOUN`, `PROPN`, `ADJ`, `VERB`), não terminar em conectivo (`ADP`, `CCONJ`, `SCONJ`, `PRON`) e não consistir apenas em `PROPN` com menos de 3 palavras. Selecionam-se até dois sintagmas não sobrepostos (`|A ∩ B| <= 1`) compostos como `Principal / Secundário`.
- **Suavização temporal entre execuções:** devido a flutuações marginais de empates no BM25 sob concorrência (~15,5% de variação de vizinhança de borda), clusters consecutivos cuja sobreposição de membros atinge Jaccard $\ge 0{,}75$ — calibrado no centro do vazio empírico `[0,66; 0,85]` observado em 2.161 comparações entre rodadas consecutivas — e cujo título mantém similaridade de *tokens* $\ge 0{,}50$ herdam o nome anterior, eliminando o efeito visual de "pisca-pisca".

---

## 4. Desenho Experimental e Protocolo de Avaliação

### 4.1 Base de Dados e Conjuntos de Referência

Os experimentos foram conduzidos sobre o acervo ativo do sistema Infoco (`20.196` RICs ativos, dos quais `18.712` possuem `embedding_ementa`, `18.685` possuem `keywords_ementa` e `20.196` possuem `dsc_assunto` e `embedding_assunto`).

O módulo de avaliação ([`nlp_avaliacao.py`](file:///home/guicarramilo/git/infoco/backend/api/services/nlp_avaliacao.py#L1-L179) e [`cmd_avaliar_agrupamento.py`](file:///home/guicarramilo/git/infoco/backend/api/management/commands/cmd_avaliar_agrupamento.py#L44-L383)) estabelece quatro salvaguardas metodológicas estritas:

1. **Separação entre *Correção* e *Fidelidade*:** a *Correção* é medida contra um conjunto congelado de **15 grupos curados manualmente** (`consultas_congeladas_19372.json`, totalizando 137 RICs distintos, após exclusão documentada do grupo `5`, composto por registros sintéticos de teste). A *Fidelidade* mede apenas conformidade com um protótipo algorítmico anterior (271 grupos, 5.201 vínculos) que sabidamente continha fusões errôneas (componente de 1.955 nós), jamais sendo somada ou promediada à *Correção*.
2. **Retenção macro por grupo (nunca por par):** como o maior grupo do conjunto manual (`grupo 1`, 51 membros) concentra $\binom{51}{2} = 1.275$ dos ~1.702 pares (~75% de todos os pares), a métrica avalia cada grupo de referência $G_i$ com peso igual:

$$\text{Retenção}(G_i) = \frac{\max_{C \in \mathcal{C}_{\text{persist}}} |G_i \cap C|}{|G_i|}, \qquad \text{Retenção}_{\text{macro}} = \frac{1}{n}\sum_{i=1}^{n}\text{Retenção}(G_i)$$

3. **Regra da persistência efetiva:** `medir_retencao()` exige explicitamente `tamanho_max_grupo` e exclui clusters acima do teto antes do cômputo. Contar cobertura dentro de blocos estourados que nunca chegam ativos ao banco produz métricas ilusórias.
4. **Negativos rotulados e não-circularidade:** vínculos desativados manualmente por analistas (`flg_ativo = False` em grupos manuais) fornecem pares negativos verificados para medir reincidência de falsos positivos. Para novos pares descobertos e grupos `COLISAO_FORMULA`, o protocolo emite CSVs estratificados em 5 faixas de cosseno (até 300 pares) para adjudicação manual, proibindo o cálculo circular da regra contra si mesma.

---

## 5. Resultados e Discussão

### 5.1 Representação Tripartida e Redução da Anisotropia de Fundo

A Tabela 1 resume o impacto estrutural da representação tripartida sobre os `20.196` RICs ativos e sobre a distribuição da similaridade de cosseno em uma amostra determinística de `2.000` pares aleatórios extraídos do acervo.

| Métrica / Representação | `dsc_ementa` (v0) | `dsc_assunto` (v2) | `keywords_ementa` (v1/v2) | Variação (v2 vs. v0) |
| :--- | :---: | :---: | :---: | :---: |
| Cobertura no acervo ativo (`N = 20.196`) | 100,0% (20.196) | **95,80% com corte** (19.348) / 100% c/ *fallback* | 92,52% (18.685) | — |
| Comprimento médio (caracteres) | 237,9 | **153,6** (prefixo médio: 76,5) | 92,1 | **−35,4%** (assunto) |
| Cosseno médio em 2.000 pares aleatórios | `0,8399` | **`0,7639`** | — | **−0,0760 (−7,60 pp)** |
| Cosseno mediano (`p50`) aleatório | `0,8452` | **`0,7728`** | — | **−0,0724 (−7,24 pp)** |
| Cosseno `p90` aleatório | `0,9016` | **`0,8724`** | — | **−0,0292 (−2,92 pp)** |
| Cosseno `p95` aleatório | `0,9223` | **`0,9077`** | — | **−0,0146 (−1,46 pp)** |

Dois resultados destacam-se. Primeiro, os 9 marcadores regulares cobrem **95,80%** de todo o acervo ativo, removendo um prefixo protocolar médio de `76,5` caracteres (`32,2%` da ementa) sem exigir anotação manual ou chamadas a LLMs. Segundo, embora o modelo `legal-bert-base-cased-ptbr` ainda exiba anisotropia intrínseca considerável mesmo sobre assuntos limpos (`p50 = 0,7728`), a remoção do prefixo reduz a similaridade média entre documentos não relacionados em **`7,60` pontos percentuais**, deslocando o `p95` de `0,9223` para `0,9077` e fundamentando empiricamente a escolha do piso `piso_cosseno = 0,90` no agrupamento N-N.

### 5.2 Estudo de Caso Diagnóstico: Evolução v0 → v1 → v2

Para ilustrar concretamente o comportamento de cada geração do pipeline diante do problema do *boilerplate* institucional, avaliamos a consulta **`ID 17252`** (*"Requer informações ao Senhor Wellington Dias, Ministro de Estado do Desenvolvimento e Assistência Social, Família e Combate à Fome, sobre as viagens realizadas pela Primeira-Dama da República, Senhora Rosângela Lula da Silva (Janja)..."*) frente a três categorias de documentos do acervo: (a) a série de coesão idêntica enviada a outros ministérios (`17334`, `17254`, `17330`, `17339`, `17255`); (b) verdadeiros positivos correlatos dirigidos ao mesmo ministro (`6494` e `13257`, ambos sobre viagem da Primeira-Dama a Roma); e (c) falsos positivos de tema completamente distinto dirigidos ao **mesmo ministro** (`5613`, `14105` e `5514`, todos sobre o *Programa Cozinha Solidária*).

| ID Candidato | Categoria (Relação com `17252`) | Cosseno v0 (`ementa`) | *Rank* v0 (Denso) | BM25 Norm. | *Score* v1 (Híbrido) | *Rank* v1 | Cosseno v2 (`assunto`) | *Rank* v2 (Denso) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `17334` | VP — Série idêntica (outro órgão) | `0,9785` | #1 | `1,0000` | `0,9871` | #1 | **`1,0000`** | **#1** |
| `17254` | VP — Série idêntica (outro órgão) | `0,9623` | #6 | `0,9672` | `0,9643` | #2 | **`1,0000`** | **#1** |
| `17330` | VP — Série idêntica (outro órgão) | `0,9696` | #2 | `0,9365` | `0,9564` | #3 | **`1,0000`** | **#1** |
| `13257` | VP — Viagem Janja a Roma (mesmo min.) | `0,9200` | #93 | `0,6085` | `0,7954` | **#9** | **`0,8454`** | #209 |
| `6494` | VP — Convite Primeira-Dama Roma (mesmo min.) | `0,9389` | #9 | `0,4991` | `0,7630` | **#11** | **`0,8881`** | #44 |
| **`5613`** | **FP — Projeto Cozinha Solidária (mesmo min.)** | **`0,9381`** | **#10** | `0,4293` | `0,7346` | **#25** | **`0,7584`** | **#999** |
| `14105` | FP — Programa Cozinha Solidária (mesmo min.) | `0,9162` | #132 | `0,4492` | `0,7294` | #36 | **`0,7086`** | **#1279** |
| `5514` | FP — Execução Cozinha Solidária (mesmo min.) | `0,9135` | #158 | `0,3645` | `0,6939` | #115 | **`0,7100`** | **#1271** |

A Tabela 2 revela quatro achados decisivos:
1. **Colapso da v0:** na busca densa pura, o falso positivo `5613` (*Cozinha Solidária*) empata tecnicamente (`0,9381`, `#10`) com o verdadeiro positivo `6494` (`0,9389`, `#9`) e supera em 83 posições o verdadeiro positivo `13257` (`0,9200`, `#93`). Sobre todos os 9 pares cruzados Janja × Cozinha Solidária (mesmo ministro), a média em v0 era `0,9102` contra `0,9309` nos 3 pares Janja × Janja — uma margem de separabilidade quase nula (`+0,0207`).
2. **Ganho e limite da v1:** o BM25 sobre `keywords_ementa` eleva `13257` de `#93` para `#9` e empurra `5613` para `#25`. Entretanto, `5613` ainda obtém `BM25_norm = 0,4293` porque os *tokens* `"wellington dias assistência família fome"` não ultrapassaram o percentil 99,5 da entropia global e **vazaram para `keywords_ementa`**.
3. **Efeito radical da v2:** ao isolar `dsc_assunto`, toda a série interministerial idêntica atinge similaridade exata **`1,0000`**, enquanto o falso positivo `5613` despenca **`−17,96` pontos percentuais** (`0,9381 → 0,7584`, abaixo da própria mediana aleatória de `0,7728`), caindo do *rank* **`#10` para `#999`**. Nos 9 pares cruzados Janja × Cozinha Solidária, a média em v2 cai para `0,7265` frente a `0,8687` nos pares Janja × Janja — elevando a margem de separabilidade de `+0,0207` para **`+0,1422` (`6,9×` maior)**.
4. **Complementaridade indispensável (por que v2 continua híbrida):** observa-se que `13257` caiu para `#209` no cosseno denso isolado de `dsc_assunto` (devido à alta densidade de mais de 40 RICs quase literais sobre viagens da Primeira-Dama), mas permanece no `#9` do BM25; logo, a fusão híbrida (denso em `dsc_assunto` + léxico BM25) é necessária para conciliar precisão (rejeição de `5613`) e revocação temática (recuperação de `13257`).

### 5.3 Decomposição Taxonômica Linear e Agrupamento Temático N-N

A Tabela 3 apresenta o retrato completo dos agrupamentos gerados pelo pipeline em produção sobre os `20.196` RICs ativos.

| Etapa / Tipo de Grupo | Status (`flg_ativo`) | Qtd. Grupos | Total de Vínculos | Mín. | Mediana | `p90` | Máx. | Papel Operacional |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Etapa 4 — `FAMILIA` (`familias-v1`) | Ativo | **1.128** | **7.824** | 2 | 2,0 | 3,0 | **2.375** | Produção em massa (colapsada em `min(id)`) |
| Etapa 4 — `SERIE_COESAO` (`familias-v1`) | Ativo | **23** | **335** | 5 | 10,0 | 32,0 | **38** | Coesão interministerial (nunca colapsada) |
| Etapa 4 — `COLISAO_FORMULA` (`familias-v1`) | Inativo | **18** | **103** | 2 | 3,0 | 8,7 | **40** | Falso positivo de fórmula (auditoria) |
| Etapa 6 — `TEMATICO` (`tematico-v2`) | Ativo | **1.070** | **4.533** | 2 | 2,0 | 8,0 | **46** | Comunidades temáticas N-N válidas ($\le 50$) |
| Etapa 6 — `TEMATICO_ESTOURADO` (`tematico-v2`) | Inativo | **3** | **205** | 51 | 69,0 | 81,8 | **85** | Grandes temas para adjudicação humana |

A decomposição linear da Etapa 4 remove `7.824 - 1.128 = 6.696` nós redundantes (`−33,2%` do acervo) antes da execução do grafo N-N, absorvendo em tempo $O(N)$ campanhas massivas como os `2.375` RICs sobre repasses da CONAB e os `1.545` RICs sobre a FUNAI no Programa de Aquisição de Alimentos (PAA). Simultaneamente, destaca `23` séries de coesão genuínas — como pedidos idênticos enviados a **32 ministérios** sobre divulgação de agendas públicas (`38` RICs), ações afirmativas (`35` RICs), uso de aeronaves da FAB (`32` RICs, 31 órgãos) e situação dos indígenas Yanomami (`14` RICs, 6 órgãos) — e isola `18` colisões regimentais (ex.: 40 RICs iniciados por *"Requeiro a V. Exª, com base no art. 50 da Constituição Federal..."*).

### 5.4 O "Penhasco do RRF" e a Inversão de *Ranking* na Avaliação

A Tabela 4 sintetiza o comportamento de transição de fase observado na calibração do limiar de RRF mútuo (`k_rrf = 60`, `top_k = 20`) e o impacto da regra de persistência efetiva sobre os 15 grupos manuais curados (`n = 15`, 137 RICs).

| Configuração (`piso_rrf` / Algoritmo) | Arestas Sobreviventes | Maior Componente | Retenção Aparente (c/ estourados) | **Retenção Real (persistidos $\le 50$)** | Diagnóstico |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `piso_rrf ∈ [0,005; 0,010]` (unilateral) | `92.849` | **8.977 nós** | `79,7%` *(ilusório)* | **`19,9%`** *(pior)* | Colapso em componente gigante; maioria descartada pelo teto |
| `piso_rrf = 0,020` + `Componentes` | `11.223` | Contido ($\le 50$ ativos) | — | **`63,4%`** | Corroboração bilateral efetiva; totalmente determinístico |
| `piso_rrf = 0,020` + **`Louvain`** *(adotado)* | `11.223` | Contido (`estourados`: 51, 69, 85) | — | **`63,4%`** (+47 RICs cobertos) | Empate técnico em retenção; habilita repartição de estourados |
| `piso_rrf >= 0,033` | `0` | — | `0,0%` | `0,0%` | Acima do máximo teórico $2/(60+1) = 0,0328$ |

Os dados evidenciam duas lições metodológicas de amplo alcance para pesquisas em recuperação híbrida:
1. **Natureza discreta do limiar de RRF:** entre `0,005` e `0,010`, o conjunto de arestas permanece rigorosamente idêntico (`92.849` pares), pois qualquer par recuperado em um único ramo já satisfaz o piso; ao cruzar o teto unilateral ($1/61 = 0,0164$) em direção a `0,020`, o grafo cai abruptamente em **87,9%** para `11.223` arestas bilateralmente corroboradas.
2. **Inversão de *ranking* por artefato de avaliação:** sem aplicar o corte `tamanho_max_grupo = 50` durante a avaliação, `piso_rrf = 0,010` aparentava ser a melhor configuração (`79,7%`), simplesmente porque agrupava quase metade do acervo num megabloco de `8.977` nós; avaliada exclusivamente sobre clusters efetivamente gravados, revelou-se a pior (`19,9%`), sendo amplamente superada por `piso_rrf = 0,020` (`63,4%`). Já os 3 grupos `TEMATICO_ESTOURADO` retidos inativos para adjudicação (tamanhos `85`, `69` e `51`) correspondem a macrotemas legítimos e coerentes — respectivamente obras paralisadas, viagens da Primeira-Dama e Sistema Único de Saúde (SUS) — confirmando o acerto de não descartá-los silenciosamente.

### 5.5 Qualidade e Estabilidade da Rotulagem Automática (v1 → v2.1)

A Tabela 5 contrasta exemplos reais da evolução dos títulos gerados automaticamente em produção.

| Tipo / Versão | Exemplos Reais Gerados no Acervo (`Infoco`) | Característica Principal |
| :--- | :--- | :--- |
| `TEMATICO` — **v1 (unigrama)** | `"fornecidas · respostas · maiores · oficio · necessidade"` | Lista telegráfica sem acentuação; suscetível a ruído se DF não cobrir acervo inteiro |
| `TEMATICO` — **v2.1 (`RotularService`)** | `"Respostas fornecidas / meio oficio"` · `"Primeira dama / nadine heredia"` · `"Estados ibero / ibero americanos"` · `"Nacional livro / didatico pnld"` · `"Acoes estrategias combate enfrentamento dengue / dengue no estado"` | Sintagmas nominais/verbais de 2–6 palavras validados por POS, interpretáveis sem LLM |
| `SERIE_COESAO` | `"a utilização de aeronaves do Comando da Aeronáutica para transporte aéreo nos dias em… (31 órgãos)"` | Comunica assunto literal e dispersão institucional |
| `TEMATICO_ESTOURADO` | `"Status paralisada inacabada pelo painel informativo / contratacao obra"` (85) · `"Primeira dama / lula da silva"` (69) · `"Unico saude / sistema unico"` (51) | Permite triagem humana imediata sobre macrotemas |

A correção do denominador IDF (do subconjunto colapsado $\mathcal{P}$ para o acervo ativo completo) eliminou distorções de até `31,4×` no peso de termos oriundos das grandes famílias PAA. Além disso, em `2.161` comparações de clusters entre execuções consecutivas, mais de `98%` apresentaram sobreposição de membros $\ge 0{,}95$, com vazio empírico total entre `0,66` e `0,85`, validando o limiar de suavização temporal `0,75`.

---

## 6. Ameaças à Validade e Limitações

Seguindo boas práticas de engenharia empírica, explicitamos as limitações estruturais identificadas ao longo do estudo:

1. **Validade de Construto (Referências em Partição e Amostra Curada):** o conjunto manual congelado (`n = 15` grupos, 137 RICs) é uma **partição estrita** — nenhum RIC pertence simultaneamente a dois grupos. Consequentemente, a retenção macro não consegue validar nós-ponte legítimos entre dois temas correlatos, e o tamanho reduzido de `n = 15` implica que diferenças marginais entre configurações devem ser tratadas como empate técnico. Adicionalmente, a precisão global sobre os `1.070` clusters temáticos depende da conclusão da adjudicação humana sobre os CSVs estratificados de 300 pares novos e dos `18` grupos `COLISAO_FORMULA`.
2. **Validade Interna (Assimetria Léxica Residual e Viés de Entropia):** como o `BM25Index` no ParadeDB opera atualmente sobre `keywords_ementa` (derivado da ementa integral, e não de `dsc_assunto`), nomes de ministros e pastas ainda vazam parcialmente para o ramo esparso, conforme evidenciado no par `17252 × 5613` (`BM25_norm = 0,4293`). De forma correlata, as 80 *stop words* extraídas pelo percentil 99,5 da entropia acumulada misturam fórmulas protocolares legítimas (`requer`, `ministro`, `informações`) com termos hiper-frequentes das maiores campanhas replicadas (`conab`, `paa`, `indígenas`, `aquisição`), o que reforça a conveniência de recalcular a entropia **após** o colapso de famílias e sobre `dsc_assunto`. Por fim, a busca interativa 1-N (`buscar_similares`) ainda utiliza `embedding_ementa` com soma ponderada (`ALPHA = 0,6`), coexistindo com a v2 adotada no pipeline N-N.
3. **Validade Interna (Determinismo e Cobertura Heurística):** embora a semente `19372` estabilize o algoritmo de Louvain para uma versão fixa do `networkx`, empates concorrentes no BM25 introduzem variação marginal de vizinhança (~15,5% em borda), mitigada porém não anulada pela suavização temporal. Nos `4,20%` do acervo sem marcador de corte regex, o *fallback* mantém o texto integral; além disso, a extração de destinatário trunca nomes ministeriais longos na primeira vírgula, podendo gerar ruído pontual na contagem de órgãos distintos.
4. **Validade Externa:** o isolamento estrutural por regex e a decomposição por esqueleto pressupõem a regularidade formulaica típica de RICs da Câmara dos Deputados; a generalização para proposições mais heterogêneas (como projetos de lei ou decisões judiciais extensas) exigiria adaptação dos marcadores de corte e estratégias de segmentação (*chunking*).

---

## 7. Conclusão e Trabalhos Futuros

Este artigo apresentou o desenho, a evolução empírica e a avaliação de um pipeline híbrido multiestágio para busca de similaridade, agrupamento temático e rotulagem automática de Requerimentos de Informação no Executivo Federal. Respondendo às questões de pesquisa propostas: (i) a **representação tripartida** (Entropia de Shannon no ramo léxico + isolamento de `dsc_assunto` por regex preservando sintaxe natural no ramo denso) reduziu drasticamente a contaminação por *boilerplate*, ampliando em `6,9×` a separabilidade entre verdadeiros e falsos positivos do mesmo ministério sem depender de LLMs; (ii) a **decomposição taxonômica linear $O(N)$** acoplada ao grafo N-N em PostgreSQL (`pgvector` + `ParadeDB`) com **RRF mútuo** e **Louvain** contornou simultaneamente a assimetria do BM25, a explosão quadrática e o colapso transitivo no "Penhasco do RRF", atingindo `63,4%` de retenção real; e (iii) o **protocolo de avaliação anti-viés** e a **rotulagem TF-IDF de n-gramas `(2, 6)` com validação POS e suavização temporal** entregaram transparência metodológica e estabilidade operacional em produção.

Como trabalhos futuros, destacam-se cinco frentes prioritárias:
1. **Unificação completa da v2:** indexar `BM25Index` sobre `keywords_assunto` (com entropia recalculada sobre representantes desduplicados de `dsc_assunto`) e migrar a busca online 1-N para `embedding_assunto` + RRF.
2. **Repartição hierárquica de `TEMATICO_ESTOURADO`:** aplicar sub-clusterização controlada com Louvain/Leiden (ajustando o parâmetro de resolução $\gamma$) sobre os 3 macrotemas acima de 50 nós.
3. **Adjudicação humana e curva Precisão-Revocação:** consolidar o preenchimento dos CSVs estratificados de 300 pares e dos 18 grupos `COLISAO_FORMULA` para reportar intervalos de confiança de precisão e *F1*.
4. **Avaliação comparativa com *encoders* e *rerankers* modernos:** confrontar o `legal-bert-base-cased-ptbr` com modelos densos multilíngues mais recentes (`BAAI/bge-m3`, `intfloat/multilingual-e5-large`), interação tardia (`ColBERT`) e *reranking* seletivo por *Cross-Encoder* (`BAAI/bge-reranker-v2-m3` sobre *top*-30) sob restrições reais de CPU.
5. **Extensão ao inteiro teor:** incorporar estratégias de *chunking* hierárquico para aproveitar os anexos e justificativas completas dos RICs além das ementas.

---

## Referências

- **Blondel, V. D., Guillaume, J.-L., Lambiotte, R., e Lefebvre, E.** (2008). Fast unfolding of communities in large networks. *Journal of Statistical Mechanics: Theory and Experiment*, 2008(10), P10008.
- **Cormack, G. V., Clarke, C. L. A., e Büttcher, S.** (2009). Reciprocal rank fusion outperforms condorcet and individual rank learning methods. In *Proceedings of the 32nd International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR '09)*, pp. 758–759.
- **Devlin, J., Chang, M.-W., Lee, K., e Toutanova, K.** (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. In *Proceedings of NAACL-HLT 2019*, pp. 4171–4186.
- **Domingues, M.** (2022). Language Model in the legal domain in Portuguese (`dominguesm/legal-bert-base-cased-ptbr`). Disponível em: https://huggingface.co/dominguesm/legal-bert-base-cased-ptbr/.
- **Ethayarajh, K.** (2019). How contextual are contextualized word representations? Comparing the geometry of BERT, ELMo, and GPT-2 embeddings. In *Proceedings of EMNLP-IJCNLP 2019*, pp. 55–65.
- **Grootendorst, M.** (2022). BERTopic: Neural topic modeling with a class-based TF-IDF procedure. *arXiv preprint arXiv:2203.05794*.
- **Khattab, O., e Zaharia, M.** (2020). ColBERT: Efficient and effective passage search via contextualized late interaction over BERT. In *Proceedings of the 43rd International ACM SIGIR Conference (SIGIR '20)*, pp. 39–48.
- **Malkov, Y. A., e Yashunin, D. A.** (2020). Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs. *IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)*, 42(4), 824–836.
- **Reimers, N., e Gurevych, I.** (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. In *Proceedings of EMNLP-IJCNLP 2019*, pp. 3982–3992.
- **Robertson, S., e Zaragoza, H.** (2009). The probabilistic relevance framework: BM25 and beyond. *Foundations and Trends in Information Retrieval*, 3(4), 333–389.
- **Salton, G., e Buckley, C.** (1988). Term-weighting approaches in automatic text retrieval. *Information Processing & Management*, 24(5), 513–523.
- **Shannon, C. E.** (1948). A mathematical theory of communication. *The Bell System Technical Journal*, 27(3), 379–423.
- **Souza, F., Nogueira, R., e Lotufo, R.** (2020). BERTimbau: Pretrained BERT models for Brazilian Portuguese. In *Brazilian Conference on Intelligent Systems (BRACIS 2020)*, Lecture Notes in Computer Science, vol. 12319, pp. 403–417, Springer.
- **Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., e Polosukhin, I.** (2017). Attention is all you need. In *Advances in Neural Information Processing Systems (NeurIPS 2017)*, vol. 30.
