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

---

### D12 — Faz sentido conduzir os testes da Sprint 2 em ordem linear acompanhando o histórico (`mBERT → v0 → v1 → v2 → N-N → Rotulagem`)?
- **Resposta:** **Sim — é excelente tanto para clareza narrativa quanto para controle científico**, com um único cuidado de rigor:
  - **O que roda degrau por degrau:** todas as medições automáticas, diagnósticos, ablações e benchmarks de engenharia — assim cada degrau comprova numericamente *o que resolveu* e *qual dor remanescente motivou o degrau seguinte*.
  - **Único cuidado anti-viés (cegamento):** a **avaliação humana** do *TREC Pooling* (Exp. 1B) só acontece na Sprint 3 depois que os *top*-5 de **todos** os degraus (`mBERT`, `v0`, `v1`, `v2-Denso`, `v2-Lin`, `v2-RRF`) forem reunidos e embaralhados num único formulário cego — evitando que julgar a v1 antes contamine o julgamento da v2. Todos os degraus compartilham exatamente o mesmo *snapshot* (`N = 20.166`, `SEED = 19372`).

---

### D13 — O que é "anisotropia em pares aleatórios" e qual a diferença para um *Golden Set* curado de pares certos/errados?
- **O que é Anisotropia em pares aleatórios (automático, 0,02s):**
  - **Não** compara todos os $20\text{k} \times 20\text{k}$ pares nem mede acurácia/precisão.
  - Sorteia **10.000 pares completamente aleatórios** `(doc_A, doc_B)` do acervo (onde ~99,9% não têm relação temática alguma) para medir o **"chão de ruído"** do espaço vetorial.
  - Num espaço saudável (isotrópico), pares sem relação ficariam perto de `0,0`; em modelos BERT anisotrópicos + *boilerplate*, pares aleatórios se amontoam num cone estreito (média `~0,84`, `p95 ~0,92`), provando matematicamente a causa da dor #1 e fundamentando a calibração de limiares (ex.: `piso_cosseno = 0,90`).
- **Qual é o papel do *Golden Set* curado (manual — mede acurácia real):**
  - Eles são **complementares**, nunca excludentes: a anisotropia explica *por que* o espaço colapsa; o *Golden Set* mede *o quanto cada versão acerta* (nDCG, MRR, Precisão).
- **Melhor abordagem para montar o *Golden Set* sem viés:**
  - **Principal (*TREC Pooling* cego):** em vez de tentar garimpar pares certos à mão nos 20.166 RICs (o que introduz viés de busca), rodamos todos os 6 modelos sobre `30` consultas sorteadas, unimos o *top*-5 de cada modelo sem revelar a origem (~250–300 pares no total) e os 2 avaliadores classificam `0 / 1 / 2` cegamente. Isso constrói um *Golden Set* imparcial padrão-ouro em IR!
  - **Complementar (estudo diagnóstico):** pares difíceis (*hard negatives* do mesmo ministério, como *Janja × Cozinha Solidária*) ilustram microscopicamente a margem `VP − FP`.

---

### D14 — Para que servem Média, Mediana (`p50`), `p90`/`p95`, Desvio-Padrão, `IQR` e o Teste Pareado de Wilcoxon?
- **Por que não olhar só a média?**
  - Similaridade de cosseno (e métricas em `[0, 1]`) tem distribuição **assimétrica** (teto rígido em `1,0` e cauda para baixo), então a média sozinha esconde o formato da distribuição:
    - **Média e Mediana (`p50`):** mostram o cosseno "típico" de pares aleatórios (ex.: `p50 = 0,845` = metade dos pares aleatórios já passa disso).
    - **O que é o `p` (percentil — ex.: `p25`, `p50`, `p75`, `p90`, `p95`, `p99`):** imagine todos os valores ordenados do menor para o maior (mesma lógica do `np.percentile(..., 99.5)` usado na entropia):
      - `p25` = posição de 25% (25% abaixo); `p50` = mediana (50%); `p75` = posição de 75%;
      - `p90` / `p95` / `p99` = posições da cauda superior (apenas 10%, 5% ou 1% dos valores ficam acima).
      - No cosseno aleatório (`p95 = 0,922`), mostra **onde nascem os falsos positivos** (5% dos pares aleatórios passam de `0,922`); na latência (`p95 = 40 ms`), mostra o limite de tempo que 95% das consultas respeitam.
    - **Desvio-Padrão e `IQR`:** medem o **espalhamento** do espaço vetorial (se o modelo esmagou tudo num cone estreito ou conseguiu separar temas).
- **O que é `IQR` (*Interquartile Range* / Amplitude Interquartil)?**
  - Fórmula: $\text{IQR} = p_{75} - p_{25}$ (a largura dos 50% centrais da distribuição).
  - É a versão **robusta a *outliers*** do desvio-padrão (assim como a mediana é a versão robusta da média). Em artigos com distribuições assimétricas, o par clássico é **Mediana + IQR**.
- **O que é o Teste Pareado de Wilcoxon (*Wilcoxon Signed-Rank Test*)?**
  - Responde à pergunta do revisor: *"A diferença observada entre dois modelos é real ou pode ter sido acaso da amostra?"*
  - **Pareado:** compara os dois modelos **exatamente nos mesmos 10.000 pares** (ou nas mesmas 30 consultas), calculando a diferença $d_i = \text{modelo B}(i) - \text{modelo A}(i)$ item a item.
  - **Não paramétrico (por que Wilcoxon e não Teste-$t$):** ordena os tamanhos absolutos $|d_i|$ (*ranks*) mantendo o sinal (`+`/`-`) e verifica se há desbalanceamento estatisticamente significativo ($p < 0{,}05$ ou $p < 0{,}001$). Diferente do Teste-$t$, **não exige distribuição Normal** — por isso é o padrão ouro em artigos de NLP e IR.

---

### D15 — Posso focar ao mesmo tempo no LASDiGov (CSBC/SBC) e na revista iSys (SBC)?
- **Regra ética fundamental:** **não** é permitido submeter o **mesmo manuscrito simultaneamente** em dois veículos (*submissão dupla* é proibida por ambos).
- **Como combinar os dois de forma 100% legítima (estratégia clássica na SBC):**
  1. **Caminho A (Congresso → Extensão para Revista):** submete primeiro a versão de congresso no **LASDiGov 2027** (prazo esperado ~1º tri/2027). Após a publicação nos anais, submete uma **versão estendida na iSys** com **≥30%–40% de material inédito** (ex.: adicionando novos experimentos comparativos, como *encoder* contrastivo moderno `bge-m3`/`e5` ou análise expandida de rotulagem/produção), citando explicitamente o artigo do LASDiGov.
  2. **Caminho B (Sequencial Plano A → Plano B):** submete primeiro no **LASDiGov 2027**; caso não seja aceito, aproveita o feedback dos revisores para fortalecer o manuscrito e submete na **iSys** (fluxo contínuo).
- **Impacto prático agora:** ambos são veículos da **SBC** com a mesma exigência de rigor empírico — então **100% dos experimentos das Sprints 1–3 atendem aos dois**.

---

### D16 — Posso eu mesmo fazer as duas avaliações da Sprint 3, ou isso prejudica o rigor científico?
- **Resposta direta: NÃO faça as duas avaliações você mesmo.**
  - Apresentar duas rodadas da mesma pessoa como "2 avaliadores independentes" seria **má conduta metodológica**.
  - Mesmo declarando honestamente que foi a mesma pessoa, isso mediria apenas **consistência intra-anotador** (*test-retest*) — e, como você já viu os resultados da 1ª rodada, o cegamento para uma 2ª rodada sua já foi quebrado.
- **Alternativas 100% legítimas e aceitas na SBC (LASDiGov / iSys):**
  1. **Opção Ouro — 2º avaliador apenas em subamostra estratificada (~20–25%, ~120–150 itens, ~30 min):** padrão muito usado em IR/PLN (ACL, SIGIR, SBC). Você mantém suas `596` anotações cegas completas e um colega (da SSGP ou da equipe) anota apenas uma subamostra (~`20–25%` de cada tarefa) para medir o **Kappa de Cohen ($\kappa$)** real de confiabilidade da rubrica.
  2. **Opção Prata — 1 único avaliador cego com transparência total:** perfeitamente aceitável no LASDiGov (especialmente com protocolo duplo-cego rigoroso, rubrica pré-definida, `596` julgamentos, ICs de Wilson e testes de Wilcoxon/binomiais), declarando explicitamente em *Ameaças à Validade* que a anotação foi feita por um único especialista cego e que validação multi-anotador fica para extensão futura. (Para a **iSys**, porém, conseguir ao menos a subamostra da Opção Ouro blinda muito mais contra a crítica clássica de *author-as-annotator*.)

---

### D17 — O que significa cada métrica da Exp. 1B (`nDCG@5`, `P@5 Estrita`, `P@5 Ampla`, `MRR`, `nDCG@10*`, `MAP@10*`)?
- **`P@5 Estrita (=2)` (*Precision at 5*):** proporção dos 5 primeiros resultados que receberam nota máxima **`2`** (mesmo tema/demanda correlata). Não considera a ordem dentro do top-5 (`3` acertos em `5` = `60%`).
- **`P@5 Ampla (>=1)`:** proporção dos 5 primeiros resultados com nota **`1` ou `2`** (úteis/relacionados, mesmo que parcialmente).
- **`nDCG@5` (*Normalized Discounted Cumulative Gain @ 5*):** métrica principal de ranqueamento graduado (`0 / 1 / 2`). Combina **grau de relevância** (ganho exponencial $2^{\text{rel}} - 1$: nota `0→0`, `1→1`, `2→3`) com **posição** (dividido por $\log_2(\text{pos} + 1)$, penalizando bons resultados que caem para baixo) e normaliza pelo melhor ranking ideal possível da consulta (`IDCG@5`). Vai de `0` a `1` (`1,0` = ordenação perfeita).
- **`MRR` (*Mean Reciprocal Rank*):** avalia **quão rápido aparece o 1º resultado relevante (`>= 1`)**. Vale `1/pos` do primeiro acerto (`#1 → 1,0`, `#2 → 0,5`, `#3 → 0,33`, nenhum `→ 0`), em média nas 30 consultas. Responde: *"o analista já acerta logo de cara no topo da tela?"*
- **`nDCG@10*`:** igual ao `nDCG@5`, mas avaliado até a 10ª posição.
- **`MAP@10*` (*Mean Average Precision @ 10*):** calcula a precisão acumulada a cada posição entre `#1` e `#10` em que surge um relevante (`>= 1`), divide pelo total de relevantes conhecidos da consulta no pool e tira a média nas 30 consultas. Une **precisão + ordem + cobertura (recall)** de todos os relevantes da consulta.
- **Por que o asterisco (`*`) em `nDCG@10*` e `MAP@10*`?** Como o *TREC Pool* foi formado pelo **top-5** de cada sistema, as posições `1–5` são 100% julgadas (`nDCG@5` e `P@5` são exatas). Entre `6–10`, candidatos que não entraram no top-5 de nenhum sistema não foram julgados e assumem nota `0`, tornando `@10*` uma **cota inferior conservadora**. Por isso, a métrica principal do artigo é **`nDCG@5`**.
