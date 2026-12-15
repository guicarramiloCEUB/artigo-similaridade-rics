# Protocolo Experimental Científico — Pipeline de Similaridade, Agrupamento e Rotulagem de RICs

> **Escopo definido no *Grill-Me*:** Pacote Essencial completo (ablação rigorosa de tudo o que foi construído: `mBERT` → `v0` → `v1` → `v2` → grafo N-N + rotulagem v1 vs. v2.1 + performance), avaliação humana **cega com 2 avaliadores** (Precisão + Kappa de Cohen $\kappa$) e geração de embeddings de *baseline* (`mBERT`) em **GPU**.

---

## 1. Regras de Ouro de Rigor Científico (Anti-Viés e Reprodutibilidade)

Antes de rodar qualquer experimento, fixamos cinco invariantes que blindam o artigo contra as críticas mais comuns de revisores:

1. **Congelamento de *Snapshot* (imutabilidade da base):** exportar um *snapshot* fechado dos RICs ativos (`N = 20.196`, data e *hash* `SHA-256` registrados) contendo `id`, `ano_requerimento`, `siorg_orgao_destinatario`, `json_autor`, `dsc_ementa`, `dsc_prefixo`, `dsc_assunto`, `keywords_ementa`, `embedding_ementa` e `embedding_assunto`. **Todos** os experimentos (1 a 5) operam sobre exatamente o mesmo conjunto de IDs — nenhum dado novo entra no meio das rodadas.
2. **Controle de Semente e Versões:** fixar `SEED = 19372` em todas as amostragens, *bootstraps* e execuções de Louvain, registrando em um arquivo `ambiente_experimento.json` as versões exatas de Python, PyTorch, `sentence-transformers`, `spaCy`, `scikit-learn`, `networkx`, PostgreSQL, `pgvector` e `ParadeDB` + hardware (CPU/RAM/GPU).
3. **Separação Calibração × Avaliação (sem *data leakage*):** os hiperparâmetros operacionais (`ALPHA = 0,6`, `percentil = 99,5`, `k_rrf = 60`, `piso_rrf = 0,02`, `piso_cosseno = 0,90`, `tamanho_max_grupo = 50`, `ngram_range = (2, 6)`) foram definidos **antes** da adjudicação cega humana; nenhum limiar será ajustado após a abertura dos rótulos da amostra de precisão.
4. **Cegamento e Aleatorização na Avaliação Humana:** nas interfaces/planilhas entregues aos 2 avaliadores, o identificador do modelo/versão é ocultado e a ordem `A`/`B` é embaralhada por item com chave secreta salva à parte (`gabarito_cego_seed19372.json`), aberta apenas no script final de apuração.
5. **Significância Estatística e Incerteza:** nenhuma diferença de média será reportada "seca"; incluiremos testes pareados não paramétricos (**Wilcoxon signed-rank** / **McNemar**), intervalos de confiança (95% via *bootstrap* ou **Wilson** para proporções) e concordância inter-anotador (**Kappa de Cohen $\kappa$**).

---

## 2. Os 5 Blocos Experimentais

### Experimento 1 — Anisotropia e Mitigação de *Boilerplate* na Busca 1-N (RQ1)

**Objetivo:** provar quantitativamente (além do exemplo qualitativo *Janja × Cozinha Solidária*) o ganho progressivo de cada decisão de representação na busca interativa 1-N.

**Sistemas comparados sobre exatamente o mesmo *snapshot* (`N = 20.196`):**

| Código | Modelo / Entrada Densa | Ramo Léxico | Fusão | Papel na História |
| :--- | :--- | :--- | :--- | :--- |
| **`S0-mBERT`** | `bert-base-multilingual-cased` (`dsc_ementa`, gerado em GPU) | — | Denso puro | POC inicial (22/04) |
| **`S0-Legal` (v0)** | `legal-bert-base-cased-ptbr` (`dsc_ementa`) | — | Denso puro | Troca para modelo jurídico (23/04) |
| **`S1-Híbrido` (v1)** | `legal-bert-base-cased-ptbr` (`dsc_ementa`) | `BM25(keywords_ementa)` | Linear ($\alpha = 0{,}6$) | Produção v1 (Jun/2026) |
| **`S2-Assunto-Denso`** | `legal-bert-base-cased-ptbr` (`dsc_assunto`) | — | Denso puro | Isola efeito puro do regex (ablação) |
| **`S2-Assunto-Lin` (v2-L)** | `legal-bert-base-cased-ptbr` (`dsc_assunto`) | `BM25(keywords_ementa)` | Linear ($\alpha = 0{,}6$) | v2 com mesma fusão da v1 |
| **`S2-Assunto-RRF` (v2-R)** | `legal-bert-base-cased-ptbr` (`dsc_assunto`) | `BM25(keywords_ementa)` | RRF ($k = 60$) | Ponte direta com a etapa N-N |

**Sub-experimentos e métricas:**
- **1A — Geometria do Espaço (Anisotropia):** amostrar **10.000 pares aleatórios** (`seed = 19372`, sem repetição) e comparar `mBERT (ementa)` vs. `Legal-BERT (ementa)` vs. `Legal-BERT (assunto)` em: média, mediana (`p50`), `p90`, `p95`, desvio-padrão e intervalo interquartil (IQR). **Gráfico:** curvas KDE / histogramas sobrepostos dos 3 modelos.
- **1B — Benchmark Quantitativo de Recuperação 1-N (*Leave-One-Out*):** usar os **15 grupos manuais congelados** (`137` RICs) como conjunto de consultas: cada RIC $q \in G_i$ consulta o acervo inteiro (`20.195` candidatos), tendo $G_i \setminus \{q\}$ como relevantes.
  - **Métricas (agregadas por macro-média dos 15 grupos, nunca micro por consulta, para o Grupo 1 de 51 RICs não dominar!):** **MRR**, **MAP**, **nDCG@10**, **Recall@20** e **Taxa de Invasão de Falsos Positivos do Mesmo Ministério** (*quantos documentos do mesmo `siorg_orgao_destinatario` fora de $G_i$ invadem o top-10?*).
  - **Teste estatístico:** Wilcoxon pareado entre sistemas consecutivos (`S0-mBERT` → `S0-Legal` → `S1` → `S2`) + IC 95% *bootstrap*.
- **1C — Estudo de Caso Microscópico (*Janja × Cozinha Solidária*):** mantém-se como análise qualitativa detalhada dos mecanismos (por que v0 falha, por que o nome do ministro vaza na v1, e como v2 + RRF resolve).

---

### Experimento 2 — Decomposição Taxonômica Linear $O(N)$ (RQ2)

**Objetivo:** validar a separação pré-grafo entre `FAMILIA`, `SERIE_COESAO` e `COLISAO_FORMULA`.

- **Métricas automáticas (sobre o *snapshot* congelado):**
  - Cobertura exata dos 9 marcadores regex (`dsc_prefixo` preenchido vs. *fallback*) e cobertura da extração do órgão destinatário.
  - Quantidade de grupos, vínculos, distribuição de tamanho (mín, mediana, `p90`, máx) e redução exata de nós enviados ao grafo N-N ($-\Delta N$ e %).
  - Tempo de execução de passagem única $O(N)$.
- **Validação sem circularidade (`COLISAO_FORMULA`):** os ~18 grupos `COLISAO_FORMULA` são incluídos na avaliação humana cega (Experimento 4A) para medir a **taxa real de acertos da regra de Jaccard** ($J_{p05} < 0{,}40 \land J_{\text{med}} < 0{,}75$).

---

### Experimento 3 — Ablação Fatorial do Grafo Temático N-N e "Penhasco do RRF" (RQ2)

**Objetivo:** isolar a contribuição individual de cada componente do agrupamento N-N em rodadas `--dry-run` reprodutíveis sobre o mesmo *snapshot*.

**Matriz de ablação controlada (sempre reportando Retenção Real $\le 50$ e Retenção Aparente):**

| Eixo de Ablação | Variantes Testadas | O que prova no artigo |
| :--- | :--- | :--- |
| **3A. Texto-base (perna densa)** | `ementa` vs. `assunto` | Valor real do regex v2 no agrupamento N-N |
| **3B. Ramos de recuperação** | `denso` puro vs. `bm25` puro vs. `uniao` (RRF) | Necessidade da fusão híbrida frente a cada sinal isolado |
| **3C. Reciprocidade de aresta** | `aresta = uniao` (unilateral) vs. `aresta = mutua` (bilateral) | Efeito da simetrização na contenção de falsas pontes |
| **3D. Curva do Penhasco do RRF** | `piso_rrf ∈ {0,005; 0,010; 0,015; 0,017; 0,020; 0,025; 0,030; 0,033}` | Transição de fase discreta + inversão de *ranking* (aparente vs. real) |
| **3E. Algoritmo de clusterização** | `componentes` (*Union-Find*) vs. `louvain` (`seed = 19372`) | Empate em retenção + trade-off determinismo × estourados |
| **3F. Pré-colapso da Etapa 4** | **Com** colapso de `FAMILIA` vs. **Sem** colapso (todos os 20k nós no grafo) | Prova quantitativa de ganho de tempo e contenção de super-clusters |

**Métricas coletadas em cada célula:** `n_arestas`, `n_clusters_ativos`, `n_estourados`, `maior_cluster`, `nos_cobertos`, **Retenção Macro Real (15 grupos)**, **Retenção Aparente**, **Taxa de Reincidência em Negativos Humanos** (vínculos desativados por analistas) e tempo de execução.

---

### Experimento 4 — Avaliação Humana Cega com 2 Avaliadores (Precisão e Rotulagem) (RQ2 & RQ3)

> [!TIP]
> **Por que este experimento eleva drasticamente a chance de aceitação do artigo:** ele resolve a principal fragilidade de estudos de clustering sem *ground truth* exaustivo, entregando **Precisão com intervalo de confiança** e **concordância inter-anotador ($\kappa$ de Cohen)**.

#### 4A — Precisão Real dos Clusters `TEMATICO` + Auditoria de `COLISAO_FORMULA`
- **Amostra congelada (`seed = 19372`):**
  - **100 pares novos** extraídos dos `1.070` clusters `TEMATICO` ativos (excluindo pares já presentes nos 15 grupos manuais), estratificados em **5 faixas iguais de cosseno** (`20` pares por faixa).
  - **18 grupos `COLISAO_FORMULA`** completos (uma decisão por grupo, com até 10 ementas amostradas nos 2 grupos maiores).
- **Rubrica objetiva de anotação (para os 100 pares — definida ANTES da leitura):**
  - **`0` — Não relacionado (Falso Positivo):** assuntos distintos (ainda que endereçados ao mesmo ministério ou com fórmula parecida); não justificam coordenação de resposta.
  - **`1` — Parcialmente relacionado:** mesma grande área temática (ex.: saúde pública ou obras), mas objetos/fatos específicos distintos.
  - **`2` — Correlato / Mesmo Tema (Verdadeiro Positivo Estrito):** mesmo fato, programa, contrato ou política específica; exigem alinhamento/coesão de resposta.
- **Execução:** 2 avaliadores (Gui + 1 colega/analista da SSGP) preenchem independentemente sem ver scores (`cosseno`, `rrf`) nem as notas do outro.
- **Análise estatística:**
  - Concordância: **Kappa de Cohen ponderado quadrático ($\kappa_w$)** e **$\kappa$ binário** (agrupando `{0}` vs. `{1, 2}` e `{0, 1}` vs. `{2}`).
  - Desempate: reunião breve de consenso apenas nos pares discordantes para compor o gabarito final.
  - Reporte: **Precisão Estrita (`nível = 2`)** e **Precisão Ampla (`nível >= 1`)** com **IC 95% de Wilson**, global e **por faixa de cosseno** (mostrando se a precisão degrada na fronteira `0,90`).

#### 4B — Avaliação Cega A/B da Rotulagem Automática (`v1 unigrama` vs. `v2.1 n-gramas 2–6 + POS`)
- **Amostra congelada (`seed = 19372`):** **40 clusters `TEMATICO`** estratificados por tamanho:
  - `15` pequenos (`2–4` membros), `15` médios (`5–15` membros) e `10` grandes (`16–46` membros).
- **Interface cega (HTML estático ou planilha gerada automaticamente):** para cada cluster, exibe até 5 `dsc_assunto` representativos + **`Título A`** e **`Título B`** com ordem embaralhada aleatoriamente (o avaliador não sabe qual é `v1` e qual é `v2.1`).
- **Critérios avaliados por cada um dos 2 avaliadores:**
  1. **Preferência pareada:** `A melhor` / `Empate` / `B melhor`.
  2. **Fidelidade Temática (escala Likert 1–5):** o título representa corretamente o assunto comum das ementas?
  3. **Legibilidade / Fluidez (escala Likert 1–5):** o título faz sentido imediato para um analista da Casa Civil sem precisar abrir os RICs?
- **Análise estatística:**
  - Taxa de vitória de `v2.1` vs. `v1` + **teste binomial / McNemar** (com $p$-valor).
  - Média/mediana das notas 1–5 + **Wilcoxon signed-rank test pareado**.
  - Concordância inter-anotador (**$\kappa$** na preferência e **$\kappa_w$** nas notas).

---

### Experimento 5 — Engenharia, Latência, Memória e Estabilidade Temporal (RQ2 & RQ3)

**Objetivo:** comprovar operacionalmente que a arquitetura roda em produção sem GPU online e com estabilidade entre ciclos diários.

1. **Latência da busca 1-N (`100` consultas fixas, `3` repetições, reportando `p50`, `p95`, `p99`):**
   - `v0-memória` (`torch.stack` sobre ~18,7k vetores em Python) vs. `v1-intermediária` (`pgvector` + `BM25Okapi` Python) vs. `v1-produção` (`pgvector` + `ParadeDB` em query única).
2. **Pico de Memória na Entropia de Shannon:**
   - Medição em subconjuntos crescentes (`2k`, `5k`, `10k`, `20k` docs) comparando matriz densa única (`fit_transform().toarray()`) vs. processamento em *chunks* de `1.000` documentos.
3. **Escalabilidade do Grafo N-N e HNSW:**
   - Benchmark do filtro `id__in` em SQL vs. `OVERFETCH = 4` (`ms/nó`), tempo total do `cmd_bootstrap_similaridade` por etapa e tamanho/tempo do `REINDEX` HNSW (`max_parallel_maintenance_workers = 0`).
4. **Estabilidade Temporal dos Rótulos (3 execuções consecutivas sobre o mesmo *snapshot*):**
   - Percentual de clusters que trocam de título entre rodadas **sem** suavização vs. **com** suavização temporal (`Jaccard >= 0,75` + `mesmo_termo_principal_v2`), quantificando a eliminação do efeito "pisca-pisca".

---

## 3. Plano Prático de Execução (4 Sprints Enxutos)

| Sprint | Entrega Concreta | Esforço Estimado | Onde roda |
| :--- | :--- | :--- | :--- |
| **Sprint 1 — *Snapshot* + `mBERT`** | Congelar `snapshot_rics.parquet` + `SHA-256`; gerar embeddings `bert-base-multilingual-cased` em GPU (Colab/local) para os `20.196` RICs | ~30–60 min | Postgres local + GPU |
| **Sprint 2 — Scripts Automáticos (Exps. 1, 2, 3 e 5)** | Executar bateria somente-leitura (`--dry-run`) salvando todos os resultados em `experimentos/resultados/*.json` + testes estatísticos | ~2–4 horas (máquina rodando) | Local (Python + Postgres) |
| **Sprint 3 — Adjudicação Cega (Exp. 4)** | Gerar 2 HTMLs/planilhas cegos (100 pares + 18 colisões + 40 títulos A/B); preenchimento independente pelos 2 avaliadores + script de apuração ($\kappa$, Wilson, Wilcoxon) | ~1,5–2h por avaliador | Navegador / Planilha |
| **Sprint 4 — Figuras + Artigo Final (SBC/LaTeX)** | Gerar gráficos vetoriais reais (KDE anisotropia, Penhasco RRF, barras precisão por faixa, A/B rotulagem) e consolidar o texto final com citações auditadas | ~2–3 horas | Local / Overleaf |
