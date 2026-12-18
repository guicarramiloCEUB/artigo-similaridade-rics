# Relatório — Sprint 2 · Degrau 3 (Decomposição Linear O(N) + Grafo Temático N-N)

- **Gerado em (UTC):** `2026-12-17T23:26:15.609966+00:00`
- **Snapshot:** `N = 20166` · `SEED = 19372`

## 1. Exp. 2 — Decomposição Taxonômica Linear $O(N)$ (`dsc_assunto`, 15 tokens s/ dígitos)
- **Tempo total:** `0.942 s` · **Redução para o grafo N-N:** `20166` → **`13483` nós** (`-6683` nós, **`-33.14%`**)

| Classe | Grupos | Vínculos | Mín | Mediana | `p90` | Máx |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `FAMILIA` | `1117` | `7800` | `2` | `2.0` | `3` | `2375` |
| `SERIE_COESAO` | `23` | `335` | `5` | `10.0` | `32` | `38` |
| `COLISAO_FORMULA` | `18` | `103` | `2` | `3.0` | `6` | `40` |

## 2. Exp. 3 — Curva do "Penhasco do RRF" (`assunto`, `uniao`, `mutua`, `Louvain`, `cosseno >= 0.90`)
| `piso_rrf` | Arestas pós-RRF | Arestas finais (`cos>=0.90`) | Clusters ativos ($\le 50$) | Nós cobertos (%) | Estourados ($>50$) | Maior bloco bruto |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.005` | `104839` | `47376` | `526` | `2352 (17.44%)` | `37 (6011 nós)` | `1955` |
| `0.010` | `104839` | `47376` | `526` | `2352 (17.44%)` | `37 (6011 nós)` | `1955` |
| `0.015` | `36774` | `20946` | `719` | `3211 (23.82%)` | `41 (4631 nós)` | `255` |
| `0.016` | `20505` | `14522` | `1165` | `5382 (39.92%)` | `20 (1706 nós)` | `165` |
| `0.017` | `13915` | `11727` | `1259` | `5344 (39.64%)` | `5 (370 nós)` | `85` |
| `0.020` | `13915` | `11727` | `1259` | `5344 (39.64%)` | `5 (370 nós)` | `85` |
| `0.025` | `13915` | `11727` | `1259` | `5344 (39.64%)` | `5 (370 nós)` | `85` |
| `0.030` | `5316` | `4320` | `1356` | `4270 (31.67%)` | `0 (0 nós)` | `33` |
| `0.033` | `0` | `0` | `0` | `0 (0.0%)` | `0 (0 nós)` | `0` |

## 3. Exp. 3 — Ablação Fatorial dos Componentes do Grafo N-N
| Variante | População | Arestas Finais | Clusters Ativos | Cobertura Ativa | Estourados (`nós`) | Maior Bloco | Tempo (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PROD (assunto + RRF mutuo 0.02 + cos 0.90 + Louvain + colapso)` | `13483` | `11727` | `1259` | `5344 (39.64%)` | `5 (370)` | `85` | `1.67` |
| `3A_texto_ementa (embedding_ementa)` | `13483` | `16840` | `1173` | `5694 (42.23%)` | `29 (2667)` | `211` | `1.613` |
| `3B_ramo_denso_puro (piso_rrf=0.01, cos>=0.90)` | `13483` | `32557` | `557` | `2544 (18.87%)` | `38 (5672)` | `1616` | `1.828` |
| `3B_ramo_bm25_puro (piso_rrf=0.01, sem cos)` | `13483` | `70963` | `192` | `2045 (15.17%)` | `42 (10945)` | `1136` | `2.326` |
| `3C_aresta_unilateral (aresta=uniao, piso=0.02)` | `13483` | `27330` | `845` | `3384 (25.1%)` | `43 (3872)` | `224` | `2.007` |
| `3E_algoritmo_componentes (Union-Find)` | `13483` | `11727` | `1257` | `5278 (39.15%)` | `5 (436)` | `117` | `0.745` |
| `3F_sem_pre_colapso_etapa4 (todos os 20.166 nós)` | `20166` | `19450` | `2344` | `9207 (45.66%)` | `9 (731)` | `111` | `2.641` |

## 4. Exp. 5C — Benchmark `OVERFETCH = 4` vs. `id = ANY(...)` (`n = 100` nós, array `13483` IDs)
| Estratégia | Média (ms/nó) | `p50` (ms/nó) | `p95` (ms/nó) |
| :--- | :---: | :---: | :---: |
| `id = ANY(populacao)` em SQL | `89.94` | `85.74` | `129.75` |
| `OVERFETCH = 4` (`LIMIT 80`) + filtro `set` Python | `31.26` | `30.91` | `36.31` |

- **Ganho de velocidade (`p50`):** **`2.8×`** mais rápido com `OVERFETCH = 4`!
