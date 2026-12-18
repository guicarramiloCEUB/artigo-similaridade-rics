# Relatório — Sprint 2 · Degrau 2 (Evolução `v2`: Isolamento por Regex `dsc_assunto`)

- **Gerado em (UTC):** `2026-12-17T23:10:24.800858+00:00`
- **Snapshot:** `N = 20166` · `SEED = 19372`

## 1. Anisotropia nos Mesmos 10.000 Pares Aleatórios (`mBERT` × `v0 ementa` × `v2 assunto`)
| Sistema / Representação | Média | Mediana (`p50`) | IQR | `p90` | `p95` | `p99` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `S0-mBERT` (`dsc_ementa`) | `0.8` | `0.7993` | `0.0644` | `0.86` | `0.889` | `0.9838` |
| `S0-Legal v0` (`dsc_ementa`) | `0.838` | `0.8431` | `0.066` | `0.8994` | `0.9206` | `0.9885` |
| **`S2-Assunto v2` (`dsc_assunto`)** | `0.7621` | `0.7709` | `0.1146` | `0.8663` | `0.9032` | `0.9801` |

- **Redução `v2` vs. `v0`:** `Δ média = -0.0759` (Wilcoxon `p = 0.00e+00`)
- **Redução `v2` vs. `mBERT`:** `Δ média = -0.0378` (Wilcoxon `p = 0.00e+00`)

## 2. Caso Diagnóstico Completo — *Janja × Cozinha Solidária* (`ID 17252`, 6 sistemas)
| ID | Categoria | Rank `mBERT` | Rank `v0` | Rank `v1` | Cos `v2` | Rank `v2-Denso` | Rank `v2-Lin` | Rank `v2-RRF` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `17334` | VP — Série idêntica (outro órgão) | #2 | #1 | #1 | `1.0` | #5 | #1 | #2 |
| `17254` | VP — Série idêntica (outro órgão) | #4 | #6 | #2 | `1.0` | #2 | #2 | #1 |
| `17330` | VP — Série idêntica (outro órgão) | #5 | #2 | #3 | `1.0` | #4 | #3 | #4 |
| `17339` | VP — Série idêntica (outro órgão) | #6 | #4 | #4 | `1.0` | #6 | #4 | #6 |
| `17255` | VP — Série idêntica (outro órgão) | #3 | #3 | #5 | `1.0` | #3 | #5 | #5 |
| `13257` | VP — Viagem Janja a Roma (mesmo min.) | #678 | #133 | #9 | `0.8454` | #3290 | #10 | #13 |
| `6494` | VP — Convite Primeira-Dama Roma (mesmo min.) | #16 | #9 | #11 | `0.8881` | #45 | #17 | #22 |
| `5613` | FP — Projeto Cozinha Solidária (mesmo min.) | #13 | #10 | #26 | `0.7584` | #13744 | #112 | fora |
| `14105` | FP — Programa Cozinha Solidária (mesmo min.) | #160 | #211 | #44 | `0.7086` | #17145 | #144 | fora |
| `5514` | FP — Execução Cozinha Solidária (mesmo min.) | #20 | #283 | #117 | `0.71` | #17038 | #294 | fora |

- **Margem VP − FP:** `mBERT = +0.0129` → `v0 = +0.0207` → **`v2 = +0.1422`** (**`6.87×`** sobre `v0` e **`11.02×`** sobre `mBERT`)

## 3. Fechamento do Pool TREC (`30` consultas · `29` com SIORG)
| Sistema | Concentração Mesmo Ministério `@10` |
| :--- | :---: |
| `S0_mBERT` | `67.2%` |
| `S0_Legal_v0` | `65.2%` |
| `S1_Hibrido_v1` | `80.3%` |
| `S2_Assunto_Denso` | `50.0%` |
| `S2_Assunto_Lin` | `77.6%` |
| `S2_Assunto_RRF` | `65.5%` |

- **Wilcoxon Concentração@10:** `v0 vs. v2-Denso`: `p = 0.001402` · `v1 vs. v2-Lin`: `p = 0.09049` · `v1 vs. v2-RRF`: `p = 0.002165`
- **Pool cego congelado para Sprint 3 (`top-5` × 6 sistemas):** **`438` pares únicos** (`14.6` candidatos/consulta)

## 4. Exp. 5C — Fidelidade do Índice HNSW (`idx_hnsw_embedding_assunto`, `n = 100` consultas)
- **Recall@20 vs. busca exata:** média **`97.35%`** · mediana `100.00%` · `p05 = 85.00%` · mínimo `55.00%` (`78/100` consultas com Recall@20 = 100%)
- **Latência HNSW puro (`pgvector`):** `p50 = 8.55 ms` · `p95 = 41.28 ms`
