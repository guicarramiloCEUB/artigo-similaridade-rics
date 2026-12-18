# Relatório — Sprint 2 · Degrau 1 (Engenharia da v1: Memória e Latência)

- **Gerado em (UTC):** `2026-12-17T19:10:50.219702+00:00`

## 1. Exp. 5B — Pico de Memória no Cálculo da Entropia (`toarray()` vs. *Chunks* de 1.000)
| `N` Docs | Modo | Vocabulário | Tempo (s) | Pico `tracemalloc` (MB) | Pico RSS OS (MB) | Matriz Densa Teórica (MB) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2000` | `denso` | `4827` | `0.442` | `346.67` | `450.15` | `73.65` |
| `2000` | `chunks` | `4827` | `0.394` | `199.36` | `303.35` | `73.65` |
| `5000` | `denso` | `8029` | `1.695` | `1277.51` | `1385.45` | `306.28` |
| `5000` | `chunks` | `8029` | `1.112` | `297.44` | `405.5` | `306.28` |
| `10000` | `denso` | `11446` | `4.588` | `3545.93` | `3660.69` | `873.26` |
| `10000` | `chunks` | `11446` | `2.92` | `402.2` | `517.46` | `873.26` |
| `20166` | `denso` | — | *pulado (OOM risk)* | — | — | — |
| `20166` | `chunks` | `17260` | `7.414` | `580.12` | `694.21` | `2655.53` |

## 2. Exp. 5A — Latência da Busca 1-N (`100` consultas × `3` repetições)
| Arquitetura | Média (ms) | `p50` (ms) | `p95` (ms) | `p99` (ms) | Mín / Máx (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v0` Python (`torch.stack` em memória) | `112.15` | `112.86` | `119.46` | `126.85` | `100.32 / 149.21` |
| `v1` PostgreSQL (`pgvector` + `ParadeDB`) | `73.56` | `69.63` | `123.62` | `135.19` | `16.51 / 188.09` |

- **Ganho de velocidade (`p50`):** **`1.6×`** mais rápido no PostgreSQL!
