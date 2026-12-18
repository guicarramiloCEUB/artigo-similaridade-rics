# Relatório — Sprint 2 · Degrau 1 (Baseline `mBERT` → `v0` → Produção `v1`)

- **Gerado em (UTC):** `2026-12-17T19:09:02.993205+00:00`
- **Snapshot:** `N = 20166` · `SEED = 19372` · `ALPHA = 0.6`

## 1. Anisotropia em 10.000 Pares Aleatórios (`dsc_ementa`)
| Sistema | Média | Mediana (`p50`) | IQR | `p90` | `p95` | `p99` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `S0-mBERT` (`bert-base-multilingual-cased`) | `0.8` | `0.7993` | `0.0644` | `0.86` | `0.889` | `0.9838` |
| `S0-Legal (v0)` (`legal-bert-base-cased-ptbr`) | `0.838` | `0.8431` | `0.066` | `0.8994` | `0.9206` | `0.9885` |

- **Wilcoxon pareado (`mBERT` vs. `v0`):** `p = 0.00e+00` (`Δ média = +0.0380`)

## 2. Auditoria da Entropia de Shannon (`keywords_ementa`)
- **Total de *stop words* de domínio (percentil 99,5):** `80`
- **RICs com `keywords_ementa` vazia no snapshot:** `27` (`13` sem marcador de assunto / provável *boilerplate* puro; `14` com assunto real apagado pelas *stop words*)

## 3. Caso Diagnóstico — *Janja × Cozinha Solidária* (Consulta `ID 17252`)
| ID | Categoria | Cos `mBERT` | Rank `mBERT` | Cos `v0` | Rank `v0` | BM25 Norm. | Score `v1` | Rank `v1` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `17334` | VP — Série idêntica (outro órgão) | `0.9641` | #2 | `0.9785` | #1 | `1.0` | `0.9871` | #1 |
| `17254` | VP — Série idêntica (outro órgão) | `0.9606` | #4 | `0.9623` | #6 | `0.9678` | `0.9645` | #2 |
| `17330` | VP — Série idêntica (outro órgão) | `0.9604` | #5 | `0.9696` | #2 | `0.9376` | `0.9568` | #3 |
| `17339` | VP — Série idêntica (outro órgão) | `0.956` | #6 | `0.968` | #4 | `0.9376` | `0.9559` | #4 |
| `17255` | VP — Série idêntica (outro órgão) | `0.9609` | #3 | `0.9682` | #3 | `0.9093` | `0.9446` | #5 |
| `13257` | VP — Viagem Janja a Roma (mesmo min.) | `0.8727` | #678 | `0.92` | #133 | `0.6062` | `0.7945` | #9 |
| `6494` | VP — Convite Primeira-Dama Roma (mesmo min.) | `0.9107` | #16 | `0.9389` | #9 | `0.4972` | `0.7622` | #11 |
| `5613` | FP — Projeto Cozinha Solidária (mesmo min.) | `0.9121` | #13 | `0.9381` | #10 | `0.4203` | `0.731` | #26 |
| `14105` | FP — Programa Cozinha Solidária (mesmo min.) | `0.8885` | #160 | `0.9162` | #211 | `0.4394` | `0.7255` | #44 |
| `5514` | FP — Execução Cozinha Solidária (mesmo min.) | `0.9082` | #20 | `0.9135` | #283 | `0.3582` | `0.6914` | #117 |

- **Margem VP − FP (`mBERT`):** `+0.0129` (VP=`0.8863`, FP=`0.8735`)
- **Margem VP − FP (`v0 Legal-BERT`):** `+0.0207` (VP=`0.9309`, FP=`0.9102`)

## 4. Consultas TREC (`n = 30` · `29` com SIORG)
| Métrica Automática | `S0-mBERT` | `S0-Legal (v0)` | `S1-Híbrido (v1)` |
| :--- | :---: | :---: | :---: |
| Concentração de Mesmo Ministério `@10` | `67.2%` | `65.2%` | `80.3%` |

- **Wilcoxon Concentração@10 (`v0` vs. `v1`):** `p = 0.01191`
- **Sobreposição média Jaccard@10:** `mBERT vs. v0 = 0.1814` · `v0 vs. v1 = 0.2433`
