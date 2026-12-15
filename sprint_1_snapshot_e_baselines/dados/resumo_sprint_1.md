# Resumo Auditado — Sprint 1 (Snapshot Congelado)

- **Gerado em (UTC):** `2026-12-15T22:05:01.791681+00:00`
- **Seed global:** `19372`
- **Status da validação:** APROVADO (0 erros)

## Funil de Elegibilidade do Corpus
| Etapa | Contagem |
| :--- | :---: |
| Total bruto em `api_requerimento` | 20338 |
| Ativos (`flg_ativo = TRUE`) | 20196 |
| Excluídos — ano anômalo (`< 2000` ou `> 2026` ou `NULL`) | -5 |
| Excluídos — ementa curta (`< 15` chars) | -1 |
| Excluídos — URL ou prefixo `[TESTE]` | -1 |
| Excluídos — sem `embedding_ementa` | -23 |
| Excluídos — sem `embedding_assunto` | -0 |
| **Total congelado final (`N`)** | **20166** |

## Estatísticas Descritivas do Snapshot
- **Janela temporal:** `2023–2026`
- **Cobertura do regex (`dsc_prefixo`):** `19343/20166` (`95.92%`)
- **Com `keywords_ementa` não vazia:** `20139/20166` (`27` vazias pós-entropia)
- **Com `siorg_orgao_destinatario`:** `18033/20166` (`2133` ausentes)
- **Comprimento médio (chars):** ementa `238.15` · prefixo `76.5` · assunto `153.7` · keywords `95.74`

## Sanidade das Matrizes de Embeddings
| Arquivo | Status | Shape | Normas (min / med / max) | Tamanho (MB) |
| :--- | :---: | :---: | :---: | :---: |
| `emb_legal_ementa.npy` | OK | `[20166, 768]` | `5.817 / 6.7432 / 9.1863` | 61.95 |
| `emb_legal_assunto.npy` | OK | `[20166, 768]` | `5.8744 / 7.1598 / 10.3297` | 61.95 |
| `emb_mbert_ementa.npy` | OK | `[20166, 768]` | `8.1806 / 10.5574 / 15.6407` | 61.95 |
