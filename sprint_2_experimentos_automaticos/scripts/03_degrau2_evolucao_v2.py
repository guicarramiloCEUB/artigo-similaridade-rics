#!/usr/bin/env python3
"""
Sprint 2 — Degrau 2: Evolução para v2 (Isolamento por Regex `dsc_assunto`), Fechamento
do Pool TREC (6 sistemas) e Validação de Fidelidade do Índice HNSW (Exp. 5C).

Compara diretamente o Degrau 1 (`S0-mBERT`, `S0-Legal v0`, `S1-Híbrido v1`) com os três
sistemas da geração v2 sobre exatamente o mesmo snapshot (`N = 20.166`, `SEED = 19372`):
  - `S2-Assunto-Denso`: cosseno exato em `emb_legal_assunto.npy` (isola o efeito puro do regex)
  - `S2-Assunto-Lin`:   `0,6 * cos(embedding_assunto) + 0,4 * bm25_norm(keywords_ementa)`
  - `S2-Assunto-RRF`:   fusão Reciprocal Rank Fusion (`k = 60`, top-20 denso ∪ top-20 BM25)

Entregas gravadas em `sprint_2_experimentos_automaticos/resultados/`:
  - `pool_trec_30_6sistemas.json` (pool desduplicado top-5 × 6 sistemas pronto para Sprint 3)
  - `degrau2_resultados.json`     (métricas completas + Wilcoxon + Recall@20 do HNSW)
  - `degrau2_relatorio.md`        (relatório tabular completo)

Uso:
  cd /home/guicarramilo/git/artigo-similaridade-rics
  .venv/bin/python sprint_2_experimentos_automaticos/scripts/03_degrau2_evolucao_v2.py
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import wilcoxon

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = Path('/home/guicarramilo/git/infoco/backend')
DADOS_S1_DIR = ROOT_DIR / 'sprint_1_snapshot_e_baselines' / 'dados'
OUT_DIR = Path(__file__).resolve().parents[1] / 'resultados'

SEED = 19372
ALPHA = 0.6
K_RRF = 60
TOP_K_RRF = 20
TOP_K_SALVAR = 20
TOP_K_POOL_TREC = 5
TOP_K_CONCENTRACAO = 10

ID_ALVO_DIAG = 17252
IDS_DIAG_GRUPOS = {
    17334: 'VP — Série idêntica (outro órgão)',
    17254: 'VP — Série idêntica (outro órgão)',
    17330: 'VP — Série idêntica (outro órgão)',
    17339: 'VP — Série idêntica (outro órgão)',
    17255: 'VP — Série idêntica (outro órgão)',
    13257: 'VP — Viagem Janja a Roma (mesmo min.)',
    6494: 'VP — Convite Primeira-Dama Roma (mesmo min.)',
    5613: 'FP — Projeto Cozinha Solidária (mesmo min.)',
    14105: 'FP — Programa Cozinha Solidária (mesmo min.)',
    5514: 'FP — Execução Cozinha Solidária (mesmo min.)',
}
IDS_JANJA = [17252, 13257, 6494]
IDS_COZINHA = [5613, 5514, 14105]


def carregar_snapshot(dados_dir: Path) -> tuple[list[dict], np.ndarray, dict[int, int]]:
    """
    Carrega os registros de `snapshot_rics.jsonl` e `ids.npy`, retornando a lista de
    registros, o vetor de IDs e o mapa `id -> indice_linha` para consulta O(1) nas matrizes.
    """
    ids = np.load(dados_dir / 'ids.npy')
    registros = []
    with (dados_dir / 'snapshot_rics.jsonl').open('r', encoding='utf-8') as f:
        for linha in f:
            registros.append(json.loads(linha))
    if len(registros) != len(ids):
        raise RuntimeError(f'Tamanho divergente: jsonl={len(registros)} vs ids.npy={len(ids)}')
    return registros, ids, {int(rid): i for i, rid in enumerate(ids)}


def normalizar_l2(matriz: np.ndarray) -> np.ndarray:
    """Normaliza linha a linha em L2 (`float32`) para cálculo exato de cosseno por produto escalar."""
    normas = np.linalg.norm(matriz, axis=1, keepdims=True)
    return (matriz / np.where(normas == 0, 1.0, normas)).astype(np.float32)


def carregar_bm25_1n(dados_dir: Path) -> dict[int, dict]:
    """
    Carrega o cache real do ParadeDB (`bm25_consultas_1n_completo.jsonl.gz`) mantendo
    tanto a lista ordenada de hits quanto o dicionário `{cand_id: score}`.
    """
    mapa: dict[int, dict] = {}
    with gzip.open(dados_dir / 'bm25_consultas_1n_completo.jsonl.gz', 'rt', encoding='utf-8') as f:
        for linha in f:
            item = json.loads(linha)
            qid = int(item['id'])
            hits_ordenados = [(int(cid), float(sc)) for cid, sc in item['hits']]
            mapa[qid] = {
                'bm25_max': float(item['bm25_max']),
                'hits_ordenados': hits_ordenados,
                'hits': dict(hits_ordenados),
            }
    return mapa


def resumir_distribuicao(valores: np.ndarray) -> dict:
    """Computa estatísticas descritivas robustas (`media`, `std`, `p25`, `p50`, `p75`, `iqr`, `p90`, `p95`, `p99`)."""
    p25, p50, p75, p90, p95, p99 = np.percentile(valores, [25, 50, 75, 90, 95, 99])
    return {
        'n': int(len(valores)),
        'media': round(float(np.mean(valores)), 4),
        'desvio_padrao': round(float(np.std(valores, ddof=1)), 4),
        'p25': round(float(p25), 4),
        'p50_mediana': round(float(p50), 4),
        'p75': round(float(p75), 4),
        'iqr': round(float(p75 - p25), 4),
        'p90': round(float(p90), 4),
        'p95': round(float(p95), 4),
        'p99': round(float(p99), 4),
    }


def teste_wilcoxon_seguro(a: np.ndarray | list[float], b: np.ndarray | list[float]) -> dict:
    """Executa Wilcoxon pareado retornando `p_valor = 1.0` caso todas as diferenças sejam nulas."""
    diffs = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if np.all(diffs == 0):
        return {'estatistica': 0.0, 'p_valor': 1.0}
    st, pv = wilcoxon(a, b)
    return {'estatistica': float(st), 'p_valor': float(pv)}


def medir_anisotropia_completa(
    emb_mbert_norm: np.ndarray,
    emb_legal_em_norm: np.ndarray,
    emb_legal_ass_norm: np.ndarray,
    pares_path: Path,
) -> dict:
    """
    Avalia a distribuição de cosseno dos três encoders (`mBERT`, `v0 ementa`, `v2 assunto`)
    exatamente sobre os mesmos 10.000 pares aleatórios congelados no Degrau 1 (`pares_aleatorios_10k.npy`).
    """
    pares = np.load(pares_path)
    idx_a, idx_b = pares[:, 0], pares[:, 1]
    cos_mbert = np.sum(emb_mbert_norm[idx_a] * emb_mbert_norm[idx_b], axis=1)
    cos_v0 = np.sum(emb_legal_em_norm[idx_a] * emb_legal_em_norm[idx_b], axis=1)
    cos_v2 = np.sum(emb_legal_ass_norm[idx_a] * emb_legal_ass_norm[idx_b], axis=1)

    return {
        'n_pares': int(len(pares)),
        'S0_mBERT_ementa': resumir_distribuicao(cos_mbert),
        'S0_Legal_ementa_v0': resumir_distribuicao(cos_v0),
        'S2_Legal_assunto_v2': resumir_distribuicao(cos_v2),
        'delta_media_v2_menos_v0': round(float(np.mean(cos_v2 - cos_v0)), 4),
        'delta_media_v2_menos_mbert': round(float(np.mean(cos_v2 - cos_mbert)), 4),
        'wilcoxon_v0_vs_v2': teste_wilcoxon_seguro(cos_v0, cos_v2),
        'wilcoxon_mbert_vs_v2': teste_wilcoxon_seguro(cos_mbert, cos_v2),
    }


def ranquear_consulta_v2(
    q_id: int,
    id_to_idx: dict[int, int],
    ids: np.ndarray,
    emb_assunto_norm: np.ndarray,
    bm25_entry: dict,
) -> dict:
    """
    Computa os rankings dos três sistemas da geração v2 para uma consulta `q_id`:
      - `S2_Assunto_Denso`: cosseno exato em `emb_legal_assunto.npy` sobre todos os `N - 1` docs.
      - `S2_Assunto_Lin`:   `0,6 * cos(assunto) + 0,4 * (bm25 / bm25_max)` sobre os hits do ParadeDB.
      - `S2_Assunto_RRF`:   Reciprocal Rank Fusion (`k = 60`) unindo o `top-20` denso (`assunto`)
                            e o `top-20` esparso (`ParadeDB BM25`), espelhando a fusão da Etapa 6.
    """
    q_idx = id_to_idx[q_id]
    cos_ass = emb_assunto_norm @ emb_assunto_norm[q_idx]
    cos_ass[q_idx] = -2.0

    # Desempate determinístico por id crescente quando cossenos empatam exatamente (ex.: 1.0000)
    ordem_denso = np.lexsort((ids, -cos_ass))
    ordem_denso = ordem_denso[ordem_denso != q_idx]
    rank_denso = {int(ids[idx]): pos for pos, idx in enumerate(ordem_denso, start=1)}

    # S2-Assunto-Lin (mesma fórmula da v1, trocando apenas embedding_ementa -> embedding_assunto)
    bm25_max = bm25_entry['bm25_max']
    lin_itens: list[tuple[int, float, float, float]] = []
    for cid, sc_raw in bm25_entry['hits_ordenados']:
        if cid == q_id or cid not in id_to_idx:
            continue
        c_idx = id_to_idx[cid]
        bm25_norm = (sc_raw / bm25_max) if bm25_max > 0 else 0.0
        cos_a = float(cos_ass[c_idx])
        sc_lin = ALPHA * cos_a + (1.0 - ALPHA) * bm25_norm
        lin_itens.append((cid, sc_lin, cos_a, bm25_norm))
    lin_itens.sort(key=lambda t: (-t[1], t[0]))
    rank_lin = {cid: pos for pos, (cid, _, _, _) in enumerate(lin_itens, start=1)}
    score_lin_map = {cid: sc for cid, sc, _, _ in lin_itens}

    # S2-Assunto-RRF (k=60 sobre top-20 denso ∪ top-20 BM25)
    top_denso_ids = [int(ids[idx]) for idx in ordem_denso[:TOP_K_RRF]]
    top_bm25_ids = [cid for cid, _ in bm25_entry['hits_ordenados'] if cid != q_id and cid in id_to_idx][:TOP_K_RRF]
    rrf_scores: dict[int, float] = defaultdict(float)
    for pos, cid in enumerate(top_denso_ids, start=1):
        rrf_scores[cid] += 1.0 / (K_RRF + pos)
    for pos, cid in enumerate(top_bm25_ids, start=1):
        rrf_scores[cid] += 1.0 / (K_RRF + pos)
    rrf_itens = sorted(rrf_scores.items(), key=lambda kv: (-kv[1], kv[0]))
    rank_rrf = {cid: pos for pos, (cid, _) in enumerate(rrf_itens, start=1)}

    return {
        'cos_ass': cos_ass,
        'ordem_denso': ordem_denso,
        'rank_denso': rank_denso,
        'lin_itens': lin_itens,
        'rank_lin': rank_lin,
        'score_lin_map': score_lin_map,
        'rrf_itens': rrf_itens,
        'rank_rrf': rank_rrf,
        'rrf_scores': dict(rrf_scores),
    }


def avaliar_caso_diagnostico_6sistemas(
    id_to_idx: dict[int, int],
    ids: np.ndarray,
    emb_assunto_norm: np.ndarray,
    bm25_1n: dict[int, dict],
    diag_degrau1: dict,
) -> dict:
    """
    Amplia a tabela diagnóstica *Janja × Cozinha Solidária* (`ID 17252`) do Degrau 1 com
    as colunas da v2 (`S2-Assunto-Denso`, `S2-Assunto-Lin`, `S2-Assunto-RRF`) e calcula o
    salto de separabilidade `VP − FP` entre `mBERT`, `v0` e `v2`.
    """
    res_v2 = ranquear_consulta_v2(ID_ALVO_DIAG, id_to_idx, ids, emb_assunto_norm, bm25_1n[ID_ALVO_DIAG])
    linhas_completas = []
    for row_d1 in diag_degrau1['tabela_candidatos']:
        cid = int(row_d1['id'])
        c_idx = id_to_idx[cid]
        linhas_completas.append(
            {
                **row_d1,
                'cos_v2_assunto': round(float(res_v2['cos_ass'][c_idx]), 4),
                'rank_v2_denso': res_v2['rank_denso'][cid],
                'score_v2_lin': round(float(res_v2['score_lin_map'][cid]), 4) if cid in res_v2['score_lin_map'] else None,
                'rank_v2_lin': res_v2['rank_lin'].get(cid),
                'score_v2_rrf': round(float(res_v2['rrf_scores'][cid]), 5) if cid in res_v2['rrf_scores'] else 0.0,
                'rank_v2_rrf': res_v2['rank_rrf'].get(cid),
            }
        )

    vp = [
        float(emb_assunto_norm[id_to_idx[a]] @ emb_assunto_norm[id_to_idx[b]])
        for i, a in enumerate(IDS_JANJA)
        for b in IDS_JANJA[i + 1 :]
    ]
    fp = [
        float(emb_assunto_norm[id_to_idx[a]] @ emb_assunto_norm[id_to_idx[b]])
        for a in IDS_JANJA
        for b in IDS_COZINHA
    ]
    m_vp, m_fp = float(np.mean(vp)), float(np.mean(fp))
    margem_v2 = round(m_vp - m_fp, 4)
    margem_v0 = diag_degrau1['separabilidade_v0_legal']['margem_vp_menos_fp']
    margem_mbert = diag_degrau1['separabilidade_mbert']['margem_vp_menos_fp']

    return {
        'id_consulta': ID_ALVO_DIAG,
        'tabela_6_sistemas': linhas_completas,
        'separabilidade': {
            'S0_mBERT': diag_degrau1['separabilidade_mbert'],
            'S0_Legal_v0': diag_degrau1['separabilidade_v0_legal'],
            'S2_Assunto_v2': {
                'media_vp_janja': round(m_vp, 4),
                'media_fp_janja_cozinha': round(m_fp, 4),
                'margem_vp_menos_fp': margem_v2,
            },
            'fator_ganho_v2_sobre_v0': round(margem_v2 / margem_v0, 2) if margem_v0 > 0 else None,
            'fator_ganho_v2_sobre_mbert': round(margem_v2 / margem_mbert, 2) if margem_mbert > 0 else None,
        },
    }


def fechar_pool_trec_6sistemas(
    consultas_ids: list[int],
    registros: list[dict],
    id_to_idx: dict[int, int],
    ids: np.ndarray,
    emb_assunto_norm: np.ndarray,
    bm25_1n: dict[int, dict],
    top20_d1: dict,
) -> tuple[dict, dict]:
    """
    Executa os três sistemas v2 nas 30 consultas TREC congeladas, compara a Concentração de
    Mesmo Ministério `@10` entre todos os 6 sistemas (com testes pareados de Wilcoxon) e gera
    o pool desduplicado (`top-5` por sistema) pronto para a avaliação humana cega da Sprint 3.
    """
    siorg_por_id = {int(r['id']): r['siorg_orgao_destinatario'] for r in registros}
    sistemas = ['S0_mBERT', 'S0_Legal_v0', 'S1_Hibrido_v1', 'S2_Assunto_Denso', 'S2_Assunto_Lin', 'S2_Assunto_RRF']
    conc_por_sis: dict[str, list[float]] = {s: [] for s in sistemas}

    pool_final: dict[str, dict] = {}
    total_pares_unicos = 0
    for q_id in consultas_ids:
        res_v2 = ranquear_consulta_v2(q_id, id_to_idx, ids, emb_assunto_norm, bm25_1n[q_id])
        d1_q = top20_d1[str(q_id)]

        t20_v2_denso = [
            {'id': int(ids[idx]), 'score': round(float(res_v2['cos_ass'][idx]), 6)}
            for idx in res_v2['ordem_denso'][:TOP_K_SALVAR]
        ]
        t20_v2_lin = [
            {'id': cid, 'score': round(float(sc), 6), 'cos': round(float(c), 6), 'bm25_norm': round(float(b), 6)}
            for cid, sc, c, b in res_v2['lin_itens'][:TOP_K_SALVAR]
        ]
        t20_v2_rrf = [{'id': cid, 'score': round(float(sc), 6)} for cid, sc in res_v2['rrf_itens'][:TOP_K_SALVAR]]

        rankings_q = {
            'S0_mBERT': d1_q['S0_mBERT'],
            'S0_Legal_v0': d1_q['S0_Legal_v0'],
            'S1_Hibrido_v1': d1_q['S1_Hibrido_v1'],
            'S2_Assunto_Denso': t20_v2_denso,
            'S2_Assunto_Lin': t20_v2_lin,
            'S2_Assunto_RRF': t20_v2_rrf,
        }

        siorg_q = siorg_por_id.get(q_id, '')
        if siorg_q != '':
            for s in sistemas:
                top10 = rankings_q[s][:TOP_K_CONCENTRACAO]
                if top10:
                    conc_por_sis[s].append(sum(1 for x in top10 if siorg_por_id.get(x['id']) == siorg_q) / len(top10))

        # Pool desduplicado com o top-5 de cada um dos 6 sistemas
        origem_por_cand: dict[int, list[str]] = defaultdict(list)
        for s in sistemas:
            for item in rankings_q[s][:TOP_K_POOL_TREC]:
                origem_por_cand[int(item['id'])].append(s)

        candidatos_pool = sorted(origem_por_cand.keys())
        total_pares_unicos += len(candidatos_pool)
        pool_final[str(q_id)] = {
            'query_id': q_id,
            'candidatos_pool_top5': candidatos_pool,
            'origem_por_candidato': {str(cid): origens for cid, origens in sorted(origem_por_cand.items())},
            'top20_por_sistema': rankings_q,
        }

    resumo = {
        'n_consultas': len(consultas_ids),
        'n_consultas_com_siorg': len(conc_por_sis['S0_Legal_v0']),
        'top_k_pool_por_sistema': TOP_K_POOL_TREC,
        'total_pares_unicos_no_pool': total_pares_unicos,
        'media_candidatos_unicos_por_consulta': round(total_pares_unicos / len(consultas_ids), 2),
        'concentracao_mesmo_ministerio_at10': {s: round(float(np.mean(conc_por_sis[s])), 4) for s in sistemas},
        'wilcoxon_concentracao': {
            'v0_vs_v2_denso': teste_wilcoxon_seguro(conc_por_sis['S0_Legal_v0'], conc_por_sis['S2_Assunto_Denso']),
            'v1_vs_v2_lin': teste_wilcoxon_seguro(conc_por_sis['S1_Hibrido_v1'], conc_por_sis['S2_Assunto_Lin']),
            'v1_vs_v2_rrf': teste_wilcoxon_seguro(conc_por_sis['S1_Hibrido_v1'], conc_por_sis['S2_Assunto_RRF']),
            'v2_denso_vs_v2_rrf': teste_wilcoxon_seguro(conc_por_sis['S2_Assunto_Denso'], conc_por_sis['S2_Assunto_RRF']),
        },
    }
    return resumo, pool_final


def carregar_config_postgres() -> dict[str, str]:
    """Lê credenciais somente-leitura do Postgres via `.env` local (ou fallback em `infoco/backend/.env`)."""
    from dotenv import load_dotenv

    env_local = ROOT_DIR / '.env'
    env_infoco = BACKEND_DIR / '.env'
    if env_local.exists():
        load_dotenv(env_local)
    elif env_infoco.exists():
        load_dotenv(env_infoco)

    return {
        'host': os.getenv('DB_HOST', 'localhost'),
        'port': os.getenv('DB_PORT', '5432'),
        'dbname': os.getenv('DB_NAME', 'dbinfoco'),
        'user': os.getenv('DB_USER', 'ussam'),
        'password': os.getenv('DB_PASSWORD', ''),
    }


def medir_recall_hnsw_vs_exato(
    ids_consultas: list[int],
    id_to_idx: dict[int, int],
    ids: np.ndarray,
    emb_assunto_norm: np.ndarray,
    k: int = 20,
) -> dict:
    """
    Exp. 5C — Mede o Recall@20 real do índice `idx_hnsw_embedding_assunto` (build único)
    no PostgreSQL contra a busca exata `float32` em NumPy sobre o mesmo conjunto de `N` IDs,
    além da latência `p50`/`p95` do HNSW puro.

    Observação metodológica:
      Pede `LIMIT 30` no HNSW e filtra pelos IDs congelados no snapshot (descartando os 30
      registros excluídos no funil da Sprint 1) antes de cortar nos primeiros `k = 20`. Em caso
      de empates exatos no `k`-ésimo cosseno (ex.: séries idênticas com cosseno `1.0000`),
      considera válido qualquer candidato cujo cosseno atinja `cos_k_exato - 1e-5`.
    """
    import psycopg

    ids_validos = set(id_to_idx.keys())
    cfg = carregar_config_postgres()
    sql_alvo = 'SELECT embedding_assunto::text FROM api_requerimentonlp WHERE requerimento_id = %s'
    sql_hnsw = """
        SELECT requerimento_id
        FROM api_requerimentonlp
        WHERE requerimento_id <> %s AND embedding_assunto IS NOT NULL
        ORDER BY embedding_assunto <=> %s::vector
        LIMIT 30
    """

    recalls: list[float] = []
    tempos_ms: list[float] = []
    with psycopg.connect(**cfg) as conn:
        conn.read_only = True
        with conn.cursor() as cur:
            for q_id in ids_consultas:
                cur.execute(sql_alvo, (q_id,))
                row = cur.fetchone()
                if not row:
                    continue
                emb_txt = row[0]

                t0 = perf_counter()
                cur.execute(sql_hnsw, (q_id, emb_txt))
                hnsw_raw = [int(r[0]) for r in cur.fetchall()]
                tempos_ms.append((perf_counter() - t0) * 1000.0)

                hnsw_top_k = [cid for cid in hnsw_raw if cid in ids_validos][:k]

                q_idx = id_to_idx[q_id]
                cos_all = emb_assunto_norm @ emb_assunto_norm[q_idx]
                cos_all[q_idx] = -2.0
                top_exato_idxs = np.argpartition(-cos_all, k)[:k]
                corte_cos = float(np.min(cos_all[top_exato_idxs]))
                acertos = sum(1 for cid in hnsw_top_k if float(cos_all[id_to_idx[cid]]) >= corte_cos - 1e-5)
                recalls.append(acertos / k)

    arr_r = np.asarray(recalls, dtype=np.float64)
    arr_t = np.asarray(tempos_ms, dtype=np.float64)
    return {
        'n_consultas': int(len(arr_r)),
        'k': k,
        'recall_medio': round(float(np.mean(arr_r)), 4),
        'recall_mediano': round(float(np.median(arr_r)), 4),
        'recall_p05': round(float(np.percentile(arr_r, 5)), 4),
        'recall_minimo': round(float(np.min(arr_r)), 4),
        'consultas_recall_100_pct': int(np.sum(arr_r == 1.0)),
        'latencia_hnsw_p50_ms': round(float(np.percentile(arr_t, 50)), 2),
        'latencia_hnsw_p95_ms': round(float(np.percentile(arr_t, 95)), 2),
    }


def gerar_relatorio_degrau2_md(resultados: dict, out_md: Path) -> None:
    """Formata o relatório completo do Degrau 2 em Markdown pronto para revisão e transposição ao artigo."""
    an = resultados['anisotropia_completa']
    diag = resultados['caso_diagnostico_6sistemas']
    trec = resultados['trec30_6sistemas']
    conc = trec['concentracao_mesmo_ministerio_at10']
    hnsw = resultados.get('exp5c_recall_hnsw')

    linhas = [
        '# Relatório — Sprint 2 · Degrau 2 (Evolução `v2`: Isolamento por Regex `dsc_assunto`)',
        '',
        f'- **Gerado em (UTC):** `{resultados["gerado_em_utc"]}`',
        f'- **Snapshot:** `N = {resultados["n_snapshot"]}` · `SEED = {resultados["seed"]}`',
        '',
        '## 1. Anisotropia nos Mesmos 10.000 Pares Aleatórios (`mBERT` × `v0 ementa` × `v2 assunto`)',
        '| Sistema / Representação | Média | Mediana (`p50`) | IQR | `p90` | `p95` | `p99` |',
        '| :--- | :---: | :---: | :---: | :---: | :---: | :---: |',
    ]
    for chave, rotulo in [
        ('S0_mBERT_ementa', '`S0-mBERT` (`dsc_ementa`)'),
        ('S0_Legal_ementa_v0', '`S0-Legal v0` (`dsc_ementa`)'),
        ('S2_Legal_assunto_v2', '**`S2-Assunto v2` (`dsc_assunto`)**'),
    ]:
        d = an[chave]
        linhas.append(
            f'| {rotulo} | `{d["media"]}` | `{d["p50_mediana"]}` | `{d["iqr"]}` | `{d["p90"]}` | `{d["p95"]}` | `{d["p99"]}` |'
        )
    linhas += [
        '',
        f'- **Redução `v2` vs. `v0`:** `Δ média = {an["delta_media_v2_menos_v0"]:+.4f}` (Wilcoxon `p = {an["wilcoxon_v0_vs_v2"]["p_valor"]:.2e}`)',
        f'- **Redução `v2` vs. `mBERT`:** `Δ média = {an["delta_media_v2_menos_mbert"]:+.4f}` (Wilcoxon `p = {an["wilcoxon_mbert_vs_v2"]["p_valor"]:.2e}`)',
        '',
        '## 2. Caso Diagnóstico Completo — *Janja × Cozinha Solidária* (`ID 17252`, 6 sistemas)',
        '| ID | Categoria | Rank `mBERT` | Rank `v0` | Rank `v1` | Cos `v2` | Rank `v2-Denso` | Rank `v2-Lin` | Rank `v2-RRF` |',
        '| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
    ]
    for r in diag['tabela_6_sistemas']:
        rrf_txt = f'#{r["rank_v2_rrf"]}' if r['rank_v2_rrf'] is not None else 'fora'
        linhas.append(
            f'| `{r["id"]}` | {r["categoria"]} | #{r["rank_mbert"]} | #{r["rank_v0_legal"]} | #{r["rank_v1"]} | '
            f'`{r["cos_v2_assunto"]}` | #{r["rank_v2_denso"]} | #{r["rank_v2_lin"]} | {rrf_txt} |'
        )
    sep = diag['separabilidade']
    linhas += [
        '',
        f'- **Margem VP − FP:** `mBERT = {sep["S0_mBERT"]["margem_vp_menos_fp"]:+.4f}` → '
        f'`v0 = {sep["S0_Legal_v0"]["margem_vp_menos_fp"]:+.4f}` → '
        f'**`v2 = {sep["S2_Assunto_v2"]["margem_vp_menos_fp"]:+.4f}`** '
        f'(**`{sep["fator_ganho_v2_sobre_v0"]}×`** sobre `v0` e **`{sep["fator_ganho_v2_sobre_mbert"]}×`** sobre `mBERT`)',
        '',
        f'## 3. Fechamento do Pool TREC (`{trec["n_consultas"]}` consultas · `{trec["n_consultas_com_siorg"]}` com SIORG)',
        '| Sistema | Concentração Mesmo Ministério `@10` |',
        '| :--- | :---: |',
    ]
    for s in ['S0_mBERT', 'S0_Legal_v0', 'S1_Hibrido_v1', 'S2_Assunto_Denso', 'S2_Assunto_Lin', 'S2_Assunto_RRF']:
        linhas.append(f'| `{s}` | `{conc[s]:.1%}` |')
    w = trec['wilcoxon_concentracao']
    linhas += [
        '',
        f'- **Wilcoxon Concentração@10:** `v0 vs. v2-Denso`: `p = {w["v0_vs_v2_denso"]["p_valor"]:.4g}` · '
        f'`v1 vs. v2-Lin`: `p = {w["v1_vs_v2_lin"]["p_valor"]:.4g}` · '
        f'`v1 vs. v2-RRF`: `p = {w["v1_vs_v2_rrf"]["p_valor"]:.4g}`',
        f'- **Pool cego congelado para Sprint 3 (`top-{trec["top_k_pool_por_sistema"]}` × 6 sistemas):** '
        f'**`{trec["total_pares_unicos_no_pool"]}` pares únicos** (`{trec["media_candidatos_unicos_por_consulta"]}` candidatos/consulta)',
    ]

    if hnsw:
        linhas += [
            '',
            f'## 4. Exp. 5C — Fidelidade do Índice HNSW (`idx_hnsw_embedding_assunto`, `n = {hnsw["n_consultas"]}` consultas)',
            f'- **Recall@20 vs. busca exata:** média **`{hnsw["recall_medio"]:.2%}`** · mediana `{hnsw["recall_mediano"]:.2%}` · '
            f'`p05 = {hnsw["recall_p05"]:.2%}` · mínimo `{hnsw["recall_minimo"]:.2%}` '
            f'(`{hnsw["consultas_recall_100_pct"]}/{hnsw["n_consultas"]}` consultas com Recall@20 = 100%)',
            f'- **Latência HNSW puro (`pgvector`):** `p50 = {hnsw["latencia_hnsw_p50_ms"]} ms` · `p95 = {hnsw["latencia_hnsw_p95_ms"]} ms`',
        ]
    out_md.write_text('\n'.join(linhas) + '\n', encoding='utf-8')


def main() -> None:
    """Orquestra o Degrau 2 completo (offline + opcionalmente Exp. 5C HNSW no Postgres local)."""
    parser = argparse.ArgumentParser(description='Degrau 2: evolução v2, pool TREC 6 sistemas e Recall@20 HNSW.')
    parser.add_argument('--offline', action='store_true', help='Pula a verificação de Recall@20 no PostgreSQL.')
    args = parser.parse_args()

    print('[1/5] Carregando snapshot, matrizes normalizadas e saídas do Degrau 1...')
    registros, ids, id_to_idx = carregar_snapshot(DADOS_S1_DIR)
    emb_mbert_norm = normalizar_l2(np.load(DADOS_S1_DIR / 'emb_mbert_ementa.npy'))
    emb_v0_norm = normalizar_l2(np.load(DADOS_S1_DIR / 'emb_legal_ementa.npy'))
    emb_v2_norm = normalizar_l2(np.load(DADOS_S1_DIR / 'emb_legal_assunto.npy'))
    bm25_1n = carregar_bm25_1n(DADOS_S1_DIR)
    consultas_trec = json.loads((DADOS_S1_DIR / 'consultas_trec_30.json').read_text(encoding='utf-8'))['consultas_trec_ids']
    d1_res = json.loads((OUT_DIR / 'degrau1_resultados.json').read_text(encoding='utf-8'))
    d1_top20 = json.loads((OUT_DIR / 'degrau1_trec_top20.json').read_text(encoding='utf-8'))

    print('[2/5] Medindo anisotropia completa nos mesmos 10.000 pares aleatórios...')
    anisotropia = medir_anisotropia_completa(
        emb_mbert_norm, emb_v0_norm, emb_v2_norm, OUT_DIR / 'pares_aleatorios_10k.npy'
    )

    print('[3/5] Avaliando caso diagnóstico completo nos 6 sistemas...')
    diag_6 = avaliar_caso_diagnostico_6sistemas(
        id_to_idx, ids, emb_v2_norm, bm25_1n, d1_res['caso_diagnostico']
    )

    print('[4/5] Fechando pool TREC (30 consultas × 6 sistemas)...')
    trec_resumo, pool_final = fechar_pool_trec_6sistemas(
        consultas_trec, registros, id_to_idx, ids, emb_v2_norm, bm25_1n, d1_top20
    )

    hnsw_res = None
    if not args.offline:
        print('[5/5] Medindo Recall@20 real do idx_hnsw_embedding_assunto no PostgreSQL...')
        eng_d1 = json.loads((OUT_DIR / 'degrau1_engenharia_resultados.json').read_text(encoding='utf-8'))
        ids_lat = eng_d1['exp5a_latencia_1n']['consultas_ids']
        hnsw_res = medir_recall_hnsw_vs_exato(ids_lat, id_to_idx, ids, emb_v2_norm, k=20)
        print(f'      HNSW Recall@20 médio={hnsw_res["recall_medio"]:.2%} · p50={hnsw_res["latencia_hnsw_p50_ms"]} ms')
    else:
        print('[5/5] Modo --offline: pulando Recall@20 do HNSW.')

    resultados = {
        'gerado_em_utc': datetime.now(timezone.utc).isoformat(),
        'n_snapshot': len(registros),
        'seed': SEED,
        'anisotropia_completa': anisotropia,
        'caso_diagnostico_6sistemas': diag_6,
        'trec30_6sistemas': trec_resumo,
        'exp5c_recall_hnsw': hnsw_res,
    }
    (OUT_DIR / 'degrau2_resultados.json').write_text(
        json.dumps(resultados, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    (OUT_DIR / 'pool_trec_30_6sistemas.json').write_text(
        json.dumps(pool_final, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    gerar_relatorio_degrau2_md(resultados, OUT_DIR / 'degrau2_relatorio.md')
    print('Concluído! Relatório salvo em:', OUT_DIR / 'degrau2_relatorio.md')


if __name__ == '__main__':
    main()
