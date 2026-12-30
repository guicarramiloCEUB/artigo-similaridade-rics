#!/usr/bin/env python3
"""
Sprint 2 — Degrau 1 (Parte A): Avaliação Automática do Baseline e da Produção v1.

Avalia em ordem cronológica os três primeiros sistemas do projeto sobre exatamente o
mesmo snapshot congelado (`N = 20.166`, `SEED = 19372`), 100% offline:
  - `S0-mBERT`:  `bert-base-multilingual-cased` em `dsc_ementa` (POC 22/04)
  - `S0-Legal`:  `dominguesm/legal-bert-base-cased-ptbr` em `dsc_ementa` (v0, 23/04)
  - `S1-Hibrido`: `0,6 * cos(embedding_ementa) + 0,4 * bm25_norm(keywords_ementa)` (v1, Jun/2026)

Entregas gravadas em `sprint_2_experimentos_automaticos/resultados/`:
  - `pares_aleatorios_10k.npy`      (índices congelados para reutilização no Degrau 2)
  - `degrau1_trec_top20.json`       (top-20 de cada sistema nas 30 consultas TREC)
  - `degrau1_resultados.json`       (métricas numéricas completas + testes de Wilcoxon)
  - `degrau1_relatorio.md`          (resumo tabular pronto para análise)

Uso:
  cd /home/guicarramilo/git/artigo-similaridade-rics
  .venv/bin/python sprint_2_experimentos_automaticos/scripts/01_degrau1_baseline_e_v1.py
"""

from __future__ import annotations

import gzip
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT_DIR = Path(__file__).resolve().parents[2]
DADOS_S1_DIR = ROOT_DIR / 'sprint_1_snapshot_e_baselines' / 'dados'
OUT_DIR = Path(__file__).resolve().parents[1] / 'resultados'

SEED = 19372
N_PARES_ANISOTROPIA = 10_000
ALPHA_V1 = 0.6
TOP_K_SALVAR = 20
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
    Carrega os registros congelados de `snapshot_rics.jsonl` e valida o alinhamento
    estrito linha-a-linha com `ids.npy`.

    Retorno:
      - `registros`: lista de dicionários de metadados/textos na ordem oficial.
      - `ids`: vetor `int64` de tamanho `N`.
      - `id_to_idx`: mapa `{requerimento_id: indice_linha}` para acesso O(1) nas matrizes `.npy`.
    """
    ids = np.load(dados_dir / 'ids.npy')
    registros = []
    with (dados_dir / 'snapshot_rics.jsonl').open('r', encoding='utf-8') as f:
        for linha in f:
            registros.append(json.loads(linha))

    if len(registros) != len(ids):
        raise RuntimeError(f'Tamanho divergente: jsonl={len(registros)} vs ids.npy={len(ids)}')
    id_to_idx = {int(rid): i for i, rid in enumerate(ids)}
    return registros, ids, id_to_idx


def normalizar_l2(matriz: np.ndarray) -> np.ndarray:
    """
    Normaliza cada linha de uma matriz `(N, D)` pela sua norma euclidiana L2 (`float32`).

    Finalidade:
      Permitir o cálculo exato da similaridade de cosseno por produto escalar simples
      (`v @ M.T`), mantendo compatibilidade numérica com `1 - CosineDistance` do pgvector.
    """
    normas = np.linalg.norm(matriz, axis=1, keepdims=True)
    return (matriz / np.where(normas == 0, 1.0, normas)).astype(np.float32)


def carregar_bm25_1n(dados_dir: Path) -> dict[int, dict]:
    """
    Carrega o cache real do ParadeDB (`bm25_consultas_1n_completo.jsonl.gz`) gerado na Sprint 1
    para as 30 consultas TREC + 6 consultas diagnósticas.

    Retorno:
      Dicionário `{query_id: {'bm25_max': float, 'hits': {cand_id: score_float}}}` preservando
      exatamente os scores produzidos pelo motor Tantivy/ParadeDB em Rust.
    """
    mapa: dict[int, dict] = {}
    with gzip.open(dados_dir / 'bm25_consultas_1n_completo.jsonl.gz', 'rt', encoding='utf-8') as f:
        for linha in f:
            item = json.loads(linha)
            qid = int(item['id'])
            mapa[qid] = {
                'bm25_max': float(item['bm25_max']),
                'total_hits': int(item['total_hits']),
                'hits': {int(cid): float(sc) for cid, sc in item['hits']},
            }
    return mapa


def resumir_distribuicao(valores: np.ndarray) -> dict:
    """
    Calcula estatísticas descritivas robustas sobre um vetor numérico 1D: média,
    desvio-padrão, quartis (`p25`, `p50`, `p75`, `iqr`) e cauda superior (`p90`, `p95`, `p99`).
    """
    p25, p50, p75, p90, p95, p99 = np.percentile(valores, [25, 50, 75, 90, 95, 99])
    return {
        'n': int(len(valores)),
        'media': round(float(np.mean(valores)), 4),
        'desvio_padrao': round(float(np.std(valores, ddof=1)), 4),
        'minimo': round(float(np.min(valores)), 4),
        'p25': round(float(p25), 4),
        'p50_mediana': round(float(p50), 4),
        'p75': round(float(p75), 4),
        'iqr': round(float(p75 - p25), 4),
        'p90': round(float(p90), 4),
        'p95': round(float(p95), 4),
        'p99': round(float(p99), 4),
        'maximo': round(float(np.max(valores)), 4),
    }


def medir_anisotropia(
    emb_mbert_norm: np.ndarray,
    emb_legal_norm: np.ndarray,
    n_pares: int,
    seed: int,
    out_pares_path: Path,
) -> dict:
    """
    Mede o grau de anisotropia semântica ("chão de ruído") de `S0-mBERT` e `S0-Legal (v0)`
    sobre `n_pares` pares distintos sorteados aleatoriamente (`SEED = 19372`).

    Comportamento:
      - Sorteia `n_pares` pares não ordenados únicos `(i, j)` com `i < j`.
      - Persiste os índices em `pares_aleatorios_10k.npy` para que o Degrau 2 avalie
        `embedding_assunto` exatamente sobre os mesmos 10.000 pares.
      - Aplica o teste pareado de Wilcoxon signed-rank entre `S0-mBERT` e `S0-Legal (v0)`.
    """
    n = len(emb_mbert_norm)
    rng = np.random.default_rng(seed)
    vistos: set[tuple[int, int]] = set()
    pares_lista: list[tuple[int, int]] = []
    while len(pares_lista) < n_pares:
        a = rng.integers(0, n, size=n_pares)
        b = rng.integers(0, n, size=n_pares)
        for i, j in zip(a.tolist(), b.tolist()):
            if i == j:
                continue
            par = (i, j) if i < j else (j, i)
            if par not in vistos:
                vistos.add(par)
                pares_lista.append(par)
                if len(pares_lista) >= n_pares:
                    break

    pares_arr = np.asarray(pares_lista, dtype=np.int32)
    np.save(out_pares_path, pares_arr)

    idx_a, idx_b = pares_arr[:, 0], pares_arr[:, 1]
    cos_mbert = np.sum(emb_mbert_norm[idx_a] * emb_mbert_norm[idx_b], axis=1)
    cos_legal = np.sum(emb_legal_norm[idx_a] * emb_legal_norm[idx_b], axis=1)

    stat_w, p_valor = wilcoxon(cos_mbert, cos_legal)
    return {
        'n_pares': n_pares,
        'seed': seed,
        'S0_mBERT_ementa': resumir_distribuicao(cos_mbert),
        'S0_Legal_ementa_v0': resumir_distribuicao(cos_legal),
        'delta_media_legal_menos_mbert': round(float(np.mean(cos_legal - cos_mbert)), 4),
        'wilcoxon_mbert_vs_legal': {
            'estatistica': float(stat_w),
            'p_valor': float(p_valor),
        },
    }


def auditar_entropia_e_vazias(registros: list[dict], stopwords_path: Path) -> dict:
    """
    Audita o vocabulário das 80 *stop words* de domínio geradas por Entropia de Shannon
    e caracteriza os RICs do snapshot cuja coluna `keywords_ementa` ficou vazia após a limpeza.

    Finalidade:
      Fornecer evidência quantitativa e exemplos reais para a discussão da v1 e de suas
      limitações (ex.: termos de campanhas massivas como `conab`/`paa`/`indígenas` absorvidos
      pelo percentil 99,5 e esvaziando ementas legítimas).
    """
    sw_data = json.loads(stopwords_path.read_text(encoding='utf-8'))
    stopwords = sw_data['stopwords']

    vazias = [r for r in registros if not r['keywords_ementa']]
    vazias_sem_prefixo = [r for r in vazias if not r['dsc_prefixo']]
    vazias_com_prefixo = [r for r in vazias if r['dsc_prefixo']]

    return {
        'qtd_stopwords_entropia': len(stopwords),
        'lista_stopwords': sorted(stopwords),
        'total_keywords_vazias': len(vazias),
        'vazias_sem_marcador_assunto_provavel_boilerplate_puro': len(vazias_sem_prefixo),
        'vazias_com_marcador_assunto_apagadas_por_stopwords': len(vazias_com_prefixo),
        'amostra_vazias_com_assunto': [
            {'id': r['id'], 'ano': r['ano_requerimento'], 'dsc_ementa': r['dsc_ementa']}
            for r in vazias_com_prefixo[:10]
        ],
        'amostra_vazias_sem_assunto': [
            {'id': r['id'], 'ano': r['ano_requerimento'], 'dsc_ementa': r['dsc_ementa']}
            for r in vazias_sem_prefixo[:5]
        ],
    }


def ranquear_consulta_degrau1(
    q_id: int,
    id_to_idx: dict[int, int],
    ids: np.ndarray,
    emb_mbert_norm: np.ndarray,
    emb_legal_norm: np.ndarray,
    bm25_entry: dict,
    alpha: float,
) -> dict:
    """
    Calcula os scores e rankings completos sobre todo o snapshot (`N - 1` candidatos) para
    uma consulta `q_id` nos três sistemas do Degrau 1:
      - `S0_mBERT`: cosseno exato em `emb_mbert_ementa`.
      - `S0_Legal`: cosseno exato em `emb_legal_ementa` (v0).
      - `S1_Hibrido`: fórmula fiel ao `RequerimentoSimilarService.buscar_similares` (v1),
        restrita aos candidatos retornados por `ParadeDB(MatchAny(keywords))` com
        `score = alpha * cos_legal + (1 - alpha) * (bm25 / bm25_max)`.

    Retorno:
      Dicionário contendo arrays/mapas de scores e rankings (`1`-indexado) para cada sistema.
    """
    q_idx = id_to_idx[q_id]
    cos_mbert = emb_mbert_norm @ emb_mbert_norm[q_idx]
    cos_legal = emb_legal_norm @ emb_legal_norm[q_idx]
    cos_mbert[q_idx] = -2.0
    cos_legal[q_idx] = -2.0

    ordem_mbert = np.argsort(-cos_mbert)
    ordem_legal = np.argsort(-cos_legal)
    rank_mbert = {int(ids[idx]): pos for pos, idx in enumerate(ordem_mbert[:-1], start=1)}
    rank_legal = {int(ids[idx]): pos for pos, idx in enumerate(ordem_legal[:-1], start=1)}

    bm25_max = bm25_entry['bm25_max']
    hits_bm25 = bm25_entry['hits']
    v1_itens: list[tuple[int, float, float, float]] = []
    for cid, sc_raw in hits_bm25.items():
        if cid == q_id or cid not in id_to_idx:
            continue
        c_idx = id_to_idx[cid]
        bm25_norm = (sc_raw / bm25_max) if bm25_max > 0 else 0.0
        cos_l = float(cos_legal[c_idx])
        sc_v1 = alpha * cos_l + (1.0 - alpha) * bm25_norm
        v1_itens.append((cid, sc_v1, cos_l, bm25_norm))

    v1_itens.sort(key=lambda t: (-t[1], t[0]))
    rank_v1 = {cid: pos for pos, (cid, _, _, _) in enumerate(v1_itens, start=1)}
    score_v1_map = {cid: (sc_v1, bm25_norm) for cid, sc_v1, _, bm25_norm in v1_itens}

    return {
        'cos_mbert': cos_mbert,
        'cos_legal': cos_legal,
        'ordem_mbert': ordem_mbert,
        'ordem_legal': ordem_legal,
        'v1_itens': v1_itens,
        'rank_mbert': rank_mbert,
        'rank_legal': rank_legal,
        'rank_v1': rank_v1,
        'score_v1_map': score_v1_map,
    }


def avaliar_caso_diagnostico(
    id_to_idx: dict[int, int],
    ids: np.ndarray,
    emb_mbert_norm: np.ndarray,
    emb_legal_norm: np.ndarray,
    bm25_1n: dict[int, dict],
) -> dict:
    """
    Produz a tabela diagnóstica do estudo de caso *Janja × Cozinha Solidária* (`ID 17252`)
    nos sistemas `S0-mBERT`, `S0-Legal (v0)` e `S1-Híbrido (v1)`, além da margem média de
    separabilidade `VP - FP` entre os 3 pares Janja×Janja e os 9 pares Janja×Cozinha Solidária.
    """
    res = ranquear_consulta_degrau1(
        ID_ALVO_DIAG, id_to_idx, ids, emb_mbert_norm, emb_legal_norm, bm25_1n[ID_ALVO_DIAG], ALPHA_V1
    )

    linhas = []
    for cid, categoria in IDS_DIAG_GRUPOS.items():
        c_idx = id_to_idx[cid]
        sc_v1, bm25_norm = res['score_v1_map'].get(cid, (None, 0.0))
        linhas.append(
            {
                'id': cid,
                'categoria': categoria,
                'cos_mbert': round(float(res['cos_mbert'][c_idx]), 4),
                'rank_mbert': res['rank_mbert'][cid],
                'cos_v0_legal': round(float(res['cos_legal'][c_idx]), 4),
                'rank_v0_legal': res['rank_legal'][cid],
                'bm25_norm': round(float(bm25_norm), 4),
                'score_v1': round(float(sc_v1), 4) if sc_v1 is not None else None,
                'rank_v1': res['rank_v1'].get(cid),
            }
        )

    def margem_vp_fp(emb_norm: np.ndarray) -> dict:
        """Calcula médias VP (Janja×Janja), FP (Janja×Cozinha) e margem (VP - FP) para um encoder."""
        vp = [
            float(emb_norm[id_to_idx[a]] @ emb_norm[id_to_idx[b]])
            for i, a in enumerate(IDS_JANJA)
            for b in IDS_JANJA[i + 1 :]
        ]
        fp = [
            float(emb_norm[id_to_idx[a]] @ emb_norm[id_to_idx[b]])
            for a in IDS_JANJA
            for b in IDS_COZINHA
        ]
        m_vp, m_fp = float(np.mean(vp)), float(np.mean(fp))
        return {
            'media_vp_janja': round(m_vp, 4),
            'media_fp_janja_cozinha': round(m_fp, 4),
            'margem_vp_menos_fp': round(m_vp - m_fp, 4),
        }

    return {
        'id_consulta': ID_ALVO_DIAG,
        'tabela_candidatos': linhas,
        'separabilidade_mbert': margem_vp_fp(emb_mbert_norm),
        'separabilidade_v0_legal': margem_vp_fp(emb_legal_norm),
    }


def avaliar_consultas_trec_degrau1(
    consultas_ids: list[int],
    registros: list[dict],
    id_to_idx: dict[int, int],
    ids: np.ndarray,
    emb_mbert_norm: np.ndarray,
    emb_legal_norm: np.ndarray,
    bm25_1n: dict[int, dict],
) -> tuple[dict, dict]:
    """
    Executa `S0-mBERT`, `S0-Legal (v0)` e `S1-Híbrido (v1)` sobre as 30 consultas congeladas
    do *TREC Pooling* (`consultas_trec_30.json`).

    Métricas automáticas computadas (sem abrir rótulos humanos):
      - `concentracao_mesmo_ministerio_at10`: fração dos top-10 retornados que compartilham o
        mesmo `siorg_orgao_destinatario` da consulta (proxy objetivo de atração por boilerplate
        de destinatário, avaliado nas consultas que possuem SIORG preenchido).
      - Sobreposição média (Jaccard@10) entre os top-10 dos três sistemas.
      - Salva o top-20 de cada sistema para composição do pool cego no Degrau 2 / Sprint 3.
    """
    siorg_por_id = {int(r['id']): r['siorg_orgao_destinatario'] for r in registros}
    top20_por_consulta: dict[str, dict] = {}
    conc_mbert, conc_v0, conc_v1 = [], [], []
    jacc_mbert_v0, jacc_v0_v1 = [], []

    for q_id in consultas_ids:
        res = ranquear_consulta_degrau1(
            q_id, id_to_idx, ids, emb_mbert_norm, emb_legal_norm, bm25_1n[q_id], ALPHA_V1
        )
        t20_mbert = [
            {'id': int(ids[idx]), 'score': round(float(res['cos_mbert'][idx]), 6)}
            for idx in res['ordem_mbert'][:TOP_K_SALVAR]
        ]
        t20_v0 = [
            {'id': int(ids[idx]), 'score': round(float(res['cos_legal'][idx]), 6)}
            for idx in res['ordem_legal'][:TOP_K_SALVAR]
        ]
        t20_v1 = [
            {'id': cid, 'score': round(float(sc_v1), 6), 'cos': round(float(cos_l), 6), 'bm25_norm': round(float(b), 6)}
            for cid, sc_v1, cos_l, b in res['v1_itens'][:TOP_K_SALVAR]
        ]
        top20_por_consulta[str(q_id)] = {
            'S0_mBERT': t20_mbert,
            'S0_Legal_v0': t20_v0,
            'S1_Hibrido_v1': t20_v1,
        }

        s_m = {x['id'] for x in t20_mbert[:TOP_K_CONCENTRACAO]}
        s_0 = {x['id'] for x in t20_v0[:TOP_K_CONCENTRACAO]}
        s_1 = {x['id'] for x in t20_v1[:TOP_K_CONCENTRACAO]}
        jacc_mbert_v0.append(len(s_m & s_0) / len(s_m | s_0))
        jacc_v0_v1.append(len(s_0 & s_1) / len(s_0 | s_1))

        siorg_q = siorg_por_id.get(q_id, '')
        if siorg_q != '':
            conc_mbert.append(sum(1 for x in t20_mbert[:TOP_K_CONCENTRACAO] if siorg_por_id.get(x['id']) == siorg_q) / TOP_K_CONCENTRACAO)
            conc_v0.append(sum(1 for x in t20_v0[:TOP_K_CONCENTRACAO] if siorg_por_id.get(x['id']) == siorg_q) / TOP_K_CONCENTRACAO)
            conc_v1.append(sum(1 for x in t20_v1[:TOP_K_CONCENTRACAO] if siorg_por_id.get(x['id']) == siorg_q) / TOP_K_CONCENTRACAO)

    def teste_wilcoxon_seguro(a: list[float], b: list[float]) -> dict:
        """Aplica Wilcoxon pareado tratando o caso degenerado de diferenças todas nulas."""
        diffs = np.asarray(a) - np.asarray(b)
        if np.all(diffs == 0):
            return {'estatistica': 0.0, 'p_valor': 1.0}
        st, pv = wilcoxon(a, b)
        return {'estatistica': float(st), 'p_valor': float(pv)}

    resumo = {
        'n_consultas_total': len(consultas_ids),
        'n_consultas_com_siorg': len(conc_v0),
        'concentracao_mesmo_ministerio_at10': {
            'S0_mBERT': round(float(np.mean(conc_mbert)), 4),
            'S0_Legal_v0': round(float(np.mean(conc_v0)), 4),
            'S1_Hibrido_v1': round(float(np.mean(conc_v1)), 4),
            'wilcoxon_mbert_vs_v0': teste_wilcoxon_seguro(conc_mbert, conc_v0),
            'wilcoxon_v0_vs_v1': teste_wilcoxon_seguro(conc_v0, conc_v1),
        },
        'sobreposicao_jaccard_at10': {
            'mBERT_vs_v0': round(float(np.mean(jacc_mbert_v0)), 4),
            'v0_vs_v1': round(float(np.mean(jacc_v0_v1)), 4),
        },
    }
    return resumo, top20_por_consulta


def gerar_relatorio_markdown(resultados: dict, out_md: Path) -> None:
    """
    Formata o dicionário de resultados do Degrau 1 em um relatório Markdown legível
    com tabelas prontas para análise e posterior transposição ao artigo.
    """
    an = resultados['anisotropia']
    ent = resultados['auditoria_entropia']
    diag = resultados['caso_diagnostico']
    trec = resultados['trec30_metricas_automaticas']
    conc = trec['concentracao_mesmo_ministerio_at10']

    linhas = [
        '# Relatório — Sprint 2 · Degrau 1 (Baseline `mBERT` → `v0` → Produção `v1`)',
        '',
        f'- **Gerado em (UTC):** `{resultados["gerado_em_utc"]}`',
        f'- **Snapshot:** `N = {resultados["n_snapshot"]}` · `SEED = {resultados["seed"]}` · `ALPHA = {resultados["alpha_v1"]}`',
        '',
        '## 1. Anisotropia em 10.000 Pares Aleatórios (`dsc_ementa`)',
        '| Sistema | Média | Mediana (`p50`) | IQR | `p90` | `p95` | `p99` |',
        '| :--- | :---: | :---: | :---: | :---: | :---: | :---: |',
        (
            f'| `S0-mBERT` (`bert-base-multilingual-cased`) | `{an["S0_mBERT_ementa"]["media"]}` | '
            f'`{an["S0_mBERT_ementa"]["p50_mediana"]}` | `{an["S0_mBERT_ementa"]["iqr"]}` | '
            f'`{an["S0_mBERT_ementa"]["p90"]}` | `{an["S0_mBERT_ementa"]["p95"]}` | `{an["S0_mBERT_ementa"]["p99"]}` |'
        ),
        (
            f'| `S0-Legal (v0)` (`legal-bert-base-cased-ptbr`) | `{an["S0_Legal_ementa_v0"]["media"]}` | '
            f'`{an["S0_Legal_ementa_v0"]["p50_mediana"]}` | `{an["S0_Legal_ementa_v0"]["iqr"]}` | '
            f'`{an["S0_Legal_ementa_v0"]["p90"]}` | `{an["S0_Legal_ementa_v0"]["p95"]}` | `{an["S0_Legal_ementa_v0"]["p99"]}` |'
        ),
        '',
        f'- **Wilcoxon pareado (`mBERT` vs. `v0`):** `p = {an["wilcoxon_mbert_vs_legal"]["p_valor"]:.2e}` (`Δ média = {an["delta_media_legal_menos_mbert"]:+.4f}`)',
        '',
        '## 2. Auditoria da Entropia de Shannon (`keywords_ementa`)',
        f'- **Total de *stop words* de domínio (percentil 99,5):** `{ent["qtd_stopwords_entropia"]}`',
        f'- **RICs com `keywords_ementa` vazia no snapshot:** `{ent["total_keywords_vazias"]}` '
        f'(`{ent["vazias_sem_marcador_assunto_provavel_boilerplate_puro"]}` sem marcador de assunto / provável *boilerplate* puro; '
        f'`{ent["vazias_com_marcador_assunto_apagadas_por_stopwords"]}` com assunto real apagado pelas *stop words*)',
        '',
        '## 3. Caso Diagnóstico — *Janja × Cozinha Solidária* (Consulta `ID 17252`)',
        '| ID | Categoria | Cos `mBERT` | Rank `mBERT` | Cos `v0` | Rank `v0` | BM25 Norm. | Score `v1` | Rank `v1` |',
        '| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
    ]
    for r in diag['tabela_candidatos']:
        linhas.append(
            f'| `{r["id"]}` | {r["categoria"]} | `{r["cos_mbert"]}` | #{r["rank_mbert"]} | '
            f'`{r["cos_v0_legal"]}` | #{r["rank_v0_legal"]} | `{r["bm25_norm"]}` | '
            f'`{r["score_v1"]}` | #{r["rank_v1"]} |'
        )
    linhas += [
        '',
        f'- **Margem VP − FP (`mBERT`):** `{diag["separabilidade_mbert"]["margem_vp_menos_fp"]:+.4f}` '
        f'(VP=`{diag["separabilidade_mbert"]["media_vp_janja"]}`, FP=`{diag["separabilidade_mbert"]["media_fp_janja_cozinha"]}`)',
        f'- **Margem VP − FP (`v0 Legal-BERT`):** `{diag["separabilidade_v0_legal"]["margem_vp_menos_fp"]:+.4f}` '
        f'(VP=`{diag["separabilidade_v0_legal"]["media_vp_janja"]}`, FP=`{diag["separabilidade_v0_legal"]["media_fp_janja_cozinha"]}`)',
        '',
        f'## 4. Consultas TREC (`n = {trec["n_consultas_total"]}` · `{trec["n_consultas_com_siorg"]}` com SIORG)',
        '| Métrica Automática | `S0-mBERT` | `S0-Legal (v0)` | `S1-Híbrido (v1)` |',
        '| :--- | :---: | :---: | :---: |',
        f'| Concentração de Mesmo Ministério `@10` | `{conc["S0_mBERT"]:.1%}` | `{conc["S0_Legal_v0"]:.1%}` | `{conc["S1_Hibrido_v1"]:.1%}` |',
        '',
        f'- **Wilcoxon Concentração@10 (`v0` vs. `v1`):** `p = {conc["wilcoxon_v0_vs_v1"]["p_valor"]:.4g}`',
        f'- **Sobreposição média Jaccard@10:** `mBERT vs. v0 = {trec["sobreposicao_jaccard_at10"]["mBERT_vs_v0"]}` · '
        f'`v0 vs. v1 = {trec["sobreposicao_jaccard_at10"]["v0_vs_v1"]}`',
    ]
    out_md.write_text('\n'.join(linhas) + '\n', encoding='utf-8')


def main() -> None:
    """
    Orquestra todas as medições automáticas do Degrau 1 (`mBERT → v0 → v1`) 100% offline
    sobre o snapshot congelado da Sprint 1 e grava JSONs + relatório Markdown em `resultados/`.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print('[1/5] Carregando snapshot e matrizes normalizadas...')
    registros, ids, id_to_idx = carregar_snapshot(DADOS_S1_DIR)
    emb_mbert_norm = normalizar_l2(np.load(DADOS_S1_DIR / 'emb_mbert_ementa.npy'))
    emb_legal_norm = normalizar_l2(np.load(DADOS_S1_DIR / 'emb_legal_ementa.npy'))
    bm25_1n = carregar_bm25_1n(DADOS_S1_DIR)
    consultas_trec = json.loads((DADOS_S1_DIR / 'consultas_trec_30.json').read_text(encoding='utf-8'))['consultas_trec_ids']

    print(f'[2/5] Medindo anisotropia em {N_PARES_ANISOTROPIA} pares aleatórios (SEED={SEED})...')
    anisotropia = medir_anisotropia(
        emb_mbert_norm, emb_legal_norm, N_PARES_ANISOTROPIA, SEED, OUT_DIR / 'pares_aleatorios_10k.npy'
    )

    print('[3/5] Auditando stopwords de entropia e keywords vazias...')
    auditoria_entropia = auditar_entropia_e_vazias(registros, DADOS_S1_DIR / 'stopwords_entropia_80.json')

    print('[4/5] Avaliando caso diagnóstico (Janja × Cozinha Solidária)...')
    caso_diagnostico = avaliar_caso_diagnostico(id_to_idx, ids, emb_mbert_norm, emb_legal_norm, bm25_1n)

    print(f'[5/5] Avaliando {len(consultas_trec)} consultas TREC em mBERT, v0 e v1...')
    trec_resumo, trec_top20 = avaliar_consultas_trec_degrau1(
        consultas_trec, registros, id_to_idx, ids, emb_mbert_norm, emb_legal_norm, bm25_1n
    )

    resultados = {
        'gerado_em_utc': datetime.now(timezone.utc).isoformat(),
        'n_snapshot': len(registros),
        'seed': SEED,
        'alpha_v1': ALPHA_V1,
        'anisotropia': anisotropia,
        'auditoria_entropia': auditoria_entropia,
        'caso_diagnostico': caso_diagnostico,
        'trec30_metricas_automaticas': trec_resumo,
    }
    (OUT_DIR / 'degrau1_resultados.json').write_text(
        json.dumps(resultados, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    (OUT_DIR / 'degrau1_trec_top20.json').write_text(
        json.dumps(trec_top20, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    gerar_relatorio_markdown(resultados, OUT_DIR / 'degrau1_relatorio.md')
    print('Concluído! Relatório salvo em:', OUT_DIR / 'degrau1_relatorio.md')


if __name__ == '__main__':
    main()
