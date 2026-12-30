#!/usr/bin/env python3
"""
Sprint 3 — Passo 3.2: Apuração Estatística da Avaliação Humana Cega (2 Avaliadores).

Lê os arquivos JSON exportados pelos dois avaliadores em
`sprint_3_avaliacao_humana_cega/resultados/`, cruza com `gabarito_cego_seed19372.json`
e calcula automaticamente todas as métricas exigidas pelo protocolo científico:
  - Concordância inter-anotador: Kappa de Cohen (`kappa` nominal e `kappa_w` ponderado quadrático)
    + lista de desacordos para a breve sessão de consenso.
  - Exp. 1B (*TREC Pooling*): `nDCG@5`, `nDCG@10`, `MRR`, `MAP` e `Precisão@5` para os
    6 sistemas (`mBERT`, `v0`, `v1`, `v2-Denso`, `v2-Lin`, `v2-RRF`) + testes pareados de Wilcoxon.
  - Exp. 4A (Precisão `TEMATICO`): Precisão Estrita (`nivel=2`) e Ampla (`nivel>=1`) com
    IC 95% de Wilson, global e por faixa de cosseno (1 a 5).
  - Exp. 2 (`COLISAO_FORMULA`): taxa de confirmação dos 18 grupos com IC 95% de Wilson.
  - Exp. 4B (Rotulagem A/B `v1` vs `v2.1`): taxa de vitória + teste binomial exato,
    Fidelidade e Legibilidade (1–5) + Wilcoxon pareado.

Uso:
  cd /home/guicarramilo/git/artigo-similaridade-rics
  .venv/bin/python sprint_3_avaliacao_humana_cega/scripts/02_apurar_avaliacao_humana.py
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon
from sklearn.metrics import cohen_kappa_score

ROOT_DIR = Path(__file__).resolve().parents[2]
RES_S2_DIR = ROOT_DIR / 'sprint_2_experimentos_automaticos' / 'resultados'
S3_DIR = Path(__file__).resolve().parents[1]
FORM_DIR = S3_DIR / 'formularios'
RES_S3_DIR = S3_DIR / 'resultados'


def intervalo_wilson(acertos: int, total: int, z: float = 1.959964) -> tuple[float, float, float]:
    """
    Calcula proporção pontual e intervalo de confiança de Wilson (95%) para uma taxa binomial.

    Retorno:
      Tupla `(proporcao, ic_inferior, ic_superior)` em `[0, 1]`.
    """
    if total <= 0:
        return 0.0, 0.0, 0.0
    p = acertos / total
    denom = 1.0 + (z * z) / total
    centro = (p + (z * z) / (2.0 * total)) / denom
    margem = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return round(p, 4), round(max(0.0, centro - margem), 4), round(min(1.0, centro + margem), 4)


def descobrir_arquivos_tarefa(prefixo: str) -> list[Path]:
    """Lista ordenadamente os arquivos JSON de respostas exportados em `resultados/` para um prefixo."""
    return sorted(RES_S3_DIR.glob(f'{prefixo}_*.json'))


def consolidar_notas_ordinais(respostas_lista: list[dict], chaves: list[str]) -> tuple[dict[str, int], dict]:
    """
    Mede concordância inter-anotador (Kappa nominal e ponderado quadrático) quando há 2
    avaliadores e produz o gabarito consolidado (usando piso conservador `min` nos desacordos
    até que um arquivo de consenso seja fornecido, além de listar exatamente os itens discordantes).
    """
    if len(respostas_lista) == 1:
        r0 = respostas_lista[0]['respostas']
        validas = {k: int(r0[k]) for k in chaves if k in r0}
        return validas, {'n_avaliadores': 1, 'kappa_nominal': None, 'kappa_ponderado': None, 'desacordos': []}

    r1, r2 = respostas_lista[0]['respostas'], respostas_lista[1]['respostas']
    comuns = [k for k in chaves if k in r1 and k in r2]
    y1 = [int(r1[k]) for k in comuns]
    y2 = [int(r2[k]) for k in comuns]
    k_nom = float(cohen_kappa_score(y1, y2)) if len(set(y1) | set(y2)) > 1 else 1.0
    k_quad = float(cohen_kappa_score(y1, y2, weights='quadratic')) if len(set(y1) | set(y2)) > 1 else 1.0

    consolidado: dict[str, int] = {}
    desacordos = []
    for k in comuns:
        a, b = int(r1[k]), int(r2[k])
        consolidado[k] = min(a, b)
        if a != b:
            desacordos.append({'item_id': k, 'avaliador_1': a, 'avaliador_2': b})

    return consolidado, {
        'n_avaliadores': 2,
        'n_itens_comuns': len(comuns),
        'acordo_exato_pct': round(100.0 * (len(comuns) - len(desacordos)) / len(comuns), 2) if comuns else 0.0,
        'kappa_nominal': round(k_nom, 4),
        'kappa_ponderado_quadratico': round(k_quad, 4),
        'n_desacordos': len(desacordos),
        'desacordos': desacordos,
    }


def calcular_ndcg(rels: list[int], ideal_rels: list[int], k: int) -> float:
    """Computa nDCG@k usando ganho exponencial `(2^rel - 1) / log2(pos + 1)`."""
    dcg = sum(((2 ** r) - 1) / math.log2(i + 2) for i, r in enumerate(rels[:k]))
    idcg = sum(((2 ** r) - 1) / math.log2(i + 2) for i, r in enumerate(sorted(ideal_rels, reverse=True)[:k]))
    return dcg / idcg if idcg > 0 else 0.0


def apurar_exp1b_trec(arquivos: list[Path], gab_trec: dict) -> dict:
    """
    Apura o Experimento 1B (*TREC Pooling*): calcula Kappa inter-anotador e avalia os 6 sistemas
    (`nDCG@5`, `nDCG@10`, `MRR`, `MAP`, `P@5` estrito e amplo) + testes pareados de Wilcoxon.
    """
    respostas = [json.loads(p.read_text(encoding='utf-8')) for p in arquivos]
    notas_item, concordancia = consolidar_notas_ordinais(respostas, list(gab_trec.keys()))

    nota_por_par: dict[tuple[int, int], int] = {}
    rels_por_query: dict[int, list[int]] = defaultdict(list)
    for item_id, nota in notas_item.items():
        meta = gab_trec[item_id]
        q_id, cid = int(meta['query_id']), int(meta['cand_id'])
        nota_por_par[(q_id, cid)] = nota
        rels_por_query[q_id].append(nota)

    pool_s2 = json.loads((RES_S2_DIR / 'pool_trec_30_6sistemas.json').read_text(encoding='utf-8'))
    sistemas = ['S0_mBERT', 'S0_Legal_v0', 'S1_Hibrido_v1', 'S2_Assunto_Denso', 'S2_Assunto_Lin', 'S2_Assunto_RRF']
    metricas_por_q: dict[str, dict[str, list[float]]] = {
        s: {'ndcg5': [], 'ndcg10': [], 'p5_estrita': [], 'p5_ampla': [], 'mrr_amplo': [], 'ap_amplo': []}
        for s in sistemas
    }

    for q_str, bloco in sorted(pool_s2.items(), key=lambda kv: int(kv[0])):
        q_id = int(q_str)
        ideal = rels_por_query.get(q_id, [])
        n_rel_total = sum(1 for r in ideal if r >= 1)
        for s in sistemas:
            ranking = [int(x['id']) for x in bloco['top20_por_sistema'][s]]
            rels = [nota_por_par.get((q_id, cid), 0) for cid in ranking]
            metricas_por_q[s]['ndcg5'].append(calcular_ndcg(rels, ideal, 5))
            metricas_por_q[s]['ndcg10'].append(calcular_ndcg(rels, ideal, 10))
            metricas_por_q[s]['p5_estrita'].append(sum(1 for r in rels[:5] if r == 2) / 5.0)
            metricas_por_q[s]['p5_ampla'].append(sum(1 for r in rels[:5] if r >= 1) / 5.0)

            rr = next((1.0 / i for i, r in enumerate(rels, start=1) if r >= 1), 0.0)
            metricas_por_q[s]['mrr_amplo'].append(rr)

            hits, soma_p = 0, 0.0
            for i, r in enumerate(rels[:10], start=1):
                if r >= 1:
                    hits += 1
                    soma_p += hits / i
            metricas_por_q[s]['ap_amplo'].append(soma_p / n_rel_total if n_rel_total > 0 else 0.0)

    resumo_sistemas = {
        s: {m: round(float(np.mean(vals)), 4) for m, vals in dic.items()} for s, dic in metricas_por_q.items()
    }

    def w_pair(s_a: str, s_b: str, met: str) -> float:
        """Retorna p-valor do teste pareado de Wilcoxon entre dois sistemas numa métrica."""
        a, b = np.asarray(metricas_por_q[s_a][met]), np.asarray(metricas_por_q[s_b][met])
        if np.all(a == b):
            return 1.0
        return float(wilcoxon(a, b).pvalue)

    return {
        'concordancia': concordancia,
        'sistemas': resumo_sistemas,
        'wilcoxon_ndcg5': {
            'mBERT_vs_v0': w_pair('S0_mBERT', 'S0_Legal_v0', 'ndcg5'),
            'v0_vs_v1': w_pair('S0_Legal_v0', 'S1_Hibrido_v1', 'ndcg5'),
            'v1_vs_v2_lin': w_pair('S1_Hibrido_v1', 'S2_Assunto_Lin', 'ndcg5'),
            'v1_vs_v2_rrf': w_pair('S1_Hibrido_v1', 'S2_Assunto_RRF', 'ndcg5'),
            'v2_denso_vs_v2_rrf': w_pair('S2_Assunto_Denso', 'S2_Assunto_RRF', 'ndcg5'),
        },
    }


def apurar_exp4a_precisao(arquivos: list[Path], gab_pares: dict) -> dict:
    """Apura Precisão Estrita (`=2`) e Ampla (`>=1`) com IC 95% de Wilson, global e por faixa de cosseno."""
    respostas = [json.loads(p.read_text(encoding='utf-8')) for p in arquivos]
    notas, concordancia = consolidar_notas_ordinais(respostas, list(gab_pares.keys()))

    tot = len(notas)
    est = sum(1 for v in notas.values() if v == 2)
    amp = sum(1 for v in notas.values() if v >= 1)

    por_faixa = {}
    for f in range(1, 6):
        chaves_f = [k for k in notas if gab_pares[k]['faixa_cosseno'] == f]
        e_f = sum(1 for k in chaves_f if notas[k] == 2)
        a_f = sum(1 for k in chaves_f if notas[k] >= 1)
        p_e, lo_e, hi_e = intervalo_wilson(e_f, len(chaves_f))
        p_a, lo_a, hi_a = intervalo_wilson(a_f, len(chaves_f))
        por_faixa[f'faixa_{f}'] = {
            'n': len(chaves_f),
            'precisao_estrita': {'p': p_e, 'ic95': [lo_e, hi_e]},
            'precisao_ampla': {'p': p_a, 'ic95': [lo_a, hi_a]},
        }

    p_e, lo_e, hi_e = intervalo_wilson(est, tot)
    p_a, lo_a, hi_a = intervalo_wilson(amp, tot)
    return {
        'concordancia': concordancia,
        'global': {
            'n': tot,
            'precisao_estrita': {'acertos': est, 'p': p_e, 'ic95': [lo_e, hi_e]},
            'precisao_ampla': {'acertos': amp, 'p': p_a, 'ic95': [lo_a, hi_a]},
        },
        'por_faixa_cosseno': por_faixa,
    }


def apurar_exp2_colisao(arquivos: list[Path], gab_col: dict) -> dict:
    """Apura a taxa real de acerto dos 18 grupos `COLISAO_FORMULA` e Kappa nominal entre avaliadores."""
    respostas = [json.loads(p.read_text(encoding='utf-8')) for p in arquivos]
    chaves = list(gab_col.keys())
    r1 = respostas[0]['respostas']
    kappa = None
    desacordos = []
    if len(respostas) >= 2:
        r2 = respostas[1]['respostas']
        comuns = [k for k in chaves if k in r1 and k in r2]
        y1, y2 = [r1[k] for k in comuns], [r2[k] for k in comuns]
        kappa = round(float(cohen_kappa_score(y1, y2)), 4) if len(set(y1) | set(y2)) > 1 else 1.0
        desacordos = [{'item_id': k, 'av1': r1[k], 'av2': r2[k]} for k in comuns if r1[k] != r2[k]]

    conf = sum(1 for k in chaves if r1.get(k) == 'colisao_confirmada')
    misto = sum(1 for k in chaves if r1.get(k) == 'misto_parcial')
    valido = sum(1 for k in chaves if r1.get(k) == 'grupo_valido')
    p_c, lo_c, hi_c = intervalo_wilson(conf, len(chaves))
    return {
        'n_avaliadores': len(respostas),
        'kappa_nominal': kappa,
        'desacordos': desacordos,
        'contagens_av1': {'colisao_confirmada': conf, 'misto_parcial': misto, 'grupo_valido': valido},
        'taxa_confirmacao_wilson': {'p': p_c, 'ic95': [lo_c, hi_c]},
    }


def apurar_exp4b_rotulagem(arquivos: list[Path], gab_rot: dict) -> dict:
    """
    Decodifica `Título A` / `Título B` de volta para `v1` vs `v2.1` usando `mapa_ab`,
    calcula taxa de vitória + teste binomial exato, médias/medianas de Fidelidade e
    Legibilidade (1–5) + Wilcoxon pareado, e Kappa inter-anotador.
    """
    respostas = [json.loads(p.read_text(encoding='utf-8')) for p in arquivos]
    chaves = list(gab_rot.keys())

    def decodificar_avaliador(resp_dict: dict) -> dict:
        """Traduz respostas cegas (A/B) de um avaliador para rótulos reais (`v1` e `v2.1`)."""
        prefs, fid_v1, fid_v21, leg_v1, leg_v21 = {}, [], [], [], []
        for k in chaves:
            if k not in resp_dict:
                continue
            r = resp_dict[k]
            mapa = gab_rot[k]['mapa_ab']
            p_ab = r['preferencia']
            prefs[k] = 'empate' if p_ab == 'empate' else mapa[p_ab]
            if mapa['A'] == 'v2.1':
                fid_v21.append(int(r['fid_a'])); leg_v21.append(int(r['leg_a']))
                fid_v1.append(int(r['fid_b'])); leg_v1.append(int(r['leg_b']))
            else:
                fid_v1.append(int(r['fid_a'])); leg_v1.append(int(r['leg_a']))
                fid_v21.append(int(r['fid_b'])); leg_v21.append(int(r['leg_b']))
        return {'prefs': prefs, 'fid_v1': fid_v1, 'fid_v21': fid_v21, 'leg_v1': leg_v1, 'leg_v21': leg_v21}

    dec = [decodificar_avaliador(x['respostas']) for x in respostas]
    d0 = dec[0]
    vitorias_v21 = sum(1 for v in d0['prefs'].values() if v == 'v2.1')
    vitorias_v1 = sum(1 for v in d0['prefs'].values() if v == 'v1')
    empates = sum(1 for v in d0['prefs'].values() if v == 'empate')
    n_decididos = vitorias_v21 + vitorias_v1
    p_binom = float(binomtest(vitorias_v21, n_decididos, 0.5).pvalue) if n_decididos > 0 else 1.0

    kappa_pref = None
    if len(dec) >= 2:
        comuns = [k for k in chaves if k in dec[0]['prefs'] and k in dec[1]['prefs']]
        y1 = [dec[0]['prefs'][k] for k in comuns]
        y2 = [dec[1]['prefs'][k] for k in comuns]
        kappa_pref = round(float(cohen_kappa_score(y1, y2)), 4) if len(set(y1) | set(y2)) > 1 else 1.0

    return {
        'n_avaliadores': len(dec),
        'kappa_preferencia': kappa_pref,
        'preferencia_av1': {'v2.1': vitorias_v21, 'v1': vitorias_v1, 'empate': empates, 'p_binomial': p_binom},
        'fidelidade_1_5': {
            'media_v1': round(float(np.mean(d0['fid_v1'])), 2),
            'media_v21': round(float(np.mean(d0['fid_v21'])), 2),
            'wilcoxon_p': float(wilcoxon(d0['fid_v1'], d0['fid_v21']).pvalue) if d0['fid_v1'] != d0['fid_v21'] else 1.0,
        },
        'legibilidade_1_5': {
            'media_v1': round(float(np.mean(d0['leg_v1'])), 2),
            'media_v21': round(float(np.mean(d0['leg_v21'])), 2),
            'wilcoxon_p': float(wilcoxon(d0['leg_v1'], d0['leg_v21']).pvalue) if d0['leg_v1'] != d0['leg_v21'] else 1.0,
        },
    }


def main() -> None:
    """Detecta arquivos preenchidos em `resultados/`, apura todas as tarefas disponíveis e salva o relatório."""
    RES_S3_DIR.mkdir(parents=True, exist_ok=True)
    gab_path = FORM_DIR / 'gabarito_cego_seed19372.json'
    if not gab_path.exists():
        raise FileNotFoundError('Rode 01_gerar_formularios_cegos.py antes de apurar.')
    gab = json.loads(gab_path.read_text(encoding='utf-8'))

    saida: dict = {'apurado_em_utc': datetime.now(timezone.utc).isoformat()}
    for nome_chave, prefixo, fn, secao_gab in [
        ('exp1b_trec_pooling', 'resp_01_trec_pooling', apurar_exp1b_trec, 'exp1b_trec_pooling'),
        ('exp4a_precisao_100', 'resp_02_precisao_100', apurar_exp4a_precisao, 'exp4a_precisao_tematico_100'),
        ('exp2_colisao_18', 'resp_03_colisao_18', apurar_exp2_colisao, 'exp2_colisao_formula_18'),
        ('exp4b_rotulagem_40', 'resp_04_rotulagem_40', apurar_exp4b_rotulagem, 'exp4b_rotulagem_ab_40'),
    ]:
        arqs = descobrir_arquivos_tarefa(prefixo)
        if not arqs:
            print(f'[PENDENTE] {nome_chave}: nenhum arquivo `{prefixo}_*.json` em {RES_S3_DIR}')
            saida[nome_chave] = None
            continue
        print(f'[APURANDO] {nome_chave}: {[a.name for a in arqs]}')
        saida[nome_chave] = fn(arqs, gab[secao_gab])

    out_json = RES_S3_DIR / 'sprint3_apuracao_completa.json'
    out_json.write_text(json.dumps(saida, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Apuração salva em:', out_json)


if __name__ == '__main__':
    main()
