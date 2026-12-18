#!/usr/bin/env python3
"""
Sprint 2 — Degrau 4: Rotulagem Automática (`v1 unigrama` vs. `v2.1 n-gramas 2–6 + POS`),
Quantificação do Viés de DF, Estabilidade Temporal e Congelamento da Amostra A/B (Sprint 3).

100% autocontido e offline no `.venv` de `artigo-similaridade-rics`, reproduzindo fielmente:
  - `v1`: TF-IDF documental de unigramas (`nlp_nomeacao.py`) sobre `dsc_assunto`.
  - `v2.1`: `RotularService` (`service-nlp/app/services/rotular.py`): limpeza toponímica,
    TF-IDF global `ngram_range=(2, 6)`, `min_df=2`, `max_df=0.30`, validação POS via
    `spaCy pt_core_news_md` e composição não redundante `Principal / Secundário`.

Entregas gravadas em `sprint_2_experimentos_automaticos/resultados/`:
  - `degrau4_resultados.json`             (viés DF, estatísticas v1 vs v2.1, estabilidade temporal)
  - `degrau4_relatorio.md`                (tabelas e exemplos qualitativos pareados)
  - `rotulos_tematico_v1_vs_v21.json`     (todos os 1.259 clusters ativos + 5 estourados)
  - `sprint3_rotulagem_40_clusters.json`  (amostra estratificada 15/15/10 para Exp. 4B cego)

Uso:
  cd /home/guicarramilo/git/artigo-similaridade-rics
  .venv/bin/python sprint_2_experimentos_automaticos/scripts/05_degrau4_rotulagem_e_estabilidade.py
"""

from __future__ import annotations

import json
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT_DIR = Path(__file__).resolve().parents[2]
DADOS_S1_DIR = ROOT_DIR / 'sprint_1_snapshot_e_baselines' / 'dados'
OUT_DIR = Path(__file__).resolve().parents[1] / 'resultados'

SEED = 19372
TAMANHO_MINIMO_TOKEN = 3
LIMITE_CHARS_TITULO = 100
NGRAM_RANGE_V21 = (2, 6)
MAX_DF_V21 = 0.30
MIN_DF_V21 = 2
LIMIAR_SOBREPOSICAO_MEMBROS = 0.75
LIMIAR_JACCARD_TITULO_V2 = 0.50

RE_NAO_PALAVRA = re.compile(r'[^\w\s]', re.UNICODE)
RE_ESPACOS = re.compile(r'\s+')

UFS_EXTENSO = (
    'acre alagoas amapa amazonas bahia ceara distrito federal espirito santo goias maranhao '
    'mato grosso mato grosso do sul minas gerais para paraiba parana pernambuco piaui '
    'rio de janeiro rio grande do norte rio grande do sul rondonia roraima santa catarina '
    'sao paulo sergipe tocantins'
).split()

RE_TOPONIMO = [
    re.compile(
        r"\b(?:no |do |da |de |em |ao )?municipi[oa]s? de [a-z\-' ]{3,40}?(?=[,\.;]| para\b| no estado| e |$)",
        re.IGNORECASE,
    ),
    re.compile(r"\bno estado d[oae] [a-z\-' ]{3,30}?(?=[,\.;]| e |$)", re.IGNORECASE),
    re.compile(r"\bmunicipios? d[eoa]s? [a-z\-' ]{3,40}?(?=[,\.;]|$)", re.IGNORECASE),
]


def carregar_dados() -> tuple[dict[int, dict], dict]:
    """
    Carrega o snapshot congelado (`snapshot_rics.jsonl`) e os clusters temáticos do Degrau 3
    (`clusters_tematico_v2.json`), retornando `reg_por_id` e o dicionário de clusters.
    """
    reg_por_id: dict[int, dict] = {}
    with (DADOS_S1_DIR / 'snapshot_rics.jsonl').open('r', encoding='utf-8') as f:
        for linha in f:
            r = json.loads(linha)
            reg_por_id[int(r['id'])] = r
    clusters_data = json.loads((OUT_DIR / 'clusters_tematico_v2.json').read_text(encoding='utf-8'))
    return reg_por_id, clusters_data


def tokens_jaccard(texto: str) -> frozenset[str]:
    """Tokenização canônica única (`nlp_familias.tokens_jaccard`): NFKD, minúsculas, sem acentos, len >= 3."""
    t = unicodedata.normalize('NFKD', (texto or '').lower())
    t = ''.join(c for c in t if not unicodedata.combining(c))
    t = RE_ESPACOS.sub(' ', RE_NAO_PALAVRA.sub(' ', t)).strip()
    return frozenset(tok for tok in t.split() if len(tok) >= TAMANHO_MINIMO_TOKEN)


def jaccard_sets(a: frozenset, b: frozenset) -> float:
    """Calcula o coeficiente de Jaccard entre dois conjuntos."""
    if not a and not b:
        return 1.0
    uniao = len(a | b)
    return len(a & b) / uniao if uniao else 0.0


def truncar_com_reticencias(texto: str, limite: int = LIMITE_CHARS_TITULO) -> str:
    """Corta um título no último espaço antes de `limite` caracteres sem partir palavras ao meio."""
    texto = (texto or '').strip()
    if len(texto) <= limite:
        return texto
    cortado = texto[: limite - 1]
    ultimo_espaco = cortado.rfind(' ')
    if ultimo_espaco > 0:
        cortado = cortado[:ultimo_espaco]
    return cortado.rstrip() + '…'


def calcular_df(textos: list[str]) -> tuple[Counter, int]:
    """Calcula a frequência documental (`df[token]`) e o total de documentos sobre `tokens_jaccard`."""
    df: Counter = Counter()
    for txt in textos:
        df.update(tokens_jaccard(txt))
    return df, len(textos)


def gerar_rotulo_v1(membros: list[int], tokens_por_id: dict[int, frozenset[str]], df: Counter, n_docs: int) -> str:
    """
    Reproduz a rotulagem v1 (`nlp_nomeacao.top_termos_tfidf` + `formatar_nome_tematico`):
    top-5 unigramas por `tf_cluster * ln(N / df)` separados por `' · '`.
    """
    cont: Counter = Counter()
    for rid in membros:
        cont.update(tokens_por_id.get(rid, frozenset()))
    pontuados = []
    for tok, tf in cont.items():
        d = df.get(tok, 0)
        if d <= 0:
            continue
        pontuados.append((tf * math.log(n_docs / d), tok))
    pontuados.sort(key=lambda par: (-par[0], par[1]))
    termos = [tok for _, tok in pontuados[:5]]
    return truncar_com_reticencias(' · '.join(termos)) if termos else f'tematico ({len(membros)})'


def quantificar_vies_df(
    reg_por_id: dict[int, dict],
    pop_ids: set[int],
    clusters_ativos: list[list[int]],
    tokens_por_id: dict[int, frozenset[str]],
) -> tuple[dict, Counter, int]:
    """
    Quantifica o viés matemático corrigido na v1 (#19529): compara o denominador DF calculado
    apenas sobre a população colapsada (`|P| = 13.483`) vs. sobre o acervo ativo integral
    (`N = 20.166`), medindo a inflação relativa de raridade por termo e quantos títulos v1 mudam.
    """
    df_full, n_full = calcular_df([r['dsc_assunto'] for r in reg_por_id.values()])
    df_pop, n_pop = calcular_df([reg_por_id[rid]['dsc_assunto'] for rid in pop_ids])

    distorcoes = []
    for tok, c_full in df_full.items():
        c_pop = df_pop.get(tok, 0)
        if c_full >= 50 and c_pop >= 5:
            p_full = c_full / n_full
            p_pop = c_pop / n_pop
            razao_freq = p_full / p_pop
            idf_full = math.log(n_full / c_full)
            idf_pop = math.log(n_pop / c_pop)
            distorcoes.append(
                {
                    'termo': tok,
                    'df_acervo_inteiro': c_full,
                    'df_populacao_colapsada': c_pop,
                    'razao_frequencia_relativa': round(razao_freq, 2),
                    'idf_acervo_inteiro': round(idf_full, 3),
                    'idf_populacao_colapsada': round(idf_pop, 3),
                    'inflacao_idf_pct': round(100.0 * (idf_pop - idf_full) / idf_full, 1) if idf_full > 0 else 0.0,
                }
            )
    distorcoes.sort(key=lambda x: (-x['razao_frequencia_relativa'], x['termo']))

    mudaram = 0
    exemplos_mudanca = []
    for idx_c, membros in enumerate(clusters_ativos):
        r_pop = gerar_rotulo_v1(membros, tokens_por_id, df_pop, n_pop)
        r_full = gerar_rotulo_v1(membros, tokens_por_id, df_full, n_full)
        if r_pop != r_full:
            mudaram += 1
            if len(exemplos_mudanca) < 10:
                exemplos_mudanca.append({'cluster_idx': idx_c, 'tamanho': len(membros), 'v1_df_pop': r_pop, 'v1_df_full': r_full})

    resumo = {
        'n_acervo_inteiro': n_full,
        'n_populacao_colapsada': n_pop,
        'top_15_termos_distorcidos': distorcoes[:15],
        'clusters_v1_alterados_pela_correcao_df': mudaram,
        'clusters_v1_alterados_pct': round(100.0 * mudaram / len(clusters_ativos), 2) if clusters_ativos else 0.0,
        'exemplos_mudanca_titulo_v1': exemplos_mudanca,
    }
    return resumo, df_full, n_full


class RotuladorV21:
    """
    Espelho fiel e otimizado de `service-nlp/app/services/rotular.py` (`RotularService`)
    para execução offline em lote sobre os 1.259 clusters temáticos.
    """

    def __init__(self):
        """Carrega `pt_core_news_md` desabilitando pipes desnecessários (`ner`, `parser`, `lemmatizer`) preservando `pos_`."""
        self.nlp = spacy.load('pt_core_news_md', disable=['ner', 'parser', 'lemmatizer'])
        self.vectorizer = TfidfVectorizer(
            ngram_range=NGRAM_RANGE_V21,
            max_df=MAX_DF_V21,
            min_df=MIN_DF_V21,
            strip_accents='unicode',
        )
        self.nomes_features = np.array([])
        self._validar_cached = lru_cache(maxsize=200_000)(self._validar_gramatica_raw)

    @staticmethod
    def limpar_texto(texto: str) -> str:
        """Remove referências toponímicas (`RE_TOPONIMO`) e estados por extenso (`UFS_EXTENSO`)."""
        for rgx in RE_TOPONIMO:
            texto = rgx.sub(' ', texto)
        for uf in UFS_EXTENSO:
            texto = re.sub(r'\b' + uf + r'\b', ' ', texto, flags=re.IGNORECASE)
        return RE_ESPACOS.sub(' ', texto).strip()

    def _validar_gramatica_raw(self, candidato: str) -> bool:
        """Valida POS via spaCy: início forte, sem conectivo solto no fim e sem local curto puramente PROPN."""
        doc = self.nlp(candidato)
        if len(doc) == 0:
            return False
        inicio_valido = doc[0].pos_ in ('NOUN', 'PROPN', 'ADJ', 'VERB')
        fim_valido = doc[-1].pos_ not in ('ADP', 'CCONJ', 'SCONJ', 'PRON')
        apenas_local = all(t.pos_ == 'PROPN' for t in doc) and len(doc) < 3
        return inicio_valido and fim_valido and not apenas_local

    def _extrair_rotulo_de_matriz(self, matriz_tfidf, nomes_features: np.ndarray, validar_gramatica: bool = True) -> str:
        """Soma os pesos TF-IDF do cluster e compõe até dois n-gramas não sobrepostos (`Principal / Secundário`)."""
        linha = np.asarray(matriz_tfidf.sum(axis=0)).ravel()
        positivos = np.flatnonzero(linha > 0)
        if len(positivos) == 0:
            return ''
        indices_ord = positivos[np.argsort(-linha[positivos])]

        candidatos_validos: list[str] = []
        for idx in indices_ord:
            termo = str(nomes_features[idx])
            if not validar_gramatica or self._validar_cached(termo):
                candidatos_validos.append(termo)
                if len(candidatos_validos) >= 16:
                    break

        if not candidatos_validos:
            return ''

        principal = candidatos_validos[0]
        secundario = ''
        palavras_p = set(principal.split())
        for cand in candidatos_validos[1:15]:
            palavras_c = set(cand.split())
            if not palavras_c.issubset(palavras_p) and not palavras_p.issubset(palavras_c):
                if len(palavras_p & palavras_c) <= 1:
                    secundario = cand
                    break

        frase = f'{principal} / {secundario}' if secundario else principal
        return truncar_com_reticencias(RE_ESPACOS.sub(' ', frase).strip().capitalize())

    def fit(self, todos_assuntos: list[str]) -> float:
        """Ajusta o `TfidfVectorizer` global sobre todos os assuntos limpos do acervo e retorna o tempo em segundos."""
        t0 = perf_counter()
        limpos = [self.limpar_texto(a) for a in todos_assuntos if a and a.strip()]
        limpos = [t for t in limpos if t]
        self.vectorizer.fit(limpos)
        self.nomes_features = np.asarray(self.vectorizer.get_feature_names_out())
        return perf_counter() - t0

    def gerar_rotulo(self, assuntos_grupo: list[str]) -> tuple[str, str]:
        """
        Gera o título v2.1 de um cluster seguindo a cascata de fallback do `RotularService`.

        Retorno:
          Tupla `(titulo, origem)` onde `origem` ∈ `{'global_pos', 'local_pos', 'local_sem_pos', 'fallback_prefixo'}`.
        """
        limpos = [self.limpar_texto(a) for a in assuntos_grupo if a and a.strip()]
        limpos = [t for t in limpos if t] or [a.strip() for a in assuntos_grupo if a and a.strip()]
        if not limpos:
            return '', 'vazio'

        mat = self.vectorizer.transform(limpos)
        rot = self._extrair_rotulo_de_matriz(mat, self.nomes_features, validar_gramatica=True)
        if rot:
            return rot, 'global_pos'

        opcoes_min_df = [MIN_DF_V21, 1] if len(limpos) >= MIN_DF_V21 else [1]
        for min_df_l in opcoes_min_df:
            for validar in (True, False):
                try:
                    vec = TfidfVectorizer(ngram_range=NGRAM_RANGE_V21, max_df=1.0, min_df=min_df_l, strip_accents='unicode')
                    mat_l = vec.fit_transform(limpos)
                    feats = np.asarray(vec.get_feature_names_out())
                    rot = self._extrair_rotulo_de_matriz(mat_l, feats, validar_gramatica=validar)
                    if rot:
                        return rot, ('local_pos' if validar else 'local_sem_pos')
                except ValueError:
                    continue

        return truncar_com_reticencias(' '.join(limpos[0].split()[:6]).capitalize()), 'fallback_prefixo'


def mesmo_termo_principal_v2(nome_novo: str, nome_antigo: str) -> bool:
    """Reproduz `nlp_nomeacao.mesmo_termo_principal_v2` (suavização temporal v2 por Jaccard >= 0,50 ou inclusão)."""
    t_novo = tokens_jaccard(nome_novo)
    t_ant = tokens_jaccard(nome_antigo)
    if not t_novo or not t_ant:
        return nome_novo.strip().lower() == nome_antigo.strip().lower()
    return t_novo.issubset(t_ant) or t_ant.issubset(t_novo) or jaccard_sets(t_novo, t_ant) >= LIMIAR_JACCARD_TITULO_V2


def medir_estabilidade_temporal(
    clusters_ativos: list[list[int]],
    nomes_base: list[str],
    reg_por_id: dict[int, dict],
    rotulador: RotuladorV21,
) -> dict:
    """
    Avalia a redução do efeito "pisca-pisca" de títulos sob pequenas perturbações marginais
    de fronteira entre execuções diárias (simulando a remoção/adição de 1 membro em 20% dos
    clusters com tamanho >= 4, preservando Jaccard de membros >= 0,75).

    Compara a taxa de troca de título **sem suavização** vs. **com suavização temporal v2**.
    """
    rng = random.Random(SEED)
    elegiveis = [i for i, c in enumerate(clusters_ativos) if len(c) >= 4]
    n_pert = max(1, int(0.20 * len(elegiveis)))
    perturbados_idx = set(rng.sample(elegiveis, n_pert))

    trocou_sem_suav = 0
    trocou_com_suav = 0
    estabilizados_exemplos = []

    for i in sorted(perturbados_idx):
        orig = clusters_ativos[i]
        # Perturbação de 1 membro na borda (mantém Jaccard = (k-1)/k >= 0.75 para k >= 4)
        removido = rng.choice(orig)
        novo_membros = [rid for rid in orig if rid != removido]
        j_membros = jaccard_sets(frozenset(orig), frozenset(novo_membros))
        nome_antigo = nomes_base[i]
        nome_novo, _ = rotulador.gerar_rotulo([reg_por_id[rid]['dsc_assunto'] for rid in novo_membros])

        if nome_novo != nome_antigo:
            trocou_sem_suav += 1
            herdou = j_membros >= LIMIAR_SOBREPOSICAO_MEMBROS and mesmo_termo_principal_v2(nome_novo, nome_antigo)
            if not herdou:
                trocou_com_suav += 1
            elif len(estabilizados_exemplos) < 8:
                estabilizados_exemplos.append(
                    {
                        'cluster_idx': i,
                        'tamanho_original': len(orig),
                        'jaccard_membros': round(j_membros, 3),
                        'nome_herdado': nome_antigo,
                        'nome_bruto_oscilado': nome_novo,
                    }
                )

    reducao_pct = (
        round(100.0 * (trocou_sem_suav - trocou_com_suav) / trocou_sem_suav, 1) if trocou_sem_suav > 0 else 0.0
    )
    return {
        'n_clusters_elegiveis_tam_ge_4': len(elegiveis),
        'n_clusters_perturbados_borda': n_pert,
        'oscilaram_sem_suavizacao': trocou_sem_suav,
        'taxa_oscilacao_sem_suav_pct': round(100.0 * trocou_sem_suav / n_pert, 2),
        'oscilaram_com_suavizacao': trocou_com_suav,
        'taxa_oscilacao_com_suav_pct': round(100.0 * trocou_com_suav / n_pert, 2),
        'reducao_pisca_pisca_pct': reducao_pct,
        'exemplos_estabilizados': estabilizados_exemplos,
    }


def amostrar_40_clusters_sprint3(rotulos_ativos: list[dict], reg_por_id: dict[int, dict]) -> list[dict]:
    """
    Seleciona determinísticamente (`SEED = 19372`) 40 clusters `TEMATICO` estratificados por
    tamanho (`15` pequenos 2–4, `15` médios 5–15, `10` grandes 16–50) com até 5 `dsc_assunto`
    representativos para o formulário HTML cego A/B (Exp. 4B da Sprint 3).
    """
    rng = random.Random(SEED)
    estratos = [
        ('pequeno_2_4', [c for c in rotulos_ativos if 2 <= c['tamanho'] <= 4], 15),
        ('medio_5_15', [c for c in rotulos_ativos if 5 <= c['tamanho'] <= 15], 15),
        ('grande_16_50', [c for c in rotulos_ativos if 16 <= c['tamanho'] <= 50], 10),
    ]
    amostra: list[dict] = []
    for nome_estrato, lista, qtd in estratos:
        escolhidos = rng.sample(lista, min(qtd, len(lista)))
        for c in sorted(escolhidos, key=lambda x: (-x['tamanho'], x['cluster_idx'])):
            membros = c['membros']
            amostra_membros = membros if len(membros) <= 5 else sorted(rng.sample(membros, 5))
            amostra.append(
                {
                    'estrato': nome_estrato,
                    'cluster_idx': c['cluster_idx'],
                    'tamanho': c['tamanho'],
                    'titulo_v1': c['titulo_v1'],
                    'titulo_v21': c['titulo_v21'],
                    'origem_v21': c['origem_v21'],
                    'exemplos_assunto': [
                        {'id': rid, 'ano': reg_por_id[rid]['ano_requerimento'], 'dsc_assunto': reg_por_id[rid]['dsc_assunto']}
                        for rid in amostra_membros
                    ],
                }
            )
    return amostra


def gerar_relatorio_degrau4_md(resultados: dict, out_md: Path) -> None:
    """Formata o relatório Markdown completo do Degrau 4 com tabelas de viés DF, v1 vs. v2.1 e estabilidade."""
    vdf = resultados['vies_df_populacao_vs_acervo']
    comp = resultados['comparacao_v1_vs_v21']
    est = resultados['estabilidade_temporal']

    linhas = [
        '# Relatório — Sprint 2 · Degrau 4 (Rotulagem Automática `v1` → `v2.1` + Estabilidade)',
        '',
        f'- **Gerado em (UTC):** `{resultados["gerado_em_utc"]}`',
        f'- **Clusters avaliados:** `{comp["n_clusters_ativos"]}` ativos (`TEMATICO`) + `{comp["n_clusters_estourados"]}` estourados (`TEMATICO_ESTOURADO`)',
        '',
        '## 1. Viés de Frequência Documental (`população colapsada` vs. `acervo inteiro`)',
        f'- `N` acervo inteiro = `{vdf["n_acervo_inteiro"]}` vs. `|P|` população colapsada = `{vdf["n_populacao_colapsada"]}`',
        f'- **Clusters `v1` que mudaram de título após corrigir o DF:** `{vdf["clusters_v1_alterados_pela_correcao_df"]}` (`{vdf["clusters_v1_alterados_pct"]}%`)',
        '',
        '| Termo | `df` Acervo Inteiro | `df` População Colapsada | Razão Freq. Relativa | IDF Correto | IDF Enviesado | Inflação IDF |',
        '| :--- | :---: | :---: | :---: | :---: | :---: | :---: |',
    ]
    for t in vdf['top_15_termos_distorcidos'][:10]:
        linhas.append(
            f'| `{t["termo"]}` | `{t["df_acervo_inteiro"]}` | `{t["df_populacao_colapsada"]}` | '
            f'**`{t["razao_frequencia_relativa"]}×`** | `{t["idf_acervo_inteiro"]}` | `{t["idf_populacao_colapsada"]}` | `+{t["inflacao_idf_pct"]}%` |'
        )

    linhas += [
        '',
        '## 2. Comparação Automática `v1` (Unigrama) vs. `v2.1` (N-gramas `2–6` + POS `spaCy`)',
        f'- **Tempo fit global TF-IDF (`20.166` docs):** `{comp["tempo_fit_v21_segundos"]} s` · **Rotulagem de todos os `{comp["n_clusters_ativos"] + comp["n_clusters_estourados"]}` clusters:** `{comp["tempo_rotulagem_v21_segundos"]} s`',
        f'- **Comprimento médio (chars):** `v1 = {comp["media_chars_v1"]}` vs. `v2.1 = {comp["media_chars_v21"]}`',
        f'- **Origem dos rótulos `v2.1` nos clusters ativos:** `{comp["origens_v21_ativos"]}`',
        '',
        '### Exemplos Pareados (Maiores Clusters Ativos + Estourados)',
        '| Tipo | Tam | Título `v1` (unigrama `·`) | Título `v2.1` (n-gramas `2–6` + POS) |',
        '| :--- | :---: | :--- | :--- |',
    ]
    for ex in comp['exemplos_pareados_destaque']:
        linhas.append(f'| `{ex["tipo"]}` | `{ex["tamanho"]}` | `{ex["titulo_v1"]}` | **`{ex["titulo_v21"]}`** |')

    linhas += [
        '',
        '## 3. Estabilidade Temporal (Perturbação de 1 Membro na Borda em 20% dos Clusters `>= 4`)',
        f'- **Clusters perturbados:** `{est["n_clusters_perturbados_borda"]}` (de `{est["n_clusters_elegiveis_tam_ge_4"]}` elegíveis)',
        f'- **Oscilação SEM suavização:** `{est["oscilaram_sem_suavizacao"]}` (`{est["taxa_oscilacao_sem_suav_pct"]}%`)',
        f'- **Oscilação COM suavização temporal (`v2`):** `{est["oscilaram_com_suavizacao"]}` (`{est["taxa_oscilacao_com_suav_pct"]}%`)',
        f'- **Redução do efeito "pisca-pisca":** **`-{est["reducao_pisca_pisca_pct"]}%`**',
    ]
    out_md.write_text('\n'.join(linhas) + '\n', encoding='utf-8')


def main() -> None:
    """Orquestra o Degrau 4 completo (viés DF, rotulagem v1 vs v2.1, estabilidade temporal e amostra 40 clusters)."""
    print('[1/5] Carregando snapshot e clusters do Degrau 3...')
    reg_por_id, c_data = carregar_dados()
    clusters_ativos = c_data['clusters_ativos']
    clusters_estourados = c_data['clusters_estourados']
    tokens_por_id = {rid: tokens_jaccard(r['dsc_assunto']) for rid, r in reg_por_id.items()}

    # População reduzida (reconstruída dos IDs presentes no Degrau 3 via exp2)
    deg3 = json.loads((OUT_DIR / 'degrau3_resultados.json').read_text(encoding='utf-8'))
    # Para quantificar DF da população exata, usamos os representantes + fora de família reconstruídos
    # de forma determinística pelo mesmo conjunto de assuntos:
    from collections import defaultdict as dd

    re_dig = re.compile(r'\d+')
    esq_map: dict[str, list[int]] = dd(list)
    dest_map: dict[str, set[int]] = dd(set)
    for rid, r in reg_por_id.items():
        t = unicodedata.normalize('NFKD', (r['dsc_assunto'] or '').lower())
        t = ''.join(c for c in t if not unicodedata.combining(c))
        t = RE_ESPACOS.sub(' ', RE_NAO_PALAVRA.sub(' ', t)).strip()
        toks = [x for x in re_dig.sub('', t).split() if x][:15]
        if toks:
            import hashlib

            h = hashlib.sha1(' '.join(toks).encode('utf-8')).hexdigest()
            esq_map[h].append(rid)
            if r['siorg_orgao_destinatario'] != '':
                dest_map[h].add(int(r['siorg_orgao_destinatario']))
    membros_fam, reps_fam = set(), set()
    for h, ids_g in esq_map.items():
        if len(ids_g) < 2:
            continue
        ids_ord = sorted(ids_g)
        if len(ids_ord) > 100:
            ids_ord = sorted(random.Random(SEED).sample(ids_ord, 50))
        vals = sorted(
            jaccard_sets(tokens_por_id[ids_ord[i]], tokens_por_id[ids_ord[j]])
            for i in range(len(ids_ord))
            for j in range(i + 1, len(ids_ord))
        )
        med = vals[len(vals) // 2] if len(vals) % 2 else 0.5 * (vals[len(vals) // 2 - 1] + vals[len(vals) // 2])
        p05 = vals[max(0, int(0.05 * (len(vals) - 1)))]
        if not (p05 < 0.40 and med < 0.75) and len(dest_map[h]) < 5:
            membros_fam.update(ids_g)
            reps_fam.add(min(ids_g))
    pop_ids = reps_fam | (set(reg_por_id.keys()) - membros_fam)

    print(f'[2/5] Quantificando viés de DF (população={len(pop_ids)} vs. acervo={len(reg_por_id)})...')
    vies_df, df_full, n_full = quantificar_vies_df(reg_por_id, pop_ids, clusters_ativos, tokens_por_id)

    print('[3/5] Ajustando RotuladorV21 global (TF-IDF n-gramas 2–6 + spaCy POS)...')
    rotulador = RotuladorV21()
    t_fit = rotulador.fit([r['dsc_assunto'] for r in reg_por_id.values()])
    print(f'      Fit global concluído em {t_fit:.2f}s (vocabulário: {len(rotulador.nomes_features)} n-gramas)')

    print(f'[4/5] Rotulando {len(clusters_ativos)} clusters ativos + {len(clusters_estourados)} estourados (v1 vs v2.1)...')
    t0_rot = perf_counter()
    rotulos_ativos = []
    origens_counter: Counter = Counter()
    for idx_c, membros in enumerate(clusters_ativos):
        t_v1 = gerar_rotulo_v1(membros, tokens_por_id, df_full, n_full)
        t_v21, origem = rotulador.gerar_rotulo([reg_por_id[rid]['dsc_assunto'] for rid in membros])
        origens_counter[origem] += 1
        rotulos_ativos.append(
            {
                'cluster_idx': idx_c,
                'tipo': 'TEMATICO',
                'tamanho': len(membros),
                'membros': membros,
                'titulo_v1': t_v1,
                'titulo_v21': t_v21,
                'origem_v21': origem,
            }
        )

    rotulos_estourados = []
    for idx_e, membros in enumerate(clusters_estourados):
        t_v1 = gerar_rotulo_v1(membros, tokens_por_id, df_full, n_full)
        t_v21, origem = rotulador.gerar_rotulo([reg_por_id[rid]['dsc_assunto'] for rid in membros])
        rotulos_estourados.append(
            {
                'cluster_idx': idx_e,
                'tipo': 'TEMATICO_ESTOURADO',
                'tamanho': len(membros),
                'membros': membros,
                'titulo_v1': t_v1,
                'titulo_v21': t_v21,
                'origem_v21': origem,
            }
        )
    t_rot = perf_counter() - t0_rot
    print(f'      Rotulagem concluída em {t_rot:.2f}s · origens={dict(origens_counter)}')

    print('[5/5] Medindo estabilidade temporal e congelando amostra dos 40 clusters (Sprint 3)...')
    estabilidade = medir_estabilidade_temporal(
        clusters_ativos, [c['titulo_v21'] for c in rotulos_ativos], reg_por_id, rotulador
    )
    amostra_40 = amostrar_40_clusters_sprint3(rotulos_ativos, reg_por_id)

    destaques = [
        {'tipo': c['tipo'], 'tamanho': c['tamanho'], 'titulo_v1': c['titulo_v1'], 'titulo_v21': c['titulo_v21']}
        for c in (rotulos_estourados + rotulos_ativos[:10])
    ]
    resultados = {
        'gerado_em_utc': datetime.now(timezone.utc).isoformat(),
        'seed': SEED,
        'vies_df_populacao_vs_acervo': vies_df,
        'comparacao_v1_vs_v21': {
            'n_clusters_ativos': len(rotulos_ativos),
            'n_clusters_estourados': len(rotulos_estourados),
            'vocabulario_ngramas_global': int(len(rotulador.nomes_features)),
            'tempo_fit_v21_segundos': round(t_fit, 2),
            'tempo_rotulagem_v21_segundos': round(t_rot, 2),
            'media_chars_v1': round(float(np.mean([len(c['titulo_v1']) for c in rotulos_ativos])), 1),
            'media_chars_v21': round(float(np.mean([len(c['titulo_v21']) for c in rotulos_ativos])), 1),
            'origens_v21_ativos': dict(origens_counter),
            'exemplos_pareados_destaque': destaques,
        },
        'estabilidade_temporal': estabilidade,
        'amostra_sprint3_n': len(amostra_40),
    }

    (OUT_DIR / 'degrau4_resultados.json').write_text(
        json.dumps(resultados, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    (OUT_DIR / 'rotulos_tematico_v1_vs_v21.json').write_text(
        json.dumps({'ativos': rotulos_ativos, 'estourados': rotulos_estourados}, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    (OUT_DIR / 'sprint3_rotulagem_40_clusters.json').write_text(
        json.dumps(amostra_40, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    gerar_relatorio_degrau4_md(resultados, OUT_DIR / 'degrau4_relatorio.md')
    print('Concluído! Relatório salvo em:', OUT_DIR / 'degrau4_relatorio.md')


if __name__ == '__main__':
    main()
