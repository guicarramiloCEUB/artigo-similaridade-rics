#!/usr/bin/env python3
"""
Sprint 2 — Degrau 3: Decomposição Taxonômica Linear O(N) (Exp. 2), Ablação Fatorial do
Grafo Temático N-N + Curva do "Penhasco do RRF" (Exp. 3) e Benchmark `OVERFETCH = 4`
vs. `id = ANY(...)` no PostgreSQL (Exp. 5C).

100% autocontido no `.venv` de `artigo-similaridade-rics` (sem importar código de `infoco`),
reproduzindo fielmente as regras puras de `nlp_familias.py` e `cmd_gerar_grupos_similares.py`
sobre o snapshot congelado (`N = 20.166`, `SEED = 19372`) e o cache real `bm25_paradedb_top80.jsonl.gz`.

Entregas gravadas em `sprint_2_experimentos_automaticos/resultados/`:
  - `degrau3_resultados.json`      (Exp. 2 + todas as ablações Exp. 3 + Exp. 5C OVERFETCH)
  - `degrau3_relatorio.md`         (tabelas prontas para análise e artigo)
  - `clusters_tematico_v2.json`    (clusters ativos e estourados — entrada do Degrau 4)
  - `sprint3_colisao_formula.json` (grupos COLISAO_FORMULA congelados para adjudicação)
  - `sprint3_pares_tematicos_100.json` (100 pares estratificados em 5 faixas para Exp. 4A)

Uso:
  cd /home/guicarramilo/git/artigo-similaridade-rics
  .venv/bin/python sprint_2_experimentos_automaticos/scripts/04_degrau3_decomposicao_e_grafo_nn.py
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import re
import statistics
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import networkx as nx
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = Path('/home/guicarramilo/git/infoco/backend')
DADOS_S1_DIR = ROOT_DIR / 'sprint_1_snapshot_e_baselines' / 'dados'
OUT_DIR = Path(__file__).resolve().parents[1] / 'resultados'

SEED = 19372
TOKENS_ESQUELETO = 15
TAMANHO_MINIMO_TOKEN = 3
JACCARD_P05_COLISAO = 0.40
JACCARD_MEDIANO_COLISAO = 0.75
DEST_MINIMO_COESAO = 5
MEMBROS_MAX_EXAUSTIVO = 100
TAMANHO_AMOSTRA_JACCARD = 50

TOP_K = 20
K_RRF = 60
PISO_RRF_PROD = 0.02
PISO_COSSENO_PROD = 0.90
TAMANHO_MAX_GRUPO = 50
N_PARES_ADJUDICACAO = 100
N_CONSULTAS_OVERFETCH = 100

RE_NAO_PALAVRA = re.compile(r'[^\w\s]', re.UNICODE)
RE_DIGITOS = re.compile(r'\d+')
RE_ESPACOS = re.compile(r'\s+')


@dataclass
class GrupoEsqueleto:
    """Estrutura de agrupamento linear O(N) por esqueleto de assunto (espelha `nlp_familias.Grupo`)."""

    esqueleto: str
    ids: list[int] = field(default_factory=list)
    destinatarios: set[int] = field(default_factory=set)
    anos: list[int] = field(default_factory=list)
    jaccard_mediano: float = 0.0
    jaccard_p05: float = 0.0
    classificacao: str = ''

    @property
    def tamanho(self) -> int:
        """Retorna o número de RICs no grupo de esqueleto."""
        return len(self.ids)

    @property
    def representante(self) -> int:
        """Retorna o representante determinístico do grupo (menor ID)."""
        return min(self.ids)


class UniaoBusca:
    """Estrutura Union-Find com compressão de caminho para clusterização por componentes conexos."""

    def __init__(self, elementos: set[int]):
        """Inicializa cada nó como seu próprio pai."""
        self.pai = {e: e for e in elementos}

    def encontrar(self, x: int) -> int:
        """Localiza a raiz do componente conexo de `x` aplicando compressão de caminho."""
        raiz = x
        while self.pai[raiz] != raiz:
            raiz = self.pai[raiz]
        while self.pai[x] != raiz:
            self.pai[x], x = raiz, self.pai[x]
        return raiz

    def unir(self, a: int, b: int) -> None:
        """Une os componentes conexos de `a` e `b`."""
        ra, rb = self.encontrar(a), self.encontrar(b)
        if ra != rb:
            self.pai[ra] = rb


def carregar_snapshot(dados_dir: Path) -> tuple[list[dict], np.ndarray, dict[int, int]]:
    """Carrega `snapshot_rics.jsonl` e `ids.npy`, validando alinhamento 1-para-1."""
    ids = np.load(dados_dir / 'ids.npy')
    registros = []
    with (dados_dir / 'snapshot_rics.jsonl').open('r', encoding='utf-8') as f:
        for linha in f:
            registros.append(json.loads(linha))
    if len(registros) != len(ids):
        raise RuntimeError('Desalinhamento entre snapshot_rics.jsonl e ids.npy')
    return registros, ids, {int(rid): i for i, rid in enumerate(ids)}


def normalizar_l2(matriz: np.ndarray) -> np.ndarray:
    """Normaliza cada vetor linha em L2 (`float32`) para cálculo exato de cosseno por produto escalar."""
    normas = np.linalg.norm(matriz, axis=1, keepdims=True)
    return (matriz / np.where(normas == 0, 1.0, normas)).astype(np.float32)


def carregar_bm25_top80(dados_dir: Path) -> dict[int, list[int]]:
    """
    Carrega `bm25_paradedb_top80.jsonl.gz` (output real do ParadeDB) retornando para cada
    RIC a lista ordenada de IDs candidatos (`top-80` = `top_k=20 * OVERFETCH=4`).
    """
    mapa: dict[int, list[int]] = {}
    with gzip.open(dados_dir / 'bm25_paradedb_top80.jsonl.gz', 'rt', encoding='utf-8') as f:
        for linha in f:
            item = json.loads(linha)
            mapa[int(item['id'])] = [int(cid) for cid, _ in item['hits']]
    return mapa


def normalizar_texto_esqueleto(texto: str) -> str:
    """Remove acentos (NFKD), converte para minúsculas, substitui não-palavras por espaço e colapsa espaços."""
    t = unicodedata.normalize('NFKD', (texto or '').lower())
    t = ''.join(c for c in t if not unicodedata.combining(c))
    return RE_ESPACOS.sub(' ', RE_NAO_PALAVRA.sub(' ', t)).strip()


def calcular_esqueleto(assunto: str) -> str | None:
    r"""
    Gera o hash SHA-1 dos 15 primeiros tokens de `dsc_assunto` sem dígitos (`\d+`),
    espelhando exatamente `nlp_familias.calcular_esqueleto`.
    """
    normalizado = RE_DIGITOS.sub('', normalizar_texto_esqueleto(assunto))
    tokens = [t for t in normalizado.split() if t][:TOKENS_ESQUELETO]
    if not tokens:
        return None
    return hashlib.sha1(' '.join(tokens).encode('utf-8')).hexdigest()


def tokens_jaccard(assunto: str) -> frozenset[str]:
    """Extrai o conjunto de tokens normalizados com comprimento >= 3 de `dsc_assunto`."""
    return frozenset(t for t in normalizar_texto_esqueleto(assunto).split() if len(t) >= TAMANHO_MINIMO_TOKEN)


def jaccard_sets(a: frozenset[str], b: frozenset[str]) -> float:
    """Calcula o coeficiente de Jaccard entre dois conjuntos de tokens."""
    if not a and not b:
        return 1.0
    uniao = len(a | b)
    return len(a & b) / uniao if uniao else 0.0


def executar_decomposicao_taxonomica(registros: list[dict]) -> tuple[dict, list[GrupoEsqueleto], set[int]]:
    """
    Executa o Experimento 2 (Etapa 4 — Decomposição Taxonômica Linear O(N)) sobre o snapshot.

    Etapas:
      1. Passagem única O(N) agrupando RICs por hash de esqueleto de `dsc_assunto`.
      2. Cálculo determinístico de `jaccard_mediano` e `jaccard_p05` (`SEED = 19372`).
      3. Classificação em `COLISAO_FORMULA`, `SERIE_COESAO` (>=5 destinatários) e `FAMILIA`.
      4. Construção da população reduzida para o grafo N-N: representantes de `FAMILIA` ∪
         RICs fora de `FAMILIA` (`SERIE_COESAO` e `COLISAO_FORMULA` permanecem individuais).

    Retorno:
      Tupla `(resumo_exp2, lista_grupos, populacao_reduzida_ids)`.
    """
    t0 = perf_counter()
    por_esqueleto: dict[str, GrupoEsqueleto] = {}
    textos_tok: dict[int, frozenset[str]] = {}

    for r in registros:
        rid = int(r['id'])
        assunto = r['dsc_assunto']
        esq = calcular_esqueleto(assunto)
        if not esq:
            continue
        g = por_esqueleto.setdefault(esq, GrupoEsqueleto(esqueleto=esq))
        g.ids.append(rid)
        if r['siorg_orgao_destinatario'] != '':
            g.destinatarios.add(int(r['siorg_orgao_destinatario']))
        g.anos.append(int(r['ano_requerimento']))
        textos_tok[rid] = tokens_jaccard(assunto)

    grupos = [g for g in por_esqueleto.values() if g.tamanho >= 2]
    for g in grupos:
        ids_ord = sorted(g.ids)
        if len(ids_ord) > MEMBROS_MAX_EXAUSTIVO:
            ids_ord = sorted(random.Random(SEED).sample(ids_ord, TAMANHO_AMOSTRA_JACCARD))
        vals = [jaccard_sets(textos_tok[ids_ord[i]], textos_tok[ids_ord[j]]) for i in range(len(ids_ord)) for j in range(i + 1, len(ids_ord))]
        if vals:
            vals.sort()
            g.jaccard_mediano = statistics.median(vals)
            g.jaccard_p05 = vals[max(0, int(0.05 * (len(vals) - 1)))]
        if g.jaccard_p05 < JACCARD_P05_COLISAO and g.jaccard_mediano < JACCARD_MEDIANO_COLISAO:
            g.classificacao = 'COLISAO_FORMULA'
        elif len(g.destinatarios) >= DEST_MINIMO_COESAO:
            g.classificacao = 'SERIE_COESAO'
        else:
            g.classificacao = 'FAMILIA'

    elapsed = perf_counter() - t0

    todos_ids = {int(r['id']) for r in registros}
    membros_familia: set[int] = set()
    reps_familia: set[int] = set()
    for g in grupos:
        if g.classificacao == 'FAMILIA':
            membros_familia.update(g.ids)
            reps_familia.add(g.representante)
    populacao_reduzida = reps_familia | (todos_ids - membros_familia)

    def estat_classe(classe: str) -> dict:
        """Resume contagem, vínculos e quartis de tamanho para uma classe taxonômica."""
        gs = [g for g in grupos if g.classificacao == classe]
        tams = sorted(g.tamanho for g in gs)
        if not tams:
            return {'qtd_grupos': 0, 'total_vinculos': 0}
        return {
            'qtd_grupos': len(tams),
            'total_vinculos': sum(tams),
            'min': tams[0],
            'mediana': round(float(statistics.median(tams)), 1),
            'p90': int(tams[max(0, int(0.90 * (len(tams) - 1)))]),
            'max': tams[-1],
        }

    nos_reduzidos = len(todos_ids) - len(populacao_reduzida)
    resumo = {
        'tempo_execucao_segundos': round(elapsed, 3),
        'n_snapshot': len(todos_ids),
        'n_populacao_reduzida': len(populacao_reduzida),
        'nos_colapsados': nos_reduzidos,
        'reducao_nos_pct': round(100.0 * nos_reduzidos / len(todos_ids), 2),
        'por_classe': {
            'FAMILIA': estat_classe('FAMILIA'),
            'SERIE_COESAO': estat_classe('SERIE_COESAO'),
            'COLISAO_FORMULA': estat_classe('COLISAO_FORMULA'),
        },
    }
    return resumo, grupos, populacao_reduzida


def calcular_top_k_denso_populacao(
    populacao_ids: set[int],
    id_to_idx: dict[int, int],
    emb_norm: np.ndarray,
    top_k: int = TOP_K,
    batch_size: int = 512,
) -> dict[int, list[int]]:
    """
    Computa exatamente os `top_k` vizinhos densos mais próximos dentro de `populacao_ids`
    usando multiplicação matricial em blocos (`float32`), sem erro de aproximação ANN.

    Retorno:
      Mapa `{rid: [vizinho_1, ..., vizinho_k]}` ordenado por cosseno decrescente.
    """
    pop_sorted = sorted(populacao_ids)
    pop_idxs = np.asarray([id_to_idx[rid] for rid in pop_sorted], dtype=np.int32)
    mat_pop = emb_norm[pop_idxs]  # shape (M, 768)
    pop_arr = np.asarray(pop_sorted, dtype=np.int64)
    m = len(pop_sorted)

    vizinhos: dict[int, list[int]] = {}
    for start in range(0, m, batch_size):
        end = min(start + batch_size, m)
        sims = mat_pop[start:end] @ mat_pop.T  # shape (B, M)
        for local_i in range(end - start):
            global_i = start + local_i
            row = sims[local_i]
            row[global_i] = -2.0
            k_eff = min(top_k, m - 1)
            part = np.argpartition(-row, k_eff)[:k_eff]
            # Ordenação determinística (-cosseno, id crescente)
            part_sorted = sorted(part.tolist(), key=lambda j: (-float(row[j]), int(pop_arr[j])))
            vizinhos[int(pop_arr[global_i])] = [int(pop_arr[j]) for j in part_sorted]
    return vizinhos


def rodar_uma_configuracao_nn(
    populacao_ids: set[int],
    denso_por_no: dict[int, list[int]],
    bm25_por_no: dict[int, list[int]],
    id_to_idx: dict[int, int],
    emb_norm: np.ndarray,
    *,
    candidatos: str,
    aresta: str,
    piso_rrf: float,
    piso_cosseno: float,
    algoritmo: str,
    tamanho_max_grupo: int = TAMANHO_MAX_GRUPO,
) -> tuple[dict, list[set[int]], list[set[int]], dict[tuple[int, int], dict]]:
    """
    Executa uma célula da matriz fatorial do Experimento 3 (RRF direcional → simetrização
    de aresta → piso de cosseno exato → clusterização Louvain ou Componentes Conexos →
    disjuntor de tamanho `<= 50`).

    Retorno:
      Tupla `(metricas_resumo, clusters_ativos, clusters_estourados, arestas_finais)`.
    """
    t0 = perf_counter()
    # 1. RRF direcional
    rrf_dir: dict[tuple[int, int], float] = {}
    for a in populacao_ids:
        pont: dict[int, float] = defaultdict(float)
        if candidatos in ('denso', 'uniao'):
            for pos, b in enumerate(denso_por_no.get(a, []), start=1):
                pont[b] += 1.0 / (K_RRF + pos)
        if candidatos in ('bm25', 'uniao'):
            for pos, b in enumerate(bm25_por_no.get(a, []), start=1):
                pont[b] += 1.0 / (K_RRF + pos)
        for b, sc in pont.items():
            rrf_dir[(a, b)] = sc

    # 2. Arestas por piso_rrf
    pares_vistos = {(a, b) if a < b else (b, a) for a, b in rrf_dir if a != b}
    arestas_rrf: dict[tuple[int, int], float] = {}
    for a, b in pares_vistos:
        r_ab = rrf_dir.get((a, b), 0.0)
        r_ba = rrf_dir.get((b, a), 0.0)
        peso = min(r_ab, r_ba) if aresta == 'mutua' else max(r_ab, r_ba)
        if peso >= piso_rrf:
            arestas_rrf[(a, b)] = peso

    # 3. Piso de cosseno exato
    arestas: dict[tuple[int, int], dict] = {}
    if arestas_rrf:
        pares_ord = sorted(arestas_rrf.keys())
        ia = np.asarray([id_to_idx[a] for a, _ in pares_ord], dtype=np.int32)
        ib = np.asarray([id_to_idx[b] for _, b in pares_ord], dtype=np.int32)
        cossenos = np.sum(emb_norm[ia] * emb_norm[ib], axis=1)
        for (a, b), cos in zip(pares_ord, cossenos.tolist()):
            if cos >= piso_cosseno:
                arestas[(a, b)] = {'rrf': arestas_rrf[(a, b)], 'cosseno': round(float(cos), 6)}

    # 4. Clusterização
    if algoritmo == 'componentes':
        uf = UniaoBusca(populacao_ids)
        for a, b in arestas:
            uf.unir(a, b)
        agrupado: dict[int, set[int]] = defaultdict(set)
        for rid in populacao_ids:
            agrupado[uf.encontrar(rid)].add(rid)
        brutos = [m for m in agrupado.values() if len(m) >= 2]
    else:
        grafo = nx.Graph()
        grafo.add_nodes_from(sorted(populacao_ids))
        for (a, b), dados in sorted(arestas.items()):
            grafo.add_edge(a, b, weight=dados['rrf'])
        coms = nx.community.louvain_communities(grafo, weight='weight', seed=SEED)
        brutos = [set(c) for c in coms if len(c) >= 2]

    ativos = sorted([c for c in brutos if len(c) <= tamanho_max_grupo], key=lambda c: (-len(c), min(c)))
    estourados = sorted([c for c in brutos if len(c) > tamanho_max_grupo], key=lambda c: (-len(c), min(c)))
    elapsed = perf_counter() - t0

    tams_ativos = sorted(len(c) for c in ativos)
    tams_brutos = sorted(len(c) for c in brutos)
    nos_ativos = sum(tams_ativos)
    nos_estourados = sum(len(c) for c in estourados)
    metricas = {
        'n_nos_populacao': len(populacao_ids),
        'n_arestas_pos_rrf': len(arestas_rrf),
        'n_arestas_finais': len(arestas),
        'n_clusters_ativos': len(ativos),
        'nos_cobertos_ativos': nos_ativos,
        'cobertura_ativos_pct': round(100.0 * nos_ativos / len(populacao_ids), 2),
        'mediana_ativos': round(float(statistics.median(tams_ativos)), 1) if tams_ativos else 0.0,
        'p90_ativos': int(tams_ativos[max(0, int(0.90 * (len(tams_ativos) - 1)))]) if tams_ativos else 0,
        'max_ativo': tams_ativos[-1] if tams_ativos else 0,
        'n_estourados': len(estourados),
        'nos_estourados': nos_estourados,
        'tamanhos_estourados': [len(c) for c in estourados],
        'maior_componente_bruto': tams_brutos[-1] if tams_brutos else 0,
        'tempo_segundos': round(elapsed, 3),
    }
    return metricas, ativos, estourados, arestas


def congelar_amostras_sprint3(
    grupos_etapa4: list[GrupoEsqueleto],
    clusters_ativos: list[set[int]],
    arestas_prod: dict[tuple[int, int], dict],
    reg_por_id: dict[int, dict],
    id_to_idx: dict[int, int],
    emb_assunto_norm: np.ndarray,
) -> tuple[list[dict], list[dict]]:
    """
    Prepara e congela (`SEED = 19372`) duas amostras oficiais para a Sprint 3 (avaliação cega):
      1. Todos os grupos `COLISAO_FORMULA` da Etapa 4 (com até 10 ementas amostradas em grupos >10).
      2. `100` pares intra-cluster extraídos dos clusters `TEMATICO` ativos (`<= 50`),
         estratificados em `5` faixas iguais de cosseno (`20` pares por faixa).
    """
    colisoes_out: list[dict] = []
    for idx_g, g in enumerate(
        sorted([x for x in grupos_etapa4 if x.classificacao == 'COLISAO_FORMULA'], key=lambda x: (-x.tamanho, x.representante)),
        start=1,
    ):
        membros = sorted(g.ids)
        amostrados = sorted(random.Random(SEED).sample(membros, 10)) if len(membros) > 10 else membros
        colisoes_out.append(
            {
                'ordem': idx_g,
                'esqueleto': g.esqueleto,
                'tamanho': g.tamanho,
                'destinatarios_distintos': len(g.destinatarios),
                'jaccard_mediano': round(g.jaccard_mediano, 4),
                'jaccard_p05': round(g.jaccard_p05, 4),
                'membros_amostrados': [
                    {'id': rid, 'ano': reg_por_id[rid]['ano_requerimento'], 'dsc_ementa': reg_por_id[rid]['dsc_ementa']}
                    for rid in amostrados
                ],
            }
        )

    pares_todos: list[dict] = []
    for cid_cluster, cluster in enumerate(clusters_ativos):
        membros = sorted(cluster)
        for i in range(len(membros)):
            for j in range(i + 1, len(membros)):
                a, b = membros[i], membros[j]
                cos = float(emb_assunto_norm[id_to_idx[a]] @ emb_assunto_norm[id_to_idx[b]])
                pares_todos.append(
                    {
                        'cluster_idx': cid_cluster,
                        'cluster_tamanho': len(membros),
                        'id_a': a,
                        'id_b': b,
                        'cosseno_assunto': round(cos, 6),
                        'eh_aresta_direta': (a, b) in arestas_prod,
                        'rrf_aresta': round(arestas_prod[(a, b)]['rrf'], 6) if (a, b) in arestas_prod else None,
                    }
                )

    pares_todos.sort(key=lambda p: (-p['cosseno_assunto'], p['id_a'], p['id_b']))
    faixas = 5
    por_faixa = N_PARES_ADJUDICACAO // faixas
    tam_faixa = len(pares_todos) / faixas
    amostra_100: list[dict] = []
    rng = random.Random(SEED)
    for f_idx in range(faixas):
        ini, fim = int(f_idx * tam_faixa), int((f_idx + 1) * tam_faixa)
        bloco = pares_todos[ini:fim]
        escolhidos = rng.sample(bloco, min(por_faixa, len(bloco)))
        for p in sorted(escolhidos, key=lambda x: (-x['cosseno_assunto'], x['id_a'], x['id_b'])):
            amostra_100.append({**p, 'faixa_cosseno': f_idx + 1})

    return colisoes_out, amostra_100


def carregar_config_postgres() -> dict[str, str]:
    """Carrega credenciais somente-leitura do PostgreSQL via `.env` local ou fallback do `infoco`."""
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


def benchmark_overfetch_vs_idin(populacao_ids: set[int], reg_por_id: dict[int, dict]) -> dict:
    """
    Exp. 5C — Compara em `100` nós da população (`SEED = 19372`, somente-leitura no Postgres)
    o custo real de filtrar `id = ANY(populacao_ids)` dentro da query ParadeDB vs. usar
    `OVERFETCH = 4` (`LIMIT 80`) com filtro O(1) em Python sobre `set`.
    """
    import psycopg

    elegiveis = sorted(rid for rid in populacao_ids if reg_por_id[rid]['keywords_ementa'])
    amostra_ids = random.Random(SEED).sample(elegiveis, min(N_CONSULTAS_OVERFETCH, len(elegiveis)))
    pop_lista = sorted(populacao_ids)

    sql_idin = """
        SELECT id
        FROM api_requerimento
        WHERE flg_ativo = TRUE AND id <> %s AND id = ANY(%s)
          AND keywords_ementa ||| %s
        ORDER BY paradedb.score(id) DESC
        LIMIT 20
    """
    sql_overfetch = """
        SELECT id
        FROM api_requerimento
        WHERE flg_ativo = TRUE AND id <> %s
          AND keywords_ementa ||| %s
        ORDER BY paradedb.score(id) DESC
        LIMIT 80
    """

    cfg = carregar_config_postgres()
    t_idin_ms, t_over_ms = [], []
    with psycopg.connect(**cfg) as conn:
        conn.read_only = True
        with conn.cursor() as cur:
            for rid in amostra_ids[:5]:
                kw = reg_por_id[rid]['keywords_ementa']
                cur.execute(sql_overfetch, (rid, kw))
                cur.fetchall()

            for rid in amostra_ids:
                kw = reg_por_id[rid]['keywords_ementa']
                t0 = perf_counter()
                cur.execute(sql_idin, (rid, pop_lista, kw))
                _ = cur.fetchall()
                t_idin_ms.append((perf_counter() - t0) * 1000.0)

                t1 = perf_counter()
                cur.execute(sql_overfetch, (rid, kw))
                _ = [int(r[0]) for r in cur.fetchall() if int(r[0]) in populacao_ids][:20]
                t_over_ms.append((perf_counter() - t1) * 1000.0)

    a_in = np.asarray(t_idin_ms, dtype=np.float64)
    a_ov = np.asarray(t_over_ms, dtype=np.float64)
    return {
        'n_nos': len(amostra_ids),
        'tamanho_array_populacao': len(pop_lista),
        'idin_sql': {
            'media_ms': round(float(np.mean(a_in)), 2),
            'p50_ms': round(float(np.percentile(a_in, 50)), 2),
            'p95_ms': round(float(np.percentile(a_in, 95)), 2),
        },
        'overfetch4_python': {
            'media_ms': round(float(np.mean(a_ov)), 2),
            'p50_ms': round(float(np.percentile(a_ov, 50)), 2),
            'p95_ms': round(float(np.percentile(a_ov, 95)), 2),
        },
        'speedup_p50': round(float(np.percentile(a_in, 50) / np.percentile(a_ov, 50)), 1),
    }


def gerar_relatorio_degrau3_md(resultados: dict, out_md: Path) -> None:
    """Formata todas as tabelas do Degrau 3 (Exp. 2, Exp. 3 e Exp. 5C OVERFETCH) em Markdown."""
    e2 = resultados['exp2_decomposicao_taxonomica']
    e3 = resultados['exp3_ablacao_grafo_nn']
    ov = resultados.get('exp5c_overfetch')

    linhas = [
        '# Relatório — Sprint 2 · Degrau 3 (Decomposição Linear O(N) + Grafo Temático N-N)',
        '',
        f'- **Gerado em (UTC):** `{resultados["gerado_em_utc"]}`',
        f'- **Snapshot:** `N = {e2["n_snapshot"]}` · `SEED = {SEED}`',
        '',
        '## 1. Exp. 2 — Decomposição Taxonômica Linear $O(N)$ (`dsc_assunto`, 15 tokens s/ dígitos)',
        f'- **Tempo total:** `{e2["tempo_execucao_segundos"]} s` · **Redução para o grafo N-N:** `{e2["n_snapshot"]}` → **`{e2["n_populacao_reduzida"]}` nós** (`-{e2["nos_colapsados"]}` nós, **`-{e2["reducao_nos_pct"]}%`**)',
        '',
        '| Classe | Grupos | Vínculos | Mín | Mediana | `p90` | Máx |',
        '| :--- | :---: | :---: | :---: | :---: | :---: | :---: |',
    ]
    for cl in ('FAMILIA', 'SERIE_COESAO', 'COLISAO_FORMULA'):
        d = e2['por_classe'][cl]
        linhas.append(
            f'| `{cl}` | `{d["qtd_grupos"]}` | `{d["total_vinculos"]}` | `{d.get("min", 0)}` | '
            f'`{d.get("mediana", 0)}` | `{d.get("p90", 0)}` | `{d.get("max", 0)}` |'
        )

    linhas += [
        '',
        '## 2. Exp. 3 — Curva do "Penhasco do RRF" (`assunto`, `uniao`, `mutua`, `Louvain`, `cosseno >= 0.90`)',
        r'| `piso_rrf` | Arestas pós-RRF | Arestas finais (`cos>=0.90`) | Clusters ativos ($\le 50$) | Nós cobertos (%) | Estourados ($>50$) | Maior bloco bruto |',
        '| :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
    ]
    for item in e3['curva_penhasco_rrf']:
        m = item['metricas']
        linhas.append(
            f'| `{item["piso_rrf"]:.3f}` | `{m["n_arestas_pos_rrf"]}` | `{m["n_arestas_finais"]}` | '
            f'`{m["n_clusters_ativos"]}` | `{m["nos_cobertos_ativos"]} ({m["cobertura_ativos_pct"]}%)` | '
            f'`{m["n_estourados"]} ({m["nos_estourados"]} nós)` | `{m["maior_componente_bruto"]}` |'
        )

    linhas += [
        '',
        '## 3. Exp. 3 — Ablação Fatorial dos Componentes do Grafo N-N',
        '| Variante | População | Arestas Finais | Clusters Ativos | Cobertura Ativa | Estourados (`nós`) | Maior Bloco | Tempo (s) |',
        '| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
    ]
    for nome, m in e3['ablacao_fatorial'].items():
        linhas.append(
            f'| `{nome}` | `{m["n_nos_populacao"]}` | `{m["n_arestas_finais"]}` | `{m["n_clusters_ativos"]}` | '
            f'`{m["nos_cobertos_ativos"]} ({m["cobertura_ativos_pct"]}%)` | '
            f'`{m["n_estourados"]} ({m["nos_estourados"]})` | `{m["maior_componente_bruto"]}` | `{m["tempo_segundos"]}` |'
        )

    if ov:
        linhas += [
            '',
            f'## 4. Exp. 5C — Benchmark `OVERFETCH = 4` vs. `id = ANY(...)` (`n = {ov["n_nos"]}` nós, array `{ov["tamanho_array_populacao"]}` IDs)',
            '| Estratégia | Média (ms/nó) | `p50` (ms/nó) | `p95` (ms/nó) |',
            '| :--- | :---: | :---: | :---: |',
            f'| `id = ANY(populacao)` em SQL | `{ov["idin_sql"]["media_ms"]}` | `{ov["idin_sql"]["p50_ms"]}` | `{ov["idin_sql"]["p95_ms"]}` |',
            f'| `OVERFETCH = 4` (`LIMIT 80`) + filtro `set` Python | `{ov["overfetch4_python"]["media_ms"]}` | `{ov["overfetch4_python"]["p50_ms"]}` | `{ov["overfetch4_python"]["p95_ms"]}` |',
            '',
            f'- **Ganho de velocidade (`p50`):** **`{ov["speedup_p50"]}×`** mais rápido com `OVERFETCH = 4`!',
        ]

    out_md.write_text('\n'.join(linhas) + '\n', encoding='utf-8')


def main() -> None:
    """Orquestra todo o Degrau 3 (Exp. 2, Exp. 3, amostras da Sprint 3 e opcionalmente Exp. 5C OVERFETCH)."""
    parser = argparse.ArgumentParser(description='Degrau 3: decomposição linear, ablação N-N e OVERFETCH.')
    parser.add_argument('--offline', action='store_true', help='Pula o benchmark OVERFETCH no PostgreSQL.')
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print('[1/6] Carregando snapshot, matrizes normalizadas e cache ParadeDB top-80...')
    registros, ids, id_to_idx = carregar_snapshot(DADOS_S1_DIR)
    reg_por_id = {int(r['id']): r for r in registros}
    emb_em_norm = normalizar_l2(np.load(DADOS_S1_DIR / 'emb_legal_ementa.npy'))
    emb_ass_norm = normalizar_l2(np.load(DADOS_S1_DIR / 'emb_legal_assunto.npy'))
    bm25_raw_top80 = carregar_bm25_top80(DADOS_S1_DIR)

    print('[2/6] Rodando Exp. 2 — Decomposição Taxonômica Linear O(N)...')
    exp2_res, grupos_et4, pop_reduzida = executar_decomposicao_taxonomica(registros)
    print(
        f'      População: {exp2_res["n_snapshot"]} → {exp2_res["n_populacao_reduzida"]} '
        f'(-{exp2_res["reducao_nos_pct"]}%) em {exp2_res["tempo_execucao_segundos"]}s'
    )

    print('[3/6] Pré-computando vizinhos top-20 densos (assunto e ementa) e filtrando BM25...')
    denso_ass_pop = calcular_top_k_denso_populacao(pop_reduzida, id_to_idx, emb_ass_norm, TOP_K)
    denso_em_pop = calcular_top_k_denso_populacao(pop_reduzida, id_to_idx, emb_em_norm, TOP_K)
    bm25_pop = {rid: [c for c in bm25_raw_top80.get(rid, []) if c in pop_reduzida][:TOP_K] for rid in pop_reduzida}

    print('[4/6] Rodando Exp. 3 — Curva do Penhasco do RRF e Ablação Fatorial...')
    curva_penhasco = []
    prod_ativos, prod_estourados, prod_arestas = [], [], {}
    for piso in [0.005, 0.010, 0.015, 0.016, 0.017, 0.020, 0.025, 0.030, 0.033]:
        m, ativos, est, arestas = rodar_uma_configuracao_nn(
            pop_reduzida,
            denso_ass_pop,
            bm25_pop,
            id_to_idx,
            emb_ass_norm,
            candidatos='uniao',
            aresta='mutua',
            piso_rrf=piso,
            piso_cosseno=PISO_COSSENO_PROD,
            algoritmo='louvain',
        )
        curva_penhasco.append({'piso_rrf': piso, 'metricas': m})
        print(
            f'      [Penhasco piso={piso:.3f}] arestas_rrf={m["n_arestas_pos_rrf"]:>6d} · '
            f'finais={m["n_arestas_finais"]:>5d} · ativos={m["n_clusters_ativos"]:>4d} · '
            f'estourados={m["n_estourados"]} · maior_bruto={m["maior_componente_bruto"]}'
        )
        if piso == PISO_RRF_PROD:
            prod_ativos, prod_estourados, prod_arestas = ativos, est, arestas

    ablacao: dict[str, dict] = {}
    # Referência produção
    ablacao['PROD (assunto + RRF mutuo 0.02 + cos 0.90 + Louvain + colapso)'] = [
        x['metricas'] for x in curva_penhasco if x['piso_rrf'] == PISO_RRF_PROD
    ][0]
    # 3A: Texto-base ementa vs assunto
    ablacao['3A_texto_ementa (embedding_ementa)'], *_ = rodar_uma_configuracao_nn(
        pop_reduzida, denso_em_pop, bm25_pop, id_to_idx, emb_em_norm,
        candidatos='uniao', aresta='mutua', piso_rrf=PISO_RRF_PROD, piso_cosseno=PISO_COSSENO_PROD, algoritmo='louvain',
    )
    # 3B: Ramos isolados (denso puro e bm25 puro com piso unilateral 0.010)
    ablacao['3B_ramo_denso_puro (piso_rrf=0.01, cos>=0.90)'], *_ = rodar_uma_configuracao_nn(
        pop_reduzida, denso_ass_pop, bm25_pop, id_to_idx, emb_ass_norm,
        candidatos='denso', aresta='mutua', piso_rrf=0.010, piso_cosseno=PISO_COSSENO_PROD, algoritmo='louvain',
    )
    ablacao['3B_ramo_bm25_puro (piso_rrf=0.01, sem cos)'], *_ = rodar_uma_configuracao_nn(
        pop_reduzida, denso_ass_pop, bm25_pop, id_to_idx, emb_ass_norm,
        candidatos='bm25', aresta='mutua', piso_rrf=0.010, piso_cosseno=-1.0, algoritmo='louvain',
    )
    # 3C: Reciprocidade unilateral vs mútua
    ablacao['3C_aresta_unilateral (aresta=uniao, piso=0.02)'], *_ = rodar_uma_configuracao_nn(
        pop_reduzida, denso_ass_pop, bm25_pop, id_to_idx, emb_ass_norm,
        candidatos='uniao', aresta='uniao', piso_rrf=PISO_RRF_PROD, piso_cosseno=PISO_COSSENO_PROD, algoritmo='louvain',
    )
    # 3E: Componentes Conexos (Union-Find) vs Louvain
    ablacao['3E_algoritmo_componentes (Union-Find)'], *_ = rodar_uma_configuracao_nn(
        pop_reduzida, denso_ass_pop, bm25_pop, id_to_idx, emb_ass_norm,
        candidatos='uniao', aresta='mutua', piso_rrf=PISO_RRF_PROD, piso_cosseno=PISO_COSSENO_PROD, algoritmo='componentes',
    )
    # 3F: Sem pré-colapso da Etapa 4 (todos os 20.166 nós entram no grafo)
    print('      Calculando ablação 3F (SEM pré-colapso da Etapa 4 — todos os 20.166 nós)...')
    todos_ids = set(id_to_idx.keys())
    denso_ass_full = calcular_top_k_denso_populacao(todos_ids, id_to_idx, emb_ass_norm, TOP_K)
    bm25_full = {rid: bm25_raw_top80.get(rid, [])[:TOP_K] for rid in todos_ids}
    ablacao['3F_sem_pre_colapso_etapa4 (todos os 20.166 nós)'], *_ = rodar_uma_configuracao_nn(
        todos_ids, denso_ass_full, bm25_full, id_to_idx, emb_ass_norm,
        candidatos='uniao', aresta='mutua', piso_rrf=PISO_RRF_PROD, piso_cosseno=PISO_COSSENO_PROD, algoritmo='louvain',
    )

    print('[5/6] Congelando clusters da v2 (entrada Degrau 4) e amostras da Sprint 3...')
    colisoes_s3, pares_100_s3 = congelar_amostras_sprint3(
        grupos_et4, prod_ativos, prod_arestas, reg_por_id, id_to_idx, emb_ass_norm
    )

    ov_res = None
    if not args.offline:
        print('[6/6] Rodando Exp. 5C — Benchmark OVERFETCH=4 vs. id=ANY no PostgreSQL...')
        ov_res = benchmark_overfetch_vs_idin(pop_reduzida, reg_por_id)
        print(
            f'      OVERFETCH=4: p50={ov_res["overfetch4_python"]["p50_ms"]} ms vs. '
            f'id=ANY: p50={ov_res["idin_sql"]["p50_ms"]} ms ({ov_res["speedup_p50"]}×)'
        )
    else:
        print('[6/6] Modo --offline: pulando benchmark OVERFETCH no PostgreSQL.')

    resultados = {
        'gerado_em_utc': datetime.now(timezone.utc).isoformat(),
        'seed': SEED,
        'exp2_decomposicao_taxonomica': exp2_res,
        'exp3_ablacao_grafo_nn': {
            'curva_penhasco_rrf': curva_penhasco,
            'ablacao_fatorial': ablacao,
        },
        'exp5c_overfetch': ov_res,
    }
    (OUT_DIR / 'degrau3_resultados.json').write_text(
        json.dumps(resultados, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    (OUT_DIR / 'clusters_tematico_v2.json').write_text(
        json.dumps(
            {
                'seed': SEED,
                'n_populacao': len(pop_reduzida),
                'clusters_ativos': [sorted(c) for c in prod_ativos],
                'clusters_estourados': [sorted(c) for c in prod_estourados],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding='utf-8',
    )
    (OUT_DIR / 'sprint3_colisao_formula.json').write_text(
        json.dumps(colisoes_s3, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    (OUT_DIR / 'sprint3_pares_tematicos_100.json').write_text(
        json.dumps(pares_100_s3, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    gerar_relatorio_degrau3_md(resultados, OUT_DIR / 'degrau3_relatorio.md')
    print('Concluído! Relatório salvo em:', OUT_DIR / 'degrau3_relatorio.md')


if __name__ == '__main__':
    main()
