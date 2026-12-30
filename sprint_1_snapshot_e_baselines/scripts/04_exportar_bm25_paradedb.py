#!/usr/bin/env python3
"""
Sprint 1 — Passo 1.5 (Bônus Offline): Exportação do cache real do ParadeDB (BM25).

Consulta o motor ParadeDB real do PostgreSQL local (somente-leitura, uma única vez)
sobre o snapshot congelado (`N = 20.166`) e grava dois arquivos compactados em
`sprint_1_snapshot_e_baselines/dados/`:

  1. `bm25_paradedb_top80.jsonl.gz`
     - Para cada RIC do snapshot, guarda os 80 melhores candidatos `(id, score)`
       retornados pelo ParadeDB (`top_k=20 * OVERFETCH=4`, idêntico à produção em
       `cmd_gerar_grupos_similares.py`).
     - Libera 100% das ablações do Grafo N-N (Exp. 3 — Penhasco do RRF, Louvain vs.
       Componentes, com/sem colapso de FAMILIA) para rodarem offline em segundos.

  2. `bm25_consultas_1n_completo.jsonl.gz`
     - Congela determinísticamente (`SEED = 19372`) 30 consultas reais estratificadas
       para o *TREC Pooling* (Exp. 1B) + os 6 RICs diagnósticos do estudo de caso
       *Janja × Cozinha Solidária* (Exp. 1C), salvando TODOS os pares com score > 0
       retornados pelo ParadeDB.
     - Libera 100% da busca híbrida 1-N (`v1`, `v2-Lin`, `v2-RRF`) offline com
       fidelidade matemática exata ao `RequerimentoSimilarService.buscar_similares`.

Uso:
  /home/guicarramilo/git/infoco/backend/.venv/bin/python \
    /home/guicarramilo/git/artigo-similaridade-rics/sprint_1_snapshot_e_baselines/scripts/04_exportar_bm25_paradedb.py
"""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import os
import random
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

BACKEND_DIR = Path('/home/guicarramilo/git/infoco/backend')
DADOS_DIR = Path(__file__).resolve().parents[1] / 'dados'

SEED = 19372
TOP_N_GRAFO = 80  # top_k=20 * OVERFETCH=4 (idêntico a cmd_gerar_grupos_similares.py)
N_CONSULTAS_TREC = 30
IDS_DIAGNOSTICO = [17252, 13257, 6494, 5613, 5514, 14105]
MAX_CONCURRENCY = 20


def sha256_arquivo(caminho: Path) -> str:
    """
    Calcula o hash SHA-256 de um arquivo em blocos de 1 MB.

    Finalidade:
      Registrar a integridade dos caches compactados do ParadeDB em `manifesto_bm25_paradedb.json`.
    """
    h = hashlib.sha256()
    with caminho.open('rb') as f:
        for bloco in iter(lambda: f.read(1024 * 1024), b''):
            h.update(bloco)
    return h.hexdigest()


def carregar_snapshot(dados_dir: Path) -> list[dict]:
    """
    Carrega os registros congelados de `snapshot_rics.jsonl` preservando a ordem oficial.

    Retorno:
      Lista de dicionários contendo `id`, `ano_requerimento`, `siorg_orgao_destinatario`,
      `dsc_ementa`, `dsc_assunto` e `keywords_ementa`.
    """
    registros = []
    with (dados_dir / 'snapshot_rics.jsonl').open('r', encoding='utf-8') as f:
        for linha in f:
            registros.append(json.loads(linha))
    return registros


def selecionar_consultas_trec(registros: list[dict], n_consultas: int, seed: int) -> list[int]:
    """
    Sorteia determinísticamente `n_consultas` RICs reais estratificados por órgão/ano
    para compor o conjunto congelado de consultas do *TREC Pooling* (Experimento 1B).

    Critérios de elegibilidade da consulta:
      - Possuir `keywords_ementa` não vazia e `dsc_prefixo` presente (garante representatividade
        típica do corpus sem distorção de registros incompletos).
      - Excluir os IDs já reservados para o estudo de caso diagnóstico (`IDS_DIAGNOSTICO`).
      - Estratificar em rodízio pelos órgãos (`siorg_orgao_destinatario`) mais frequentes +
        estrato 'outros', evitando que um único ministério domine a amostra de consultas.
    """
    rng = random.Random(seed)
    excluidos = set(IDS_DIAGNOSTICO)
    elegiveis = [
        r
        for r in registros
        if r['id'] not in excluidos and r['keywords_ementa'] and r['dsc_prefixo'] and len(r['dsc_assunto']) >= 30
    ]

    por_orgao: dict[str, list[int]] = defaultdict(list)
    for r in elegiveis:
        chave = str(r['siorg_orgao_destinatario']) if r['siorg_orgao_destinatario'] != '' else 'sem_siorg'
        por_orgao[chave].append(int(r['id']))

    for ids in por_orgao.values():
        rng.shuffle(ids)

    orgaos_ordenados = sorted(por_orgao.keys(), key=lambda k: (-len(por_orgao[k]), k))
    selecionados: list[int] = []
    idx_rodizio = 0
    while len(selecionados) < n_consultas and orgaos_ordenados:
        orgao = orgaos_ordenados[idx_rodizio % len(orgaos_ordenados)]
        if por_orgao[orgao]:
            selecionados.append(por_orgao[orgao].pop())
        else:
            orgaos_ordenados.remove(orgao)
            continue
        idx_rodizio += 1

    return sorted(selecionados)


def consultar_paradedb_um(rid: int, keywords: str, limite: int | None, ids_validos: set[int]) -> list[list]:
    """
    Executa uma consulta BM25 somente-leitura no ParadeDB real do PostgreSQL para um RIC.

    Parâmetros:
      - `rid`: ID do requerimento-consulta (excluído do resultado).
      - `keywords`: conteúdo de `keywords_ementa` usado em `ParadeDB(MatchAny(keywords))`.
      - `limite`: `TOP_N_GRAFO` (80) para o cache N-N, ou `None` para retorno completo nas
        consultas 1-N do *TREC Pooling*.
      - `ids_validos`: conjunto dos IDs congelados no snapshot (garante universo fechado).

    Retorno:
      Lista de pares `[candidato_id, score_float]` ordenada por score decrescente.
    """
    from paradedb import MatchAny, ParadeDB, Score
    from api.models import Requerimento

    kw = (keywords or '').strip()
    if not kw:
        return []

    qs = (
        Requerimento.objects.exclude(id=rid)
        .filter(keywords_ementa=ParadeDB(MatchAny(kw)))
        .annotate(score=Score('id'))
        .order_by('-score')
        .values_list('id', 'score')
    )
    if limite is not None:
        qs = qs[:limite]

    return [[int(cid), round(float(sc), 6)] for cid, sc in qs if int(cid) in ids_validos]


async def exportar_em_lote_async(
    itens: list[tuple[int, str]],
    limite: int | None,
    ids_validos: set[int],
    rotulo: str,
) -> list[tuple[int, list[list]]]:
    """
    Executa consultas ParadeDB concorrentemente via `asyncio.Semaphore` + `asyncio.to_thread`,
    preservando conexões Django por thread e exibindo progresso a cada 1.000 documentos.
    """
    from django.db import close_old_connections

    semaforo = asyncio.Semaphore(MAX_CONCURRENCY)
    total = len(itens)
    concluidos = 0
    inicio = perf_counter()

    def worker(rid: int, kw: str) -> list[list]:
        """Wrapper síncrono por thread garantindo limpeza segura de conexões antigas do Django."""
        close_old_connections()
        return consultar_paradedb_um(rid, kw, limite, ids_validos)

    async def tarefa(rid: int, kw: str) -> tuple[int, list[list]]:
        """Agenda uma consulta individual sob controle do semáforo de concorrência."""
        nonlocal concluidos
        async with semaforo:
            res = await asyncio.to_thread(worker, rid, kw)
        concluidos += 1
        if concluidos % 1000 == 0 or concluidos == total:
            elapsed = perf_counter() - inicio
            ms_efetivo = (elapsed / concluidos) * 1000
            print(f'  [{rotulo}] {concluidos}/{total} · {elapsed:.1f}s ({ms_efetivo:.1f} ms/nó efetivo)')
        return rid, res

    return await asyncio.gather(*[tarefa(rid, kw) for rid, kw in itens])


def main() -> None:
    """
    Orquestra a exportação dos caches do ParadeDB real para uso 100% offline nas Sprints 2 e 3.

    Etapas executadas:
      1. Inicializa o ORM Django somente-leitura (`infoco.settings`).
      2. Carrega `snapshot_rics.jsonl` e seleciona as 30 consultas estratificadas do *TREC Pooling*.
      3. Exporta `bm25_consultas_1n_completo.jsonl.gz` (30 consultas TREC + 6 diagnósticas).
      4. Exporta `bm25_paradedb_top80.jsonl.gz` (top-80 real do ParadeDB para todos os 20.166 RICs).
      5. Salva `consultas_trec_30.json` e `manifesto_bm25_paradedb.json` com métricas e SHA-256.
    """
    sys.path.insert(0, str(BACKEND_DIR))
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'infoco.settings')

    import django

    django.setup()
    from django.db import connection

    conn = connection.settings_dict
    print(f'[1/4] Conectado somente-leitura em {conn["HOST"]}:{conn["PORT"]}/{conn["NAME"]}')

    registros = carregar_snapshot(DADOS_DIR)
    ids_validos = {int(r['id']) for r in registros}
    kw_por_id = {int(r['id']): r['keywords_ementa'] for r in registros}

    consultas_trec = selecionar_consultas_trec(registros, N_CONSULTAS_TREC, SEED)
    ids_1n = sorted(set(consultas_trec) | (set(IDS_DIAGNOSTICO) & ids_validos))
    print(f'[2/4] Exportando retorno completo ParadeDB para {len(ids_1n)} consultas 1-N (30 TREC + diagnóstico)...')
    t0_1n = perf_counter()
    res_1n = asyncio.run(
        exportar_em_lote_async([(rid, kw_por_id[rid]) for rid in ids_1n], None, ids_validos, '1-N completo')
    )
    elapsed_1n = perf_counter() - t0_1n

    arq_1n = DADOS_DIR / 'bm25_consultas_1n_completo.jsonl.gz'
    with gzip.open(arq_1n, 'wt', encoding='utf-8') as f:
        for rid, hits in res_1n:
            bm25_max = hits[0][1] if hits else 0.0
            f.write(json.dumps({'id': rid, 'bm25_max': bm25_max, 'total_hits': len(hits), 'hits': hits}) + '\n')

    arq_trec = DADOS_DIR / 'consultas_trec_30.json'
    arq_trec.write_text(
        json.dumps(
            {
                'seed': SEED,
                'n_consultas_trec': len(consultas_trec),
                'consultas_trec_ids': consultas_trec,
                'diagnostico_ids': [i for i in IDS_DIAGNOSTICO if i in ids_validos],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding='utf-8',
    )

    print(f'[3/4] Exportando top-{TOP_N_GRAFO} ParadeDB para todos os {len(registros)} RICs do snapshot...')
    t0_nn = perf_counter()
    itens_nn = [(int(r['id']), r['keywords_ementa']) for r in registros]
    res_nn = asyncio.run(exportar_em_lote_async(itens_nn, TOP_N_GRAFO, ids_validos, f'N-N top-{TOP_N_GRAFO}'))
    elapsed_nn = perf_counter() - t0_nn

    arq_nn = DADOS_DIR / 'bm25_paradedb_top80.jsonl.gz'
    with gzip.open(arq_nn, 'wt', encoding='utf-8') as f:
        for rid, hits in res_nn:
            bm25_max = hits[0][1] if hits else 0.0
            f.write(json.dumps({'id': rid, 'bm25_max': bm25_max, 'hits': hits}) + '\n')

    print('[4/4] Gravando manifesto_bm25_paradedb.json...')
    manifesto = {
        'gerado_em_utc': datetime.now(timezone.utc).isoformat(),
        'seed': SEED,
        'n_rics_snapshot': len(registros),
        'top_n_grafo': TOP_N_GRAFO,
        'max_concurrency': MAX_CONCURRENCY,
        'tempo_1n_segundos': round(elapsed_1n, 2),
        'tempo_nn_segundos': round(elapsed_nn, 2),
        'arquivos_sha256': {
            arq.name: {'bytes': arq.stat().st_size, 'sha256': sha256_arquivo(arq)}
            for arq in (arq_trec, arq_1n, arq_nn)
        },
    }
    arq_man = DADOS_DIR / 'manifesto_bm25_paradedb.json'
    arq_man.write_text(json.dumps(manifesto, ensure_ascii=False, indent=2), encoding='utf-8')
    print(
        f'Concluído! {arq_nn.name} ({arq_nn.stat().st_size / 1e6:.2f} MB em {elapsed_nn:.1f}s) · '
        f'{arq_1n.name} ({arq_1n.stat().st_size / 1e6:.2f} MB em {elapsed_1n:.1f}s)'
    )


if __name__ == '__main__':
    main()
