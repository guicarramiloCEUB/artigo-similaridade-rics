#!/usr/bin/env python3
"""
Sprint 1 (Fonte Pública) — Carga do Snapshot Público no PostgreSQL Docker (pgvector + ParadeDB).

Lê `dados_publicos_dbstage/snapshot_publico_enriquecido.jsonl` e (quando disponíveis) os vetores
`emb_legal_ementa.npy` e `emb_legal_assunto.npy`, carrega tudo na tabela `public.rics_publicos`
do container `docker-compose.yml` e constrói os índices idênticos aos de produção:
  - `idx_bm25` (ParadeDB `USING bm25 (id, ((keywords_ementa)::pdb.unicode_words)) WITH (key_field=id)`)
  - `idx_hnsw_embedding_ementa`  (`hnsw (embedding_ementa vector_cosine_ops) WITH (m='16', ef_construction='64')`)
  - `idx_hnsw_embedding_assunto` (`hnsw (embedding_assunto vector_cosine_ops) WITH (m='16', ef_construction='64')`)

Os índices HNSW são criados somente após a carga em lote completa, preservando a qualidade do
grafo (evitando degradação por inserção incremental).

Uso:
  docker compose up -d --build
  .venv/bin/python sprint_1_snapshot_e_baselines/scripts/02_carregar_banco_publico.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import psycopg

BASE_DIR = Path(__file__).resolve().parents[1] / 'dados_publicos_dbstage'
ARQ_JSONL = BASE_DIR / 'snapshot_publico_enriquecido.jsonl'
ARQ_EMB_EMENTA = BASE_DIR / 'emb_legal_ementa.npy'
ARQ_EMB_ASSUNTO = BASE_DIR / 'emb_legal_assunto.npy'


def conectar_postgres_docker() -> psycopg.Connection:
    """Conecta ao container PostgreSQL + pgvector + ParadeDB definido em `docker-compose.yml`."""
    return psycopg.connect(
        host=os.getenv('EXP_DB_HOST', 'localhost'),
        port=os.getenv('EXP_DB_PORT', '5439'),
        dbname=os.getenv('EXP_DB_NAME', 'db_rics_publicos'),
        user=os.getenv('EXP_DB_USER', 'experimentos'),
        password=os.getenv('EXP_DB_PASSWORD', 'experimentos'),
    )


def formatar_vetor_pg(vec: np.ndarray | None) -> str | None:
    """Converte um vetor 1D NumPy em literal textual `[v1,v2,...]` aceito pelo `pgvector`."""
    if vec is None:
        return None
    return '[' + ','.join(f'{float(x):.7g}' for x in vec) + ']'


def carregar_registros_e_vetores() -> tuple[list[dict], np.ndarray | None, np.ndarray | None]:
    """Lê o snapshot enriquecido JSONL e, se existirem, valida e carrega os `.npy` de embeddings."""
    registros = [json.loads(linha) for linha in ARQ_JSONL.open('r', encoding='utf-8')]
    emb_em = np.load(ARQ_EMB_EMENTA) if ARQ_EMB_EMENTA.exists() else None
    emb_as = np.load(ARQ_EMB_ASSUNTO) if ARQ_EMB_ASSUNTO.exists() else None
    if emb_em is not None and len(emb_em) != len(registros):
        raise ValueError(f'Tamanho divergente em {ARQ_EMB_EMENTA.name}: {len(emb_em)} != {len(registros)}')
    if emb_as is not None and len(emb_as) != len(registros):
        raise ValueError(f'Tamanho divergente em {ARQ_EMB_ASSUNTO.name}: {len(emb_as)} != {len(registros)}')
    return registros, emb_em, emb_as


def recriar_indices(conn: psycopg.Connection, tem_emb_ementa: bool, tem_emb_assunto: bool) -> None:
    """Recria o índice BM25 do ParadeDB e os índices HNSW do pgvector após a carga em lote."""
    with conn.cursor() as cur:
        print('Criando índice ParadeDB BM25 (`idx_bm25`, tokenizer `pdb.unicode_words`)...')
        cur.execute('DROP INDEX IF EXISTS public.idx_bm25;')
        cur.execute(
            """
            CREATE INDEX idx_bm25
            ON public.rics_publicos
            USING bm25 (id, ((keywords_ementa)::pdb.unicode_words))
            WITH (key_field = id);
            """
        )

        if tem_emb_ementa:
            print('Criando índice HNSW `idx_hnsw_embedding_ementa` (m=16, ef_construction=64)...')
            cur.execute('DROP INDEX IF EXISTS public.idx_hnsw_embedding_ementa;')
            cur.execute(
                """
                CREATE INDEX idx_hnsw_embedding_ementa
                ON public.rics_publicos
                USING hnsw (embedding_ementa vector_cosine_ops)
                WITH (m = 16, ef_construction = 64);
                """
            )

        if tem_emb_assunto:
            print('Criando índice HNSW `idx_hnsw_embedding_assunto` (m=16, ef_construction=64)...')
            cur.execute('DROP INDEX IF EXISTS public.idx_hnsw_embedding_assunto;')
            cur.execute(
                """
                CREATE INDEX idx_hnsw_embedding_assunto
                ON public.rics_publicos
                USING hnsw (embedding_assunto vector_cosine_ops)
                WITH (m = 16, ef_construction = 64);
                """
            )

        cur.execute('ANALYZE public.rics_publicos;')
    conn.commit()


def main() -> None:
    """Carrega `rics_publicos` via `COPY` e constrói os índices BM25 e HNSW no container local."""
    t0 = perf_counter()
    registros, emb_em, emb_as = carregar_registros_e_vetores()
    print(
        f'Carregando {len(registros)} RICs públicos '
        f'(emb_ementa={"SIM" if emb_em is not None else "NÃO"}, '
        f'emb_assunto={"SIM" if emb_as is not None else "NÃO"})...'
    )

    colunas = (
        'id, ric_id, origem, sigla_tipo_ric, num_ric, ano_requerimento, '
        'destinatario_norm, autores, dsc_ementa, dsc_prefixo, dsc_assunto, '
        'keywords_ementa, embedding_ementa, embedding_assunto'
    )

    with conectar_postgres_docker() as conn:
        with conn.cursor() as cur:
            cur.execute('TRUNCATE TABLE public.rics_publicos;')
            with cur.copy(f'COPY public.rics_publicos ({colunas}) FROM STDIN') as copy:
                for i, r in enumerate(registros):
                    copy.write_row((
                        int(r['id']),
                        int(r['ric_id']),
                        r['origem'],
                        r['sigla_tipo_ric'],
                        r['num_ric'],
                        int(r['ano_requerimento']),
                        r.get('destinatario_norm'),
                        r.get('autores') or '',
                        r['dsc_ementa'],
                        r.get('dsc_prefixo'),
                        r['dsc_assunto'],
                        r.get('keywords_ementa') or '',
                        formatar_vetor_pg(emb_em[i]) if emb_em is not None else None,
                        formatar_vetor_pg(emb_as[i]) if emb_as is not None else None,
                    ))
        conn.commit()
        print(f'Carga COPY concluída em {perf_counter() - t0:.2f}s.')
        recriar_indices(conn, emb_em is not None, emb_as is not None)

    print(f'Banco local 100% pronto em {perf_counter() - t0:.2f}s!')


if __name__ == '__main__':
    main()
