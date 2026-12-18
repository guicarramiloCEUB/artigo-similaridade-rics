#!/usr/bin/env python3
"""
Sprint 2 — Degrau 1 (Parte B): Benchmarks de Engenharia da v1 (Memória da Entropia e Latência 1-N).

Mede objetivamente as duas grandes dores de engenharia resolvidas até a v1:
  1. **Exp. 5B — Pico de RAM na Entropia de Shannon (offline, em subprocessos isolados):**
     Compara `CountVectorizer.fit_transform().toarray()` (matriz densa única — causava OOM)
     vs. `fit` + `transform` em chunks de 1.000 documentos (`KeywordsService._calcular_entropia`),
     em escalas crescentes (`2.000`, `5.000`, `10.000` e `20.166` documentos).
  2. **Exp. 5A — Latência da Busca 1-N (`100` consultas fixas × `3` repetições, `p50`/`p95`/`p99`):**
     Compara `v0-memória` (`torch.stack` + cosseno sobre toda a base em Python, dor de 3–4s)
     vs. `v1-Postgres` (consulta real `pgvector` + `ParadeDB` de `buscar_similares` em
     `dbInfocoLocal`, somente-leitura).

Uso completo (com dbInfocoLocal no ar, independente do env do infoco):
  cd /home/guicarramilo/git/artigo-similaridade-rics
  .venv/bin/python sprint_2_experimentos_automaticos/scripts/02_degrau1_engenharia_v1.py

Uso 100% offline (pula apenas a consulta ao Postgres):
  cd /home/guicarramilo/git/artigo-similaridade-rics
  .venv/bin/python sprint_2_experimentos_automaticos/scripts/02_degrau1_engenharia_v1.py --offline
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import subprocess
import sys
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = Path('/home/guicarramilo/git/infoco/backend')
DADOS_S1_DIR = ROOT_DIR / 'sprint_1_snapshot_e_baselines' / 'dados'
OUT_DIR = Path(__file__).resolve().parents[1] / 'resultados'

SEED = 19372
ESCALAS_ENTROPIA = [2000, 5000, 10000, 20166]
CHUNK_SIZE = 1000
N_CONSULTAS_LATENCIA = 100
N_WARMUP = 5
N_REPETICOES = 3
ALPHA_V1 = 0.6


def carregar_corpus_entropia(dados_dir: Path, n_docs: int) -> list[str]:
    """
    Carrega os primeiros `n_docs` textos de `dsc_ementa` do snapshot congelado para o
    benchmark controlado de memória da Entropia de Shannon.
    """
    textos: list[str] = []
    with (dados_dir / 'snapshot_rics.jsonl').open('r', encoding='utf-8') as f:
        for linha in f:
            textos.append(json.loads(linha)['dsc_ementa'])
            if len(textos) >= n_docs:
                break
    return textos


def executar_entropia_densa(textos: list[str]) -> tuple[int, float]:
    """
    Reproduz a implementação original (pré-otimização) que materializava a matriz inteira
    `CountVectorizer().fit_transform(textos).toarray().astype(float)` de uma só vez em RAM.

    Retorno:
      Tupla `(tamanho_vocabulario, tempo_segundos)`.
    """
    from sklearn.feature_extraction.text import CountVectorizer

    t0 = perf_counter()
    vectorizer = CountVectorizer()
    matriz = vectorizer.fit_transform(textos).toarray().astype(float)
    row_sums = matriz.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums == 0, 1, row_sums)
    freq = matriz / row_sums
    _ = -np.sum(freq * np.log(freq + 1e-9), axis=0)
    elapsed = perf_counter() - t0
    n_vocab = len(vectorizer.vocabulary_)
    del matriz, row_sums, freq
    gc.collect()
    return n_vocab, elapsed


def executar_entropia_chunks(textos: list[str], chunk_size: int = CHUNK_SIZE) -> tuple[int, float]:
    """
    Reproduz a implementação otimizada de produção (`KeywordsService._calcular_entropia`):
    separa `fit` de `transform` e acumula a entropia em lotes de `chunk_size` documentos
    com liberação explícita (`del`) a cada iteração.

    Retorno:
      Tupla `(tamanho_vocabulario, tempo_segundos)`.
    """
    from sklearn.feature_extraction.text import CountVectorizer

    t0 = perf_counter()
    vectorizer = CountVectorizer()
    X = vectorizer.fit(textos)
    n_vocab = len(X.vocabulary_)
    entropia = np.zeros(n_vocab)

    for start in range(0, len(textos), chunk_size):
        chunk = vectorizer.transform(textos[start : start + chunk_size]).toarray().astype(float)
        row_sums = chunk.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1, row_sums)
        freq = chunk / row_sums
        entropia_chunk = -np.sum(freq * np.log(freq + 1e-9), axis=0)
        entropia += entropia_chunk
        del chunk, row_sums, freq, entropia_chunk

    elapsed = perf_counter() - t0
    return n_vocab, elapsed


def modo_worker_entropia(modo: str, n_docs: int, chunk_size: int) -> None:
    """
    Ponto de entrada interno chamado em subprocesso isolado para medir o pico real de memória
    (`tracemalloc` para alocações Python/NumPy e `ru_maxrss` do sistema operacional) sem
    contaminação de execuções anteriores. Imprime uma única linha JSON em stdout.
    """
    textos = carregar_corpus_entropia(DADOS_S1_DIR, n_docs)
    gc.collect()
    tracemalloc.start()
    if modo == 'denso':
        n_vocab, elapsed = executar_entropia_densa(textos)
    else:
        n_vocab, elapsed = executar_entropia_chunks(textos, chunk_size=chunk_size)
    _, pico_trace_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(
        json.dumps(
            {
                'modo': modo,
                'n_docs': len(textos),
                'n_vocab': n_vocab,
                'tempo_segundos': round(elapsed, 3),
                'pico_tracemalloc_mb': round(pico_trace_bytes / (1024 * 1024), 2),
                'pico_rss_os_mb': round(rss_kb / 1024.0, 2),
                'matriz_densa_teorica_mb': round((len(textos) * n_vocab * 8) / (1024 * 1024), 2),
            }
        )
    )


def rodar_benchmark_memoria(incluir_denso_20k: bool) -> list[dict]:
    """
    Dispara subprocessos isolados para medir pico de RAM e tempo dos modos `denso` e
    `chunks` nas escalas `ESCALAS_ENTROPIA`. Por segurança, omite `denso` em `20.166`
    documentos caso `--incluir-denso-20k` não seja passado (matriz densa ~3–4 GB + cópia `freq`).
    """
    resultados: list[dict] = []
    for n_docs in ESCALAS_ENTROPIA:
        for modo in ('denso', 'chunks'):
            if modo == 'denso' and n_docs >= 20000 and not incluir_denso_20k:
                resultados.append(
                    {
                        'modo': 'denso',
                        'n_docs': n_docs,
                        'pulado_por_seguranca_ram': True,
                        'observacao': 'Use --incluir-denso-20k se houver >12 GB de RAM livre.',
                    }
                )
                continue
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                '--worker-entropia',
                modo,
                '--n-docs',
                str(n_docs),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            dados = json.loads(proc.stdout.strip().splitlines()[-1])
            resultados.append(dados)
            print(
                f'  [Entropia {modo:>6s} | N={n_docs:>5d}] tempo={dados["tempo_segundos"]:.2f}s · '
                f'pico_RSS={dados["pico_rss_os_mb"]:.1f} MB · pico_trace={dados["pico_tracemalloc_mb"]:.1f} MB'
            )
    return resultados


def selecionar_consultas_latencia(dados_dir: Path, n: int, seed: int) -> tuple[list[int], list[int]]:
    """
    Seleciona determinísticamente `n` RICs elegíveis (com `keywords_ementa` não vazia) do
    snapshot congelado para o benchmark pareado de latência 1-N.

    Retorno:
      Tupla `(indices_linha, requerimento_ids)`.
    """
    elegiveis = []
    with (dados_dir / 'snapshot_rics.jsonl').open('r', encoding='utf-8') as f:
        for idx, linha in enumerate(f):
            reg = json.loads(linha)
            if reg['keywords_ementa']:
                elegiveis.append((idx, int(reg['id'])))
    rng = np.random.default_rng(seed)
    escolhidos = rng.choice(len(elegiveis), size=min(n, len(elegiveis)), replace=False)
    idxs = [elegiveis[i][0] for i in escolhidos]
    rids = [elegiveis[i][1] for i in escolhidos]
    return idxs, rids


def resumir_latencias_ms(tempos_ms: list[float]) -> dict:
    """Calcula estatísticas de latência em milissegundos (`media`, `p50`, `p95`, `p99`, `min`, `max`)."""
    arr = np.asarray(tempos_ms, dtype=np.float64)
    p50, p95, p99 = np.percentile(arr, [50, 95, 99])
    return {
        'n_medicoes': int(len(arr)),
        'media_ms': round(float(np.mean(arr)), 2),
        'p50_ms': round(float(p50), 2),
        'p95_ms': round(float(p95), 2),
        'p99_ms': round(float(p99), 2),
        'min_ms': round(float(np.min(arr)), 2),
        'max_ms': round(float(np.max(arr)), 2),
    }


def benchmark_latencia_v0_torch_stack(emb_legal: np.ndarray, idxs_consultas: list[int]) -> dict:
    """
    Reproduz o gargalo original da v0 em Python: converter lista de embeddings em tensor
    com `torch.stack` + produto de cosseno contra todos os `N` documentos a cada requisição.

    Parâmetros:
      - `emb_legal`: matriz `(N, 768)` carregada de `emb_legal_ementa.npy`.
      - `idxs_consultas`: índices das 100 consultas fixas.
    """
    import torch
    import torch.nn.functional as F

    # Simula a lista de tensores individuais vindos do ORM antes do torch.stack a cada request
    lista_tensores = [torch.from_numpy(v) for v in emb_legal]

    def uma_consulta(q_idx: int) -> None:
        corpus = torch.stack(lista_tensores)
        alvo = lista_tensores[q_idx].unsqueeze(0)
        sims = F.cosine_similarity(alvo, corpus)
        _ = torch.topk(sims, k=21)

    for idx in idxs_consultas[:N_WARMUP]:
        uma_consulta(idx)

    tempos_ms: list[float] = []
    for _ in range(N_REPETICOES):
        for idx in idxs_consultas:
            t0 = perf_counter()
            uma_consulta(idx)
            tempos_ms.append((perf_counter() - t0) * 1000.0)
    return resumir_latencias_ms(tempos_ms)


def carregar_config_postgres() -> dict[str, str]:
    """
    Carrega credenciais de conexão somente-leitura com o PostgreSQL local a partir de
    variáveis de ambiente (ou do arquivo `.env` local / fallback em `infoco/backend/.env`),
    sem depender do Django ou do ambiente virtual do `infoco`.
    """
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


def benchmark_latencia_v1_postgres(ids_consultas: list[int]) -> dict:
    """
    Mede a latência real (somente-leitura, via `psycopg` puro) da busca híbrida v1 no
    PostgreSQL local (`pgvector` `<=>` + `ParadeDB` `|||` / `paradedb.score` / `MAX OVER ()`
    em consulta única, retornando o top-20 exatamente como o `buscar_similares`).
    """
    import psycopg

    cfg = carregar_config_postgres()
    sql_alvos = """
        SELECT id, embedding_ementa::text, keywords_ementa
        FROM api_requerimento
        WHERE id = ANY(%s)
    """
    sql_busca = """
        SELECT
            r.id,
            (%s * ((1.0 - (r.embedding_ementa <=> %s::vector)) * 100.0))
            + (%s * (COALESCE(paradedb.score(r.id) / NULLIF(MAX(paradedb.score(r.id)) OVER (), 0.0), 0.0) * 100.0))
                AS score_final
        FROM api_requerimento r
        WHERE r.flg_ativo = TRUE
          AND r.embedding_ementa IS NOT NULL
          AND r.id <> %s
          AND r.keywords_ementa ||| %s
        ORDER BY score_final DESC
        LIMIT 20
    """

    with psycopg.connect(**cfg) as conn:
        conn.read_only = True
        with conn.cursor() as cur:
            cur.execute(sql_alvos, (ids_consultas,))
            alvos = {int(rid): (emb_txt, kw) for rid, emb_txt, kw in cur.fetchall()}

            def uma_consulta_sql(rid: int) -> int:
                """Executa a query híbrida v1 completa no Postgres e materializa o top-20."""
                emb_txt, kw = alvos[rid]
                cur.execute(sql_busca, (ALPHA_V1, emb_txt, 1.0 - ALPHA_V1, rid, kw))
                return len(cur.fetchall())

            for rid in ids_consultas[:N_WARMUP]:
                uma_consulta_sql(rid)

            tempos_ms: list[float] = []
            for _ in range(N_REPETICOES):
                for rid in ids_consultas:
                    t0 = perf_counter()
                    uma_consulta_sql(rid)
                    tempos_ms.append((perf_counter() - t0) * 1000.0)

    return resumir_latencias_ms(tempos_ms)


def gerar_relatorio_engenharia_md(resultados: dict, out_md: Path) -> None:
    """
    Salva um relatório Markdown claro com as tabelas de consumo de RAM da Entropia (Exp. 5B)
    e latência p50/p95/p99 da busca 1-N (Exp. 5A).
    """
    linhas = [
        '# Relatório — Sprint 2 · Degrau 1 (Engenharia da v1: Memória e Latência)',
        '',
        f'- **Gerado em (UTC):** `{resultados["gerado_em_utc"]}`',
        '',
        '## 1. Exp. 5B — Pico de Memória no Cálculo da Entropia (`toarray()` vs. *Chunks* de 1.000)',
        '| `N` Docs | Modo | Vocabulário | Tempo (s) | Pico `tracemalloc` (MB) | Pico RSS OS (MB) | Matriz Densa Teórica (MB) |',
        '| :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
    ]
    for item in resultados['exp5b_memoria_entropia']:
        if item.get('pulado_por_seguranca_ram'):
            linhas.append(f'| `{item["n_docs"]}` | `denso` | — | *pulado (OOM risk)* | — | — | — |')
        else:
            linhas.append(
                f'| `{item["n_docs"]}` | `{item["modo"]}` | `{item["n_vocab"]}` | `{item["tempo_segundos"]}` | '
                f'`{item["pico_tracemalloc_mb"]}` | `{item["pico_rss_os_mb"]}` | `{item["matriz_densa_teorica_mb"]}` |'
            )

    lat = resultados['exp5a_latencia_1n']
    linhas += [
        '',
        f'## 2. Exp. 5A — Latência da Busca 1-N (`{N_CONSULTAS_LATENCIA}` consultas × `{N_REPETICOES}` repetições)',
        '| Arquitetura | Média (ms) | `p50` (ms) | `p95` (ms) | `p99` (ms) | Mín / Máx (ms) |',
        '| :--- | :---: | :---: | :---: | :---: | :---: |',
    ]
    v0 = lat['v0_memoria_torch_stack']
    linhas.append(
        f'| `v0` Python (`torch.stack` em memória) | `{v0["media_ms"]}` | `{v0["p50_ms"]}` | '
        f'`{v0["p95_ms"]}` | `{v0["p99_ms"]}` | `{v0["min_ms"]} / {v0["max_ms"]}` |'
    )
    v1 = lat.get('v1_postgres_pgvector_paradedb')
    if v1:
        speedup = round(v0['p50_ms'] / v1['p50_ms'], 1) if v1['p50_ms'] > 0 else 0.0
        linhas.append(
            f'| `v1` PostgreSQL (`pgvector` + `ParadeDB`) | `{v1["media_ms"]}` | `{v1["p50_ms"]}` | '
            f'`{v1["p95_ms"]}` | `{v1["p99_ms"]}` | `{v1["min_ms"]} / {v1["max_ms"]}` |'
        )
        linhas += ['', f'- **Ganho de velocidade (`p50`):** **`{speedup}×`** mais rápido no PostgreSQL!']
    else:
        linhas.append('| `v1` PostgreSQL (`pgvector` + `ParadeDB`) | *modo `--offline`* | — | — | — | — |')

    out_md.write_text('\n'.join(linhas) + '\n', encoding='utf-8')


def main() -> None:
    """
    Ponto de entrada CLI do benchmark de engenharia da v1.

    Suporta:
      - `--offline`: pula a medição no PostgreSQL (executa Exp. 5B + `v0 torch.stack`).
      - `--incluir-denso-20k`: permite rodar a matriz densa completa em 20.166 docs (exige RAM alta).
      - `--worker-entropia`: modo interno usado por `rodar_benchmark_memoria` para isolamento de RSS.
    """
    parser = argparse.ArgumentParser(description='Benchmarks de engenharia da v1 (memória e latência).')
    parser.add_argument('--offline', action='store_true', help='Pula benchmark no PostgreSQL.')
    parser.add_argument('--incluir-denso-20k', action='store_true', help='Inclui matriz densa em N=20.166.')
    parser.add_argument('--worker-entropia', choices=['denso', 'chunks'], default=None)
    parser.add_argument('--n-docs', type=int, default=2000)
    args = parser.parse_args()

    if args.worker_entropia:
        modo_worker_entropia(args.worker_entropia, args.n_docs, CHUNK_SIZE)
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print('[1/3] Rodando Exp. 5B — Pico de memória da Entropia de Shannon...')
    mem_res = rodar_benchmark_memoria(incluir_denso_20k=args.incluir_denso_20k)

    print(f'[2/3] Rodando Exp. 5A — Latência v0 (`torch.stack`) em {N_CONSULTAS_LATENCIA} consultas × {N_REPETICOES}...')
    idxs_lat, ids_lat = selecionar_consultas_latencia(DADOS_S1_DIR, N_CONSULTAS_LATENCIA, SEED)
    emb_legal = np.load(DADOS_S1_DIR / 'emb_legal_ementa.npy')
    lat_v0 = benchmark_latencia_v0_torch_stack(emb_legal, idxs_lat)
    print(f'      v0 torch.stack: p50={lat_v0["p50_ms"]} ms · p95={lat_v0["p95_ms"]} ms')

    lat_v1 = None
    if not args.offline:
        print(f'[3/3] Rodando Exp. 5A — Latência v1 (`pgvector + ParadeDB`) nas mesmas {N_CONSULTAS_LATENCIA} consultas...')
        lat_v1 = benchmark_latencia_v1_postgres(ids_lat)
        print(f'      v1 Postgres:    p50={lat_v1["p50_ms"]} ms · p95={lat_v1["p95_ms"]} ms')
    else:
        print('[3/3] Modo --offline: pulando medição no PostgreSQL.')

    resultados = {
        'gerado_em_utc': datetime.now(timezone.utc).isoformat(),
        'seed': SEED,
        'exp5b_memoria_entropia': mem_res,
        'exp5a_latencia_1n': {
            'consultas_ids': ids_lat,
            'v0_memoria_torch_stack': lat_v0,
            'v1_postgres_pgvector_paradedb': lat_v1,
        },
    }
    (OUT_DIR / 'degrau1_engenharia_resultados.json').write_text(
        json.dumps(resultados, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    gerar_relatorio_engenharia_md(resultados, OUT_DIR / 'degrau1_engenharia_relatorio.md')
    print('Concluído! Relatório salvo em:', OUT_DIR / 'degrau1_engenharia_relatorio.md')


if __name__ == '__main__':
    main()
