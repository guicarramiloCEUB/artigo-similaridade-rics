#!/usr/bin/env python3
"""
Sprint 1 (Fonte Pública) — Reprodução Completa dos Derivados NLP a partir de `ric_processados`.

Lê o snapshot público congelado (`dados_publicos_dbstage/ric_processados_validos.jsonl`) e
reproduz, 100% offline e sem dependência do Infoco ou do `service-nlp`, todas as etapas de
pré-processamento:
  1. Separação de `dsc_prefixo`, `dsc_assunto` e `destinatario_norm` (`prefixo_assunto`).
  2. Remoção de conectivos via spaCy (`pt_core_news_md`) + cálculo das stopwords por entropia
     de Shannon em chunks de 1.000 documentos (`percentil = 99.5`) + geração de `keywords_ementa`.
  3. (Opcional via `--gerar-embeddings`) Geração dos 3 conjuntos de embeddings densos em `float32`:
     - `emb_legal_ementa.npy`  (`dominguesm/legal-bert-base-cased-ptbr` sobre `dsc_ementa`)
     - `emb_legal_assunto.npy` (`dominguesm/legal-bert-base-cased-ptbr` sobre `dsc_assunto`)
     - `emb_mbert_ementa.npy`  (`bert-base-multilingual-cased` sobre `dsc_ementa`)

Uso:
  cd /home/guicarramilo/git/artigo-similaridade-rics

  # Passo 1: derivados textuais (prefixo, assunto, destinatário, stopwords e keywords — ~15s)
  .venv/bin/python sprint_1_snapshot_e_baselines/scripts/01_reproduzir_base_publica.py

  # Passo 2: gerar embeddings (em casa ou no Colab com GPU)
  .venv/bin/python sprint_1_snapshot_e_baselines/scripts/01_reproduzir_base_publica.py --gerar-embeddings
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from pipeline_nlp_publico import (  # noqa: E402
    extrair_destinatario,
    gerar_embeddings_lote,
    gerar_keywords_de_tratado,
    gerar_stopwords_entropia,
    separar_prefixo_assunto,
    tratar_conectivos_lote,
)

BASE_DIR = Path(__file__).resolve().parents[1] / 'dados_publicos_dbstage'
ARQ_ENTRADA = BASE_DIR / 'ric_processados_validos.jsonl'

MODELOS_EMBEDDING = {
    'legal_ementa': ('dominguesm/legal-bert-base-cased-ptbr', 'dsc_ementa', 'emb_legal_ementa.npy'),
    'legal_assunto': ('dominguesm/legal-bert-base-cased-ptbr', 'dsc_assunto', 'emb_legal_assunto.npy'),
    'mbert_ementa': ('bert-base-multilingual-cased', 'dsc_ementa', 'emb_mbert_ementa.npy'),
}


def calcular_sha256(caminho: Path) -> str:
    """Calcula o hash SHA-256 de um arquivo em disco para rastreabilidade do experimento."""
    h = hashlib.sha256()
    with caminho.open('rb') as f:
        for bloco in iter(lambda: f.read(1 << 20), b''):
            h.update(bloco)
    return h.hexdigest()


def carregar_rics_validos(caminho: Path) -> list[dict]:
    """Lê todos os registros válidos do snapshot público JSONL preservando a ordem determinística."""
    registros: list[dict] = []
    with caminho.open('r', encoding='utf-8') as f:
        for linha in f:
            registros.append(json.loads(linha))
    return registros


def processar_derivados_textuais(
    registros: list[dict],
    percentil_entropia: float = 99.5,
    chunk_size: int = 1000,
) -> tuple[list[dict], list[str], dict]:
    """
    Executa o pipeline textual completo (prefixo/assunto/destinatário + stopwords por entropia +
    `keywords_ementa`) sobre todos os registros públicos e retorna registros enriquecidos e métricas.
    """
    t0 = perf_counter()
    ementas = [r.get('ementa') or '' for r in registros]

    prefixos: list[str | None] = []
    assuntos: list[str] = []
    destinatarios: list[str | None] = []
    for ementa in ementas:
        pref, ass = separar_prefixo_assunto(ementa)
        prefixos.append(pref)
        assuntos.append(ass)
        destinatarios.append(extrair_destinatario(pref))

    t1 = perf_counter()
    print(f'[1/3] Prefixo/assunto/destinatário extraídos para {len(registros)} RICs em {t1 - t0:.2f}s.')

    corpus_tratado = tratar_conectivos_lote(ementas)
    t2 = perf_counter()
    print(f'[2/3] Conectivos/pontuação removidos via spaCy em {t2 - t1:.2f}s.')

    stopwords_lista, meta_entropia = gerar_stopwords_entropia(
        corpus_tratado,
        percentil_entropia=percentil_entropia,
        chunk_size=chunk_size,
    )
    sw_set = set(stopwords_lista)
    keywords_lista = [gerar_keywords_de_tratado(txt, sw_set) for txt in corpus_tratado]
    t3 = perf_counter()
    print(
        f'[3/3] Entropia ({meta_entropia["qtd_stopwords"]} stopwords em vocab={meta_entropia["n_vocabulario"]}) '
        f'e keywords geradas em {t3 - t2:.2f}s.'
    )

    enriquecidos: list[dict] = []
    for r, pref, ass, dest, kw in zip(registros, prefixos, assuntos, destinatarios, keywords_lista):
        enriquecidos.append({
            'id': int(r['id']),
            'ric_id': int(r['ric_id']),
            'origem': r.get('origem') or '',
            'sigla_tipo_ric': r.get('sigla_tipo_ric') or '',
            'num_ric': str(r.get('num_ric') or '').strip(),
            'ano_requerimento': int(r['ano_ric']),
            'destinatario_norm': dest,
            'autores': r.get('autores_texto') or '',
            'dsc_ementa': r.get('ementa') or '',
            'dsc_prefixo': pref,
            'dsc_assunto': ass,
            'keywords_ementa': kw,
        })

    n = len(enriquecidos)
    com_pref = sum(1 for x in enriquecidos if x['dsc_prefixo'])
    com_dest = sum(1 for x in enriquecidos if x['destinatario_norm'])
    kw_vazias = sum(1 for x in enriquecidos if not x['keywords_ementa'])
    estatisticas = {
        'total_rics': n,
        'cobertura_prefixo_qtd': com_pref,
        'cobertura_prefixo_pct': round(100.0 * com_pref / n, 2) if n else 0.0,
        'cobertura_destinatario_qtd': com_dest,
        'cobertura_destinatario_pct': round(100.0 * com_dest / n, 2) if n else 0.0,
        'keywords_vazias_qtd': kw_vazias,
        'media_chars_ementa': round(float(np.mean([len(x['dsc_ementa']) for x in enriquecidos])), 2),
        'media_chars_prefixo': round(
            float(np.mean([len(x['dsc_prefixo']) for x in enriquecidos if x['dsc_prefixo']])), 2
        ),
        'media_chars_assunto': round(float(np.mean([len(x['dsc_assunto']) for x in enriquecidos])), 2),
        'media_chars_keywords': round(float(np.mean([len(x['keywords_ementa']) for x in enriquecidos])), 2),
        'tempo_total_textual_segundos': round(t3 - t0, 2),
        'entropia': meta_entropia,
    }
    return enriquecidos, stopwords_lista, estatisticas


def salvar_derivados_textuais(
    enriquecidos: list[dict],
    stopwords_lista: list[str],
    estatisticas: dict,
) -> dict:
    """Persiste JSONL, CSV, `ids_publicos.npy`, `stopwords_entropia_publico.json` e retorna hashes."""
    arq_jsonl = BASE_DIR / 'snapshot_publico_enriquecido.jsonl'
    with arq_jsonl.open('w', encoding='utf-8') as f:
        for reg in enriquecidos:
            f.write(json.dumps(reg, ensure_ascii=False) + '\n')

    colunas_csv = list(enriquecidos[0].keys())
    arq_csv = BASE_DIR / 'snapshot_publico_enriquecido.csv'
    with arq_csv.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=colunas_csv)
        writer.writeheader()
        writer.writerows(enriquecidos)

    arq_ids = BASE_DIR / 'ids_publicos.npy'
    np.save(arq_ids, np.asarray([r['id'] for r in enriquecidos], dtype=np.int64))

    arq_sw = BASE_DIR / 'stopwords_entropia_publico.json'
    arq_sw.write_text(
        json.dumps(
            {
                'gerado_em_utc': datetime.now(timezone.utc).isoformat(),
                'meta': estatisticas['entropia'],
                'stopwords': stopwords_lista,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding='utf-8',
    )

    return {
        arq.name: {'bytes': arq.stat().st_size, 'sha256': calcular_sha256(arq)}
        for arq in (arq_jsonl, arq_csv, arq_ids, arq_sw)
    }


def executar_geracao_embeddings(
    enriquecidos: list[dict],
    alvo: str,
    batch_size: int,
    device: str | None,
    refazer: bool,
) -> dict:
    """Gera e salva os arquivos `.npy` de embeddings densos selecionados (pulando existentes salvo `--refazer`)."""
    chaves = list(MODELOS_EMBEDDING.keys()) if alvo == 'todos' else [alvo]
    info_embs: dict = {}
    for chave in chaves:
        model_name, campo, nome_arq = MODELOS_EMBEDDING[chave]
        destino = BASE_DIR / nome_arq
        if destino.exists() and not refazer:
            print(f'  [PULADO] {nome_arq} já existe (use --refazer para sobrescrever).')
            arr = np.load(destino, mmap_mode='r')
            info_embs[nome_arq] = {'shape': list(arr.shape), 'dtype': str(arr.dtype), 'modelo': model_name}
            continue

        print(f'  [EMBEDDING] {chave}: {model_name} sobre `{campo}` ({len(enriquecidos)} textos)...')
        t0 = perf_counter()
        matriz = gerar_embeddings_lote(
            [r[campo] for r in enriquecidos],
            model_name=model_name,
            batch_size=batch_size,
            device=device,
        )
        np.save(destino, matriz)
        dt = perf_counter() - t0
        print(f'  [OK] {nome_arq}: shape={matriz.shape} dtype={matriz.dtype} em {dt:.1f}s.')
        info_embs[nome_arq] = {
            'shape': list(matriz.shape),
            'dtype': str(matriz.dtype),
            'modelo': model_name,
            'campo_texto': campo,
            'tempo_segundos': round(dt, 2),
        }
    return info_embs


def parse_args() -> argparse.Namespace:
    """Define os argumentos de linha de comando para rodar derivados textuais e/ou embeddings."""
    parser = argparse.ArgumentParser(description='Reproduz derivados NLP a partir de ric_processados (dbstage).')
    parser.add_argument('--percentil', type=float, default=99.5, help='Percentil de entropia para stopwords (padrão 99.5).')
    parser.add_argument('--chunk-size', type=int, default=1000, help='Tamanho do chunk na entropia (padrão 1000).')
    parser.add_argument('--gerar-embeddings', action='store_true', help='Também gera os arquivos .npy de embeddings.')
    parser.add_argument(
        '--modelo',
        choices=['todos', 'legal_ementa', 'legal_assunto', 'mbert_ementa'],
        default='todos',
        help='Qual(is) matriz(es) de embedding gerar quando --gerar-embeddings estiver ativo.',
    )
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size da inferência SentenceTransformer.')
    parser.add_argument('--device', type=str, default=None, help='Dispositivo PyTorch (ex.: cuda, cpu; padrão auto).')
    parser.add_argument('--refazer', action='store_true', help='Sobrescreve arquivos .npy já existentes.')
    return parser.parse_args()


def main() -> None:
    """Orquestra a leitura do snapshot público, derivados textuais, embeddings opcionais e manifesto."""
    args = parse_args()
    registros = carregar_rics_validos(ARQ_ENTRADA)
    enriquecidos, stopwords_lista, estatisticas = processar_derivados_textuais(
        registros,
        percentil_entropia=args.percentil,
        chunk_size=args.chunk_size,
    )
    arquivos_info = salvar_derivados_textuais(enriquecidos, stopwords_lista, estatisticas)

    embeddings_info = {}
    if args.gerar_embeddings:
        embeddings_info = executar_geracao_embeddings(
            enriquecidos,
            alvo=args.modelo,
            batch_size=args.batch_size,
            device=args.device,
            refazer=args.refazer,
        )

    manifesto = {
        'gerado_em_utc': datetime.now(timezone.utc).isoformat(),
        'entrada': ARQ_ENTRADA.name,
        'estatisticas': estatisticas,
        'arquivos_textuais': arquivos_info,
        'embeddings': embeddings_info,
    }
    arq_manifesto = BASE_DIR / 'manifesto_base_publica.json'
    arq_manifesto.write_text(json.dumps(manifesto, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\nResumo salvo em: {arq_manifesto}')
    print(f'  Cobertura prefixo:      {estatisticas["cobertura_prefixo_pct"]}% ({estatisticas["cobertura_prefixo_qtd"]}/{estatisticas["total_rics"]})')
    print(f'  Cobertura destinatário: {estatisticas["cobertura_destinatario_pct"]}% ({estatisticas["cobertura_destinatario_qtd"]}/{estatisticas["total_rics"]})')
    print(f'  Stopwords entropia:     {estatisticas["entropia"]["qtd_stopwords"]} termos (limiar={estatisticas["entropia"]["limiar_entropia"]})')
    print(f'  Keywords vazias:        {estatisticas["keywords_vazias_qtd"]}')


if __name__ == '__main__':
    main()
