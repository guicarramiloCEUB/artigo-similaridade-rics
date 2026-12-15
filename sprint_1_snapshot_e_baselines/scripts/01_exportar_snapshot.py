#!/usr/bin/env python3
"""
Sprint 1 — Passo 1.2: Exportação somente-leitura e congelamento do Snapshot Experimental.

Executa contra a base local configurada no backend Django do Infoco (sem modificar
nenhuma tabela), aplica o funil objetivo de higienização e grava em:
  sprint_1_snapshot_e_baselines/dados/
    - snapshot_rics.csv          (textos e metadados para inspeção humana)
    - snapshot_rics.jsonl        (textos e metadados sem ambiguidade de escape)
    - ids.npy                    (int64, shape (N,) — trava alinhamento linha-a-linha)
    - emb_legal_ementa.npy       (float32, shape (N, 768))
    - emb_legal_assunto.npy      (float32, shape (N, 768))
    - stopwords_entropia_80.json (lista congelada de stopwords de domínio)
    - manifesto_snapshot.json    (funil de elegibilidade, estatísticas, SHA-256)

Uso:
  /home/guicarramilo/git/infoco/backend/.venv/bin/python \
    /home/guicarramilo/git/artigo-similaridade-rics/sprint_1_snapshot_e_baselines/scripts/01_exportar_snapshot.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

BACKEND_DIR = Path('/home/guicarramilo/git/infoco/backend')
OUT_DIR = Path(__file__).resolve().parents[1] / 'dados'
SEED = 19372
ANO_MIN = 2000
ANO_MAX = 2026
MIN_CHARS_EMENTA = 15

RE_URL = re.compile(r'https?://', re.IGNORECASE)
RE_TESTE_PREFIXO = re.compile(r'^\s*\[teste\]', re.IGNORECASE)


def sha256_arquivo(caminho: Path) -> str:
    """
    Calcula o hash criptográfico SHA-256 de um arquivo lendo-o em blocos de 1 MB.

    Finalidade:
      Garantir rastreabilidade e integridade do snapshot experimental congelado.
      Qualquer alteração posterior nos arquivos exportados será detectada na validação.
    """
    h = hashlib.sha256()
    with caminho.open('rb') as f:
        for bloco in iter(lambda: f.read(1024 * 1024), b''):
            h.update(bloco)
    return h.hexdigest()


def serializar_autores(json_autor) -> str:
    """
    Converte o campo JSON `json_autor` (lista de dicionários de parlamentares) em uma
    string determinística ordenada alfabeticamente e separada por '; '.

    Finalidade:
      Evitar falsas diferenças causadas pela ordem dos coautores no JSON original e
      facilitar a exportação tabular para CSV/JSONL.
    """
    if not isinstance(json_autor, list):
        return ''
    nomes = sorted({(a.get('nome') or '').strip() for a in json_autor if isinstance(a, dict) and a.get('nome')})
    return '; '.join(nomes)


def main() -> None:
    """
    Orquestra a exportação somente-leitura do snapshot congelado a partir do banco local.

    Etapas executadas:
      1. Inicializa o ORM do Django usando `infoco.settings` (sem nenhuma escrita no banco).
      2. Percorre todos os RICs ativos ordenados por `id`, aplicando o funil objetivo de
         higienização (ano válido 2000–2026, ementa >= 15 caracteres, sem URL/prefixo
         `[TESTE]`, e com `embedding_ementa` e `embedding_assunto` presentes).
      3. Persiste textos/metadados (`snapshot_rics.csv` e `.jsonl`), matrizes de vetores
         (`ids.npy`, `emb_legal_ementa.npy`, `emb_legal_assunto.npy`), a lista congelada
         de stopwords de entropia (`stopwords_entropia_80.json`) e o log de excluídos.
      4. Gera `manifesto_snapshot.json` com contagens do funil, estatísticas descritivas
         do corpus e hashes SHA-256 de todos os arquivos produzidos.
    """
    sys.path.insert(0, str(BACKEND_DIR))
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'infoco.settings')

    import django

    django.setup()

    from django.db import connection
    from api.models import Configuracao, Requerimento

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    conn_info = connection.settings_dict
    print(f'[1/4] Conectado somente-leitura em {conn_info["HOST"]}:{conn_info["PORT"]}/{conn_info["NAME"]}')

    total_bruto = Requerimento.objects.with_inactives().count()
    qs_ativos = (
        Requerimento.objects.filter(flg_ativo=True)
        .select_related('nlp')
        .order_by('id')
        .values_list(
            'id',
            'ano_requerimento',
            'siorg_orgao_destinatario',
            'json_autor',
            'dsc_ementa',
            'keywords_ementa',
            'embedding_ementa',
            'nlp__dsc_prefixo',
            'nlp__dsc_assunto',
            'nlp__embedding_assunto',
        )
    )

    funil = {
        'total_bruto': total_bruto,
        'ativos_flg_ativo_true': 0,
        'excluidos_ano_anomalo': 0,
        'excluidos_ementa_curta_ou_vazia': 0,
        'excluidos_url_ou_prefixo_teste': 0,
        'excluidos_sem_embedding_ementa': 0,
        'excluidos_sem_embedding_assunto': 0,
        'total_congelado_final': 0,
    }
    excluidos_log: list[dict] = []

    registros: list[dict] = []
    ids: list[int] = []
    embs_ementa: list[np.ndarray] = []
    embs_assunto: list[np.ndarray] = []

    print('[2/4] Aplicando funil objetivo de higienização...')
    for (
        rid,
        ano,
        siorg,
        json_autor,
        ementa,
        keywords,
        emb_em,
        prefixo,
        assunto,
        emb_ass,
    ) in qs_ativos.iterator(chunk_size=1000):
        funil['ativos_flg_ativo_true'] += 1
        ementa_txt = (ementa or '').strip()

        if ano is None or not (ANO_MIN <= int(ano) <= ANO_MAX):
            funil['excluidos_ano_anomalo'] += 1
            excluidos_log.append({'id': int(rid), 'motivo': 'ano_anomalo', 'ano': ano, 'ementa': ementa_txt[:100]})
            continue

        if len(ementa_txt) < MIN_CHARS_EMENTA:
            funil['excluidos_ementa_curta_ou_vazia'] += 1
            excluidos_log.append({'id': int(rid), 'motivo': 'ementa_curta', 'ano': ano, 'ementa': ementa_txt[:100]})
            continue

        if RE_URL.search(ementa_txt) or RE_TESTE_PREFIXO.search(ementa_txt):
            funil['excluidos_url_ou_prefixo_teste'] += 1
            excluidos_log.append({'id': int(rid), 'motivo': 'url_ou_teste', 'ano': ano, 'ementa': ementa_txt[:100]})
            continue

        if emb_em is None:
            funil['excluidos_sem_embedding_ementa'] += 1
            excluidos_log.append({'id': int(rid), 'motivo': 'sem_embedding_ementa', 'ano': ano, 'ementa': ementa_txt[:100]})
            continue

        if emb_ass is None:
            funil['excluidos_sem_embedding_assunto'] += 1
            excluidos_log.append({'id': int(rid), 'motivo': 'sem_embedding_assunto', 'ano': ano, 'ementa': ementa_txt[:100]})
            continue

        ids.append(int(rid))
        embs_ementa.append(np.asarray(emb_em, dtype=np.float32))
        embs_assunto.append(np.asarray(emb_ass, dtype=np.float32))
        registros.append(
            {
                'id': int(rid),
                'ano_requerimento': int(ano),
                'siorg_orgao_destinatario': int(siorg) if siorg is not None else '',
                'autores': serializar_autores(json_autor),
                'dsc_ementa': ementa_txt,
                'dsc_prefixo': (prefixo or '').strip(),
                'dsc_assunto': (assunto or '').strip(),
                'keywords_ementa': (keywords or '').strip(),
            }
        )

    funil['total_congelado_final'] = len(registros)
    print(f'      Congelados: {funil["total_congelado_final"]} RICs válidos (excluídos: {len(excluidos_log)})')

    print('[3/4] Gravando arquivos do snapshot em', OUT_DIR)
    caminho_csv = OUT_DIR / 'snapshot_rics.csv'
    colunas = [
        'id',
        'ano_requerimento',
        'siorg_orgao_destinatario',
        'autores',
        'dsc_ementa',
        'dsc_prefixo',
        'dsc_assunto',
        'keywords_ementa',
    ]
    with caminho_csv.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=colunas)
        w.writeheader()
        w.writerows(registros)

    caminho_jsonl = OUT_DIR / 'snapshot_rics.jsonl'
    with caminho_jsonl.open('w', encoding='utf-8') as f:
        for reg in registros:
            f.write(json.dumps(reg, ensure_ascii=False) + '\n')

    caminho_ids = OUT_DIR / 'ids.npy'
    np.save(caminho_ids, np.asarray(ids, dtype=np.int64))

    caminho_emb_em = OUT_DIR / 'emb_legal_ementa.npy'
    np.save(caminho_emb_em, np.vstack(embs_ementa).astype(np.float32))

    caminho_emb_ass = OUT_DIR / 'emb_legal_assunto.npy'
    np.save(caminho_emb_ass, np.vstack(embs_assunto).astype(np.float32))

    stopwords_raw = Configuracao.objects.get(nom_alias='stopwords').dsc_valor
    stopwords = [s.strip() for s in stopwords_raw.split(';') if s.strip()]
    caminho_sw = OUT_DIR / 'stopwords_entropia_80.json'
    caminho_sw.write_text(
        json.dumps({'quantidade': len(stopwords), 'stopwords': stopwords}, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )

    caminho_excl = OUT_DIR / 'registros_excluidos_funil.json'
    caminho_excl.write_text(json.dumps(excluidos_log, ensure_ascii=False, indent=2), encoding='utf-8')

    print('[4/4] Gerando manifesto com estatísticas e SHA-256...')
    com_prefixo = sum(1 for r in registros if r['dsc_prefixo'])
    com_keywords = sum(1 for r in registros if r['keywords_ementa'])
    com_siorg = sum(1 for r in registros if r['siorg_orgao_destinatario'] != '')
    anos = [r['ano_requerimento'] for r in registros]

    arquivos = [
        caminho_csv,
        caminho_jsonl,
        caminho_ids,
        caminho_emb_em,
        caminho_emb_ass,
        caminho_sw,
        caminho_excl,
    ]
    manifesto = {
        'gerado_em_utc': datetime.now(timezone.utc).isoformat(),
        'seed_global': SEED,
        'regras_higienizacao': {
            'flg_ativo': True,
            'ano_min': ANO_MIN,
            'ano_max': ANO_MAX,
            'min_chars_ementa': MIN_CHARS_EMENTA,
            'exclui_url': True,
            'exclui_prefixo_teste': True,
            'exige_embedding_ementa': True,
            'exige_embedding_assunto': True,
        },
        'funil_elegibilidade': funil,
        'estatisticas_corpus': {
            'n_final': len(registros),
            'ano_min_efetivo': min(anos) if anos else None,
            'ano_max_efetivo': max(anos) if anos else None,
            'com_prefixo_regex': com_prefixo,
            'cobertura_regex_pct': round(100.0 * com_prefixo / len(registros), 2) if registros else 0.0,
            'com_keywords_nao_vazia': com_keywords,
            'keywords_vazias_pos_entropia': len(registros) - com_keywords,
            'com_siorg': com_siorg,
            'sem_siorg': len(registros) - com_siorg,
            'media_chars_ementa': round(float(np.mean([len(r['dsc_ementa']) for r in registros])), 2),
            'media_chars_prefixo': round(
                float(np.mean([len(r['dsc_prefixo']) for r in registros if r['dsc_prefixo']])), 2
            ),
            'media_chars_assunto': round(float(np.mean([len(r['dsc_assunto']) for r in registros])), 2),
            'media_chars_keywords': round(
                float(np.mean([len(r['keywords_ementa']) for r in registros if r['keywords_ementa']])), 2
            ),
        },
        'arquivos_sha256': {
            arq.name: {'bytes': arq.stat().st_size, 'sha256': sha256_arquivo(arq)} for arq in arquivos
        },
    }
    caminho_manifesto = OUT_DIR / 'manifesto_snapshot.json'
    caminho_manifesto.write_text(json.dumps(manifesto, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Concluído! Manifesto salvo em:', caminho_manifesto)


if __name__ == '__main__':
    main()
