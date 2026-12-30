#!/usr/bin/env python3
"""
Sprint 1 (Fonte Pública) — Exportação Somente Leitura de `dadosric.ric_processados` (`dbstage`).

Exporta integralmente a tabela pública `dadosric.ric_processados` (oriunda das APIs abertas da
Câmara dos Deputados e do Senado Federal) em formato portátil (`.jsonl.gz` + `.csv` + manifesto
com SHA-256), replicando fielmente as regras da extração oficial do Infoco
(`api/services/extracao_infoco.py`):
  - `dsc_ementa`: cópia literal de `ementa` (sem nenhuma modificação de texto);
  - `valido_extracao_infoco`: flag booleana que replica `_ric_valido` (exige `sigla_tipo_ric`,
    `num_ric`, `ano_ric`, `origem` e `descricao_situacao` não vazios);
  - deduplicação pela chave natural `(num_ric, ano_ric, sigla_tipo_ric, origem, ric_id)`
    mantendo o registro de maior `data_atualizacao` / `id`.

Uso:
  cd /home/guicarramilo/git/artigo-similaridade-rics
  .venv/bin/python sprint_1_snapshot_e_baselines/scripts/00_exportar_ric_processados_dbstage.py
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import psycopg
from dotenv import dotenv_values

OUT_DIR = Path(__file__).resolve().parents[1] / 'dados_publicos_dbstage'
ENV_INFOCO = Path('/home/guicarramilo/git/infoco/backend/.env')

COLUNAS_PUBLICAS = [
    'id',
    'ric_id',
    'origem',
    'num_ric',
    'ano_ric',
    'sigla_tipo_ric',
    'descricao_tipo_ric',
    'ementa',
    'cod_situacao',
    'descricao_situacao',
    'despacho',
    'autor',
    'link_congresso',
    'link_inteiro_teor',
    'data_inclusao',
    'data_atualizacao',
    'sigla_entidade',
    'casa_identificadora',
]


def conectar_dbstage_somente_leitura() -> psycopg.Connection:
    """Abre conexão PostgreSQL somente leitura ao `dbstage` usando variáveis `DBSTAGE_*` do `.env`."""
    env = dotenv_values(ENV_INFOCO)
    return psycopg.connect(
        dbname=env.get('DBSTAGE_NAME', 'dbstage'),
        user=env.get('DBSTAGE_USER', 'ussam'),
        password=env.get('DBSTAGE_PASSWORD', ''),
        host=env.get('DBSTAGE_HOST', 'localhost'),
        port=env.get('DBSTAGE_PORT', '5432'),
        options='-c default_transaction_read_only=on',
    )


def serializar_valor(valor: object) -> object:
    """Converte timestamps para string ISO-8601 preservando tipos JSON nativos."""
    if isinstance(valor, datetime):
        return valor.isoformat()
    return valor


def checar_ric_valido(reg: dict) -> bool:
    """Replica exatamente `ExtracaoInfocoService._ric_valido` sobre um registro de `ric_processados`."""
    campos = ('sigla_tipo_ric', 'num_ric', 'ano_ric', 'origem', 'descricao_situacao')
    return all(bool(str(reg.get(c) or '').strip()) for c in campos)


def calcular_sha256(caminho: Path) -> str:
    """Calcula o hash SHA-256 de um arquivo em disco para auditoria de integridade do snapshot."""
    h = hashlib.sha256()
    with caminho.open('rb') as f:
        for bloco in iter(lambda: f.read(1 << 20), b''):
            h.update(bloco)
    return h.hexdigest()


def extrair_autores_legivel(autor_json: object) -> str:
    """Extrai nomes de autores em texto legível a partir do campo JSON `autor` da API pública."""
    if not autor_json:
        return ''
    if isinstance(autor_json, str):
        return autor_json.strip()
    itens = autor_json if isinstance(autor_json, list) else [autor_json]
    nomes: list[str] = []
    for it in itens:
        if isinstance(it, dict):
            nome = it.get('nome') or it.get('nomeAutor') or it.get('name') or ''
            if nome:
                nomes.append(str(nome).strip())
        elif it:
            nomes.append(str(it).strip())
    return '; '.join(dict.fromkeys(nomes))


def exportar_snapshot_publico() -> None:
    """Lê `dadosric.ric_processados` do `dbstage` e salva dump completo, CSV filtrado e manifesto."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    sql = f"""
        SELECT {', '.join(COLUNAS_PUBLICAS)}
        FROM dadosric.ric_processados
        ORDER BY id ASC;
    """

    with conectar_dbstage_somente_leitura() as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            linhas = cur.fetchall()

    registros_brutos: list[dict] = []
    for row in linhas:
        reg = {col: serializar_valor(val) for col, val in zip(COLUNAS_PUBLICAS, row)}
        reg['valido_extracao_infoco'] = checar_ric_valido(reg)
        reg['autores_texto'] = extrair_autores_legivel(reg['autor'])
        registros_brutos.append(reg)

    # Replica a deduplicação por chave natural do update_or_create em extracao_infoco.py
    dedup_validos: dict[tuple, dict] = {}
    for reg in registros_brutos:
        if not reg['valido_extracao_infoco']:
            continue
        chave = (
            str(reg['num_ric']).strip(),
            str(reg['ano_ric']).strip(),
            str(reg['sigla_tipo_ric']).strip().lower(),
            str(reg['origem']).strip().lower(),
            int(reg['ric_id']),
        )
        dedup_validos[chave] = reg

    registros_validos = sorted(dedup_validos.values(), key=lambda r: int(r['id']))

    # 1. Dump integral compactado (todos os registros de dadosric.ric_processados)
    arq_bruto = OUT_DIR / 'ric_processados_bruto.jsonl.gz'
    with gzip.open(arq_bruto, 'wt', encoding='utf-8') as f:
        for reg in registros_brutos:
            f.write(json.dumps(reg, ensure_ascii=False) + '\n')

    # 2. Snapshot válido pós-_ric_valido e deduplicação (.jsonl e .csv)
    arq_valido_jsonl = OUT_DIR / 'ric_processados_validos.jsonl'
    with arq_valido_jsonl.open('w', encoding='utf-8') as f:
        for reg in registros_validos:
            f.write(json.dumps(reg, ensure_ascii=False) + '\n')

    colunas_csv = [
        'id',
        'ric_id',
        'origem',
        'sigla_tipo_ric',
        'num_ric',
        'ano_ric',
        'ementa',
        'autores_texto',
        'descricao_situacao',
        'data_inclusao',
        'data_atualizacao',
        'link_congresso',
    ]
    arq_valido_csv = OUT_DIR / 'ric_processados_validos.csv'
    with arq_valido_csv.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=colunas_csv)
        writer.writeheader()
        for reg in registros_validos:
            writer.writerow({c: reg.get(c, '') for c in colunas_csv})

    por_ano = dict(sorted(Counter(str(r['ano_ric']) for r in registros_validos).items()))
    por_origem = dict(Counter(f"{r['origem']} ({r['sigla_tipo_ric']})" for r in registros_validos).most_common())
    excluidos = [
        {
            'id': r['id'],
            'ric_id': r['ric_id'],
            'origem': r['origem'],
            'num_ric': r['num_ric'],
            'ano_ric': r['ano_ric'],
            'sigla_tipo_ric': r['sigla_tipo_ric'],
            'descricao_situacao': r['descricao_situacao'],
        }
        for r in registros_brutos
        if not r['valido_extracao_infoco']
    ]

    manifesto = {
        'gerado_em_utc': datetime.now(timezone.utc).isoformat(),
        'fonte': 'dbstage.dadosric.ric_processados (APIs públicas Câmara dos Deputados e Senado Federal)',
        'total_bruto': len(registros_brutos),
        'excluidos_ric_valido': len(excluidos),
        'total_validos_dedup': len(registros_validos),
        'duplicatas_chave_natural_removidas': sum(1 for r in registros_brutos if r['valido_extracao_infoco'])
        - len(registros_validos),
        'distribuicao_por_ano': por_ano,
        'distribuicao_por_origem_tipo': por_origem,
        'excluidos_detalhe': excluidos,
        'arquivos': {
            arq_bruto.name: {'bytes': arq_bruto.stat().st_size, 'sha256': calcular_sha256(arq_bruto)},
            arq_valido_jsonl.name: {
                'bytes': arq_valido_jsonl.stat().st_size,
                'sha256': calcular_sha256(arq_valido_jsonl),
            },
            arq_valido_csv.name: {'bytes': arq_valido_csv.stat().st_size, 'sha256': calcular_sha256(arq_valido_csv)},
        },
    }
    arq_manifesto = OUT_DIR / 'manifesto_dbstage_publico.json'
    arq_manifesto.write_text(json.dumps(manifesto, indent=2, ensure_ascii=False), encoding='utf-8')

    print(f'Exportação pública concluída em: {OUT_DIR}')
    print(f'  Total bruto:         {manifesto["total_bruto"]}')
    print(f'  Excluídos _ric_val:  {manifesto["excluidos_ric_valido"]}')
    print(f'  Duplicatas dedup:    {manifesto["duplicatas_chave_natural_removidas"]}')
    print(f'  Total válidos:       {manifesto["total_validos_dedup"]}')
    print(f'  Por ano:             {por_ano}')
    print(f'  Por origem/tipo:     {por_origem}')


if __name__ == '__main__':
    exportar_snapshot_publico()
