#!/usr/bin/env python3
"""
Sprint 1 — Passo 1.4: Validação de sanidade e geração do resumo da Sprint 1.

Verifica:
  - Integridade SHA-256 dos arquivos congelados
  - Alinhamento exato de `ids.npy` com `snapshot_rics.jsonl`
  - Shape idêntico (N, 768), dtype float32, zero NaN/Inf e normas positivas em
    `emb_legal_ementa.npy`, `emb_legal_assunto.npy` e `emb_mbert_ementa.npy`
  - Gera `resumo_sprint_1.md` pronto para alimentar a Seção 4.1 e Tabela 1 do artigo.

Uso:
  /home/guicarramilo/git/infoco/backend/.venv/bin/python \
    /home/guicarramilo/git/artigo-similaridade-rics/sprint_1_snapshot_e_baselines/scripts/03_validar_snapshot.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

DADOS_DIR = Path(__file__).resolve().parents[1] / 'dados'
DIM_ESPERADA = 768


def sha256_arquivo(caminho: Path) -> str:
    """
    Recalcula o hash SHA-256 de um arquivo em blocos de 1 MB para conferir integridade
    contra os valores congelados no `manifesto_snapshot.json`.
    """
    h = hashlib.sha256()
    with caminho.open('rb') as f:
        for bloco in iter(lambda: f.read(1024 * 1024), b''):
            h.update(bloco)
    return h.hexdigest()


def validar_matriz(caminho: Path, n_esperado: int) -> dict:
    """
    Executa checagens de sanidade numérica sobre um arquivo `.npy` de embeddings.

    Critérios validados:
      - Existência do arquivo em disco
      - Dimensionalidade exata `(n_esperado, 768)` e tipo `float32`
      - Ausência total de valores `NaN` ou `Inf`
      - Normas L2 estritamente positivas para todos os vetores (evita divisão por zero
        no cálculo da similaridade de cosseno)
    """
    if not caminho.exists():
        return {'existe': False}
    mat = np.load(caminho)
    normas = np.linalg.norm(mat, axis=1)
    ok = (
        mat.ndim == 2
        and mat.shape == (n_esperado, DIM_ESPERADA)
        and mat.dtype == np.float32
        and not np.isnan(mat).any()
        and not np.isinf(mat).any()
        and bool((normas > 0).all())
    )
    return {
        'existe': True,
        'ok': ok,
        'shape': list(mat.shape),
        'dtype': str(mat.dtype),
        'n_nan': int(np.isnan(mat).sum()),
        'n_inf': int(np.isinf(mat).sum()),
        'norma_min': round(float(normas.min()), 4),
        'norma_mediana': round(float(np.median(normas)), 4),
        'norma_max': round(float(normas.max()), 4),
        'tamanho_mb': round(caminho.stat().st_size / 1e6, 2),
        'sha256': sha256_arquivo(caminho),
    }


def main() -> None:
    """
    Executa a auditoria completa de fechamento da Sprint 1 e gera `resumo_sprint_1.md`.

    Etapas executadas:
      1. Verifica o hash SHA-256 de cada arquivo listado em `manifesto_snapshot.json`.
      2. Confirma o alinhamento posicional 1-para-1 entre `ids.npy` e `snapshot_rics.jsonl`.
      3. Valida as três matrizes de embeddings (`emb_legal_ementa`, `emb_legal_assunto` e
         `emb_mbert_ementa`).
      4. Consolida o funil de elegibilidade, estatísticas do corpus e tabela de sanidade
         em `dados/resumo_sprint_1.md`, encerrando com código de saída diferente de zero
         caso exista qualquer inconsistência ou arquivo ausente.
    """
    manifesto_path = DADOS_DIR / 'manifesto_snapshot.json'
    if not manifesto_path.exists():
        print('ERRO: manifesto_snapshot.json não encontrado. Rode 01_exportar_snapshot.py primeiro.')
        sys.exit(1)

    manifesto = json.loads(manifesto_path.read_text(encoding='utf-8'))
    ids = np.load(DADOS_DIR / 'ids.npy')
    n = len(ids)

    erros: list[str] = []
    # 1. Conferir SHA-256 do manifesto
    for nome, meta in manifesto['arquivos_sha256'].items():
        atual = sha256_arquivo(DADOS_DIR / nome)
        if atual != meta['sha256']:
            erros.append(f'SHA-256 divergente para {nome}')

    # 2. Conferir alinhamento jsonl x ids.npy
    ids_jsonl = []
    with (DADOS_DIR / 'snapshot_rics.jsonl').open('r', encoding='utf-8') as f:
        for linha in f:
            ids_jsonl.append(int(json.loads(linha)['id']))
    if not np.array_equal(ids, np.asarray(ids_jsonl, dtype=np.int64)):
        erros.append('Desalinhamento entre ids.npy e snapshot_rics.jsonl')

    # 3. Conferir matrizes de embeddings
    matrizes = {
        'emb_legal_ementa.npy': validar_matriz(DADOS_DIR / 'emb_legal_ementa.npy', n),
        'emb_legal_assunto.npy': validar_matriz(DADOS_DIR / 'emb_legal_assunto.npy', n),
        'emb_mbert_ementa.npy': validar_matriz(DADOS_DIR / 'emb_mbert_ementa.npy', n),
    }
    for nome, info in matrizes.items():
        if not info['existe']:
            erros.append(f'Arquivo ausente: {nome}')
        elif not info['ok']:
            erros.append(f'Falha de sanidade em {nome}: {info}')

    # 4. Gravar resumo_sprint_1.md
    funil = manifesto['funil_elegibilidade']
    est = manifesto['estatisticas_corpus']
    linhas = [
        '# Resumo Auditado — Sprint 1 (Snapshot Congelado)',
        '',
        f'- **Gerado em (UTC):** `{manifesto["gerado_em_utc"]}`',
        f'- **Seed global:** `{manifesto["seed_global"]}`',
        f'- **Status da validação:** {"APROVADO (0 erros)" if not erros else f"PENDÊNCIAS ({len(erros)})"}',
        '',
        '## Funil de Elegibilidade do Corpus',
        '| Etapa | Contagem |',
        '| :--- | :---: |',
        f'| Total bruto em `api_requerimento` | {funil["total_bruto"]} |',
        f'| Ativos (`flg_ativo = TRUE`) | {funil["ativos_flg_ativo_true"]} |',
        f'| Excluídos — ano anômalo (`< 2000` ou `> 2026` ou `NULL`) | -{funil["excluidos_ano_anomalo"]} |',
        f'| Excluídos — ementa curta (`< 15` chars) | -{funil["excluidos_ementa_curta_ou_vazia"]} |',
        f'| Excluídos — URL ou prefixo `[TESTE]` | -{funil["excluidos_url_ou_prefixo_teste"]} |',
        f'| Excluídos — sem `embedding_ementa` | -{funil["excluidos_sem_embedding_ementa"]} |',
        f'| Excluídos — sem `embedding_assunto` | -{funil["excluidos_sem_embedding_assunto"]} |',
        f'| **Total congelado final (`N`)** | **{funil["total_congelado_final"]}** |',
        '',
        '## Estatísticas Descritivas do Snapshot',
        f'- **Janela temporal:** `{est["ano_min_efetivo"]}–{est["ano_max_efetivo"]}`',
        f'- **Cobertura do regex (`dsc_prefixo`):** `{est["com_prefixo_regex"]}/{est["n_final"]}` (`{est["cobertura_regex_pct"]}%`)',
        f'- **Com `keywords_ementa` não vazia:** `{est["com_keywords_nao_vazia"]}/{est["n_final"]}` (`{est["keywords_vazias_pos_entropia"]}` vazias pós-entropia)',
        f'- **Com `siorg_orgao_destinatario`:** `{est["com_siorg"]}/{est["n_final"]}` (`{est["sem_siorg"]}` ausentes)',
        f'- **Comprimento médio (chars):** ementa `{est["media_chars_ementa"]}` · prefixo `{est["media_chars_prefixo"]}` · assunto `{est["media_chars_assunto"]}` · keywords `{est["media_chars_keywords"]}`',
        '',
        '## Sanidade das Matrizes de Embeddings',
        '| Arquivo | Status | Shape | Normas (min / med / max) | Tamanho (MB) |',
        '| :--- | :---: | :---: | :---: | :---: |',
    ]
    for nome, info in matrizes.items():
        if not info['existe']:
            linhas.append(f'| `{nome}` | AUSENTE | — | — | — |')
        else:
            st = 'OK' if info['ok'] else 'ERRO'
            linhas.append(
                f'| `{nome}` | {st} | `{info["shape"]}` | '
                f'`{info["norma_min"]} / {info["norma_mediana"]} / {info["norma_max"]}` | {info["tamanho_mb"]} |'
            )

    if erros:
        linhas += ['', '## Pendências Detectadas'] + [f'- {e}' for e in erros]

    out_md = DADOS_DIR / 'resumo_sprint_1.md'
    out_md.write_text('\n'.join(linhas) + '\n', encoding='utf-8')
    print('\n'.join(linhas))
    print('\nResumo salvo em:', out_md)
    if erros:
        sys.exit(2)


if __name__ == '__main__':
    main()
