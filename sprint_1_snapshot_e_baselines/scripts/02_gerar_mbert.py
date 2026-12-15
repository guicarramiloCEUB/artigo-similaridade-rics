#!/usr/bin/env python3
"""
Sprint 1 — Passo 1.3: Geração dos embeddings baseline `bert-base-multilingual-cased` (mBERT).

Suporta dois modos de execução sobre exatamente o mesmo snapshot congelado:
  1. Direto via SentenceTransformer (padrão — usa GPU automaticamente se disponível,
     ou CPU local rodando com o `.venv` do `service-nlp`, exatamente o mesmo encoder
     usado por `EmbeddingsService`).
  2. Via HTTP chamando o `service-nlp` rodando localmente com `--via-http http://localhost:8000`
     (útil se o usuário preferir subir o `service-nlp` com `bert-base-multilingual-cased`).

Também suporta `--checar-paridade-legal` para validar que o ambiente reproduz o
`emb_legal_ementa.npy` do banco com erro cosseno < 1e-4 em 100 documentos sorteados.

Uso local (com venv do service-nlp):
  /home/guicarramilo/git/service-nlp/.venv/bin/python \
    /home/guicarramilo/git/artigo-similaridade-rics/sprint_1_snapshot_e_baselines/scripts/02_gerar_mbert.py

Uso em Google Colab / GPU remota:
  python 02_gerar_mbert.py --dados-dir /content/dados --batch-size 128
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

MODELO_MBERT = 'bert-base-multilingual-cased'
MODELO_LEGAL = 'dominguesm/legal-bert-base-cased-ptbr'
SEED = 19372


def sha256_arquivo(caminho: Path) -> str:
    """
    Calcula o hash SHA-256 de um arquivo em disco (leitura em blocos de 1 MB).

    Finalidade:
      Registrar a impressão digital de `emb_mbert_ementa.npy` em `ambiente_mbert.json`
      para auditoria e reprodutibilidade.
    """
    h = hashlib.sha256()
    with caminho.open('rb') as f:
        for bloco in iter(lambda: f.read(1024 * 1024), b''):
            h.update(bloco)
    return h.hexdigest()


def carregar_textos(dados_dir: Path) -> tuple[list[int], list[str]]:
    """
    Lê `snapshot_rics.jsonl` preservando exatamente a ordem congelada das linhas.

    Retorno:
      Tupla `(ids, textos)` onde `ids` contém os identificadores inteiros dos RICs e
      `textos` contém as respectivas ementas (`dsc_ementa`) normalizadas com `.strip()`.
    """
    caminho_jsonl = dados_dir / 'snapshot_rics.jsonl'
    ids, textos = [], []
    with caminho_jsonl.open('r', encoding='utf-8') as f:
        for linha in f:
            reg = json.loads(linha)
            ids.append(int(reg['id']))
            textos.append(reg['dsc_ementa'].strip())
    return ids, textos


def gerar_via_sentence_transformer(textos: list[str], model_name: str, batch_size: int) -> tuple[np.ndarray, dict]:
    """
    Codifica a lista de ementas diretamente usando `SentenceTransformer` em lotes.

    Comportamento:
      - Detecta automaticamente o melhor acelerador disponível (`cuda`, `mps` ou `cpu`).
      - Mantém `normalize_embeddings=False` para espelhar exatamente o comportamento de
        `EmbeddingsService.gerar_embedding()` do `service-nlp`.
      - Retorna a matriz `(N, 768)` em `float32` e um dicionário com metadados do ambiente
        (dispositivo, GPU, versão do PyTorch, `batch_size` e tempo decorrido).
    """
    import torch
    from sentence_transformers import SentenceTransformer

    device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f'Carregando {model_name} em device={device} (batch_size={batch_size})...')
    t0 = time.perf_counter()
    model = SentenceTransformer(model_name, device=device)
    vetores = model.encode(
        textos,
        batch_size=batch_size,
        convert_to_numpy=True,
        show_progress_bar=True,
        normalize_embeddings=False,
    )
    elapsed = time.perf_counter() - t0
    info = {
        'modo': 'sentence_transformers_direto',
        'device': device,
        'gpu_nome': torch.cuda.get_device_name(0) if device == 'cuda' else None,
        'torch_version': torch.__version__,
        'batch_size': batch_size,
        'tempo_segundos': round(elapsed, 2),
    }
    return np.asarray(vetores, dtype=np.float32), info


def gerar_via_http(textos: list[str], base_url: str, workers: int) -> tuple[np.ndarray, dict]:
    """
    Codifica as ementas chamando o endpoint HTTP `/embedding/gerar` do `service-nlp`
    rodando localmente (modo alternativo ativado via `--via-http`).

    Comportamento:
      - Envia requisições concorrentes controladas por `ThreadPoolExecutor(workers)`
        preservando a ordem exata da lista `textos` via `pool.map`.
      - Retorna a matriz `(N, 768)` em `float32` e metadados de execução HTTP.
    """
    import urllib.request

    endpoint = base_url.rstrip('/') + '/embedding/gerar'
    print(f'Chamando {endpoint} para {len(textos)} documentos (workers={workers})...')
    t0 = time.perf_counter()

    def um(texto: str) -> list[float]:
        """Envia uma única ementa via POST JSON ao endpoint `/embedding/gerar` e retorna o vetor."""
        payload = json.dumps({'text': texto}).encode('utf-8')
        req = urllib.request.Request(endpoint, data=payload, headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode('utf-8'))

    vetores = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, vec in enumerate(pool.map(um, textos), start=1):
            vetores.append(vec)
            if i % 500 == 0 or i == len(textos):
                print(f'  progresso: {i}/{len(textos)} ({time.perf_counter() - t0:.1f}s)')

    elapsed = time.perf_counter() - t0
    info = {
        'modo': 'service_nlp_http',
        'endpoint': endpoint,
        'workers': workers,
        'tempo_segundos': round(elapsed, 2),
    }
    return np.asarray(vetores, dtype=np.float32), info


def checar_paridade_legal(dados_dir: Path, textos: list[str], batch_size: int) -> dict:
    """
    Verifica a equivalência numérica entre o ambiente de execução atual e os vetores
    `emb_legal_ementa.npy` já armazenados no banco pelo `service-nlp`.

    Como funciona:
      Sorteia 100 documentos determinísticos (`SEED = 19372`), recalcula o embedding com
      `dominguesm/legal-bert-base-cased-ptbr` e mede a maior diferença de cosseno `|1 - cos|`.
      Um valor < 1e-4 comprova paridade justa entre os dois modelos no experimento.
    """
    emb_banco = np.load(dados_dir / 'emb_legal_ementa.npy')
    rng = np.random.default_rng(SEED)
    idxs = sorted(rng.choice(len(textos), size=min(100, len(textos)), replace=False).tolist())
    amostra = [textos[i] for i in idxs]
    recalculados, _ = gerar_via_sentence_transformer(amostra, MODELO_LEGAL, batch_size=batch_size)
    originais = emb_banco[idxs]
    cos = np.sum(recalculados * originais, axis=1) / (
        np.linalg.norm(recalculados, axis=1) * np.linalg.norm(originais, axis=1)
    )
    max_diff = float(np.max(np.abs(1.0 - cos)))
    print(f'Paridade Legal-BERT (100 docs): min_cos={float(np.min(cos)):.8f} | max_|1-cos|={max_diff:.2e}')
    return {'n_amostra': len(idxs), 'min_cosseno': float(np.min(cos)), 'max_erro_cosseno': max_diff}


def main() -> None:
    """
    Ponto de entrada CLI para gerar o baseline `emb_mbert_ementa.npy`.

    Etapas executadas:
      1. Lê os argumentos de linha de comando (`--dados-dir`, `--modelo`, `--batch-size`,
         `--via-http`, `--checar-paridade-legal`).
      2. Carrega `snapshot_rics.jsonl` e verifica alinhamento estrito com `ids.npy`.
      3. Opcionalmente executa a checagem de paridade do `Legal-BERT`.
      4. Gera todos os embeddings do modelo especificado, salva `emb_mbert_ementa.npy`
         e registra metadados, tempo de execução e SHA-256 em `ambiente_mbert.json`.
    """
    parser = argparse.ArgumentParser(description='Gera emb_mbert_ementa.npy sobre o snapshot congelado.')
    parser.add_argument(
        '--dados-dir',
        type=Path,
        default=Path(__file__).resolve().parents[1] / 'dados',
        help='Diretório contendo snapshot_rics.jsonl e ids.npy.',
    )
    parser.add_argument('--modelo', default=MODELO_MBERT, help='Nome do modelo HuggingFace.')
    parser.add_argument('--batch-size', type=int, default=64, help='Tamanho do lote no encode().')
    parser.add_argument('--via-http', default=None, help='URL do service-nlp (ex.: http://localhost:8000).')
    parser.add_argument('--workers', type=int, default=4, help='Concorrência HTTP no modo --via-http.')
    parser.add_argument(
        '--checar-paridade-legal',
        action='store_true',
        help='Valida equivalência numérica contra emb_legal_ementa.npy em 100 docs.',
    )
    args = parser.parse_args()

    ids, textos = carregar_textos(args.dados_dir)
    ids_ref = np.load(args.dados_dir / 'ids.npy')
    if len(ids) != len(ids_ref) or not np.array_equal(np.asarray(ids, dtype=np.int64), ids_ref):
        raise RuntimeError('Desalinhamento entre snapshot_rics.jsonl e ids.npy!')

    paridade = None
    if args.checar_paridade_legal:
        paridade = checar_paridade_legal(args.dados_dir, textos, batch_size=args.batch_size)

    if args.via_http:
        matriz, exec_info = gerar_via_http(textos, args.via_http, workers=args.workers)
    else:
        matriz, exec_info = gerar_via_sentence_transformer(textos, args.modelo, batch_size=args.batch_size)

    out_npy = args.dados_dir / 'emb_mbert_ementa.npy'
    np.save(out_npy, matriz)

    ambiente = {
        'gerado_em_utc': datetime.now(timezone.utc).isoformat(),
        'modelo': args.modelo,
        'n_documentos': len(textos),
        'shape': list(matriz.shape),
        'dtype': str(matriz.dtype),
        'sha256': sha256_arquivo(out_npy),
        'python_version': platform.python_version(),
        'sistema': platform.platform(),
        'execucao': exec_info,
        'paridade_legal_bert': paridade,
    }
    out_json = args.dados_dir / 'ambiente_mbert.json'
    out_json.write_text(json.dumps(ambiente, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Concluído! Salvo {out_npy} ({matriz.shape}, {out_npy.stat().st_size / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
