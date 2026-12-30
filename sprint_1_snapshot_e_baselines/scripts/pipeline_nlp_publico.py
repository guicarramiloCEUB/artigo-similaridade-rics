#!/usr/bin/env python3
"""
Módulo Autocontido de Pré-Processamento NLP (Fiel ao Infoco e ao service-nlp).

Reúne, sem nenhuma dependência de banco de dados, Django ou microserviço HTTP, as funções
exatas utilizadas em produção para reproduzir integralmente os derivados textuais e vetoriais
a partir da coluna pública `ementa` de `dadosric.ric_processados`:

  1. Separação de prefixo protocolar, assunto e extração/normalização de órgão destinatário
     (fiel a `infoco/backend/api/services/prefixo_assunto.py`).
  2. Remoção de conectivos/pontuação via spaCy (`pt_core_news_md`), cálculo de stopwords por
     entropia de Shannon em chunks de 1.000 documentos (percentil 99,5) e geração de
     `keywords_ementa` (fiel a `service-nlp/app/services/keywords.py`).
  3. Geração em lote de embeddings densos via `sentence-transformers`
     (fiel a `service-nlp/app/services/embedding.py`).
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Sequence

import numpy as np
import spacy
from sklearn.feature_extraction.text import CountVectorizer

# ======================================================================================
# 1. PREFIXO, ASSUNTO E DESTINATÁRIO (fiel a infoco/backend/api/services/prefixo_assunto.py)
# ======================================================================================

MARCADORES_CORTE = (
    r'\bacerca\s+d[aeo]s?\b',
    r'\bsobre\b',
    r'\ba\s+respeito\s+d[aeo]s?\b',
    r'\bquanto\s+[aà]o?s?\b',
    r'\breferentes?\s+[aà]o?s?\b',
    r'\brelativ[oa]s?\s+[aà]o?s?\b',
    r'\bde\s+quanto\s+que\b',
    r'\bcom\s+rela[çc][ãa]o\s+[aà]o?s?\b',
    r'\bem\s+rela[çc][ãa]o\s+[aà]o?s?\b',
)

RE_CORTE = re.compile('|'.join(MARCADORES_CORTE), re.IGNORECASE)
TAMANHO_MINIMO_PREFIXO = 15

_COMPLEMENTO = r'(?P<orgao>d[aeo]s?\s+[^,;:()\[\]\-–—]+)'

PADROES_DESTINATARIO = (
    re.compile(r'minist[ée]rio\s+(?:de\s+estado\s+)?' + _COMPLEMENTO, re.IGNORECASE),
    re.compile(r'minist(?:ro|ra)\s+(?:de\s+estado\s+)?(?:chefe\s+)?' + _COMPLEMENTO, re.IGNORECASE),
    re.compile(r'(?P<orgao>advocacia[\s-]geral\s+da\s+uni[ãa]o)', re.IGNORECASE),
    re.compile(r'(?P<orgao>controladoria[\s-]geral\s+da\s+uni[ãa]o)', re.IGNORECASE),
    re.compile(r'(?P<orgao>banco\s+central\s+do\s+brasil)', re.IGNORECASE),
    re.compile(r'(?P<orgao>casa\s+civil(?:\s+da\s+presid[êe]ncia\s+da\s+rep[úu]blica)?)', re.IGNORECASE),
)

_CAUDA_TERMOS = (
    r'informa[çc][õo]es',
    r'dados',
    r'esclarecimentos',
    r'senhor[ae]?',
    r'sr[ao]?',
    r'excelent[íi]ssim[ao]',
    r'exm[ao]',
    r'para',
    r'por',
    r'solicitando',
    r'requerendo',
    r'apresenta[çc][ãa]o',
    r'quanto',
    r'nos?\s+termos',
    r'no\s+[âa]mbito',
    r'e\s+[àa]o?s?',
    r'e\s+outr[ao]s',
    r'estimativa',
)

RE_CAUDA = re.compile(r'\s+(?:' + '|'.join(_CAUDA_TERMOS) + r')\b.*$', re.IGNORECASE)
RE_CARGO_DUPLICADO = re.compile(r'^minist(?:ro|ra|[ée]rio)\s+d[aeo]s?\s+', re.IGNORECASE)
RE_ESPACOS = re.compile(r'\s+')
RE_PONTUACAO = re.compile(r'[^\w\s]', re.UNICODE)
RE_PREPOSICAO_INICIAL = re.compile(r'^d[aeo]s?\s+', re.IGNORECASE)


def normalizar_espacos(texto: str) -> str:
    """Colapsa espaços, tabulações e quebras de linha em um único espaço e remove bordas."""
    return RE_ESPACOS.sub(' ', texto or '').strip()


def normalizar_destinatario(texto: str) -> str:
    """Normaliza o nome do órgão destinatário (minúsculas, sem preposição inicial, pontuação ou acentos)."""
    if not texto:
        return ''
    texto = normalizar_espacos(texto).lower()
    texto = RE_PREPOSICAO_INICIAL.sub('', texto)
    texto = RE_PONTUACAO.sub(' ', texto)
    texto = unicodedata.normalize('NFKD', texto)
    texto = ''.join(c for c in texto if not unicodedata.combining(c))
    return normalizar_espacos(texto)


def separar_prefixo_assunto(ementa: str) -> tuple[str | None, str]:
    """
    Separa `(dsc_prefixo, dsc_assunto)` da ementa pelo primeiro marcador de corte válido
    (`pos >= 15`). Quando não há corte utilizável, retorna `(None, ementa_normalizada)`.
    """
    texto = normalizar_espacos(ementa)
    if not texto:
        return None, ''

    for corte in RE_CORTE.finditer(texto):
        if corte.start() < TAMANHO_MINIMO_PREFIXO:
            continue
        prefixo = texto[: corte.start()].strip(' ,;:')
        assunto = texto[corte.end() :].strip(' ,;:')
        if not assunto:
            break
        return prefixo, assunto

    return None, texto


def extrair_destinatario(prefixo: str | None) -> str | None:
    """Extrai e normaliza o órgão destinatário a partir do prefixo protocolar (`None` se não casar)."""
    if not prefixo:
        return None

    texto = normalizar_espacos(prefixo)
    for padrao in PADROES_DESTINATARIO:
        casamento = padrao.search(texto)
        if not casamento:
            continue
        orgao = RE_CAUDA.sub('', casamento.group('orgao'))
        orgao = RE_PREPOSICAO_INICIAL.sub('', normalizar_espacos(orgao))
        orgao = RE_CARGO_DUPLICADO.sub('', orgao)
        orgao = normalizar_destinatario(orgao)
        if orgao:
            return orgao
    return None


# ======================================================================================
# 2. STOPWORDS POR ENTROPIA E KEYWORDS (fiel a service-nlp/app/services/keywords.py)
# ======================================================================================

def carregar_spacy_tokenizer(spacy_model: str = 'pt_core_news_md'):
    """
    Carrega o modelo spaCy mantendo apenas a tokenização lexical (suficiente para `is_stop`,
    `is_punct` e `is_space`, produzindo saída 100% idêntica ao `KeywordsService` com ~30× menos tempo).
    """
    return spacy.load(
        spacy_model,
        disable=['tok2vec', 'morphologizer', 'parser', 'lemmatizer', 'attribute_ruler', 'ner'],
    )


def tratar_conectivos_lote(
    textos: Sequence[str],
    spacy_model: str = 'pt_core_news_md',
    batch_size: int = 1000,
) -> list[str]:
    """
    Remove conectivos (`is_stop`), pontuações (`is_punct`) e espaços (`is_space`) de uma lista de
    textos exatamente como `KeywordsService._tratar_conectivos`.
    """
    nlp = carregar_spacy_tokenizer(spacy_model)
    tratados: list[str] = []
    for doc in nlp.pipe((t or '' for t in textos), batch_size=batch_size):
        tratados.append(
            ' '.join(
                token.text
                for token in doc
                if not token.is_stop and not token.is_punct and not token.is_space
            )
        )
    return tratados


def calcular_entropia_chunks(
    corpus_tratado: Sequence[str],
    chunk_size: int = 1000,
) -> tuple[np.ndarray, dict[str, int]]:
    """
    Calcula a entropia acumulada por termo do vocabulário (`CountVectorizer`) em chunks fixos
    de `chunk_size` documentos, replicando fielmente `KeywordsService._calcular_entropia`.
    """
    corpus_nao_vazio = [t for t in corpus_tratado if t]
    vectorizer = CountVectorizer()
    vectorizer.fit(corpus_nao_vazio)

    n_termos = len(vectorizer.vocabulary_)
    entropia = np.zeros(n_termos, dtype=np.float64)

    for start in range(0, len(corpus_nao_vazio), chunk_size):
        chunk_corpus = corpus_nao_vazio[start : start + chunk_size]
        chunk = vectorizer.transform(chunk_corpus).toarray().astype(np.float64)

        row_sums = chunk.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1.0, row_sums)

        freq = chunk / row_sums
        entropia += -np.sum(freq * np.log(freq + 1e-9), axis=0)
        del chunk, row_sums, freq

    return entropia, vectorizer.vocabulary_


def gerar_stopwords_entropia(
    corpus_tratado: Sequence[str],
    percentil_entropia: float = 99.5,
    chunk_size: int = 1000,
) -> tuple[list[str], dict]:
    """
    Seleciona como stopwords de domínio todos os termos cuja entropia é `>= percentil_entropia`
    (padrão `99.5`, idêntico a `KeywordsService._gerar_stop_words`).
    """
    entropia, vocabulario = calcular_entropia_chunks(corpus_tratado, chunk_size=chunk_size)
    threshold = float(np.percentile(entropia, percentil_entropia))
    pares = sorted(
        ((termo, float(entropia[idx])) for termo, idx in vocabulario.items() if entropia[idx] >= threshold),
        key=lambda x: (-x[1], x[0]),
    )
    stopwords_ordenadas = [t for t, _ in pares]
    meta = {
        'percentil_entropia': percentil_entropia,
        'chunk_size': chunk_size,
        'n_vocabulario': len(vocabulario),
        'limiar_entropia': round(threshold, 6),
        'qtd_stopwords': len(stopwords_ordenadas),
        'top_20_entropia': [{'termo': t, 'entropia': round(v, 4)} for t, v in pares[:20]],
    }
    return stopwords_ordenadas, meta


def gerar_keywords_de_tratado(texto_tratado: str, stop_words: Iterable[str]) -> str:
    """
    Filtra as stopwords de entropia sobre um texto já tratado pelo spaCy, replicando
    `KeywordsService.gerar_keywords` (`lower().split()` → remove `stop_words` → `' '.join`).
    """
    if not texto_tratado:
        return ''
    sw_set = stop_words if isinstance(stop_words, set) else {w.lower() for w in stop_words}
    tokens = texto_tratado.lower().split()
    return ' '.join(t for t in tokens if t not in sw_set)


# ======================================================================================
# 3. EMBEDDINGS DENSOS (fiel a service-nlp/app/services/embedding.py)
# ======================================================================================

def gerar_embeddings_lote(
    textos: Sequence[str],
    model_name: str,
    batch_size: int = 64,
    device: str | None = None,
) -> np.ndarray:
    """
    Gera matriz `[N, D]` em `float32` aplicando `texto.strip()` e `SentenceTransformer.encode`,
    fiel a `EmbeddingsService.gerar_embedding` (`dominguesm/legal-bert-base-cased-ptbr` ou
    `bert-base-multilingual-cased`).
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)
    textos_limpos = [(t or '').strip() for t in textos]
    matriz = model.encode(
        textos_limpos,
        batch_size=batch_size,
        convert_to_numpy=True,
        show_progress_bar=True,
        normalize_embeddings=False,
    )
    return np.asarray(matriz, dtype=np.float32)
