-- Inicialização do banco local de experimentos (100% dados públicos de ric_processados).
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_search;

CREATE TABLE IF NOT EXISTS public.rics_publicos (
    id                  INTEGER PRIMARY KEY,
    ric_id              INTEGER NOT NULL,
    origem              TEXT NOT NULL,
    sigla_tipo_ric      TEXT NOT NULL,
    num_ric             TEXT NOT NULL,
    ano_requerimento    INTEGER NOT NULL,
    destinatario_norm   TEXT,
    autores             TEXT,
    dsc_ementa          TEXT NOT NULL,
    dsc_prefixo         TEXT,
    dsc_assunto         TEXT NOT NULL,
    keywords_ementa     TEXT NOT NULL DEFAULT '',
    embedding_ementa    vector(768),
    embedding_assunto   vector(768)
);

CREATE INDEX IF NOT EXISTS idx_rics_publicos_ano ON public.rics_publicos (ano_requerimento);
CREATE INDEX IF NOT EXISTS idx_rics_publicos_dest ON public.rics_publicos (destinatario_norm);
