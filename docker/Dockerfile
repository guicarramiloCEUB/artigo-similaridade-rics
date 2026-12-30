FROM pgvector/pgvector:0.8.3-pg18-bookworm

# Mesma versão de pg_search (ParadeDB v0.24.1) usada no ambiente do estudo.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates \
    && curl -fsSL -o /tmp/pg-search.deb \
        https://github.com/paradedb/paradedb/releases/download/v0.24.1/postgresql-18-pg-search_0.24.1-1PARADEDB-bookworm_amd64.deb \
    && apt-get install -y --no-install-recommends /tmp/pg-search.deb \
    && rm -rf /tmp/pg-search.deb /var/lib/apt/lists/* \
    && apt-get purge -y curl \
    && apt-get autoremove -y

RUN echo "shared_preload_libraries = 'pg_search'" >> /usr/share/postgresql/postgresql.conf.sample

RUN localedef -i pt_BR -c -f UTF-8 -A /usr/share/locale/locale.alias pt_BR.UTF-8
ENV LANG=pt_BR.utf8
