#!/usr/bin/env python3
"""
Sprint 3 — Passo 3.1: Gerador dos 4 Formulários HTML Cegos e Offline para Avaliação Humana.

Lê as 4 amostras congeladas da Sprint 2, embaralha itens e ordem A/B com `SEED = 19372`,
salva a chave secreta isoladamente em `formularios/gabarito_cego_seed19372.json` e gera
4 aplicações HTML autocontidas (zero dependências externas, salvamento automático em
`localStorage`, atalhos de teclado, modo claro/escuro nativo e exportação JSON):

  1. `01_trec_pooling_438_pares.html`      (Exp. 1B — 30 consultas × pool desduplicado)
  2. `02_precisao_clusters_100_pares.html` (Exp. 4A — 100 pares estratificados em 5 faixas)
  3. `03_auditoria_colisao_18_grupos.html` (Exp. 2  — 18 grupos COLISAO_FORMULA)
  4. `04_rotulagem_ab_40_clusters.html`    (Exp. 4B — 40 clusters A/B cegos v1 vs v2.1)

Uso:
  cd /home/guicarramilo/git/artigo-similaridade-rics
  .venv/bin/python sprint_3_avaliacao_humana_cega/scripts/01_gerar_formularios_cegos.py
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DADOS_S1_DIR = ROOT_DIR / 'sprint_1_snapshot_e_baselines' / 'dados'
RES_S2_DIR = ROOT_DIR / 'sprint_2_experimentos_automaticos' / 'resultados'
FORM_DIR = Path(__file__).resolve().parents[1] / 'formularios'

SEED = 19372

CSS_BASE = """
:root {
  color-scheme: light dark;
  --bg-light: #f6f7f9;
  --bg-dark: #111317;
  --card-light: #ffffff;
  --card-dark: #1a1d24;
  --text-light: #1a1f29;
  --text-dark: #eceff4;
  --muted-light: #525d70;
  --muted-dark: #9aa5b8;
  --border-light: #d0d7e2;
  --border-dark: #303746;
  --brand-light: #0b57d0;
  --brand-dark: #7cacf8;
  --brand-text-light: #ffffff;
  --brand-text-dark: #081c3a;
  --ok-light: #137333;
  --ok-dark: #81c995;
  --warn-light: #b06000;
  --warn-dark: #fdd663;
  --bg: var(--bg-light);
  --card: var(--card-light);
  --text: var(--text-light);
  --muted: var(--muted-light);
  --border: var(--border-light);
  --brand: var(--brand-light);
  --brand-text: var(--brand-text-light);
  --ok: var(--ok-light);
  --warn: var(--warn-light);
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: var(--bg-dark);
    --card: var(--card-dark);
    --text: var(--text-dark);
    --muted: var(--muted-dark);
    --border: var(--border-dark);
    --brand: var(--brand-dark);
    --brand-text: var(--brand-text-dark);
    --ok: var(--ok-dark);
    --warn: var(--warn-dark);
  }
}
@supports (color: light-dark(white, black)) {
  :root {
    --bg: light-dark(var(--bg-light), var(--bg-dark));
    --card: light-dark(var(--card-light), var(--card-dark));
    --text: light-dark(var(--text-light), var(--text-dark));
    --muted: light-dark(var(--muted-light), var(--muted-dark));
    --border: light-dark(var(--border-light), var(--border-dark));
    --brand: light-dark(var(--brand-light), var(--brand-dark));
    --brand-text: light-dark(var(--brand-text-light), var(--brand-text-dark));
    --ok: light-dark(var(--ok-light), var(--ok-dark));
    --warn: light-dark(var(--warn-light), var(--warn-dark));
  }
}
html { accent-color: var(--brand); }
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  line-height: 1.5;
  background: var(--bg);
  color: var(--text);
}
.skip-link:where(:not(:focus-within, :active)) {
  position: absolute;
  clip-path: inset(50%);
  overflow: hidden;
  width: 1px;
  height: 1px;
  white-space: nowrap;
}
header {
  position: sticky;
  top: 0;
  z-index: 10;
  background: var(--card);
  border-bottom: 1px solid var(--border);
  padding: 0.9rem 1.25rem;
}
.header-inner, main {
  max-width: 980px;
  margin-inline: auto;
}
main { padding: 1.25rem; }
h1 { font-size: 1.25rem; margin: 0 0 0.4rem 0; }
h2 { font-size: 1.05rem; margin: 0 0 0.5rem 0; }
.meta-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.75rem;
  align-items: center;
  justify-content: space-between;
}
.controls-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 0.6rem;
  align-items: center;
  margin-block-start: 0.6rem;
}
label { font-weight: 600; font-size: 0.92rem; }
input[type="text"], select {
  font: inherit;
  font-size: max(1rem, 0.95em);
  padding: 0.45rem 0.65rem;
  min-block-size: 40px;
  border: 1px solid var(--border);
  border-radius: 6px;
  background: var(--bg);
  color: var(--text);
}
button {
  font: inherit;
  font-size: 0.92rem;
  font-weight: 600;
  min-block-size: 40px;
  padding: 0.45rem 0.9rem;
  border-radius: 6px;
  border: 1px solid var(--border);
  background: var(--card);
  color: var(--text);
  cursor: pointer;
}
button.primary {
  background: var(--brand);
  color: var(--brand-text);
  border-color: var(--brand);
}
:where(button, input, select, a):focus-visible {
  outline: 3px solid var(--brand);
  outline-offset: 2px;
}
progress {
  inline-size: 100%;
  block-size: 10px;
  margin-block-start: 0.5rem;
}
.rubrica, .card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 1rem 1.15rem;
  margin-block-end: 1rem;
}
.rubrica { font-size: 0.9rem; }
.rubrica ul { margin: 0.35rem 0 0 1.2rem; padding: 0; }
.doc-box {
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 0.85rem 1rem;
  margin-block-end: 0.85rem;
}
.doc-tag {
  display: inline-block;
  font-size: 0.78rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.03em;
  color: var(--muted);
  margin-block-end: 0.25rem;
}
.doc-text { margin: 0; white-space: pre-wrap; font-size: 0.98rem; }
fieldset {
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 0.75rem 1rem;
  margin-block: 0.75rem;
}
legend { font-weight: 700; padding-inline: 0.35rem; font-size: 0.92rem; }
.radio-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.75rem;
  margin-block-start: 0.35rem;
}
.radio-opt {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  min-block-size: 44px;
  padding: 0.35rem 0.75rem;
  border: 1px solid var(--border);
  border-radius: 8px;
  cursor: pointer;
  background: var(--bg);
}
.radio-opt:has(input:checked) {
  border-color: var(--brand);
  box-shadow: inset 0 0 0 1px var(--brand);
}
.nav-footer {
  display: flex;
  flex-wrap: wrap;
  gap: 0.6rem;
  justify-content: space-between;
  align-items: center;
  margin-block-start: 1rem;
}
.status-banner {
  font-size: 0.88rem;
  color: var(--ok);
  min-block-size: 1.3rem;
}
.kbd {
  display: inline-block;
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 0.05rem 0.35rem;
  font-family: ui-monospace, monospace;
  font-size: 0.82rem;
}
.list-ementas { margin: 0.4rem 0 0 1.1rem; padding: 0; }
.list-ementas li { margin-block-end: 0.45rem; font-size: 0.94rem; }
.ab-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
  gap: 0.85rem;
  margin-block: 0.75rem;
}
.ab-title { font-size: 1.05rem; font-weight: 700; margin: 0.25rem 0 0 0; }
"""


def carregar_registros_snapshot() -> dict[int, dict]:
    """Carrega `snapshot_rics.jsonl` em um mapa `{id: registro}` para popular textos nos formulários."""
    mapa: dict[int, dict] = {}
    with (DADOS_S1_DIR / 'snapshot_rics.jsonl').open('r', encoding='utf-8') as f:
        for linha in f:
            r = json.loads(linha)
            mapa[int(r['id'])] = r
    return mapa


def escapar_json_para_script(obj: object) -> str:
    """Serializa um objeto Python em JSON seguro para embutir em `<script type="application/json">`."""
    return json.dumps(obj, ensure_ascii=False).replace('</', '<\\/')


def montar_html_shell(
    titulo_pagina: str,
    titulo_h1: str,
    storage_key: str,
    prefixo_arquivo: str,
    rubrica_html: str,
    payload_dados: dict,
    script_logica_js: str,
) -> str:
    """
    Constrói o esqueleto HTML5 acessível (Modern Web Guidance: `color-scheme`, landmarks,
    skip-link, `<progress>`, live region `role="status"` e `<script type="application/json">`
    sem handlers inline) compartilhado pelos 4 formulários cegos da Sprint 3.
    """
    dados_json = escapar_json_para_script(payload_dados)
    return f"""<!doctype html>
<html lang="pt-BR">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light dark">
  <title>{titulo_pagina}</title>
  <style>{CSS_BASE}</style>
</head>
<body>
  <a class="skip-link" href="#conteudo-principal">Ir para o formulário</a>
  <header>
    <div class="header-inner">
      <div class="meta-row">
        <h1>{titulo_h1}</h1>
        <span id="contador-progresso" aria-live="off">0 / 0</span>
      </div>
      <progress id="barra-progresso" max="1" value="0" aria-label="Progresso da avaliação"></progress>
      <div class="controls-bar">
        <label for="input-avaliador">Avaliador:</label>
        <input id="input-avaliador" name="avaliador" type="text" placeholder="ex.: avaliador_1" autocomplete="name" autocorrect="off" spellcheck="false">
        <button id="btn-proximo-pendente" type="button">Ir para próximo pendente</button>
        <button id="btn-exportar" type="button" class="primary">Exportar JSON</button>
        <button id="btn-importar" type="button">Importar JSON</button>
        <input id="input-importar-arquivo" type="file" accept="application/json" hidden>
        <span id="status-msg" class="status-banner" role="status" aria-live="polite"></span>
      </div>
    </div>
  </header>
  <main id="conteudo-principal" tabindex="-1">
    <section class="rubrica" aria-label="Rubrica de avaliação">
      {rubrica_html}
    </section>
    <form id="form-avaliacao" novalidate>
      <div id="area-item"></div>
      <nav class="nav-footer" aria-label="Navegação entre itens">
        <div>
          <button id="btn-anterior" type="button">← Anterior</button>
          <button id="btn-proximo" type="button">Próximo →</button>
        </div>
        <span id="indice-atual"></span>
      </nav>
    </form>
  </main>
  <script id="dados-formulario" type="application/json">{dados_json}</script>
  <script>
    (() => {{
      const STORAGE_KEY = {json.dumps(storage_key)};
      const PREFIXO_ARQ = {json.dumps(prefixo_arquivo)};
      const PAYLOAD = JSON.parse(document.getElementById('dados-formulario').textContent);

      const elAval = document.getElementById('input-avaliador');
      const elArea = document.getElementById('area-item');
      const elProg = document.getElementById('barra-progresso');
      const elCont = document.getElementById('contador-progresso');
      const elIdx = document.getElementById('indice-atual');
      const elStatus = document.getElementById('status-msg');
      const elImportFile = document.getElementById('input-importar-arquivo');

      let estado = {{ avaliador: '', respostas: {{}}, indice: 0 }};
      try {{
        const salvo = localStorage.getItem(STORAGE_KEY);
        if (salvo) estado = Object.assign(estado, JSON.parse(salvo));
      }} catch (_) {{}}
      elAval.value = estado.avaliador || '';

      function salvar(msg) {{
        estado.avaliador = elAval.value.trim();
        try {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(estado)); }} catch (_) {{}}
        atualizarProgresso();
        if (msg) {{ elStatus.textContent = msg; }}
      }}

      function el(tag, attrs, text) {{
        const node = document.createElement(tag);
        if (attrs) {{
          for (const [k, v] of Object.entries(attrs)) {{
            if (k === 'className') node.className = v;
            else node.setAttribute(k, v);
          }}
        }}
        if (text !== undefined && text !== null) node.textContent = String(text);
        return node;
      }}

      {script_logica_js}

      elAval.addEventListener('input', () => salvar('Avaliador salvo.'));
      document.getElementById('btn-anterior').addEventListener('click', () => {{
        if (estado.indice > 0) {{ estado.indice--; salvar(); renderizar(); }}
      }});
      document.getElementById('btn-proximo').addEventListener('click', () => {{
        if (estado.indice < PAYLOAD.itens.length - 1) {{ estado.indice++; salvar(); renderizar(); }}
      }});
      document.getElementById('btn-proximo-pendente').addEventListener('click', () => {{
        const prox = PAYLOAD.itens.findIndex((it) => !itemCompleto(it));
        if (prox >= 0) {{ estado.indice = prox; salvar(); renderizar(); }}
        else {{ elStatus.textContent = 'Todos os itens já foram preenchidos!'; }}
      }});
      document.getElementById('btn-exportar').addEventListener('click', () => {{
        const aval = (elAval.value.trim() || 'sem_nome').replace(/[^a-zA-Z0-9_-]/g, '_');
        const out = {{
          tarefa: PAYLOAD.tarefa,
          seed: PAYLOAD.seed,
          avaliador: elAval.value.trim() || 'sem_nome',
          exportado_em_utc: new Date().toISOString(),
          total_itens: PAYLOAD.itens.length,
          respondidos: PAYLOAD.itens.filter(itemCompleto).length,
          respostas: estado.respostas,
        }};
        const blob = new Blob([JSON.stringify(out, null, 2)], {{ type: 'application/json' }});
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = `${{PREFIXO_ARQ}}_${{aval}}.json`;
        a.click();
        URL.revokeObjectURL(a.href);
        salvar(`Exportado ${{a.download}} (${{out.respondidos}}/${{out.total_itens}}).`);
      }});
      document.getElementById('btn-importar').addEventListener('click', () => elImportFile.click());
      elImportFile.addEventListener('change', (ev) => {{
        const arq = ev.target.files[0];
        if (!arq) return;
        const reader = new FileReader();
        reader.onload = () => {{
          try {{
            const imp = JSON.parse(reader.result);
            if (imp.respostas) estado.respostas = imp.respostas;
            if (imp.avaliador) {{ estado.avaliador = imp.avaliador; elAval.value = imp.avaliador; }}
            salvar('Backup importado com sucesso.');
            renderizar();
          }} catch (_) {{ elStatus.textContent = 'Erro ao ler JSON importado.'; }}
        }};
        reader.readAsText(arq);
      }});

      atualizarProgresso();
      renderizar();
    }})();
  </script>
</body>
</html>
"""


def preparar_formulario_trec(reg_por_id: dict[int, dict]) -> tuple[str, dict]:
    """
    Gera `01_trec_pooling_438_pares.html` (Exp. 1B) agrupado por consulta para agilizar
    a leitura, embaralhando a ordem das consultas e dos candidatos sem revelar sistemas/scores.
    """
    pool_raw = json.loads((RES_S2_DIR / 'pool_trec_30_6sistemas.json').read_text(encoding='utf-8'))
    rng = random.Random(SEED + 1)
    chaves_q = list(pool_raw.keys())
    rng.shuffle(chaves_q)

    itens_html = []
    gabarito_pares = {}
    seq = 0
    for ordem_q, q_str in enumerate(chaves_q, start=1):
        bloco = pool_raw[q_str]
        q_id = int(bloco['query_id'])
        cands = list(bloco['candidatos_pool_top5'])
        rng.shuffle(cands)
        for ordem_c, cid in enumerate(cands, start=1):
            seq += 1
            chave_item = f'T{seq:04d}'
            itens_html.append(
                {
                    'item_id': chave_item,
                    'grupo_label': f'Consulta {ordem_q}/{len(chaves_q)} · Candidato {ordem_c}/{len(cands)}',
                    'ano_a': reg_por_id[q_id]['ano_requerimento'],
                    'ementa_a': reg_por_id[q_id]['dsc_ementa'],
                    'ano_b': reg_por_id[cid]['ano_requerimento'],
                    'ementa_b': reg_por_id[cid]['dsc_ementa'],
                }
            )
            gabarito_pares[chave_item] = {
                'query_id': q_id,
                'cand_id': int(cid),
                'sistemas_origem': bloco['origem_por_candidato'][str(cid)],
            }

    rubrica = """
      <strong>Rubrica (Exp. 1B — Busca 1-N, avaliação cega):</strong>
      Atalhos: <span class="kbd">0</span> <span class="kbd">1</span> <span class="kbd">2</span> selecionam a nota e avançam · <span class="kbd">←</span> / <span class="kbd">→</span> navegam.
      <ul>
        <li><strong>0 — Não relacionado:</strong> temas distintos (mesmo que para o mesmo ministério).</li>
        <li><strong>1 — Parcialmente relacionado:</strong> mesma grande área, mas fatos/objetos diferentes.</li>
        <li><strong>2 — Mesmo tema / Demanda correlata:</strong> mesmo fato, política específica ou programa; exige coesão de resposta.</li>
      </ul>
    """
    js_pares = """
      function itemCompleto(it) { return estado.respostas[it.item_id] !== undefined; }
      function atualizarProgresso() {
        const done = PAYLOAD.itens.filter(itemCompleto).length;
        elProg.max = PAYLOAD.itens.length;
        elProg.value = done;
        elCont.textContent = `${done} / ${PAYLOAD.itens.length} respondidos`;
      }
      function renderizar() {
        const it = PAYLOAD.itens[estado.indice];
        elIdx.textContent = `Item ${estado.indice + 1} de ${PAYLOAD.itens.length} (${it.item_id})`;
        elArea.textContent = '';

        const card = el('section', { className: 'card' });
        card.appendChild(el('h2', null, it.grupo_label));

        const boxA = el('div', { className: 'doc-box' });
        boxA.appendChild(el('span', { className: 'doc-tag' }, `Requerimento de Referência (${it.ano_a})`));
        boxA.appendChild(el('p', { className: 'doc-text' }, it.ementa_a));
        card.appendChild(boxA);

        const boxB = el('div', { className: 'doc-box' });
        boxB.appendChild(el('span', { className: 'doc-tag' }, `Requerimento Candidato (${it.ano_b})`));
        boxB.appendChild(el('p', { className: 'doc-text' }, it.ementa_b));
        card.appendChild(boxB);

        const fs = el('fieldset');
        fs.appendChild(el('legend', null, 'Grau de relação temática entre os dois requerimentos'));
        const row = el('div', { className: 'radio-row' });
        const atual = estado.respostas[it.item_id];
        const opcoes = [
          [0, '0 — Não relacionado'],
          [1, '1 — Parcialmente relacionado'],
          [2, '2 — Mesmo tema / Correlato'],
        ];
        for (const [val, txt] of opcoes) {
          const rid = `opt-${it.item_id}-${val}`;
          const lbl = el('label', { className: 'radio-opt', for: rid });
          const inp = el('input', { type: 'radio', id: rid, name: `resp-${it.item_id}`, value: String(val) });
          if (atual === val) inp.checked = true;
          inp.addEventListener('change', () => {
            estado.respostas[it.item_id] = val;
            salvar(`Salvo ${it.item_id} = ${val}`);
          });
          lbl.appendChild(inp);
          lbl.appendChild(document.createTextNode(txt));
          row.appendChild(lbl);
        }
        fs.appendChild(row);
        card.appendChild(fs);
        elArea.appendChild(card);
      }
      document.addEventListener('keydown', (e) => {
        if (document.activeElement === elAval || e.isComposing) return;
        const it = PAYLOAD.itens[estado.indice];
        if (e.key === '0' || e.key === '1' || e.key === '2') {
          estado.respostas[it.item_id] = Number(e.key);
          if (estado.indice < PAYLOAD.itens.length - 1) estado.indice++;
          salvar(`Salvo ${it.item_id} = ${e.key}`);
          renderizar();
        } else if (e.key === 'ArrowRight' && estado.indice < PAYLOAD.itens.length - 1) {
          estado.indice++; salvar(); renderizar();
        } else if (e.key === 'ArrowLeft' && estado.indice > 0) {
          estado.indice--; salvar(); renderizar();
        }
      });
    """
    html = montar_html_shell(
        'Avaliação Cega 01 — TREC Pooling (438 pares)',
        '01 · Avaliação Cega — Busca 1-N (TREC Pooling)',
        's3_trec_pooling_v1',
        'resp_01_trec_pooling',
        rubrica,
        {'tarefa': 'exp1b_trec_pooling', 'seed': SEED, 'itens': itens_html},
        js_pares,
    )
    return html, gabarito_pares


def preparar_formulario_precisao_100(reg_por_id: dict[int, dict]) -> tuple[str, dict]:
    """
    Gera `02_precisao_clusters_100_pares.html` (Exp. 4A) embaralhando os 100 pares
    estratificados em 5 faixas de cosseno sem revelar faixa, cosseno ou RRF.
    """
    pares = json.loads((RES_S2_DIR / 'sprint3_pares_tematicos_100.json').read_text(encoding='utf-8'))
    rng = random.Random(SEED + 2)
    ordem = list(range(len(pares)))
    rng.shuffle(ordem)

    itens_html = []
    gabarito = {}
    for pos, idx in enumerate(ordem, start=1):
        p = pares[idx]
        chave = f'P{pos:03d}'
        a, b = int(p['id_a']), int(p['id_b'])
        itens_html.append(
            {
                'item_id': chave,
                'grupo_label': f'Par Temático {pos} de {len(pares)}',
                'ano_a': reg_por_id[a]['ano_requerimento'],
                'ementa_a': reg_por_id[a]['dsc_ementa'],
                'ano_b': reg_por_id[b]['ano_requerimento'],
                'ementa_b': reg_por_id[b]['dsc_ementa'],
            }
        )
        gabarito[chave] = p

    rubrica = """
      <strong>Rubrica (Exp. 4A — Precisão dos Clusters TEMATICO, avaliação cega):</strong>
      Atalhos: <span class="kbd">0</span> <span class="kbd">1</span> <span class="kbd">2</span> selecionam e avançam · <span class="kbd">←</span> / <span class="kbd">→</span> navegam.
      <ul>
        <li><strong>0 — Não relacionado (Falso Positivo):</strong> temas distintos; não deveriam estar no mesmo grupo.</li>
        <li><strong>1 — Parcialmente relacionado:</strong> mesma grande área, mas objetos específicos diferentes.</li>
        <li><strong>2 — Mesmo tema (Verdadeiro Positivo Estrito):</strong> agrupamento plenamente justificado para coesão de resposta.</li>
      </ul>
    """
    # Reaproveita exatamente a mesma lógica JS limpa de pares 0/1/2
    js_pares = """
      function itemCompleto(it) { return estado.respostas[it.item_id] !== undefined; }
      function atualizarProgresso() {
        const done = PAYLOAD.itens.filter(itemCompleto).length;
        elProg.max = PAYLOAD.itens.length;
        elProg.value = done;
        elCont.textContent = `${done} / ${PAYLOAD.itens.length} respondidos`;
      }
      function renderizar() {
        const it = PAYLOAD.itens[estado.indice];
        elIdx.textContent = `Item ${estado.indice + 1} de ${PAYLOAD.itens.length} (${it.item_id})`;
        elArea.textContent = '';

        const card = el('section', { className: 'card' });
        card.appendChild(el('h2', null, it.grupo_label));

        const boxA = el('div', { className: 'doc-box' });
        boxA.appendChild(el('span', { className: 'doc-tag' }, `Requerimento A (${it.ano_a})`));
        boxA.appendChild(el('p', { className: 'doc-text' }, it.ementa_a));
        card.appendChild(boxA);

        const boxB = el('div', { className: 'doc-box' });
        boxB.appendChild(el('span', { className: 'doc-tag' }, `Requerimento B (${it.ano_b})`));
        boxB.appendChild(el('p', { className: 'doc-text' }, it.ementa_b));
        card.appendChild(boxB);

        const fs = el('fieldset');
        fs.appendChild(el('legend', null, 'Estes dois requerimentos pertencem ao mesmo tema?'));
        const row = el('div', { className: 'radio-row' });
        const atual = estado.respostas[it.item_id];
        const opcoes = [
          [0, '0 — Não relacionado (FP)'],
          [1, '1 — Parcialmente relacionado'],
          [2, '2 — Mesmo tema (VP estrito)'],
        ];
        for (const [val, txt] of opcoes) {
          const rid = `opt-${it.item_id}-${val}`;
          const lbl = el('label', { className: 'radio-opt', for: rid });
          const inp = el('input', { type: 'radio', id: rid, name: `resp-${it.item_id}`, value: String(val) });
          if (atual === val) inp.checked = true;
          inp.addEventListener('change', () => {
            estado.respostas[it.item_id] = val;
            salvar(`Salvo ${it.item_id} = ${val}`);
          });
          lbl.appendChild(inp);
          lbl.appendChild(document.createTextNode(txt));
          row.appendChild(lbl);
        }
        fs.appendChild(row);
        card.appendChild(fs);
        elArea.appendChild(card);
      }
      document.addEventListener('keydown', (e) => {
        if (document.activeElement === elAval || e.isComposing) return;
        const it = PAYLOAD.itens[estado.indice];
        if (e.key === '0' || e.key === '1' || e.key === '2') {
          estado.respostas[it.item_id] = Number(e.key);
          if (estado.indice < PAYLOAD.itens.length - 1) estado.indice++;
          salvar(`Salvo ${it.item_id} = ${e.key}`);
          renderizar();
        } else if (e.key === 'ArrowRight' && estado.indice < PAYLOAD.itens.length - 1) {
          estado.indice++; salvar(); renderizar();
        } else if (e.key === 'ArrowLeft' && estado.indice > 0) {
          estado.indice--; salvar(); renderizar();
        }
      });
    """
    html = montar_html_shell(
        'Avaliação Cega 02 — Precisão Clusters TEMATICO (100 pares)',
        '02 · Avaliação Cega — Precisão dos Clusters TEMATICO',
        's3_precisao_100_v1',
        'resp_02_precisao_100',
        rubrica,
        {'tarefa': 'exp4a_precisao_tematico_100', 'seed': SEED, 'itens': itens_html},
        js_pares,
    )
    return html, gabarito


def preparar_formulario_colisao_18() -> tuple[str, dict]:
    """
    Gera `03_auditoria_colisao_18_grupos.html` (Exp. 2) apresentando os 18 grupos
    classificados como `COLISAO_FORMULA` (ocultando métricas de Jaccard) para auditoria humana.
    """
    colisoes = json.loads((RES_S2_DIR / 'sprint3_colisao_formula.json').read_text(encoding='utf-8'))
    rng = random.Random(SEED + 3)
    ordem = list(range(len(colisoes)))
    rng.shuffle(ordem)

    itens_html = []
    gabarito = {}
    for pos, idx in enumerate(ordem, start=1):
        c = colisoes[idx]
        chave = f'C{pos:02d}'
        itens_html.append(
            {
                'item_id': chave,
                'tamanho': c['tamanho'],
                'ementas': [f'({m["ano"]}) {m["dsc_ementa"]}' for m in c['membros_amostrados']],
            }
        )
        gabarito[chave] = {
            'esqueleto': c['esqueleto'],
            'tamanho': c['tamanho'],
            'jaccard_mediano': c['jaccard_mediano'],
            'jaccard_p05': c['jaccard_p05'],
        }

    rubrica = """
      <strong>Rubrica (Exp. 2 — Auditoria dos 18 grupos descartados como COLISAO_FORMULA):</strong>
      Atalhos: <span class="kbd">1</span> Colisão confirmada · <span class="kbd">2</span> Misto/Parcial · <span class="kbd">3</span> Grupo válido (falso descarte).
      <ul>
        <li><strong>Colisão confirmada:</strong> compartilham apenas fórmula inicial genérica, mas tratam de temas diferentes (descarte acertado).</li>
        <li><strong>Misto / Parcial:</strong> mistura um núcleo coerente com intrusos de fórmula genérica.</li>
        <li><strong>Grupo válido (falso descarte):</strong> tratam de fato do mesmo tema/campanha e deveriam ter sido mantidos ativos.</li>
      </ul>
    """
    js_col = """
      function itemCompleto(it) { return estado.respostas[it.item_id] !== undefined; }
      function atualizarProgresso() {
        const done = PAYLOAD.itens.filter(itemCompleto).length;
        elProg.max = PAYLOAD.itens.length;
        elProg.value = done;
        elCont.textContent = `${done} / ${PAYLOAD.itens.length} respondidos`;
      }
      function renderizar() {
        const it = PAYLOAD.itens[estado.indice];
        elIdx.textContent = `Grupo ${estado.indice + 1} de ${PAYLOAD.itens.length} (${it.item_id})`;
        elArea.textContent = '';

        const card = el('section', { className: 'card' });
        card.appendChild(el('h2', null, `Grupo ${it.item_id} — ${it.tamanho} RICs (exibindo ${it.ementas.length})`));
        const ul = el('ul', { className: 'list-ementas' });
        for (const txt of it.ementas) ul.appendChild(el('li', null, txt));
        card.appendChild(ul);

        const fs = el('fieldset');
        fs.appendChild(el('legend', null, 'Veredito sobre este conjunto de ementas'));
        const row = el('div', { className: 'radio-row' });
        const atual = estado.respostas[it.item_id];
        const opcoes = [
          ['colisao_confirmada', '1 — Colisão de fórmula confirmada'],
          ['misto_parcial', '2 — Misto / Parcial'],
          ['grupo_valido', '3 — Grupo válido (falso descarte)'],
        ];
        for (const [val, txt] of opcoes) {
          const rid = `opt-${it.item_id}-${val}`;
          const lbl = el('label', { className: 'radio-opt', for: rid });
          const inp = el('input', { type: 'radio', id: rid, name: `resp-${it.item_id}`, value: val });
          if (atual === val) inp.checked = true;
          inp.addEventListener('change', () => {
            estado.respostas[it.item_id] = val;
            salvar(`Salvo ${it.item_id} = ${val}`);
          });
          lbl.appendChild(inp);
          lbl.appendChild(document.createTextNode(txt));
          row.appendChild(lbl);
        }
        fs.appendChild(row);
        card.appendChild(fs);
        elArea.appendChild(card);
      }
      document.addEventListener('keydown', (e) => {
        if (document.activeElement === elAval || e.isComposing) return;
        const it = PAYLOAD.itens[estado.indice];
        const mapK = { '1': 'colisao_confirmada', '2': 'misto_parcial', '3': 'grupo_valido' };
        if (mapK[e.key]) {
          estado.respostas[it.item_id] = mapK[e.key];
          if (estado.indice < PAYLOAD.itens.length - 1) estado.indice++;
          salvar(`Salvo ${it.item_id} = ${mapK[e.key]}`);
          renderizar();
        } else if (e.key === 'ArrowRight' && estado.indice < PAYLOAD.itens.length - 1) {
          estado.indice++; salvar(); renderizar();
        } else if (e.key === 'ArrowLeft' && estado.indice > 0) {
          estado.indice--; salvar(); renderizar();
        }
      });
    """
    html = montar_html_shell(
        'Avaliação Cega 03 — Auditoria COLISAO_FORMULA (18 grupos)',
        '03 · Auditoria Cega — Grupos COLISAO_FORMULA',
        's3_colisao_18_v1',
        'resp_03_colisao_18',
        rubrica,
        {'tarefa': 'exp2_colisao_formula_18', 'seed': SEED, 'itens': itens_html},
        js_col,
    )
    return html, gabarito


def preparar_formulario_rotulagem_40() -> tuple[str, dict]:
    """
    Gera `04_rotulagem_ab_40_clusters.html` (Exp. 4B) embaralhando a ordem dos 40 clusters
    e sorteando qual título aparece como `Título A` e qual aparece como `Título B` (`v1` vs `v2.1`).
    """
    amostra = json.loads((RES_S2_DIR / 'sprint3_rotulagem_40_clusters.json').read_text(encoding='utf-8'))
    rng = random.Random(SEED + 4)
    ordem = list(range(len(amostra)))
    rng.shuffle(ordem)

    itens_html = []
    gabarito = {}
    for pos, idx in enumerate(ordem, start=1):
        c = amostra[idx]
        chave = f'R{pos:02d}'
        v21_primeiro = bool(rng.randint(0, 1))
        if v21_primeiro:
            tit_a, tit_b = c['titulo_v21'], c['titulo_v1']
            mapa_ab = {'A': 'v2.1', 'B': 'v1'}
        else:
            tit_a, tit_b = c['titulo_v1'], c['titulo_v21']
            mapa_ab = {'A': 'v1', 'B': 'v2.1'}

        itens_html.append(
            {
                'item_id': chave,
                'tamanho': c['tamanho'],
                'titulo_a': tit_a,
                'titulo_b': tit_b,
                'assuntos': [f'({m["ano"]}) {m["dsc_assunto"]}' for m in c['exemplos_assunto']],
            }
        )
        gabarito[chave] = {
            'cluster_idx': c['cluster_idx'],
            'estrato': c['estrato'],
            'tamanho': c['tamanho'],
            'mapa_ab': mapa_ab,
            'titulo_v1': c['titulo_v1'],
            'titulo_v21': c['titulo_v21'],
        }

    rubrica = """
      <strong>Rubrica (Exp. 4B — Comparação A/B Cega de Títulos, 40 clusters):</strong>
      Compare os assuntos do cluster com os dois títulos gerados (A e B em ordem aleatória):
      <ul>
        <li><strong>Preferência:</strong> qual título você preferiria ver no painel da Casa Civil?</li>
        <li><strong>Fidelidade Temática (1–5):</strong> representa com precisão o tema comum dos RICs?</li>
        <li><strong>Legibilidade / Fluidez (1–5):</strong> faz sentido imediato sem precisar abrir as ementas?</li>
      </ul>
    """
    js_rot = """
      function itemCompleto(it) {
        const r = estado.respostas[it.item_id];
        return Boolean(r && r.preferencia && r.fid_a && r.leg_a && r.fid_b && r.leg_b);
      }
      function atualizarProgresso() {
        const done = PAYLOAD.itens.filter(itemCompleto).length;
        elProg.max = PAYLOAD.itens.length;
        elProg.value = done;
        elCont.textContent = `${done} / ${PAYLOAD.itens.length} respondidos`;
      }
      function setCampo(itemId, campo, valor) {
        if (!estado.respostas[itemId]) estado.respostas[itemId] = {};
        estado.respostas[itemId][campo] = valor;
        salvar(`Salvo ${itemId}`);
      }
      function criarEscala15(itemId, campo, legenda, valorAtual) {
        const fs = el('fieldset');
        fs.appendChild(el('legend', null, legenda));
        const row = el('div', { className: 'radio-row' });
        for (let v = 1; v <= 5; v++) {
          const rid = `${itemId}-${campo}-${v}`;
          const lbl = el('label', { className: 'radio-opt', for: rid });
          const inp = el('input', { type: 'radio', id: rid, name: `${itemId}-${campo}`, value: String(v) });
          if (valorAtual === v) inp.checked = true;
          inp.addEventListener('change', () => setCampo(itemId, campo, v));
          lbl.appendChild(inp);
          lbl.appendChild(document.createTextNode(String(v)));
          row.appendChild(lbl);
        }
        fs.appendChild(row);
        return fs;
      }
      function renderizar() {
        const it = PAYLOAD.itens[estado.indice];
        elIdx.textContent = `Cluster ${estado.indice + 1} de ${PAYLOAD.itens.length} (${it.item_id})`;
        elArea.textContent = '';
        const r = estado.respostas[it.item_id] || {};

        const card = el('section', { className: 'card' });
        card.appendChild(el('h2', null, `Cluster ${it.item_id} (${it.tamanho} RICs · amostra de ${it.assuntos.length} assuntos)`));
        const ul = el('ul', { className: 'list-ementas' });
        for (const txt of it.assuntos) ul.appendChild(el('li', null, txt));
        card.appendChild(ul);

        const grid = el('div', { className: 'ab-grid' });
        const boxA = el('div', { className: 'doc-box' });
        boxA.appendChild(el('span', { className: 'doc-tag' }, 'Título A'));
        boxA.appendChild(el('p', { className: 'ab-title' }, it.titulo_a));
        boxA.appendChild(criarEscala15(it.item_id, 'fid_a', 'Fidelidade A (1–5)', r.fid_a));
        boxA.appendChild(criarEscala15(it.item_id, 'leg_a', 'Legibilidade A (1–5)', r.leg_a));
        grid.appendChild(boxA);

        const boxB = el('div', { className: 'doc-box' });
        boxB.appendChild(el('span', { className: 'doc-tag' }, 'Título B'));
        boxB.appendChild(el('p', { className: 'ab-title' }, it.titulo_b));
        boxB.appendChild(criarEscala15(it.item_id, 'fid_b', 'Fidelidade B (1–5)', r.fid_b));
        boxB.appendChild(criarEscala15(it.item_id, 'leg_b', 'Legibilidade B (1–5)', r.leg_b));
        grid.appendChild(boxB);
        card.appendChild(grid);

        const fsPref = el('fieldset');
        fsPref.appendChild(el('legend', null, 'Preferência global'));
        const rowP = el('div', { className: 'radio-row' });
        for (const [val, txt] of [['A', 'Título A melhor'], ['empate', 'Empate'], ['B', 'Título B melhor']]) {
          const rid = `${it.item_id}-pref-${val}`;
          const lbl = el('label', { className: 'radio-opt', for: rid });
          const inp = el('input', { type: 'radio', id: rid, name: `${it.item_id}-pref`, value: val });
          if (r.preferencia === val) inp.checked = true;
          inp.addEventListener('change', () => setCampo(it.item_id, 'preferencia', val));
          lbl.appendChild(inp);
          lbl.appendChild(document.createTextNode(txt));
          rowP.appendChild(lbl);
        }
        fsPref.appendChild(rowP);
        card.appendChild(fsPref);
        elArea.appendChild(card);
      }
      document.addEventListener('keydown', (e) => {
        if (document.activeElement === elAval || e.isComposing) return;
        if (e.key === 'ArrowRight' && estado.indice < PAYLOAD.itens.length - 1) {
          estado.indice++; salvar(); renderizar();
        } else if (e.key === 'ArrowLeft' && estado.indice > 0) {
          estado.indice--; salvar(); renderizar();
        }
      });
    """
    html = montar_html_shell(
        'Avaliação Cega 04 — Rotulagem A/B (40 clusters)',
        '04 · Avaliação Cega A/B — Rotulagem Automática',
        's3_rotulagem_40_v1',
        'resp_04_rotulagem_40',
        rubrica,
        {'tarefa': 'exp4b_rotulagem_ab_40', 'seed': SEED, 'itens': itens_html},
        js_rot,
    )
    return html, gabarito


def main() -> None:
    """Gera os 4 formulários HTML cegos e salva o arquivo de gabarito secreto em `formularios/`."""
    FORM_DIR.mkdir(parents=True, exist_ok=True)
    reg_por_id = carregar_registros_snapshot()

    html_01, gab_01 = preparar_formulario_trec(reg_por_id)
    html_02, gab_02 = preparar_formulario_precisao_100(reg_por_id)
    html_03, gab_03 = preparar_formulario_colisao_18()
    html_04, gab_04 = preparar_formulario_rotulagem_40()

    (FORM_DIR / '01_trec_pooling_438_pares.html').write_text(html_01, encoding='utf-8')
    (FORM_DIR / '02_precisao_clusters_100_pares.html').write_text(html_02, encoding='utf-8')
    (FORM_DIR / '03_auditoria_colisao_18_grupos.html').write_text(html_03, encoding='utf-8')
    (FORM_DIR / '04_rotulagem_ab_40_clusters.html').write_text(html_04, encoding='utf-8')

    gabarito = {
        'gerado_em_utc': datetime.now(timezone.utc).isoformat(),
        'seed': SEED,
        'aviso': 'NÃO ABRIR antes de ambos os avaliadores exportarem seus arquivos JSON!',
        'exp1b_trec_pooling': gab_01,
        'exp4a_precisao_tematico_100': gab_02,
        'exp2_colisao_formula_18': gab_03,
        'exp4b_rotulagem_ab_40': gab_04,
    }
    (FORM_DIR / 'gabarito_cego_seed19372.json').write_text(
        json.dumps(gabarito, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    print(f'Concluído! 4 formulários cegos + gabarito secreto salvos em: {FORM_DIR}')
    print(f'  01_trec_pooling_438_pares.html       ({len(gab_01)} pares)')
    print(f'  02_precisao_clusters_100_pares.html  ({len(gab_02)} pares)')
    print(f'  03_auditoria_colisao_18_grupos.html  ({len(gab_03)} grupos)')
    print(f'  04_rotulagem_ab_40_clusters.html     ({len(gab_04)} clusters)')


if __name__ == '__main__':
    main()
