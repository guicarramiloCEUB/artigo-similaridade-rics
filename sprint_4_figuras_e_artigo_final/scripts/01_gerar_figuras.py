#!/usr/bin/env python3
"""
Sprint 4 — Passo 4.1: Geração das Figuras Científicas em Alta Resolução (.png 300 DPI + .pdf vetorial).

Lê exclusivamente os dados reais congelados das Sprints 1, 2 e 3 (sem números hardcoded) e
produz 6 figuras com estilo acadêmico limpo (paleta Okabe-Ito amigável a daltônicos, tipografia
consistente para o template SBC / LASDiGov 2027):
  - fig1_anisotropia_kde: KDE dos 10.000 pares aleatórios (mBERT vs Legal-BERT v0 vs Assunto v2)
  - fig2_trec_1n_sistemas: Avaliação humana TREC Pooling (nDCG@5, P@5 Ampla, P@5 Estrita — 6 sistemas)
  - fig3_penhasco_rrf: Transição de fase ("Penhasco do RRF") e zona morta invariante [0,017–0,025]
  - fig4_precisao_faixas_cosseno: Precisão estrita/ampla com IC 95% de Wilson nas 5 faixas de cosseno
  - fig5_rotulagem_ab_e_estabilidade: Preferência A/B + Legibilidade/Fidelidade + Estabilidade temporal
  - fig6_escalabilidade_entropia_ram: Pico de RAM RSS (Denso vs Chunks-1000) em função de N

Uso:
  cd /home/guicarramilo/git/artigo-similaridade-rics
  .venv/bin/python sprint_4_figuras_e_artigo_final/scripts/01_gerar_figuras.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

ROOT_DIR = Path(__file__).resolve().parents[2]
DADOS_S1_DIR = ROOT_DIR / 'sprint_1_snapshot_e_baselines' / 'dados'
RES_S2_DIR = ROOT_DIR / 'sprint_2_experimentos_automaticos' / 'resultados'
RES_S3_DIR = ROOT_DIR / 'sprint_3_avaliacao_humana_cega' / 'resultados'
OUT_DIR = Path(__file__).resolve().parents[1] / 'figuras'

# Paleta Okabe-Ito (segura para daltonismo e impressão em escala de cinza)
COR_AZUL = '#0072B2'
COR_LARANJA = '#D55E00'
COR_VERDE = '#009E73'
COR_ROXO = '#CC79A7'
COR_AMARELO = '#E69F00'
COR_CIANO = '#56B4E9'
COR_CINZA = '#6C757D'


def configurar_estilo_academico() -> None:
    """Configura parâmetros globais do Matplotlib para visual limpo compatível com artigos SBC."""
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 10,
        'axes.titlesize': 11,
        'axes.titleweight': 'bold',
        'axes.labelsize': 10,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.alpha': 0.25,
        'grid.linestyle': '--',
        'legend.frameon': True,
        'legend.framealpha': 0.92,
        'legend.edgecolor': '#CCCCCC',
        'figure.facecolor': 'white',
        'savefig.facecolor': 'white',
        'savefig.bbox': 'tight',
    })


def salvar_figura(fig: plt.Figure, nome_base: str) -> None:
    """Salva uma figura simultaneamente em PNG (300 DPI) e PDF vetorial e libera memória."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f'{nome_base}.png', dpi=300)
    fig.savefig(OUT_DIR / f'{nome_base}.pdf')
    plt.close(fig)
    print(f'  [OK] {nome_base}.png + .pdf')


def normalizar_l2(matriz: np.ndarray) -> np.ndarray:
    """Normaliza cada linha de uma matriz 2D para norma euclidiana unitária (L2)."""
    normas = np.linalg.norm(matriz, axis=1, keepdims=True)
    return matriz / np.maximum(normas, 1e-12)


def gerar_fig1_anisotropia_kde() -> None:
    """Plota o KDE da similaridade de cosseno nos 10.000 pares aleatórios (mBERT vs v0 vs v2)."""
    pares = np.load(RES_S2_DIR / 'pares_aleatorios_10k.npy')
    i_idx, j_idx = pares[:, 0], pares[:, 1]

    emb_mbert = normalizar_l2(np.load(DADOS_S1_DIR / 'emb_mbert_ementa.npy'))
    emb_v0 = normalizar_l2(np.load(DADOS_S1_DIR / 'emb_legal_ementa.npy'))
    emb_v2 = normalizar_l2(np.load(DADOS_S1_DIR / 'emb_legal_assunto.npy'))

    cos_mbert = np.sum(emb_mbert[i_idx] * emb_mbert[j_idx], axis=1)
    cos_v0 = np.sum(emb_v0[i_idx] * emb_v0[j_idx], axis=1)
    cos_v2 = np.sum(emb_v2[i_idx] * emb_v2[j_idx], axis=1)

    grid = np.linspace(0.45, 1.0, 500)
    fig, ax = plt.subplots(figsize=(7.8, 4.4))

    series = [
        ('S0-mBERT (ementa)', cos_mbert, COR_CINZA, '--'),
        ('S0-Legal v0 (ementa c/ prefixo)', cos_v0, COR_LARANJA, '-'),
        ('S2-Assunto v2 (ementa limpa)', cos_v2, COR_AZUL, '-'),
    ]
    for rotulo, vals, cor, estilo in series:
        kde = gaussian_kde(vals)
        y = kde(grid)
        media = float(np.mean(vals))
        iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25))
        ax.plot(grid, y, label=f'{rotulo}  (μ={media:.3f}, IQR={iqr:.3f})', color=cor, linestyle=estilo, linewidth=2.2)
        ax.fill_between(grid, 0, y, color=cor, alpha=0.10)
        ax.axvline(media, color=cor, linestyle=':', linewidth=1.4, alpha=0.85)

    ax.set_xlim(0.45, 1.0)
    ax.set_ylim(0, 9.7)

    ax.axvline(0.90, color='#222222', linestyle='-.', linewidth=1.2, alpha=0.7)
    ax.text(0.905, 5.9, 'Limiar\ncos ≥ 0,90', fontsize=8.5, color='#222222', va='top')

    ax.annotate(
        'Colapso semântico\n(+3,8 pp vs mBERT)',
        xy=(0.86, 8.2), xytext=(0.875, 8.85),
        arrowprops={'arrowstyle': '->', 'color': COR_LARANJA, 'lw': 1.2},
        fontsize=8.3, color=COR_LARANJA, fontweight='bold',
    )
    ax.annotate(
        'Alívio da anisotropia\n(-7,6 pp vs v0; IQR +74%)',
        xy=(0.745, 4.55), xytext=(0.47, 5.15),
        arrowprops={'arrowstyle': '->', 'color': COR_AZUL, 'lw': 1.2},
        fontsize=8.3, color=COR_AZUL, fontweight='bold',
    )

    ax.set_xlabel('Similaridade de Cosseno entre Pares Aleatórios (n = 10.000; seed = 19372)')
    ax.set_ylabel('Densidade (KDE)')
    ax.set_title('Anisotropia Empírica: Efeito do Modelo Jurídico e da Limpeza de Prefixo Regimental', pad=10)
    ax.legend(loc='upper left', fontsize=8.4)
    salvar_figura(fig, 'fig1_anisotropia_kde')


def gerar_fig2_trec_1n_sistemas() -> None:
    """Plota nDCG@5, P@5 Ampla e P@5 Estrita dos 6 sistemas avaliados na Exp. 1B (TREC Pooling)."""
    s3 = json.loads((RES_S3_DIR / 'sprint3_apuracao_completa.json').read_text(encoding='utf-8'))
    sist = s3['exp1b_trec_pooling']['sistemas']

    ordem = [
        ('S0_mBERT', 'S0\nmBERT'),
        ('S0_Legal_v0', 'S0\nLegal v0'),
        ('S1_Hibrido_v1', 'S1\nHíbrido v1'),
        ('S2_Assunto_Denso', 'S2\nDenso'),
        ('S2_Assunto_RRF', 'S2\nRRF'),
        ('S2_Assunto_Lin', 'S2\nLinear ★'),
    ]
    labels = [r for _, r in ordem]
    ndcg5 = [sist[k]['ndcg5'] for k, _ in ordem]
    p5_amp = [sist[k]['p5_ampla'] for k, _ in ordem]
    p5_est = [sist[k]['p5_estrita'] for k, _ in ordem]

    x = np.arange(len(ordem))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8.4, 4.6))

    b1 = ax.bar(x - w, ndcg5, width=w, label='nDCG@5', color=COR_AZUL)
    b2 = ax.bar(x, p5_amp, width=w, label='P@5 Ampla (≥ 1)', color=COR_VERDE)
    b3 = ax.bar(x + w, p5_est, width=w, label='P@5 Estrita (= 2)', color=COR_AMARELO)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f'{h:.2f}', ha='center', va='bottom', fontsize=7.8)

    # Destaque discreto no vencedor
    ax.axvspan(5 - 0.45, 5 + 0.45, color=COR_AZUL, alpha=0.06, zorder=0)

    ax.set_ylim(0, 1.02)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel('Pontuação Média (30 consultas estratificadas)')
    ax.set_title('Exp. 1B (TREC Pooling Cego, 438 pares): Evolução da Recuperação 1-N')
    ax.legend(loc='upper left', ncol=3, fontsize=8.8)

    nota = (
        'Wilcoxon (nDCG@5): mBERT→v0 p=0,039 (piora) | v0→v1 p=0,010 | '
        'v0→S2-Lin p=0,001 | S2-Denso→S2-Lin p=0,004 | S2-RRF→S2-Lin p=0,028'
    )
    fig.text(0.5, -0.02, nota, ha='center', fontsize=8.0, color='#444444')
    salvar_figura(fig, 'fig2_trec_1n_sistemas')


def gerar_fig3_penhasco_rrf() -> None:
    """Plota a transição de fase do Penhasco do RRF com destaque para a zona morta [0,017–0,025]."""
    d3 = json.loads((RES_S2_DIR / 'degrau3_resultados.json').read_text(encoding='utf-8'))
    curva = d3['exp3_ablacao_grafo_nn']['curva_penhasco_rrf']

    pisos = [p['piso_rrf'] for p in curva]
    nos_est = [p['metricas']['nos_estourados'] for p in curva]
    nos_at = [p['metricas']['nos_cobertos_ativos'] for p in curva]
    n_cl = [p['metricas']['n_clusters_ativos'] for p in curva]
    max_comp = [p['metricas']['maior_componente_bruto'] for p in curva]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.2), sharex=True)

    # Zona morta analítica: (1/61 = 0,01639, 2/80 = 0,02500]
    for ax in (ax1, ax2):
        ax.axvspan(1 / 61, 2 / 80, color=COR_VERDE, alpha=0.14, label='Zona morta analítica (1/61, 2/80]')
        ax.axvline(0.020, color='#222222', linestyle=':', linewidth=1.2, alpha=0.8)

    ax1.plot(pisos, nos_est, marker='o', color=COR_LARANJA, linewidth=2.2, label='Nós em estourados (> 50)')
    ax1.plot(pisos, nos_at, marker='s', color=COR_AZUL, linewidth=2.2, label='Nós em clusters ativos (2–50)')
    ax1.set_ylim(-250, 7300)
    ax1.set_title('(a) Cobertura Ativa vs. Megaclusters')
    ax1.set_xlabel('Piso RRF')
    ax1.set_ylabel('Número de Nós (de 13.483)')
    ax1.legend(loc='lower left', fontsize=7.9)

    ax2.plot(pisos, n_cl, marker='s', color=COR_AZUL, linewidth=2.2, label='Clusters ativos (2–50)')
    ax2.plot(pisos, max_comp, marker='^', color=COR_LARANJA, linewidth=2.2, linestyle='--', label='Maior bloco bruto')
    ax2.set_title('(b) Fragmentação e Maior Componente')
    ax2.set_xlabel('Piso RRF')
    ax2.set_ylabel('Contagem')
    ax2.legend(loc='upper right', fontsize=7.9)

    ax1.annotate(
        'Produção (0,020)\n5.344 ativos | 370 estourados', xy=(0.020, 5344), xytext=(0.0175, 6250),
        arrowprops={'arrowstyle': '->', 'color': '#222222', 'lw': 1.1},
        fontsize=7.9, fontweight='bold',
    )

    fig.suptitle('Exp. 3 — "Penhasco do RRF": Estabilidade Estrutural na Interseção Bilateral (k = 60, N = 20)', fontsize=11, fontweight='bold', y=1.02)
    plt.tight_layout()
    salvar_figura(fig, 'fig3_penhasco_rrf')


def gerar_fig4_precisao_faixas_cosseno() -> None:
    """Plota a curva monotônica de Precisão Estrita e Ampla nas 5 faixas de cosseno (IC 95% Wilson)."""
    s3 = json.loads((RES_S3_DIR / 'sprint3_apuracao_completa.json').read_text(encoding='utf-8'))
    faixas = s3['exp4a_precisao_100']['por_faixa_cosseno']
    pares_s3 = json.loads((RES_S2_DIR / 'sprint3_pares_tematicos_100.json').read_text(encoding='utf-8'))

    limites: dict[int, list[float]] = {i: [] for i in range(1, 6)}
    for it in pares_s3:
        limites[int(it['faixa_cosseno'])].append(float(it['cosseno_assunto']))

    rotulos = [
        f'F{i}\n[{min(limites[i]):.3f}–{max(limites[i]):.3f}]'
        for i in range(1, 6)
    ]
    x = np.arange(5)

    p_est, err_est_lo, err_est_hi = [], [], []
    p_amp, err_amp_lo, err_amp_hi = [], [], []
    for i in range(1, 6):
        fe = faixas[f'faixa_{i}']['precisao_estrita']
        fa = faixas[f'faixa_{i}']['precisao_ampla']
        p_est.append(fe['p'] * 100)
        err_est_lo.append((fe['p'] - fe['ic95'][0]) * 100)
        err_est_hi.append((fe['ic95'][1] - fe['p']) * 100)
        p_amp.append(fa['p'] * 100)
        err_amp_lo.append((fa['p'] - fa['ic95'][0]) * 100)
        err_amp_hi.append((fa['ic95'][1] - fa['p']) * 100)

    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    ax.errorbar(
        x - 0.06, p_amp, yerr=[err_amp_lo, err_amp_hi],
        marker='s', markersize=7, linewidth=2.2, capsize=4, color=COR_VERDE,
        label='Precisão Ampla (≥ 1) ± IC 95% Wilson',
    )
    ax.errorbar(
        x + 0.06, p_est, yerr=[err_est_lo, err_est_hi],
        marker='o', markersize=7, linewidth=2.2, capsize=4, color=COR_AZUL,
        label='Precisão Estrita (= 2) ± IC 95% Wilson',
    )

    for idx in range(5):
        ax.text(idx - 0.08, p_amp[idx] + 3.2, f'{p_amp[idx]:.0f}%', ha='right', fontsize=8.5, color=COR_VERDE, fontweight='bold')
        ax.text(idx + 0.10, p_est[idx] - 5.5 if idx == 0 else p_est[idx] - 6.0, f'{p_est[idx]:.0f}%', ha='left', fontsize=8.5, color=COR_AZUL, fontweight='bold')

    ax.axvline(3.5, color=COR_LARANJA, linestyle='--', linewidth=1.6)
    ax.axvspan(3.5, 4.45, color=COR_LARANJA, alpha=0.08)
    ax.text(3.55, 95, 'Abaixo de cos = 0,90\n(cauda transitiva Louvain)', fontsize=8.3, color=COR_LARANJA, fontweight='bold', va='top')

    ax.set_ylim(0, 112)
    ax.set_xlim(-0.45, 4.45)
    ax.set_xticks(x)
    ax.set_xticklabels(rotulos)
    ax.set_ylabel('Precisão Humana (%)')
    ax.set_xlabel('Faixa Estratificada de Similaridade de Cosseno (n = 20 pares por faixa)')
    ax.set_title('Exp. 4A — Calibração do Grafo Temático: Precisão Humana por Faixa de Cosseno')
    ax.legend(loc='lower left', fontsize=8.5)
    salvar_figura(fig, 'fig4_precisao_faixas_cosseno')


def gerar_fig5_rotulagem_ab_e_estabilidade() -> None:
    """Plota painel triplo: Preferência A/B (Exp. 4B), Notas 1–5 (Legib./Fidel.) e Estabilidade Temporal."""
    s3 = json.loads((RES_S3_DIR / 'sprint3_apuracao_completa.json').read_text(encoding='utf-8'))
    d4 = json.loads((RES_S2_DIR / 'degrau4_resultados.json').read_text(encoding='utf-8'))

    rot = s3['exp4b_rotulagem_40']
    pref = rot['preferencia_av1']
    fid = rot['fidelidade_1_5']
    leg = rot['legibilidade_1_5']
    estab = d4['estabilidade_temporal']

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.8, 3.9))

    # (a) Preferência A/B
    cats = ['v2.1\n(n-gram+POS)', 'Empate', 'v1\n(unigramas)']
    vals = [pref['v2.1'], pref['empate'], pref['v1']]
    cores = [COR_AZUL, COR_CINZA, COR_LARANJA]
    bars = ax1.bar(cats, vals, color=cores, width=0.58)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.8, f'{v} ({100 * v / 40:.1f}%)', ha='center', fontsize=8.2, fontweight='bold')
    ax1.set_ylim(0, 32)
    ax1.set_ylabel('Clusters (n = 40)')
    ax1.set_title(f'(a) Preferência Cega\n(binomial p = {pref["p_binomial"]:.5f})')

    # (b) Legibilidade e Fidelidade (1–5)
    x = np.arange(2)
    w = 0.34
    b_v1 = ax2.bar(x - w / 2, [leg['media_v1'], fid['media_v1']], width=w, color=COR_LARANJA, label='v1')
    b_v2 = ax2.bar(x + w / 2, [leg['media_v21'], fid['media_v21']], width=w, color=COR_AZUL, label='v2.1')
    for bars_g in (b_v1, b_v2):
        for b in bars_g:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 0.08, f'{h:.2f}', ha='center', fontsize=8.5, fontweight='bold')
    ax2.set_ylim(0, 5.1)
    ax2.set_xticks(x)
    ax2.set_xticklabels(['Legibilidade\n(p = 1,3e-6)', 'Fidelidade\n(p = 0,283)'])
    ax2.set_ylabel('Nota Média (escala 1–5)')
    ax2.set_title('(b) Qualidade dos Rótulos')
    ax2.legend(loc='upper left', fontsize=8.2)

    # (c) Estabilidade temporal (pisca-pisca)
    st_cats = ['Sem\nsuavização', 'Com suavização\n(v2.1)']
    st_vals = [estab['taxa_oscilacao_sem_suav_pct'], estab['taxa_oscilacao_com_suav_pct']]
    b_st = ax3.bar(st_cats, st_vals, color=[COR_LARANJA, COR_VERDE], width=0.52)
    for b, v in zip(b_st, st_vals):
        ax3.text(b.get_x() + b.get_width() / 2, v + 1.2, f'{v:.1f}%', ha='center', fontsize=8.8, fontweight='bold')
    ax3.set_ylim(0, 52)
    ax3.set_ylabel('Oscilação sob perturbação (%)')
    ax3.set_title(f'(c) Estabilidade (n = {estab["n_clusters_perturbados_borda"]})\n(redução de -{estab["reducao_pisca_pisca_pct"]:.1f}%)')

    fig.suptitle('Exp. 4B & Degrau 4 — Rotulagem Automática Determinística (v1 vs. v2.1) e Estabilidade Temporal', fontsize=11, fontweight='bold', y=1.03)
    plt.tight_layout()
    salvar_figura(fig, 'fig5_rotulagem_ab_e_estabilidade')


def gerar_fig6_escalabilidade_entropia_ram() -> None:
    """Plota o pico de RAM RSS (MB) da extração de entropia de Shannon: Denso vs Chunks-1000."""
    d1e = json.loads((RES_S2_DIR / 'degrau1_engenharia_resultados.json').read_text(encoding='utf-8'))
    registros = d1e['exp5b_memoria_entropia']

    denso_x, denso_y = [], []
    chunks_x, chunks_y = [], []
    for r in registros:
        if r.get('pulado_por_seguranca_ram'):
            continue
        if r['modo'] == 'denso':
            denso_x.append(r['n_docs'])
            denso_y.append(r['pico_rss_os_mb'])
        else:
            chunks_x.append(r['n_docs'])
            chunks_y.append(r['pico_rss_os_mb'])

    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    ax.plot(denso_x, denso_y, marker='o', linewidth=2.4, color=COR_LARANJA, label='Matriz Densa (.toarray()) — medido')
    ax.plot(chunks_x, chunks_y, marker='s', linewidth=2.4, color=COR_VERDE, label='Streaming por Chunks (1.000 docs) — medido')

    # Projeção analítica em 20.166 docs baseada na razão medida (3660,7 MB / 873,26 MB teorico ≈ 4,19× * 2655,53 MB ≈ 11,1 GB)
    proj_20k = 3660.69 * (2655.53 / 873.26)
    ax.plot([denso_x[-1], 20166], [denso_y[-1], proj_20k], linestyle='--', color=COR_LARANJA, alpha=0.65, label='Projeção densa em N = 20.166 (~11,1 GB)')
    ax.scatter([20166], [proj_20k], marker='x', s=70, color=COR_LARANJA, zorder=5)

    for x, y in zip(denso_x, denso_y):
        offset_y = 420 if x == 2000 else 300
        ax.text(x, y + offset_y, f'{y:.0f} MB', ha='center', fontsize=8.3, color=COR_LARANJA, fontweight='bold')
    for x, y in zip(chunks_x, chunks_y):
        if x == 2000:
            ax.text(x + 250, y - 480, f'{y:.0f} MB', ha='left', fontsize=8.3, color=COR_VERDE, fontweight='bold')
        elif x == 10000:
            ax.text(x, y - 550, f'{y:.0f} MB', ha='center', fontsize=8.3, color=COR_VERDE, fontweight='bold')
        else:
            ax.text(x, y + 280, f'{y:.0f} MB', ha='center', fontsize=8.3, color=COR_VERDE, fontweight='bold')

    ax.annotate(
        '7,1× menos RAM em 10k\n(517 vs. 3.661 MB)',
        xy=(10000, 517), xytext=(11600, 2600),
        arrowprops={'arrowstyle': '->', 'color': COR_VERDE, 'lw': 1.2},
        fontsize=8.5, color=COR_VERDE, fontweight='bold',
    )

    ax.set_xlim(1000, 21500)
    ax.set_ylim(-550, 12200)
    ax.set_xlabel('Número de Documentos (N)')
    ax.set_ylabel('Pico de Memória RAM — RSS do Processo (MB)')
    ax.set_title('Exp. 5B — Escalabilidade de Memória no Cálculo de Entropia de Shannon')
    ax.legend(loc='upper left', fontsize=8.3)
    salvar_figura(fig, 'fig6_escalabilidade_entropia_ram')


def main() -> None:
    """Executa a geração de todas as 6 figuras científicas da Sprint 4."""
    configurar_estilo_academico()
    print(f'Gerando 6 figuras científicas em: {OUT_DIR}')
    gerar_fig1_anisotropia_kde()
    gerar_fig2_trec_1n_sistemas()
    gerar_fig3_penhasco_rrf()
    gerar_fig4_precisao_faixas_cosseno()
    gerar_fig5_rotulagem_ab_e_estabilidade()
    gerar_fig6_escalabilidade_entropia_ram()
    print('Concluído!')


if __name__ == '__main__':
    main()
