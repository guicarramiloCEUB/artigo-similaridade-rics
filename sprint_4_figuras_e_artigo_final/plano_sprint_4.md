# Plano Operacional — Sprint 4: Figuras Vetoriais, Redação SBC (LASDiGov 2027) e Auditoria Bibliográfica

> **Objetivo da Sprint 4:** transformar todos os resultados reproduzíveis das Sprints 1–3 em um **artigo científico completo, auditado e pronto para submissão** no formato **SBC (LaTeX)** para o **LASDiGov 2027 (CSBC/SBC)** — estruturado de forma a permitir posterior extensão ($\ge 30\text{–}40\%$ de conteúdo inédito) para a revista **iSys (SBC, Qualis A4)**.

---

## 1. Alvo Editorial e Restrições de Submissão

| Item | Alvo Primário (Conferência) | Extensão Futura / Plano B (Periódico) |
| :--- | :--- | :--- |
| **Veículo** | **LASDiGov 2027** (CSBC/SBC — Manaus, ago/2027) | **iSys — Revista Brasileira de Sistemas de Informação** (SBC, Qualis A4, fluxo contínuo) |
| **Template** | SBC LaTeX (`sbc-template.sty`, 12 páginas máx. incluindo referências) | Template oficial iSys (artigo estendido $\ge 30\text{–}40\%$ sobre a versão de conferência) |
| **Idioma** | Português (PT-BR) com *Abstract* em inglês (ou integral em inglês) | Português (PT-BR) ou inglês |
| **Regra ética** | **Nunca** submeter simultaneamente aos dois veículos; extensão para iSys só após publicação no LASDiGov (ou usar iSys direto caso não submeta ao LASDiGov). | Referenciar explicitamente a versão de conferência quando aplicável. |

---

## 2. Etapas da Sprint 4

### Etapa 4.1 — Geração de Figuras Científicas Vetoriais (`CONCLUÍDA — prévia com 1º avaliador`)
- **Script:** [`scripts/01_gerar_figuras.py`](scripts/01_gerar_figuras.py) (leitura 100% automática dos JSONs/arrays congelados; paleta Okabe-Ito amigável a daltônicos; saída dupla `.png` 300 DPI + `.pdf` vetorial em `figuras/`).
- **Figuras produzidas:**
  1. `fig1_anisotropia_kde` — KDE da similaridade de cosseno em `10.000` pares aleatórios (`mBERT` vs. `Legal-BERT v0` vs. `Assunto v2`).
  2. `fig2_trec_1n_sistemas` — Exp. 1B (*TREC Pooling*, 6 sistemas: `nDCG@5`, `P@5 Ampla`, `P@5 Estrita` + Wilcoxon).
  3. `fig3_penhasco_rrf` — Exp. 3 (Transição de fase do "Penhasco do RRF" e platô invariante da zona morta `(1/61, 2/80]`).
  4. `fig4_precisao_faixas_cosseno` — Exp. 4A (Curva monotônica de precisão estrita/ampla ± IC 95% de Wilson nas 5 faixas de cosseno, evidenciando a cauda transitiva `< 0,90`).
  5. `fig5_rotulagem_ab_e_estabilidade` — Exp. 4B & Degrau 4 (Preferência A/B `v1` vs. `v2.1`, notas 1–5 de Legibilidade/Fidelidade e redução de `-63,0%` na oscilação temporal).
  6. `fig6_escalabilidade_entropia_ram` — Exp. 5B (Pico de RAM RSS: matriz densa vs. streaming por chunks de `1.000`).
- **Atualização automática após 2º avaliador:** assim que os JSONs do 2º avaliador entrarem em `sprint_3_avaliacao_humana_cega/resultados/`, re-rodar `02_apurar_avaliacao_humana.py` + `01_gerar_figuras.py` atualiza `fig2`, `fig4` e `fig5` sem nenhuma edição manual.

### Etapa 4.2 — Fechamento das Pendências Experimentais (`PENDENTE`)
1. **2º Avaliador & Concordância Inter-Anotador ($\kappa$ de Cohen):**
   - Receber os 4 JSONs do 2º avaliador (colega/analista da SSGP) sem vazamento prévio do gabarito.
   - Rodar `02_apurar_avaliacao_humana.py` → reportar $\kappa$ nominal e $\kappa_w$ ponderado quadrático nas 4 tarefas.
   - Fazer breve sessão de consenso nos itens discordantes para fechar a tabela definitiva da Sprint 3.
2. **Refino da Exp. 5A (Latência 1-N — Degrau 1):**
   - Ajustar `02_degrau1_engenharia_v1.py` para comparar de forma justa o custo ponta-a-ponta do modelo antigo em memória (`ORM + torch.stack + BM25Okapi`) vs. busca híbrida em banco (`pgvector HNSW + ParadeDB BM25`), além de contrastar diretamente `HNSW (8,55 ms)` vs. varredura linear `torch.stack (112,86 ms)` (`13,2×`).
3. **Higiene do repositório:** remover o rascunho parcial antigo `sprint_3_avaliacao_humana_cega/formularios/resp_01_trec_pooling_gui.json` (já substituído pelo completo em `resultados/`).

### Etapa 4.3 — Redação do Artigo em Template SBC LaTeX (`PENDENTE`)
Estrutura planejada para **12 páginas** (`artigo/main.tex` + `artigo/referencias.bib`):
1. **Resumo & Abstract** (~150 palavras cada): problema real (governo digital / Casa Civil), pipeline em 4 estágios, números-chave (`N = 20.166`, `nDCG@5 = 0,8425`, zona morta RRF, precisão `82,5%`/`88,8%` acima de `cos >= 0,90`, `v2.1` preferência `p = 0,00019`, RAM `7,1×` menor).
2. **Seção 1 — Introdução:** dor operacional da gestão de RICs na Casa Civil (PR), hipótese central (colapso de anisotropia por fórmulas regimentais + limites da recuperação densa pura), resumo das 4 contribuições verificáveis e organização do trabalho.
3. **Seção 2 — Trabalhos Relacionados:** recuperação híbrida (Denso + BM25 / RRF), anisotropia em modelos BERT/jurídicos PT-BR, agrupamento temático de textos curtos/governamentais e rotulagem extrativa sem LLM (posicionando claramente o diferencial do trabalho).
4. **Seção 3 — Contexto, Corpus e Funil de Dados:** caracterização do acervo congelado (`20.338 → 20.166` RICs válidos, `2023–2026`), anatomia do boilerplate parlamentar (cobertura regex `95,92%`, `27` casos vazios auditados), decisões de governança/anonimização.
5. **Seção 4 — Arquitetura e Evolução do Pipeline:**
   - Estágio 1: Extração de assunto (`dsc_prefixo` / `dsc_assunto`) e stopwords por entropia de Shannon em chunks.
   - Estágio 2: Recuperação híbrida 1-N (`pgvector HNSW` + `ParadeDB BM25`) — justificativa da fusão linear no 1-N.
   - Estágio 3: Decomposição taxonômica $O(N)$ (`FAMILIA`, `SERIE_COESAO`, `COLISAO_FORMULA`) + Grafo N-N (`RRF mútuo` + `cos >= 0,90` + `Louvain` + `OVERFETCH = 4`).
   - Estágio 4: Rotulagem determinística `v2.1` (`TF-IDF n-gramas 2–6` sobre o acervo inteiro + validação POS `spaCy` + suavização temporal).
6. **Seção 5 — Protocolo Experimental:** design linear histórico (`mBERT → v0 → v1 → v2`), controle de semente (`SEED = 19372`), métricas automáticas e protocolo duplo-cego humano (TREC Pooling, estratificação em 5 faixas de cosseno, auditoria completa de `COLISAO_FORMULA`, teste A/B de rotulagem, $\kappa$ de Cohen, ICs de Wilson e testes de Wilcoxon/binomiais).
7. **Seção 6 — Resultados e Análise:**
   - **6.1 Anisotropia & Recuperação 1-N (Fig. 1 e Fig. 2):** o achado contra-intuitivo da piora de `mBERT → Legal-BERT v0` (`p = 0,039`), a vitória global de `S2_Assunto_Lin` (`nDCG@5 = 0,8425`), e o contraste **Linear (1-N) vs. RRF (N-N)**.
   - **6.2 Decomposição Taxonômica & Grafo N-N (Fig. 3, Tabela de Ablação e Fig. 4):** redução de `-33,1%` de nós em `0,94s`, confirmação de `COLISAO_FORMULA` (`13/18` pura + `4/18` mista, só `1` falso positivo), Penhasco do RRF, ablação fatorial 3A–3F, e curva monotônica de precisão revelando a cauda transitiva (`F5: 25%` vs. `F1–F4: 82,5%`).
   - **6.3 Rotulagem, Viés de DF e Estabilidade (Fig. 5):** distorção de DF até `525×` (`42,0%` dos rótulos `v1` afetados), vitória de `v2.1` (`p = 0,00019`, legibilidade `p = 1,3e-6`) e redução de `-63,0%` no efeito "pisca-pisca".
   - **6.4 Engenharia e Escalabilidade em Produção (Fig. 6):** HNSW Recall@20 (`97,35%` média / `100%` mediana em `8,55 ms`), `OVERFETCH = 4` (`2,8×` p50 / `3,6×` p95 real medido) e entropia em chunks (`7,1×` menos RAM em 10k; `694 MB` em 20,2k).
8. **Seção 7 — Discussão, Ameaças à Validade e Limitações:**
   - Limitações francas observadas: cauda transitiva `< 0,90` no Louvain, teto de legibilidade extrativa (`2,75/5`), perda de acentos (`strip_accents='unicode'`), eco de 1 palavra (`|A ∩ B| <= 1`) e quebra de hífen; `nDCG@10` como cota inferior do pooling top-5; escopo institucional (RICs federais).
9. **Seção 8 — Conclusão e Trabalhos Futuros:** síntese das lições transferíveis para sistemas de governo digital e roadmap (poda de diâmetro pós-Louvain, restauração de acentos/hífens, camada híbrida opcional com LLM supervisionado por evidência extrativa).

### Etapa 4.4 — Auditoria Bibliográfica & Revisão Final (`PENDENTE`)
- Verificar **100% das referências** do `referencias.bib` via CrossRef / OpenAlex (`citation-checker`): autores, ano, título, veículo, DOI e aderência factual das afirmações citadas.
- Checar conformidade de **revisão duplo-cega** (se exigida pelo edital LASDiGov 2027): versão anonimizada sem nomes de autores/equipe na primeira submissão, reservando créditos completos à versão *camera-ready* (incluindo agradecimentos à equipe Infoco/SSGP).
- Compilar PDF final via `pdflatex`/`bibtex` (ou Overleaf) e conferir limite exato de páginas, legibilidade das figuras em escala de cinza e tabelas sem corte de margem.

---

## 3. Comando Rápido para Regenerar Tudo da Sprint 4

```bash
cd /home/guicarramilo/git/artigo-similaridade-rics

# Re-apurar Sprint 3 (após adicionar JSONs do 2º avaliador em resultados/)
.venv/bin/python sprint_3_avaliacao_humana_cega/scripts/02_apurar_avaliacao_humana.py

# Regenerar as 6 figuras vetoriais (.png + .pdf)
.venv/bin/python sprint_4_figuras_e_artigo_final/scripts/01_gerar_figuras.py
```
