# Plano Operacional — Sprint 3: Avaliação Humana Cega (2 Avaliadores + Kappa de Cohen)

> **Objetivo da Sprint 3:** produzir a validação empírica de acurácia humana **100% livre de viés** que sustenta o rigor científico do artigo (LASDiGov / iSys):
> 1. **Exp. 1B (*TREC Pooling*):** `nDCG@10`, `MRR`, `MAP` e `Precisão@5` dos 6 sistemas (`mBERT`, `v0`, `v1`, `v2-Denso`, `v2-Lin`, `v2-RRF`) sobre `30` consultas (`438` pares únicos).
> 2. **Exp. 4A (Precisão `TEMATICO`):** Precisão Estrita e Ampla com **IC 95% de Wilson**, global e por faixa de cosseno (`100` pares estratificados).
> 3. **Exp. 2 (Auditoria `COLISAO_FORMULA`):** taxa real de confirmação dos `18` grupos inativados pela regra de Jaccard (sem circularidade).
> 4. **Exp. 4B (Rotulagem A/B `v1` vs. `v2.1`):** taxa de vitória, Fidelidade Temática (1–5) e Legibilidade (1–5) sobre `40` clusters estratificados.

---

## 1. Regras de Cegamento e Independência

1. **Dois avaliadores independentes** (`avaliador_1` = autor; `avaliador_2` = colega ou analista da SSGP).
2. **Nenhuma informação de modelo ou score aparece nos formulários:**
   - Os arquivos HTML em [`formularios/`](formularios/) **não contêm** nomes de sistemas (`mBERT`, `v0`, `v1`, `v2`), scores (`cosseno`, `rrf`, `bm25`) nem qual título é `v1` ou `v2.1`.
   - A chave de decodificação fica isolada em `formularios/gabarito_cego_seed19372.json` — **não abrir antes de ambos exportarem seus JSONs!**
3. **Sem discussão durante a anotação:** cada avaliador preenche os formulários sozinho, salva o JSON exportado em `resultados/` (ex.: `trec_avaliador_1.json`, `trec_avaliador_2.json`), e só depois rodamos `02_apurar_avaliacao_humana.py` para medir **Kappa de Cohen ($\kappa$)** e listar os desacordos para desempate.

---

## 2. Rubricas Oficiais (Definidas Antes da Anotação)

### A. Rubrica de Similaridade de Pares (Formulários `01` e `02`)
| Nota | Rótulo | Critério Objetivo |
| :---: | :--- | :--- |
| **`0`** | **Não relacionado (Falso Positivo)** | Assuntos distintos (mesmo que dirigidos ao mesmo ministro ou com estrutura protocolar parecida). Não exigem coordenação de resposta. |
| **`1`** | **Parcialmente relacionado** | Mesma grande área temática ou programa macro (ex.: saúde pública / obras federais), mas fatos, contratos ou objetos específicos diferentes. |
| **`2`** | **Mesmo tema / Demanda correlata (VP Estrito)** | Mesmo fato, política específica, programa/contrato ou evento; exigem alinhamento/coesão de resposta governamental. |

### B. Rubrica de Auditoria `COLISAO_FORMULA` (Formulário `03`, `18` grupos)
- **`colisao_confirmada`**: os RICs compartilham apenas fórmula inicial genérica (ex.: art. 50 CF / impacto orçamentário de PLs diferentes), mas tratam de assuntos distintos → **acerto da regra de descarte**.
- **`misto_parcial`**: há um subconjunto coerente misturado com intrusos de fórmula genérica.
- **`grupo_valido_falso_descarte`**: todos (ou quase todos) tratam do mesmo assunto legítimo → **erro da regra de descarte**.

### C. Rubrica de Rotulagem A/B Cega (Formulário `04`, `40` clusters)
Para cada cluster (exibindo até 5 assuntos representativos e `Título A` vs. `Título B` em ordem aleatória):
1. **Preferência pareada:** `Título A melhor` / `Empate` / `Título B melhor`.
2. **Fidelidade Temática (1 a 5):** `1` = não representa o tema; `3` = representa parcialmente; `5` = captura com precisão o assunto central.
3. **Legibilidade / Fluidez (1 a 5):** `1` = lista solta/confusa; `3` = compreensível com esforço; `5` = título claro e imediato para um analista.

---

## 3. Fluxo de Execução

```bash
cd /home/guicarramilo/git/artigo-similaridade-rics

# 1. Gerar os 4 formulários HTML cegos + gabarito secreto
.venv/bin/python sprint_3_avaliacao_humana_cega/scripts/01_gerar_formularios_cegos.py

# 2. Abrir os HTMLs em sprint_3_avaliacao_humana_cega/formularios/ no navegador
#    (salvamento automático no localStorage; exportar JSONs para resultados/)

# 3. Apurar Kappa de Cohen, Wilson 95% CI, nDCG/MRR/MAP e Wilcoxon
.venv/bin/python sprint_3_avaliacao_humana_cega/scripts/02_apurar_avaliacao_humana.py
```

### Tempo Estimado por Avaliador (com atalhos de teclado `0`/`1`/`2` + `←`/`→`)
- `03_auditoria_colisao_18_grupos.html`: ~`10 min`
- `04_rotulagem_ab_40_clusters.html`: ~`20 min`
- `02_precisao_clusters_100_pares.html`: ~`25 min`
- `01_trec_pooling_438_pares.html`: ~`60–90 min` (pode pausar e retomar em 2–3 blocos — progresso salvo automaticamente no navegador!)
