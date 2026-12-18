# Relatório — Sprint 2 · Degrau 4 (Rotulagem Automática `v1` → `v2.1` + Estabilidade)

- **Gerado em (UTC):** `2026-12-17T23:33:51.200602+00:00`
- **Clusters avaliados:** `1259` ativos (`TEMATICO`) + `5` estourados (`TEMATICO_ESTOURADO`)

## 1. Viés de Frequência Documental (`população colapsada` vs. `acervo inteiro`)
- `N` acervo inteiro = `20166` vs. `|P|` população colapsada = `13483`
- **Clusters `v1` que mudaram de título após corrigir o DF:** `529` (`42.02%`)

| Termo | `df` Acervo Inteiro | `df` População Colapsada | Razão Freq. Relativa | IDF Correto | IDF Enviesado | Inflação IDF |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `repassou` | `3931` | `5` | **`525.65×`** | `1.635` | `7.9` | `+383.1%` |
| `conab` | `2394` | `12` | **`133.39×`** | `2.131` | `7.024` | `+229.6%` |
| `paa` | `3950` | `24` | **`110.04×`** | `1.63` | `6.331` | `+288.3%` |
| `companhia` | `2423` | `41` | **`39.51×`** | `2.119` | `5.796` | `+173.5%` |
| `alimentos` | `4000` | `72` | **`37.14×`** | `1.618` | `5.233` | `+223.5%` |
| `abastecimento` | `2433` | `46` | **`35.36×`** | `2.115` | `5.681` | `+168.6%` |
| `povos` | `1605` | `54` | **`19.87×`** | `2.531` | `5.52` | `+118.1%` |
| `fundacao` | `1611` | `63` | **`17.1×`** | `2.527` | `5.366` | `+112.3%` |
| `aquisicao` | `4174` | `218` | **`12.8×`** | `1.575` | `4.125` | `+161.9%` |
| `atinentes` | `153` | `9` | **`11.37×`** | `4.881` | `7.312` | `+49.8%` |

## 2. Comparação Automática `v1` (Unigrama) vs. `v2.1` (N-gramas `2–6` + POS `spaCy`)
- **Tempo fit global TF-IDF (`20.166` docs):** `3.9 s` · **Rotulagem de todos os `1264` clusters:** `43.01 s`
- **Comprimento médio (chars):** `v1 = 50.8` vs. `v2.1 = 49.4`
- **Origem dos rótulos `v2.1` nos clusters ativos:** `{'global_pos': 1258, 'local_pos': 1}`

### Exemplos Pareados (Maiores Clusters Ativos + Estourados)
| Tipo | Tam | Título `v1` (unigrama `·`) | Título `v2.1` (n-gramas `2–6` + POS) |
| :--- | :---: | :--- | :--- |
| `TEMATICO_ESTOURADO` | `85` | `unico · sus · sistema · saude · autista` | **`Unico saude / sistema unico`** |
| `TEMATICO_ESTOURADO` | `85` | `informativo · painel · status · inacabada · paralisada` | **`Status paralisada inacabada pelo painel informativo / contratacao obra`** |
| `TEMATICO_ESTOURADO` | `79` | `fornecidas · respostas · maiores · oficio · necessidade` | **`Respostas fornecidas / meio oficio`** |
| `TEMATICO_ESTOURADO` | `70` | `rosangela · dama · silva · primeira · lula` | **`Primeira dama / lula da silva`** |
| `TEMATICO_ESTOURADO` | `51` | `executar · outorgada · associacao · comunitaria · legislativo` | **`Executar servico radiodifusao comunitaria / autorizacao outorgada`** |
| `TEMATICO` | `49` | `ibero · oei · americanos · organizacao · estados` | **`Estados ibero / ibero americanos`** |
| `TEMATICO` | `47` | `dama · primeira · heredia · nadine · aerea` | **`Primeira dama / nadine heredia`** |
| `TEMATICO` | `46` | `inacabado · paralisado · convenio · informativo · painel` | **`Encontra se em status paralisado / inacabado pelo painel informativo acompanhamento`** |
| `TEMATICO` | `43` | `prazos · sinal · instalacao · funcionamento · comunidade` | **`Prazos instalacao funcionamento / funcionamento sinal`** |
| `TEMATICO` | `36` | `pnld · didatico · livro · didaticos · material` | **`Programa nacional livro / material didatico`** |
| `TEMATICO` | `35` | `localizado · inacabada · paralisada · estimada · proveniente` | **`Localizado proveniente recursos federais estimada / encontra se paralisada`** |
| `TEMATICO` | `34` | `distribuicao · rede · energia · amazonas · municipio` | **`Distribuicao energia municipio / rede distribuicao`** |
| `TEMATICO` | `30` | `conectada · programas · amazonia · brasil · amazonas` | **`Fi brasil amazonia conectada municipio / programas wi`** |
| `TEMATICO` | `28` | `clinico · pcdt · terapeuticas · protocolo · diretrizes` | **`Clinico diretrizes / protocolo clinico`** |
| `TEMATICO` | `28` | `decretacao · emergencia · inicio · face · serem` | **`Adotadas em relacao ao periodo estiagem / decretacao emergencia dos municipios`** |

## 3. Estabilidade Temporal (Perturbação de 1 Membro na Borda em 20% dos Clusters `>= 4`)
- **Clusters perturbados:** `65` (de `329` elegíveis)
- **Oscilação SEM suavização:** `27` (`41.54%`)
- **Oscilação COM suavização temporal (`v2`):** `10` (`15.38%`)
- **Redução do efeito "pisca-pisca":** **`-63.0%`**
