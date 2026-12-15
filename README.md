# Artigo Científico — Busca Híbrida, Agrupamento Temático e Rotulagem de RICs

Repositório de organização do artigo científico, histórico cronológico, protocolo experimental global e execução reproduzível das 4 sprints experimentais sobre o sistema **Infoco** + **service-nlp**.

## Estrutura de Diretórios

```text
artigo-similaridade-rics/
├── README.md                                        # Este mapa geral
├── historico/
│   └── historico_cronologico_projeto.md             # Linha do tempo oficial (Abr–Dez/2026)
├── esqueletos_e_templates/
│   ├── roteiro_artigo_academico.md                  # Esqueleto IMRaD/SBC + lacunas
│   └── draft_v0_artigo_cientifico_rics.md           # Rascunho inicial de referência
├── protocolo_experimental/
│   └── protocolo_experimental_cientifico.md         # Protocolo experimental global (5 blocos)
├── sprint_1_snapshot_e_baselines/
│   ├── plano_sprint_1.md                            # Plano detalhado da Sprint 1
│   ├── scripts/                                     # Scripts de extração, higienização e GPU (mBERT)
│   └── dados/                                       # Snapshot congelado (.parquet), .npy e manifestos
├── sprint_2_experimentos_automaticos/
│   ├── scripts/                                     # Ablações 1-N, Etapa 4, Grafo N-N e performance
│   └── resultados/                                  # JSONs/CSVs brutos e testes estatísticos
├── sprint_3_avaliacao_humana_cega/
│   ├── formularios/                                 # HTMLs/planilhas cegas para os 2 avaliadores
│   └── resultados/                                  # Gabaritos preenchidos, Kappa de Cohen e Precisão
└── sprint_4_figuras_e_artigo_final/
    ├── figuras/                                     # Gráficos vetoriais gerados dos dados reais
    └── latex/                                       # Texto final (SBC/IEEE) e referências (.bib)
```

## Status das Sprints

| Sprint | Foco | Status |
| :--- | :--- | :--- |
| **Sprint 1** | Higienização, congelamento do *snapshot* (`N ≈ 20.191`) e geração de embeddings em GPU (`mBERT` + nivelamento `v0`/`v1`) | Em planejamento / pronto para executar |
| **Sprint 2** | Execução dos experimentos automáticos (Exps. 1, 2, 3 e 5) com `--dry-run` e estatística | Aguardando Sprint 1 |
| **Sprint 3** | Avaliação humana cega com 2 avaliadores (Precisão, `COLISAO_FORMULA`, Rotulagem A/B e $\kappa$ de Cohen) | Aguardando Sprint 1/2 |
| **Sprint 4** | Figuras vetoriais finais, redação definitiva (SBC/IEEE) e auditoria de citações | Aguardando Sprints 2 e 3 |
