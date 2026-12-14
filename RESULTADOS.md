# Resultados — Reprodução de Renz et al. (2021), Etapa 3 (plano B, sem BOBSL)

| Versão | O que é | Situação | Decisão |
|---|---|---|---|
| V1 | MS-TCN sobre I3D no BSL Corpus (Renz et al. 2021), com e sem o corte das pontas | Em andamento (porte e checkpoint público concluídos) | — |

## V1 — andamento

### Parte 0: porte do código (concluída em 13/12/2026)
- Fork JonasCandid0/sign-segmentation, branch master; base 29cc109 (autores); porte no commit 9d9944e.
- Ambiente `renz` (micromamba): Python 3.11, torch 2.11.0+cu128, demais bibliotecas pelo pip. O ambiente original (Python 3.7, torch 1.4) não roda nas GPUs RTX PRO 6000 Blackwell.
- DECISÃO PRÓPRIA (porte): `utils/matlab.py` substitui o zsvision 0.5.3 (usa API do SciPy removida nas versões atuais), com a mesma lógica de leitura do .mat (licença MIT mantida).
- DECISÃO PRÓPRIA: opção `--cut_endpoints` (1 = corte das pontas pelo gabarito, como no código dos autores; 0 = sem corte, protocolo de Zhang e Stefanov 2026).
- Dados: data.zip (5,5 GB) e models.zip (296 MB) do Drive dos autores, conferidos e extraídos em ~/dados/renz; ligados ao repositório por links (`data/features`, `data/info`, `models`, `exps`), fora do git.

### Parte 1: checkpoint público no teste do BSL Corpus (concluída em 13/12/2026)
- Modelo `models/ms-tcn/mstcn_bslcp_i3d_bslcp.model`, features `i3d_kinetics_bslcp_981`, 702 vídeos de teste, limiar 0,5. Inferência: 2 a 4 s numa GPU.

| Protocolo | mF1B | mF1S | Acc | Fronteiras preditas / verdadeiras |
|---|---|---|---|---|
| Com corte (autores) | 68,32 | 45,00 | 73,62 | 3708 / 3801 |
| Sem corte | 67,28 | 43,83 | 72,76 | 3863 / 3801 |

- Os dois números são idênticos aos que Zhang e Stefanov (2026) reportam para o mesmo checkpoint: o porte não altera o resultado.
- O artigo reporta 68,68 / 47,71 como média de 3 sementes; o checkpoint público é um só modelo, o que explica a diferença.
- O corte das pontas, que lê o gabarito, infla as duas métricas em ~1 ponto (1,04 mF1B; 1,17 mF1S).

### Falta
- Treinar o MS-TCN com 3 sementes e comparar com 68,68 / 47,71, com e sem corte.
- Linha de base uniforme (`--uniform 1`), como na Tabela 2 do artigo.
