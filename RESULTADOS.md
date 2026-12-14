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

## Parte 2 — Treino próprio (V1, 3 sementes, época 50 fixada a priori)

Comando: `main.py --action train --train_data bslcp --test_data bslcp --i3d_training i3d_kinetics_bslcp_981 --num_epochs 50 --seed {0,1,2} --folder v1` (1 GPU por semente, ~30 s/época). Hiperparâmetros padrão do código (4 estágios, 10 camadas, 64 mapas, bz 8, lr 5e-4, limiar 0,5).
Predição sem corte: `--action predict --extract_set test --cut_endpoints 0 --pretrained .../seed_N/epoch-50.model`.

| Teste BSLCP | mF1B | mF1S |
|---|---|---|
| Artigo (Renz 2021, média 3 sementes) | 68,68 | 47,71 |
| Checkpoint público, com corte | 68,32 | 45,00 |
| Checkpoint público, sem corte | 67,28 | 43,83 |
| Nosso, com corte (s0/s1/s2: 65,06/65,11/65,87 e 49,24/50,72/50,13) | 65,35 ± 0,45 | 50,03 ± 0,75 |
| Nosso, sem corte (s0/s1/s2: 64,14/64,21/64,96 e 48,47/50,02/49,32) | 64,44 ± 0,46 | 49,27 ± 0,78 |
| Uniforme (`--uniform 1`), com e sem corte | 41,36 | 34,89 (artigo: 41,37 / 34,89) |

Média ± desvio-padrão amostral. Logs: `~/dados/renz/exps/treino_seed{0,1,2}.log`, `predict_teste_sem_corte_seed{0,1,2}.log`, `predict_uniforme_corte{0,1}.log`.

Diagnóstico (só leitura dos logs, sem seleção de época): o mF1B cai ao longo do treino (~70 nas épocas 5–8, ~68 nas 10–15, ~65 na 50) e o mF1S sobe e oscila muito entre épocas (ex.: semente 2, 41,12 na ép. 15). A diferença com o artigo (−3,3 mF1B, +2,3 mF1S) é compatível com a época/critério de parada dos autores, que não está claro no artigo — hipótese, não verificada.

Problemas encontrados:
- `--extract_set` tem padrão `train` no modo predict: as pastas `exps/v1_sem_corte_seed{0,1}` avaliaram o TREINO e são inválidas (não usar).
- Bug original em `eval.py` (`get_boundary_metric`, linha 187): quebra quando há fronteira prevista e nenhuma no gabarito (`np.min` de matriz vazia). Não ocorreu no teste; não corrigido.

## Decisão da V1: LEVAR

Porte e métricas validados (checkpoint público e uniforme batem com o publicado); treino próprio reproduz o resultado qualitativo, com sementes estáveis.

DECISÕES PRÓPRIAS:
1. Referência para V2–V4: os nossos 3 modelos da época 50 (não o checkpoint público), pois as versões seguintes retreinam.
2. Métrica principal sem corte (o corte usa o gabarito); com corte só para comparar com o artigo.
3. Para o modelo próprio (Etapa 5+): escolher época/parada num conjunto de validação, nunca no teste.

## V2 — Pós-processamento de Rastgoo et al. (2024) sobre o MS-TCN da V1

Mesmos 3 modelos da V1 (época 50), sem retreino. Patch: `utils/pos_rastgoo.py` chama `segmentar` de `reproducao_comum.pos_processamento.rastgoo` (mesma função da Etapa 2, via `PYTHONPATH=~/projetos/reproducao-comum`); opções `--postproc rastgoo --rastgoo_limiar L` no `main.py`; 4 linhas no `model.py` (padrão `none` = V1).
DECISÃO PRÓPRIA: cada quadro é uma janela de tamanho 1 e passo 1, com o softmax de 2 classes do MS-TCN (dentro do sinal / fronteira); os segmentos da classe fronteira viram 1. Limiar fixado a priori no valor do artigo (0,51).

| Teste BSLCP, época 50 | s0 | s1 | s2 | Média ± dp |
|---|---|---|---|---|
| V2 sem corte, mF1B | 64,22 | 64,17 | 64,94 | 64,44 ± 0,43 |
| V2 sem corte, mF1S | 48,62 | 50,05 | 49,42 | 49,36 ± 0,72 |
| V2 com corte, mF1B | 65,14 | 65,07 | 65,86 | 65,36 ± 0,44 |
| V2 com corte, mF1S | 49,41 | 50,75 | 50,21 | 50,12 ± 0,67 |

V2 − V1 por semente (sem corte): mF1B +0,08 / −0,04 / −0,02; mF1S +0,15 / +0,03 / +0,10. Abaixo da variação entre sementes: sem efeito.

Sensibilidade ao limiar (sem corte; feita no TESTE, não serve para escolher):

| Limiar | mF1B | mF1S |
|---|---|---|
| 0,6 | 64,40 ± 0,14 | 50,71 ± 0,74 |
| 0,7 | 63,94 ± 0,10 | 52,35 ± 0,69 |
| 0,8 | 62,76 ± 0,41 | 53,06 ± 0,33 |
| 0,9 | 53,58 ± 3,71 | 44,89 ± 4,26 |

Com 2 classes, limiar > 0,5 vira histerese (quadros de confiança média herdam o estado anterior): até 0,8 troca ~1,7 de mF1B por ~3,7 de mF1S (menos fronteiras falsas dentro de sinais); em 0,9 as fronteiras somem. Logs: `~/dados/renz/exps/predict_v2_*.log`.

## Decisão da V2: ADAPTAR

No limiar do artigo, a regra equivale a um limiar comum (sem efeito); com limiar livre, funciona como histerese e desloca o equilíbrio mF1B × mF1S.

DECISÕES PRÓPRIAS:
1. Levar a função como decodificador, com limiar escolhido em validação (nunca no teste).
2. Testá-la na cabeça de categorias (multiclasse) do modelo final, onde a regra do rótulo repetido tem efeito real.
