# Resultados — Reprodução de Renz et al. (2021), Etapa 3 (plano B, sem BOBSL)

| Versão | O que é | Situação | Decisão |
|---|---|---|---|
| V1 | MS-TCN sobre I3D no BSL Corpus (Renz et al. 2021), com e sem o corte das pontas | Concluída (`etapa3-v1`) | LEVAR (referência) |
| V2 | Pós-processamento de Rastgoo et al. (2024) sobre o MS-TCN | Concluída (`etapa3-v2`) | ADAPTAR |
| V3 | Pseudo-rótulos com o filtro de Momeni et al. (2022), BSLCP -> PHOENIX14 | Concluída (`etapa3-v3`; adendo de 14/12) | ADAPTAR |
| V4 | Segmentador de Moryossef et al. zero-shot no MINDS (código no `reproducao-comum`) | Concluída (`etapa3-v4`) | ADAPTAR |

## V1 — detalhes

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
- `--extract_set` tem padrão `train` no modo predict: as pastas `exps/v1_sem_corte_seed{0,1,2}` avaliaram o TREINO e são inválidas (não usar).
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

## V3 — Pseudo-rótulos com o filtro de confiança de Momeni et al. (2022): adaptação BSLCP → PHOENIX14

Protocolo inductive do Renz (CVPRW 2021, fora da Base de Conhecimento; só código e números do README): cada modelo da V1 (época 50) rotula o TREINO do PHOENIX14 sem gabarito (4556 vídeos, `--extract_save_pseudo_labels 1 --pseudo_label_type PL`); fine-tuning a partir da V1 com os pseudo-rótulos (`--use_pseudo_labels --pretrained`), 50 épocas; avaliação no teste do PHOENIX14. Features do PHOENIX14 do I3D do BSLCP (`i3d_kinetics_bslcp_981`).
Patch: `utils/filtro_momeni.py` + `--pl_limiar` no `main.py` + 3 linhas no `datasets/phoenix14.py` (0 = como os autores).
DECISÕES PRÓPRIAS: fine-tuning (não do zero); com 2 classes, quadro vira 1 se p ≥ L, 0 se p ≤ 1−L e −100 (ignorado na loss) no meio; L = 0,5 equivale ao PL do Renz; L fixado nos valores do artigo (0,5 e 0,8).

| Teste PHOENIX14, época 50 | mF1B sem corte (s0/s1/s2) | mF1S sem corte (s0/s1/s2) | mF1B / mF1S com corte |
|---|---|---|---|
| Sem adaptação (V1) | 45,73 ± 1,29 (45,87/46,94/44,37) | 32,16 ± 1,40 (31,56/33,76/31,17) | 45,99 / 32,48 |
| PL 0,5 | 47,20 ± 2,01 (47,24/49,18/45,17) | 31,42 ± 1,35 (30,43/32,96/30,87) | 47,55 / 31,86 |
| PL 0,8 (Momeni) | 46,57 ± 1,71 (46,65/48,24/44,83) | 31,84 ± 1,83 (31,05/33,94/30,54) | 46,91 / 32,29 |
| README Renz: PL inductive | — | — | 47,94 / 32,45 |
| README Renz: supervisionado (teto) | — | — | 65,06 / 44,42 |

Diferença pareada vs. sem adaptação (sem corte), mF1B: PL 0,5 +1,37/+2,24/+0,80 (média +1,47); PL 0,8 +0,78/+1,30/+0,46 (+0,85). mF1S: −0,74 e −0,32. Ganho consistente em sinal, mas < 2 dp; fecha ~8% (0,5) e ~4% (0,8) da distância até o teto. PL 0,5 reproduz o README.
Hipótese não verificada para o 0,8 não ajudar: poucos quadros de fronteira passam de 0,8, e o filtro remove justamente as fronteiras.
Logs: `~/dados/renz/exps/{predict_v3_semadapt_*,extrai_v3_pl_*,treino_v3_pl0{5,8}_*,predict_v3_pl0{5,8}_sem_corte_*}.log`.

## Decisão da V3: ADAPTAR

Pseudo-rótulo de fronteira por quadro, com ou sem filtro de confiança, adapta pouco entre línguas de sinais.

DECISÕES PRÓPRIAS:
1. No CCD-TAAL, não usar pseudo-rótulo de fronteira como estratégia principal; priorizar uma parte pequena anotada à mão (o teto supervisionado está ~18 pontos acima).
2. Manter o filtro de Momeni para rótulos de sinal/categoria (multiclasse), seu uso original: Etapa 5 e cabeça de categorias.
3. CMPL (Renz CVPRW 2021; README 53,57 / 33,82) fica só como nota: fora da Base de Conhecimento.

## V4 — Segmentador de Moryossef et al. (BIO de sinal e sentença), zero-shot no MINDS-Libras

Fora da Base de Conhecimento (veio da revisão 2023–2026). Código e resultados no `reproducao-comum` (commit 3c1fc0d, tag `etapa3-v4`): `reproducao_comum/comparacao/pose_moryossef.py`, `scripts/etapa3_v4_moryossef.py`, `scripts/etapa3_v4_diagnostico.py`, `resultados/etapa3_v4/minds/`.
Pacote `sign-language-segmentation` (repositório sign-language-processing/segmentation, commit 22ca3a6 de 29/04/2026), modelo embutido E169 (versão de 2026: CNN + Transformer, cabeças BIO de sinal e sentença; README: Sign IoU@50 0,652 no teste do DGS Corpus, contra 0,440 do modelo do artigo de 2023). Ambiente `moryossef` (Python 3.12, torch 2.15.0+cpu, pose-format 0.15.0).
Não dá para retreinar (DGS Corpus e poses descritos como internos) nem rodar no BSLCP/PHOENIX14 (só temos features I3D): inferência sem treino no MINDS concatenado, no MESMO protocolo da Etapa 2 V2 (60 sequências, mesma semente de ordem, mesmo `metricas_renz`). Checagem: o uniforme repetiu exatamente a V2 (mF1B 6,71 / mF1S 71,07).
DECISÕES PRÓPRIAS: `.pose` remontado dos `.npz` do MediaPipe da Etapa 2 (conversor testado: diferença 0,0 nas probabilidades do modelo no example.pose); cada vídeo em pixels com a própria resolução; fps da sequência = mediana; decodificação padrão de `segment_pose` (min_frames=3, merge_gap=0); CPU.

Métricas de Renz: mF1B 6,23 / mF1S 0,41 (com corte 6,50 / 3,24); 1,22 segmentos por sinal; 27,0 sentenças por sequência. O mF1S zera porque o segmento verdadeiro é o vídeo inteiro (sinal + repouso) e o Moryossef recorta só o sinal (IoU < 0,4 mesmo acertando); o mF1B não é interpretável neste protocolo (uniforme 6,7).

Diagnóstico "um segmento por vídeo" (DECISÃO PRÓPRIA, fora dos artigos): segmento atribuído ao vídeo que contém seu ponto médio; TP = vídeo com ≥ 1 segmento, FP = segmento a mais, FN = vídeo sem segmento.

| MINDS concatenado | P | R | F1 | exatamente 1 por vídeo (%) |
|---|---|---|---|---|
| Uniforme (oráculo do nº de sinais) | 96,9 | 96,9 | 96,9 | 93,9 |
| Moryossef zero-shot (DGS) | 47,8 | 58,4 | 52,6 | 21,7 |
| Rastgoo I3D (Etapa 2 V2) | 67,2 ± 3,4 | 89,5 ± 0,7 | 76,7 ± 2,2 | 58,9 ± 1,2 |
| Rastgoo MediaPipe + HaMeR | 52,4 ± 2,7 | 98,6 ± 0,2 | 68,4 ± 2,3 | 47,2 ± 4,2 |
| Rastgoo HaMeR | 44,7 ± 0,6 | 98,2 ± 0,6 | 61,5 ± 0,6 | 40,7 ± 0,9 |
| Rastgoo MediaPipe | 43,7 ± 1,3 | 98,2 ± 0,6 | 60,5 ± 1,1 | 30,2 ± 2,2 |

O Moryossef perde 42% dos sinais e varia muito entre sinalizadores (0,43 a 2,21 segmentos por sinal). Comparação desigual: o classificador do Rastgoo foi treinado nos mesmos 20 sinais de Libras (outros sinalizadores); o Moryossef nunca viu Libras nem sinais isolados.

## Decisão da V4: ADAPTAR

Modelo pronto em zero-shot não serve para Libras; a formulação serve.

DECISÕES PRÓPRIAS:
1. Descartar o uso do modelo pré-treinado sem ajuste no CCD-TAAL.
2. Levar a formulação: cabeças BIO de sinal e de sentença sobre poses do MediaPipe com velocidade, treinadas no CCD-TAAL; gera direto tiers de sinal e sentença do ELAN (o pacote já exporta `.eaf`). Respaldo na base só como apoio: BEACON (Zhang e Stefanov 2026, preprint).
3. Limitação do protocolo: sinais isolados concatenados, sem coarticulação; fronteira verdadeira = corte entre vídeos.

## V3 — adendo de 14/12/2026 (correções do dossiê)

Fração retida pelo filtro 0,8, medida nos `scores.pkl` da extração (4556 vídeos, 572.520 quadros por semente; s0/s1/s2): fronteira = 12,4 / 12,4 / 12,9% dos quadros no PL 0,5; o 0,8 retém 55,9 / 58,7 / 53,5% das fronteiras e 90,5 / 90,1 / 89,4% dos quadros "dentro do sinal" (84,8–86,2% do total); entre os quadros retidos, a fronteira cai para 8,1 / 8,5 / 8,2%.
Redação correta: o filtro de 0,8 remove desproporcionalmente a classe minoritária (medido); isso é compatível com o ganho menor do 0,8, mas a relação causal não foi testada, e a diferença 0,5 x 0,8 está dentro do ruído (< 2 dp). Os pesos de classe do treino (`--weights opt`) são recalculados a partir dos pseudo-rótulos (efeito não medido).
Comparação com o teto refeita no mesmo protocolo (com corte): 45,99 -> 47,55 (0,5) e 46,91 (0,8); teto 65,06 do README do Renz (não reproduzido): ~8% e ~5% da distância. O texto anterior misturava ganhos sem corte com teto com corte.

## Check-in 3 — Etapa 3 concluída (14/12/2026)

| Versão | Resultado principal | Decisão |
|---|---|---|
| V1 | 64,44 ± 0,46 / 49,27 ± 0,78 sem corte; checkpoint público (68,32 / 45,00) e uniforme (41,36 / 34,89) batem com o publicado | LEVAR (referência; métrica sem corte; época na validação) |
| V2 | Sem efeito no limiar 0,51; limiar maior vira histerese e troca mF1B por mF1S (sensibilidade no teste) | ADAPTAR (limiar na validação; cabeça de categorias) |
| V3 | +1,47 (0,5) e +0,85 (0,8) mF1B sem corte, dentro do ruído; 0,8 retém ~56% das fronteiras (medido) | ADAPTAR (anotação manual de parte do CCD-TAAL; filtro para rótulos multiclasse) |
| V4 | F1 de contagem por vídeo 52,6; perde 42% dos sinais | ADAPTAR (formulação BIO de sinal e sentença, treinada no CCD-TAAL) |

Pendente, sem bloquear: Bull et al. (2021) com o BOBSL, quando a licença chegar.

## PARA A METODOLOGIA (Etapa 3)

V1. Como linha de base de segmentação, reproduzimos o MS-TCN de Renz et al. (2021) sobre features I3D no BSL Corpus. O código dos autores foi portado para PyTorch 2.11/CUDA 12.8 e ganhou a opção de desligar o corte das extremidades, que usa o gabarito; seguindo Zhang e Stefanov (2026), a métrica principal é sem corte. O checkpoint público reproduziu os valores publicados por Zhang e Stefanov (68,32 / 45,00 com corte) e a linha de base uniforme reproduziu o artigo (41,36 / 34,89). O treino próprio, com 3 sementes e a época 50 fixada a priori, obteve mF1B 64,44 ± 0,46 e mF1S 49,27 ± 0,78 sem corte; o mF1B decresce ao longo do treino, o que torna a escolha de época sensível e exige validação.

V2. O pós-processamento de Rastgoo et al. (2024), aplicado às probabilidades de fronteira com o limiar do artigo (0,51), equivale a uma limiarização simples (diferença pareada máxima de 0,15 ponto). Limiares maiores fazem a regra funcionar como histerese e trocam mF1B por mF1S (até 0,8: −1,7 e +3,7), resultado obtido no teste e tratado só como sensibilidade.

V3. Na adaptação BSLCP -> PHOENIX14 por pseudo-rótulos (protocolo indutivo do repositório de Renz et al., CVPRW 2021, fora da Base de Conhecimento), com o filtro de confiança de Momeni et al. (2022) nos limiares 0,5 e 0,8, o mF1B subiu de 45,73 para 47,20 e 46,57 (sem corte), ganhos consistentes em sinal mas inferiores a dois desvios-padrão. Com corte, os ganhos fecham ~8% e ~5% da distância até o modelo supervisionado publicado (65,06, não reproduzido). O filtro de 0,8 reteve ~56% dos quadros de fronteira e ~90% dos demais (medido), reduzindo a classe minoritária de ~12,5% para ~8,3% dos rótulos.

V4. O segmentador BIO de Moryossef et al. (modelo de 2026, fora da Base de Conhecimento), sem treino, no MINDS-Libras concatenado e no mesmo protocolo da Etapa 2, obteve F1 de contagem por vídeo de 52,6 (revocação 58,4); as métricas de Renz não são interpretáveis nesse protocolo, em que o segmento de referência inclui o repouso.

Decisões próprias e limitações de cada versão: ver as seções acima.
