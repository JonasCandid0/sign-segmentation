"""Etapa 3, V2: pós-processamento de Rastgoo et al. (2024) sobre o MS-TCN.

Usa a mesma função da Etapa 2 (reproducao_comum.pos_processamento.rastgoo),
importada na hora do uso: a V1 roda sem ela. Rodar com
PYTHONPATH=~/projetos/reproducao-comum.

DECISÃO PRÓPRIA: o MS-TCN dá, em cada quadro, o softmax de 2 classes
(0 = dentro do sinal, 1 = fronteira). Cada quadro é tratado como uma janela
de tamanho 1 e passo 1 (a janela de 50 quadros do artigo existe porque o
classificador dele é de sinais isolados; o MS-TCN já classifica por quadro).
Os quadros dos segmentos de classe 1 devolvidos por `segmentar` viram 1.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def fronteiras_rastgoo(prob_fronteira: Sequence[float], limiar: float = 0.51) -> np.ndarray:
    """Converte a probabilidade de fronteira por quadro em predição 0/1.

    Args:
        prob_fronteira: probabilidade da classe fronteira em cada quadro.
        limiar: limiar de aceitação de Rastgoo et al. (0,51 no artigo).

    Returns:
        Vetor (n_quadros,) de inteiros, 1 nos quadros de fronteira.
    """
    from reproducao_comum.pos_processamento.rastgoo import segmentar

    p = np.clip(np.asarray(prob_fronteira, dtype=np.float64), 0.0, 1.0)
    probs = np.stack([1.0 - p, p], axis=1)
    pred = np.zeros(p.shape[0], dtype=np.int64)
    for s in segmentar(probs, limiar=limiar, tamanho_janela=1, passo=1):
        if s.rotulo == 1:
            pred[s.inicio:s.fim + 1] = 1
    return pred
