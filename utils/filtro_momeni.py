"""Etapa 3, V3: filtro de confiança de Momeni et al. (2022) nos pseudo-rótulos.

Momeni et al. (2022) só aceitam como pseudo-rótulo a predição cuja confiança
passa de um limiar (0,5 e 0,8 no artigo). DECISÃO PRÓPRIA: com as 2 classes do
MS-TCN, um quadro vira 1 se p(fronteira) >= limiar, 0 se p(fronteira) <=
1 - limiar e -100 (ignorado pela loss, ignore_index=-100) no meio. Com limiar
0,5 todo quadro passa e o resultado equivale ao pseudo-rótulo do Renz.
"""

from __future__ import annotations

import pickle

import numpy as np

IGNORAR: int = -100


def filtrar_confianca(caminho_scores: str, limiar: float, n_quadros: int) -> np.ndarray:
    """Lê os scores salvos na extração e aplica o filtro de confiança.

    Args:
        caminho_scores: `scores.pkl` de um episódio (p(fronteira) por quadro).
        limiar: confiança mínima, em (0,5, 1).
        n_quadros: número de quadros esperado (o das features do vídeo).

    Returns:
        Vetor (n_quadros,) com 1, 0 ou -100.
    """
    if not 0.5 < limiar < 1.0:
        raise ValueError("limiar deve estar em (0,5, 1)")
    with open(caminho_scores, 'rb') as f:
        p = np.asarray(pickle.load(f), dtype=np.float64)
    assert p.shape[0] == n_quadros, (p.shape[0], n_quadros)
    rotulos = np.full(p.shape[0], IGNORAR, dtype=np.int64)
    rotulos[p >= limiar] = 1
    rotulos[p <= 1.0 - limiar] = 0
    return rotulos
