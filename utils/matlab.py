"""Leitura de arquivos .mat e cache simples, no lugar do pacote zsvision 0.5.3.

Porte (Etapa 3, DECISÃO PRÓPRIA): o zsvision 0.5.3, exigido pelo environment.yml
original, usa `scipy.io.matlab.mio5_params.mat_struct`, removido nas versões
atuais do SciPy. As duas funções abaixo reproduzem `zsvision.zs_utils.loadmat` e
`zsvision.zs_utils.memcache` (licença MIT, Samuel Albanie) com a API atual
(`scipy.io.matlab.mat_struct`). A conversão de structs e células é a mesma.
"""

import json
import pickle
from pathlib import Path
from typing import Union

import numpy as np
import scipy.io as spio

_STRUCT = spio.matlab.mat_struct


def loadmat(src_path: Union[Path, str]) -> dict:
    """Lê um .mat (formato até v7.2) devolvendo dicionários e listas Python, como o zsvision."""
    def _todict(matobj):
        d = {}
        for campo in matobj._fieldnames:
            elem = matobj.__dict__[campo]
            if isinstance(elem, _STRUCT):
                d[campo] = _todict(elem)
            elif isinstance(elem, np.ndarray):
                d[campo] = _tolist(elem)
            else:
                d[campo] = elem
        return d

    def _tolist(arr):
        if np.issubdtype(arr.dtype, np.number):
            return arr
        saida = []
        for sub in arr:
            if isinstance(sub, _STRUCT):
                saida.append(_todict(sub))
            elif isinstance(sub, np.ndarray):
                saida.append(_tolist(sub))
            else:
                saida.append(sub)
        return saida

    dados = spio.loadmat(src_path, struct_as_record=False, squeeze_me=True)
    for chave in dados:
        if isinstance(dados[chave], _STRUCT):
            dados[chave] = _todict(dados[chave])
        elif isinstance(dados[chave], np.ndarray):
            dados[chave] = _tolist(dados[chave])
    return dados


def memcache(path: Union[Path, str]):
    """Carrega .pkl, .json, .npy ou .mat pela extensão (subconjunto do zsvision.memcache)."""
    path = Path(path)
    if path.suffix in {".pkl", ".pickle"}:
        with open(path, "rb") as f:
            return pickle.load(f)
    if path.suffix == ".json":
        with open(path, "r") as f:
            return json.load(f)
    if path.suffix == ".npy":
        return np.load(path)
    if path.suffix == ".mat":
        return loadmat(path)
    raise ValueError(f"extensão não suportada: {path.suffix} ({path})")
