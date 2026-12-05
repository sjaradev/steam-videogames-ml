"""Funciones comunes para medir la coherencia de los grupos con el índice de Jaccard.

Se usan en los scripts de la fase 3 (comparación, selección de k y evaluación final).
El índice de Jaccard entre dos juegos es: tags compartidos / tags presentes en alguno.
"""
import numpy as np

N_PAIRS = 4000  # pares muestreados por grupo


def pair_jaccard(B, i, j):
    """Jaccard de cada par (i[k], j[k]) sobre la matriz binaria B."""
    inter = (B[i] * B[j]).sum(1)
    union = B[i].sum(1) + B[j].sum(1) - inter
    return inter / np.maximum(union, 1)


def random_jaccard(B, rng, n=20000):
    """Jaccard medio de pares tomados al azar (referencia sin agrupar)."""
    i = rng.integers(0, len(B), n)
    j = rng.integers(0, len(B), n)
    keep = i != j
    return float(pair_jaccard(B, i[keep], j[keep]).mean())


def intra_jaccard(B, labels, rng, n_pairs=N_PAIRS):
    """Jaccard medio entre pares del mismo grupo.

    Devuelve (promedio ponderado por tamaño, jaccard por grupo, tamaño por grupo).
    Los grupos con un solo juego no tienen pares y quedan fuera del promedio.
    """
    per, sizes = {}, {}
    for g in np.unique(labels):
        members = np.where(labels == g)[0]
        sizes[int(g)] = len(members)
        if len(members) < 2:
            continue
        i = rng.choice(members, n_pairs)
        j = rng.choice(members, n_pairs)
        keep = i != j
        per[int(g)] = float(pair_jaccard(B, i[keep], j[keep]).mean())
    total = sum(sizes[g] for g in per)
    weighted = sum(per[g] * sizes[g] for g in per) / max(total, 1)
    return weighted, per, sizes


def jaccard_distance_matrix(B):
    """Matriz de distancias de Jaccard (1 - similitud). Crece con n², usar submuestras."""
    B = B.astype(np.float32)
    inter = B @ B.T
    n = B.sum(1)
    union = n[:, None] + n[None, :] - inter
    D = 1.0 - inter / np.maximum(union, 1)
    np.fill_diagonal(D, 0.0)
    return D


def permute_columns(X, rng):
    """Permuta cada columna por separado: conserva la frecuencia de cada tag y rompe la coocurrencia."""
    return np.column_stack([rng.permutation(X[:, c]) for c in range(X.shape[1])])
