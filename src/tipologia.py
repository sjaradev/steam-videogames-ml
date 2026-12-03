"""Modelo principal de la fase 3: K-Means sobre tags ponderados con TF-IDF y normalizados (coseno).

Este módulo concentra la regla de asignación y su explicación para que el entrenamiento,
la API y la versión estática (frontend/assets/static-api.js) calculen exactamente lo mismo.

Representación de un juego
    x  = vector binario de los 150 tags del vocabulario
    t  = x * idf                        (los tags comunes pesan menos)
    x̂ = t / ||t||                       (largo 1: la distancia euclidiana equivale a coseno)

Regla de asignación
    K-Means elige el centro c_k más cercano: min ||x̂ - c_k||² = 1 - 2·x̂·c_k + ||c_k||².
    Por eso el puntaje de cada grupo es lineal en x̂:  s_k = 2·x̂·c_k - ||c_k||².

Explicación (SHAP exacto)
    El margen entre el grupo asignado (b) y el segundo más cercano (a) es
        m = s_b - s_a = Σ_i 2·x̂_i·(c_b,i - c_a,i)  -  (||c_b||² - ||c_a||²)
    Es una función lineal de x̂, así que el valor SHAP de cada tag, con el juego sin tags
    como referencia, es exactamente φ_i = 2·x̂_i·(c_b,i - c_a,i) (Lundberg y Lee, 2017).
    Un tag ausente tiene x̂_i = 0 y no aporta: la explicación solo habla de tags presentes.
"""
import numpy as np


def idf_from_binary(X):
    """IDF suavizado, igual que sklearn.TfidfTransformer(smooth_idf=True)."""
    n = X.shape[0]
    df = (X > 0).sum(0)
    return np.log((1 + n) / (1 + df)) + 1.0


def transform(X, idf):
    """Binario → TF-IDF normalizado (L2). Filas sin tags quedan en cero."""
    T = np.asarray(X, dtype=np.float64) * idf
    norm = np.linalg.norm(T, axis=1, keepdims=True)
    return np.divide(T, norm, out=np.zeros_like(T), where=norm > 0)


def scores(Xhat, centers):
    """Puntaje lineal de cada grupo (mayor es mejor)."""
    return 2.0 * Xhat @ centers.T - (centers ** 2).sum(1)[None, :]


def distances(Xhat, centers):
    """Distancia euclidiana al centro de cada grupo, a partir del puntaje."""
    return np.sqrt(np.maximum(1.0 - scores(Xhat, centers), 0.0))


def cosine_to_centers(Xhat, centers):
    cn = centers / np.linalg.norm(centers, axis=1, keepdims=True)
    return Xhat @ cn.T


def explain(xhat, centers, vocab, top=8):
    """Asignación, alternativas y aporte de cada tag presente frente al segundo grupo más cercano."""
    s = scores(xhat[None, :], centers)[0]
    order = np.argsort(-s)
    b, a = int(order[0]), int(order[1])
    d = np.sqrt(np.maximum(1.0 - s, 0.0))
    phi = 2.0 * xhat * (centers[b] - centers[a])
    base = -float((centers[b] ** 2).sum() - (centers[a] ** 2).sum())
    present = np.flatnonzero(xhat > 0)
    contrib = sorted(({'tag': vocab[i], 'aporte': round(float(phi[i]), 5)} for i in present),
                     key=lambda r: -abs(r['aporte']))[:top]
    cos = cosine_to_centers(xhat[None, :], centers)[0]
    return {
        'cluster': b,
        'segundo_cluster': a,
        'distancia': float(d[b]),
        'margen_distancia': float(d[a] - d[b]),
        'margen_puntaje': float(s[b] - s[a]),
        'valor_base': base,
        'aportes': contrib,
        'alternativas': [{'cluster': int(k), 'distancia': round(float(d[k]), 4), 'similitud_coseno': round(float(cos[k]), 4)}
                         for k in order[:3]],
    }
