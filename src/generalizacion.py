"""Dos comprobaciones de la fase 4 que no reentrenan el modelo principal.

  * pocas_resenas: ¿sirve el modelo fuera de la población con que se entrenó? Se aplica a los juegos lanzados
    con menos de 10 reseñas, que quedaron fuera del alcance, y se comparan coherencia, ambigüedad y deriva.
  * subgrupos: ¿se puede dividir la tipología menos coherente (8, Multiplayer / Racing / Sports)? Piloto de la
    mejora propuesta: K-Means dentro del grupo, ajustado con entrenamiento y medido en prueba, frente a una
    referencia nula calculada con los tags permutados dentro del mismo grupo.

Uso: python -m src.generalizacion      # results/fase4/generalizacion.json
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from src import tipologia as tp
from src.jaccard_utils import intra_jaccard, permute_columns, random_jaccard
from src.modelo_fase3 import psi
from src.prepare import parse_tags

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/fase4/generalizacion.json'


def evaluar(X, m, rng):
    dist = np.sort(tp.distances(tp.transform(X, m['idf']), m['centers']), 1)
    lab = tp.scores(tp.transform(X, m['idf']), m['centers']).argmax(1)
    margin = dist[:, 1] - dist[:, 0]
    w, per, sizes = intra_jaccard(X, lab, rng)
    return lab, {'juegos': len(X), 'tags_por_juego': round(float(X.sum(1).mean()), 1), 'jaccard_azar': round(random_jaccard(X, rng), 4),
                 'jaccard_intra': round(w, 4), 'jaccard_grupo_min': round(min(per.values()), 4), 'margen_mediano': round(float(np.median(margin)), 4),
                 'ambiguas_pct': round(100 * float((margin < m['ambiguity_threshold']).mean()), 1),
                 'grupo_mayor_pct': round(100 * max(sizes.values()) / len(X), 1)}


def pocas_resenas(m, d):
    df = pd.read_csv(ROOT / 'app_dataset_20260907_20260918.csv', low_memory=False).drop_duplicates('appid')
    df = df[~df.coming_soon.astype(bool) & df.total_reviews.lt(10)]
    pos = {t: i for i, t in enumerate(m['vocab'])}
    X = np.zeros((len(df), len(pos)))
    for i, tags in enumerate(df.tags.map(parse_tags)):
        for t in tags:
            if t in pos:
                X[i, pos[t]] = 1
    X = X[X.any(1)]
    Xte = d['X_test'].astype(float)
    lab_n, new = evaluar(X, m, np.random.default_rng(42))
    lab_t, ref = evaluar(Xte, m, np.random.default_rng(42))
    p = lambda lab: np.bincount(lab, minlength=m['k']) / len(lab)
    a, b = np.clip(p(lab_t), 1e-4, None), np.clip(p(lab_n), 1e-4, None)
    return {'prueba': ref, 'menos_de_10_resenas': new, 'psi_tipologias': round(float(((b - a) * np.log(b / a)).sum()), 4),
            'psi_tags': round(psi(d['X_train'].mean(0), X.mean(0)), 4),
            'participacion_pct': [{'tipologia': g + 1, 'prueba': round(100 * a, 1), 'nuevos': round(100 * b, 1)} for g, (a, b) in enumerate(zip(p(lab_t), p(lab_n)))]}


def subgrupos(m, d, g=7):
    Xtr, Xte = d['X_train'].astype(float), d['X_test'].astype(float)
    Ttr, Tte = tp.transform(Xtr, m['idf']), tp.transform(Xte, m['idf'])
    a, b = tp.scores(Ttr, m['centers']).argmax(1) == g, tp.scores(Tte, m['centers']).argmax(1) == g
    rng = np.random.default_rng(42)
    whole = intra_jaccard(Xte[b], np.zeros(b.sum(), int), rng)[0]
    Ptr, Pte = permute_columns(Xtr[a], rng), permute_columns(Xte[b], rng)
    keep_tr, keep_te = Ptr.any(1), Pte.any(1)
    rows = []
    for k in (2, 3, 4, 5):
        fits = [KMeans(k, n_init=10, random_state=s).fit(Ttr[a]) for s in (42, 7, 21)]
        labs = [f.predict(Tte[b]) for f in fits]
        w, per, sizes = intra_jaccard(Xte[b], labs[0], np.random.default_rng(42))
        null = KMeans(k, n_init=10, random_state=42).fit(tp.transform(Ptr[keep_tr], m['idf'])).predict(tp.transform(Pte[keep_te], m['idf']))
        wn = intra_jaccard(Pte[keep_te], null, np.random.default_rng(42))[0]
        aris = [adjusted_rand_score(labs[i], labs[j]) for i in range(3) for j in range(i + 1, 3)]
        names = [' / '.join(m['vocab'][j] for j in np.argsort(-c)[:3]) for c in fits[0].cluster_centers_]
        rows.append({'k': k, 'jaccard': round(w, 4), 'jaccard_nula': round(wn, 4), 'ari_min': round(min(aris), 3),
                     'subgrupos': [{'nombre': names[i], 'juegos_prueba': sizes.get(i, 0), 'jaccard': round(per.get(i, float('nan')), 4)} for i in range(k)]})
    return {'tipologia': m['names'][g], 'juegos_prueba': int(b.sum()), 'jaccard_sin_dividir': round(whole, 4), 'pruebas': rows}


def main():
    m = joblib.load(ROOT / 'artifacts/modelo_tfidf.joblib')
    d = np.load(ROOT / 'data/prepared.npz')
    res = {'pocas_resenas': pocas_resenas(m, d), 'subgrupos': subgrupos(m, d)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
