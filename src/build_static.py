"""Genera la versión estática del frontend para GitHub Pages (carpeta site/).

GitHub Pages solo sirve archivos: no puede ejecutar FastAPI. Por eso este script exporta a JSON
lo que el backend calcula en línea (catálogo, perfiles y modelo) y copia la misma interfaz con
data-mode="static". En ese modo, frontend/assets/static-api.js responde las mismas rutas que la API
(búsqueda, similares, comparador, mapa, clasificación y explicación) dentro del navegador.

El modelo es pequeño (14 centros × 150 tags y el IDF), así que la clasificación y su explicación
se calculan igual que en src/tipologia.py.

Uso: python -m src.build_static            (después de entrenar y de build_catalog)
"""
import json
import shutil
from pathlib import Path

import joblib
import numpy as np

from api.catalog import INDEX, MODEL, PCA, PREPARED, SOURCE, VOCAB, build_catalog

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / 'site'


def main():
    revision = tuple(p.stat().st_mtime_ns for p in (INDEX, SOURCE, PREPARED, VOCAB, MODEL, PCA))
    cat = build_catalog(revision)
    f = cat.frame
    all_tags = cat.facets['tags']
    tag_ix = {t: i for i, t in enumerate(all_tags)}
    genres = cat.facets['genres']
    genre_ix = {g: i for i, g in enumerate(genres)}
    currencies = cat.facets['currencies']
    cur_ix = {c: i for i, c in enumerate(currencies)}

    def num(v, nd=None):
        if v is None or (isinstance(v, float) and not np.isfinite(v)) or v is np.nan:
            return None
        try:
            if np.isnan(v):
                return None
        except TypeError:
            pass
        return round(float(v), nd) if nd is not None else int(v)

    cols = {
        'appid': f.appid.astype(int).tolist(),
        'name': f.name.astype(str).tolist(),
        'cluster': f.cluster.astype(int).tolist(),
        'reviews': [num(v) for v in f.total_reviews],
        'positive': [num(v) for v in f.positive_reviews],
        'free': f.is_free.astype(bool).astype(int).tolist(),
        'adult': f.adult_content.astype(bool).astype(int).tolist(),
        'year': [None if v is None or v is np.nan or str(v) == '<NA>' else int(v) for v in f.release_year.astype(object)],
        'price': [num(v, 2) for v in f.final_price],
        'currency': [cur_ix.get(c, -1) if isinstance(c, str) else -1 for c in f.currency],
        'genres': [[genre_ix[g] for g in gs] for gs in f.genres],
        'tags': [[tag_ix[t] for t in ts] for ts in f.tags],
        'x': [round(float(v), 3) for v in cat.coordinates[:, 0]] if cat.coordinates is not None else [],
        'y': [round(float(v), 3) for v in cat.coordinates[:, 1]] if cat.coordinates is not None else [],
        'map_order': cat.map_order.astype(int).tolist(),
    }
    m = joblib.load(MODEL)
    model = {'version': m['version'], 'vocab': m['vocab'], 'idf': [round(float(v), 6) for v in m['idf']],
             'centers': [[round(float(v), 6) for v in row] for row in m['centers']], 'names': m['names'],
             'ambiguity_threshold': m['ambiguity_threshold'], 'model_version_hash': cat.model_version}
    SITE.mkdir(exist_ok=True)
    data = SITE / 'data'
    data.mkdir(exist_ok=True)
    (data / 'catalogo.json').write_text(json.dumps({'tags': all_tags, 'genres': genres, 'currencies': currencies,
                                                    'clusters': cat.facets['clusters'], 'cols': cols},
                                                   ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    (data / 'modelo.json').write_text(json.dumps(model, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    shutil.copy(ROOT / 'results/cluster_profiles.json', data / 'perfiles.json')
    if (SITE / 'ui-assets').exists():
        shutil.rmtree(SITE / 'ui-assets')
    shutil.copytree(ROOT / 'frontend/assets', SITE / 'ui-assets')
    html = (ROOT / 'frontend/index.html').read_text(encoding='utf-8')
    html = html.replace('<html lang="es">', '<html lang="es" data-mode="static">', 1)
    (SITE / 'index.html').write_text(html, encoding='utf-8')
    # Formularios de las pruebas con personas (fase 4), para responder desde el celular
    for origen, destino in (('docs/validacion/formulario_nombres.html', 'validacion.html'), ('docs/usabilidad/formulario_sus.html', 'usabilidad.html')):
        if (ROOT / origen).exists():
            shutil.copy(ROOT / origen, SITE / destino)
    (SITE / '.nojekyll').write_text('', encoding='utf-8')
    for p in sorted(data.iterdir()):
        print(p.name, round(p.stat().st_size / 1e6, 2), 'MB')


if __name__ == '__main__':
    main()
