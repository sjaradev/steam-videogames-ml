"""Prueba de la búsqueda con catálogos más grandes que el actual (RNF-05).

La prueba de carga de la fase 3 usó el catálogo de 82.649 juegos. La clasificación no depende de su
tamaño, pero la búsqueda, los similares y el mapa sí. Aquí se construyen catálogos de prueba:

  * 82.649   el catálogo del modelo.
  * ~129.600 todos los juegos lanzados del CSV con tags: se suman los de menos de 10 reseñas,
             clasificados con el modelo sin reentrenarlo. Son juegos reales.
  * 200.000  la meta de RNF-05. Lo que falta se completa con copias de juegos reales a las que se les
             cambia el nombre y una quinta parte de los tags, para que los filtros no trabajen con duplicados.
  * 400.000  el doble de la meta, para ver cómo crece la latencia.

Uso:
    python tests/prueba_catalogo.py --parte construir                 # /tmp/catalogos/*.joblib
    python tests/prueba_catalogo.py --parte medir --salida antes      # una consulta a la vez, por ruta
    python tests/prueba_catalogo.py --parte carga --salida antes      # 1 a 100 usuarios con 200.000 juegos
    python tests/prueba_catalogo.py --parte generador                 # control: el generador contra un servidor vacío

Resultados en results/fase4/: catalogo_<salida>.json, catalogo_carga_<mezcla>_<salida>.json y generador_carga.json.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TMP = Path(os.getenv('ACIF_TMP', '/tmp')) / 'catalogos'
OUT = ROOT / 'results/fase4'
SIZES = ['82649', 'lanzados', '200000', '400000']
WORDS = ['portal', 'counter', 'stardew', 'dark', 'space', 'zombie', 'farm', 'city', 'war', 'puzzle', 'love', 'racing']


def construir():
    from api import catalog as cat
    from src import tipologia as tp
    from src.prepare import parse_tags
    TMP.mkdir(parents=True, exist_ok=True)
    paths = (cat.INDEX, cat.SOURCE, cat.PREPARED, cat.VOCAB, cat.MODEL, cat.PCA)
    base = cat.build_catalog(tuple(p.stat().st_mtime_ns for p in paths))
    m, pca = joblib.load(cat.MODEL), joblib.load(cat.PCA)
    vocab = list(base.vocabulary)
    pos = {t: i for i, t in enumerate(vocab)}
    idf_order = [list(m['vocab']).index(t) for t in vocab]

    def encode(tags):
        X = np.zeros((len(tags), len(vocab)), dtype=np.uint8)
        for i, row in enumerate(tags):
            for t in row:
                if t in pos:
                    X[i, pos[t]] = 1
        return X

    def assign(X):
        Z = np.zeros((len(X), len(vocab))); Z[:, idf_order] = X
        return tp.scores(tp.transform(Z, m['idf']), m['centers']).argmax(1)

    def make(frame, X):
        xy = (X - pca.mean_) @ pca.components_[:2].T
        return cat.Catalog(frame.reset_index(drop=True), X, vocab, base.model_version, xy, m['names'])

    # 1) juegos reales lanzados con menos de 10 reseñas
    d = pd.read_csv(cat.SOURCE, low_memory=False).drop_duplicates('appid')
    d = d[~d.coming_soon.astype(bool) & d.name.notna() & ~d.appid.isin(base.frame.appid)].copy()
    d['tags'] = d.tags.map(lambda v: tuple(dict.fromkeys(parse_tags(v))))
    X2 = encode(d.tags)
    d, X2 = d[X2.any(1)], X2[X2.any(1)]
    d['genres'] = d.genres.map(lambda v: tuple(sorted(set(parse_tags(v)))))
    d['cluster'] = assign(X2)
    d['adult_content'] = d.tags.map(lambda t: bool(cat.ADULT_TAGS.intersection(t)))
    d['_search'] = d.name.map(cat.normalize_name)
    d['release_year'] = pd.to_datetime(d.release_date, format='%Y-%m-%d', errors='coerce').dt.year.astype('Int64')
    ok = d.total_reviews.gt(0) & d.positive_reviews.between(0, d.total_reviews)
    d['positive_ratio'] = d.positive_reviews.div(d.total_reviews.where(ok))
    real = pd.concat([base.frame, d[base.frame.columns]], ignore_index=True)
    XR = np.concatenate([base.vectors, X2])
    joblib.dump(base, TMP / '82649.joblib'); joblib.dump(make(real, XR), TMP / 'lanzados.joblib')
    print('lanzados', len(real), flush=True)

    # 2) copias alteradas hasta el tamaño pedido
    rng = np.random.default_rng(42)
    pool = np.array(sorted({t for tags in real.tags for t in tags}))
    for size in (200_000, 400_000):
        n = size - len(real)
        ix = rng.integers(0, len(real), n)
        extra = real.iloc[ix].copy().reset_index(drop=True)
        extra['appid'] = 10_000_000 + np.arange(n)
        extra['name'] = extra.name.astype(str) + ' ' + pd.Series(np.arange(n)).astype(str)
        extra['_search'] = extra.name.map(cat.normalize_name)
        change = rng.random((n, 20)) < .2
        new = pool[rng.integers(0, len(pool), (n, 20))]
        extra['tags'] = [tuple(dict.fromkeys(new[i, j] if change[i, j] else t for j, t in enumerate(tags[:20])))
                         for i, tags in enumerate(extra.tags)]
        Xe = encode(extra.tags)
        extra['cluster'] = assign(Xe)
        extra['adult_content'] = extra.tags.map(lambda t: bool(cat.ADULT_TAGS.intersection(t)))
        joblib.dump(make(pd.concat([real, extra], ignore_index=True), np.concatenate([XR, Xe])), TMP / f'{size}.joblib')
        print(size, flush=True)


def consultas(rng, appids):
    """Las consultas que hace la interfaz y que dependen del tamaño del catálogo."""
    return {
        'Búsqueda por nombre': ('/games', {'q': str(rng.choice(WORDS)), 'page_size': 12}),
        'Portada sin filtros': ('/games', {'page_size': 12}),
        'Filtros de género y tags': ('/games', {'genre': 'Action', 'include_tags': ['2D', 'Pixel Graphics'], 'exclude_tags': 'Horror', 'page_size': 12}),
        'Tipología, año y precio': ('/games', {'cluster_id': int(rng.integers(0, 14)), 'year_min': 2020, 'price_max': 20, 'currency': 'USD', 'sort': 'price', 'page_size': 12}),
        'Juegos similares': (f'/games/{rng.choice(appids)}/similar', {'limit': 12}),
        'Mapa': ('/map/points', {'limit': 2500}),
    }


def servidor(size, port, workers):
    env = {**os.environ, 'ACIF_CATALOGO_PRUEBA': str(TMP / f'{size}.joblib'), 'ACIF_DB': f'/tmp/carga_{port}.sqlite'}
    p = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'api.main:app', '--port', str(port), '--workers', str(workers),
                          '--log-level', 'warning', '--no-access-log'], cwd=ROOT, env=env)
    import httpx
    for _ in range(240):
        try:
            if httpx.get(f'http://127.0.0.1:{port}/health', timeout=2).status_code == 200:
                return p
        except httpx.HTTPError:
            time.sleep(.5)
    p.terminate(); raise SystemExit('El servidor no respondió.')


def medir(salida, reps=40):
    import httpx
    rows = []
    for size in SIZES:
        c = joblib.load(TMP / f'{size}.joblib')
        n = len(c.frame)
        appids = c.frame.appid[~c.frame.adult_content].sample(500, random_state=42).to_numpy()
        mb = round((c.vectors.nbytes + c.frame.memory_usage(deep=True).sum()) / 1e6, 1)
        del c
        p = servidor(size, 8011, 1)
        try:
            with httpx.Client(base_url='http://127.0.0.1:8011', timeout=60) as cl:
                rng = np.random.default_rng(42)
                lat = {}
                for i in range(reps + 3):
                    for name, (path, params) in consultas(rng, appids).items():
                        t0 = time.perf_counter(); r = cl.get(path, params=params); dt = (time.perf_counter() - t0) * 1000
                        assert r.status_code == 200, (path, r.text)
                        if i >= 3:                      # las tres primeras vueltas son de calentamiento
                            lat.setdefault(name, []).append(dt)
        finally:
            p.terminate(); p.wait()
        row = {'juegos': n, 'memoria_mb': mb, 'consultas': {k: {'mediana_ms': round(float(np.median(v)), 1), 'p95_ms': round(float(np.percentile(v, 95)), 1)} for k, v in lat.items()}}
        rows.append(row); print(json.dumps(row, ensure_ascii=False), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'catalogo_{salida}.json').write_text(json.dumps({'repeticiones': reps, 'procesos': 1, 'tamanos': rows}, ensure_ascii=False, indent=2), encoding='utf-8')


def carga(salida, size='200000', segundos=30):
    """Prueba de carga de la fase 3 con el catálogo de 200.000 juegos y otra solo con consultas al catálogo."""
    p = servidor(size, 8012, 2)
    time.sleep(5)
    try:
        for mix in ('uso', 'catalogo'):
            subprocess.run([sys.executable, 'tests/prueba_carga.py', '--url', 'http://127.0.0.1:8012', '--segundos', str(segundos), '--sin-figura',
                            '--mezcla', mix, '--salida', str(OUT / f'catalogo_carga_{mix}_{salida}.json')], cwd=ROOT, check=True)
    finally:
        p.terminate(); p.wait()


async def servidor_vacio(scope, receive, send):
    if scope['type'] == 'http':
        await send({'type': 'http.response.start', 'status': 200, 'headers': [(b'content-length', b'2')]})
        await send({'type': 'http.response.body', 'body': b'ok'})


def generador(segundos=10):
    """Latencia que agrega el propio generador de carga: mismas consultas contra un servidor que no hace nada."""
    import asyncio
    sys.path.insert(0, str(ROOT / 'tests'))
    from prueba_carga import level
    p = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'prueba_catalogo:servidor_vacio', '--app-dir', 'tests', '--port', '8014', '--workers', '2',
                          '--log-level', 'error', '--no-access-log', '--lifespan', 'off'], cwd=ROOT)
    time.sleep(6)
    try:
        rows = [asyncio.run(level('http://127.0.0.1:8014', n, segundos, [str(i) for i in range(50)], [1, 2], n)) for n in (1, 10, 25, 50, 100)]
    finally:
        p.terminate(); p.wait()
    for r in rows:
        r.pop('por_tipo'); print(json.dumps(r), flush=True)
    (OUT / 'generador_carga.json').write_text(json.dumps({'niveles': rows}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--parte', choices=['construir', 'medir', 'carga', 'generador'], required=True)
    ap.add_argument('--salida', default='final')
    ap.add_argument('--tamano', choices=SIZES, default='200000')
    a = ap.parse_args()
    if a.parte in ('construir', 'generador'):
        {'construir': construir, 'generador': generador}[a.parte]()
    elif a.parte == 'medir':
        medir(a.salida)
    else:
        carga(a.salida, a.tamano)
