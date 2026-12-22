"""Backend FastAPI: catálogo, tipologías, clasificación por tags con explicación y monitoreo.

Fase 3: el modelo principal es K-Means sobre tags TF-IDF normalizados (artifacts/modelo_tfidf.joblib).
La regla de asignación y la explicación viven en src/tipologia.py, la misma que usa el entrenamiento.
"""
from collections import Counter, deque
from contextlib import asynccontextmanager
from pathlib import Path
import hmac
import json
import logging
import os
import sqlite3
import threading
import time

import joblib
import numpy as np
from fastapi import FastAPI, Header, HTTPException, Path as PathParam
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from api.catalog import router as catalog_router, warm_catalog, current_catalog
from src import tipologia as tp

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'artifacts/modelo_tfidf.joblib'
DB = Path(os.getenv('ACIF_DB', ROOT / 'artifacts/requests.sqlite'))
PROFILES = ROOT / 'results/cluster_profiles.json'
METRICS = ROOT / 'results/fase3/modelo_final.json'
MAP = ROOT / 'results/figures/11_mapa_pca.png'
ADMIN_TOKEN = os.getenv('ACIF_ADMIN_TOKEN')  # sin token configurado, las rutas /admin quedan deshabilitadas
PSI_MIN_CALLS = 50
log = logging.getLogger(__name__)



@asynccontextmanager
async def lifespan(_app):
    # Carga el modelo, la base de monitoreo y el catálogo una sola vez al iniciar.
    load_model()
    init_db()
    warm_catalog()
    stop_writer.clear()
    thread = threading.Thread(target=writer, daemon=True)
    thread.start()
    yield
    stop_writer.set()
    thread.join(timeout=15)


app = FastAPI(title='ACIF104 - Tipologías Steam', version='0.3', lifespan=lifespan)
app.include_router(catalog_router)
app.mount('/ui-assets', StaticFiles(directory=ROOT / 'frontend/assets'), name='ui-assets')
model = None
vocab_index = {}
profiles_cache = []
reference_shares = None


class Prediction(BaseModel):
    tags: list[str] = Field(min_length=1, max_length=20)


db_lock = threading.Lock()
db_con = None


def init_db():
    """Abre una conexión por proceso en modo WAL.

    La primera prueba de carga mostró que abrir una conexión y esperar la escritura en disco en cada
    clasificación era el cuello de botella con muchos usuarios. En modo WAL, las lecturas no bloquean
    las escrituras y cada registro se confirma sin forzar una escritura física inmediata.
    """
    global db_con
    DB.parent.mkdir(exist_ok=True)
    db_con = sqlite3.connect(DB, check_same_thread=False, timeout=10)
    db_con.execute('PRAGMA journal_mode=WAL')
    db_con.execute('PRAGMA synchronous=NORMAL')
    db_con.execute('CREATE TABLE IF NOT EXISTS calls_v3 (ts TEXT, cluster INTEGER, latency_ms REAL, distance REAL, '
                   'margin REAL, ambiguous INTEGER, n_tags INTEGER, model_version TEXT)')
    db_con.commit()


pending = deque()
stop_writer = threading.Event()


def log_call(row):
    """Deja el registro en memoria; la clasificación no espera a la base de datos."""
    pending.append((time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime()), *row))


def flush_calls():
    """Escribe de una vez todo lo pendiente, en una sola transacción."""
    with db_lock:
        rows = [pending.popleft() for _ in range(len(pending))]
        if not rows:
            return
        try:
            db_con.executemany('INSERT INTO calls_v3 VALUES(?,?,?,?,?,?,?,?)', rows)
            db_con.commit()
        except sqlite3.OperationalError:      # base ocupada por otro proceso: se reintenta en la vuelta siguiente
            db_con.rollback()
            pending.extendleft(reversed(rows))
            log.warning('Registro de monitoreo ocupado; %s filas quedan pendientes.', len(rows))


def writer():
    """Con 200.000 juegos y 100 usuarios, los dos procesos competían por escribir una fila por consulta.

    Un hilo por proceso escribe por lotes cada medio segundo. Si el servidor se cae de golpe se pierde,
    como máximo, ese medio segundo de registros de monitoreo.
    """
    while not stop_writer.wait(.5):
        flush_calls()
    flush_calls()


def load_model():
    global model, vocab_index, profiles_cache, reference_shares
    model = joblib.load(MODEL) if MODEL.exists() else None
    if model is not None:
        vocab_index = {t: i for i, t in enumerate(model['vocab'])}
    profiles_cache = json.loads(PROFILES.read_text(encoding='utf8')) if PROFILES.exists() else []
    if profiles_cache:
        total = sum(p['n_games'] for p in profiles_cache)
        reference_shares = {p['id']: p['n_games'] / total for p in profiles_cache}


def require_model():
    if model is None:
        raise HTTPException(503, 'Falta entrenar el modelo principal (python -m src.modelo_fase3 --parte final).')
    return model


def explain_vector(x):
    m = require_model()
    e = tp.explain(tp.transform(x[None, :], m['idf'])[0], m['centers'], m['vocab'])
    e['nombre'] = m['names'][e['cluster']]
    e['nombre_segundo'] = m['names'][e['segundo_cluster']]
    e['ambigua'] = bool(e['margen_distancia'] < m['ambiguity_threshold'])
    for alt in e['alternativas']:
        alt['nombre'] = m['names'][alt['cluster']]
    return e


@app.get('/health')
def health():
    return {'status': 'ok' if model is not None else 'no_model', 'model_loaded': model is not None,
            'model_version': model['version'] if model else None}


@app.get('/clusters')
def clusters():
    m = require_model()
    return [{'cluster': p['id'], 'name': m['names'][p['id']],
             'top_tags': [{'tag': t['tag'], 'relative_frequency': t['frequency_in_cluster']} for t in p['tags']]}
            for p in profiles_cache]


@app.post('/predict')
def predict(req: Prediction):
    m = require_model()
    bad = [t for t in req.tags if t not in vocab_index]
    if bad:
        raise HTTPException(422, f'Tags desconocidos o no incluidos en vocabulario: {bad}')
    t0 = time.perf_counter()
    x = np.zeros(len(m['vocab']))
    for tag in set(req.tags):
        x[vocab_index[tag]] = 1
    e = explain_vector(x)
    ms = round((time.perf_counter() - t0) * 1000, 3)
    log_call((e['cluster'], ms, e['distancia'], e['margen_distancia'], int(e['ambigua']), len(set(req.tags)), m['version']))
    profile = next((p for p in profiles_cache if p['id'] == e['cluster']), None)
    salient = [{'tag': t['tag'], 'cluster_frequency': t['frequency_in_cluster']} for t in (profile['tags'][:5] if profile else [])]
    return {'cluster': e['cluster'], 'name': e['nombre'], 'distance_to_centroid': e['distancia'],
            'margin': e['margen_distancia'], 'ambiguous': e['ambigua'], 'contributions': e['aportes'],
            'second_cluster': e['segundo_cluster'], 'second_name': e['nombre_segundo'],
            'alternatives': e['alternativas'], 'cluster_top_tags': salient, 'latency_ms': ms,
            'model_version': m['version'],
            'warning': 'Los aportes explican la decisión del modelo frente al segundo grupo más cercano; no son causas.'}


@app.get('/explain/{appid}')
def explain_game(appid: int = PathParam(gt=0), hide_adult: bool = True):
    """Explicación de la tipología de un juego del catálogo (mismo cálculo que /predict)."""
    data = current_catalog()
    row = data.row(appid, hide_adult)
    m = require_model()
    x = np.zeros(len(m['vocab']))
    for j, tag in enumerate(data.vocabulary):
        x[vocab_index[tag]] = data.vectors[row, j]
    if not x.any():
        raise HTTPException(422, 'El juego no tiene tags del vocabulario del modelo.')
    e = explain_vector(x)
    return {'appid': appid, 'cluster': e['cluster'], 'name': e['nombre'], 'ambiguous': e['ambigua'],
            'margin': e['margen_distancia'], 'second_cluster': e['segundo_cluster'], 'second_name': e['nombre_segundo'],
            'contributions': e['aportes'], 'alternatives': e['alternativas'], 'model_version': m['version']}


def psi(shares_ref, shares_new, eps=1e-4):
    keys = shares_ref.keys()
    p = np.clip(np.array([shares_ref[k] for k in keys]), eps, None)
    q = np.clip(np.array([shares_new.get(k, 0) for k in keys]), eps, None)
    return float(((q - p) * np.log(q / p)).sum())


@app.get('/monitor')
def monitor():
    flush_calls()
    with db_lock:
        rows = db_con.execute('SELECT cluster, latency_ms, distance, ambiguous, model_version FROM calls_v3').fetchall()
    out = {'calls': len(rows), 'counts': dict(Counter(str(r[0]) for r in rows)), 'mean_latency_ms': None,
           'p95_latency_ms': None, 'ambiguous_pct': None, 'mean_distance': None, 'psi_clusters': None,
           'psi_status': f'Se calcula con al menos {PSI_MIN_CALLS} clasificaciones.',
           'model_version': model['version'] if model else None}
    if rows:
        lat = np.array([r[1] for r in rows])
        out.update(mean_latency_ms=round(float(lat.mean()), 3), p95_latency_ms=round(float(np.percentile(lat, 95)), 3),
                   ambiguous_pct=round(100 * float(np.mean([r[3] for r in rows])), 1),
                   mean_distance=round(float(np.mean([r[2] for r in rows])), 4))
    if len(rows) >= PSI_MIN_CALLS and reference_shares:
        counts = Counter(r[0] for r in rows)
        value = psi(reference_shares, {k: v / len(rows) for k, v in counts.items()})
        out['psi_clusters'] = round(value, 4)
        # Umbrales habituales del PSI: < 0,10 estable; 0,10-0,25 revisar; > 0,25 cambio importante.
        out['psi_status'] = 'estable' if value < .10 else 'revisar' if value < .25 else 'alerta: cambio importante'
    return out


@app.post('/admin/reload')
def admin_reload(x_admin_token: str | None = Header(None)):
    """Recarga el modelo versionado después de reentrenar fuera de línea. Requiere token."""
    if not ADMIN_TOKEN:
        raise HTTPException(403, 'Operación deshabilitada: falta configurar ACIF_ADMIN_TOKEN.')
    if not x_admin_token or not hmac.compare_digest(x_admin_token, ADMIN_TOKEN):
        raise HTTPException(401, 'Token inválido.')
    load_model()
    warm_catalog()
    return {'reloaded': True, 'model_version': model['version'] if model else None}


@app.get('/tags')
def all_tags():
    m = require_model()
    return {'tags': m['vocab'], 'count': len(m['vocab'])}


@app.get('/profiles')
def profiles():
    if not profiles_cache:
        raise HTTPException(503, 'Ejecutar el script build_catalog.')
    return profiles_cache


@app.get('/metrics')
def metrics():
    if not METRICS.exists():
        raise HTTPException(503, 'Faltan experimentos.')
    return json.loads(METRICS.read_text(encoding='utf8'))


@app.get('/map.png')
def map_png():
    if not MAP.exists():
        raise HTTPException(503, 'Mapa todavía no generado.')
    return FileResponse(MAP, media_type='image/png')


@app.get('/ui', response_class=HTMLResponse)
def ui():
    f = ROOT / 'frontend/index.html'
    if not f.exists():
        raise HTTPException(503, 'Archivo de interfaz no disponible.')
    return f.read_text(encoding='utf8')
