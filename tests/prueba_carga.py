"""Prueba de carga del backend (RNF-05 y RNF-06): usuarios concurrentes contra la meta de 1 s.

Cada usuario virtual repite, durante el tiempo indicado, una mezcla de consultas parecida al
uso real de la interfaz: 60 % clasificaciones (POST /predict con 1 a 8 tags al azar),
30 % búsquedas por nombre (GET /games?q=...) y 10 % explicaciones de un juego del catálogo
(GET /explain/{appid}). Se mide la latencia de punta a punta vista por el cliente.

Uso:
    uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 2      # en otra terminal
    python tests/prueba_carga.py --url http://127.0.0.1:8000 --usuarios 1 10 25 50 100 --segundos 30

Resultado: results/fase3/prueba_carga.json y results/figures/23_prueba_carga.png
"""
import argparse
import asyncio
import json
import random
import time
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORDS = ['portal', 'counter', 'stardew', 'dark', 'space', 'zombie', 'farm', 'city', 'war', 'puzzle', 'love', 'racing']


async def user(client, vocab, appids, until, log, rng):
    while time.perf_counter() < until:
        r = rng.random()
        t0 = time.perf_counter()
        try:
            if r < .6:
                tags = rng.sample(vocab, rng.randint(1, 8))
                resp = await client.post('/predict', json={'tags': tags})
                kind = 'predict'
            elif r < .9:
                resp = await client.get('/games', params={'q': rng.choice(WORDS), 'page_size': 12})
                kind = 'games'
            else:
                resp = await client.get(f'/explain/{rng.choice(appids)}')
                kind = 'explain'
            ok = resp.status_code == 200
        except httpx.HTTPError:
            ok, kind = False, 'error'
        log.append((kind, time.perf_counter() - t0, ok))


async def level(url, n_users, seconds, vocab, appids, seed):
    limits = httpx.Limits(max_connections=n_users, max_keepalive_connections=n_users)
    async with httpx.AsyncClient(base_url=url, timeout=30, limits=limits) as client:
        log = []
        until = time.perf_counter() + seconds
        t0 = time.perf_counter()
        await asyncio.gather(*(user(client, vocab, appids, until, log, random.Random(seed + i)) for i in range(n_users)))
        elapsed = time.perf_counter() - t0
    lat = np.array([x[1] for x in log]) * 1000
    ok = np.array([x[2] for x in log])
    by_kind = {}
    for kind in ('predict', 'games', 'explain'):
        k = np.array([x[1] for x in log if x[0] == kind]) * 1000
        if len(k):
            by_kind[kind] = {'n': int(len(k)), 'p50_ms': round(float(np.percentile(k, 50)), 1),
                             'p95_ms': round(float(np.percentile(k, 95)), 1)}
    return {'usuarios': n_users, 'segundos': round(elapsed, 1), 'solicitudes': int(len(log)),
            'por_segundo': round(len(log) / elapsed, 1), 'errores_pct': round(100 * float((~ok).mean()), 2),
            'p50_ms': round(float(np.percentile(lat, 50)), 1), 'p95_ms': round(float(np.percentile(lat, 95)), 1),
            'p99_ms': round(float(np.percentile(lat, 99)), 1), 'max_ms': round(float(lat.max()), 1),
            'pct_bajo_1s': round(100 * float((lat < 1000).mean()), 2), 'por_tipo': by_kind}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', default='http://127.0.0.1:8000')
    ap.add_argument('--usuarios', type=int, nargs='+', default=[1, 10, 25, 50, 100])
    ap.add_argument('--segundos', type=int, default=30)
    ap.add_argument('--salida', default=str(ROOT / 'results/fase3/prueba_carga.json'))
    a = ap.parse_args()
    vocab = httpx.get(a.url + '/tags', timeout=30).json()['tags']
    import pandas as pd
    appids = pd.read_csv(ROOT / 'data/catalog_index.csv').query('~adult_content').appid.sample(2000, random_state=42).tolist()
    rows = []
    for n in a.usuarios:
        r = asyncio.run(level(a.url, n, a.segundos, vocab, appids, seed=n))
        print(json.dumps(r, ensure_ascii=False))
        rows.append(r)
    out = Path(a.salida)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'url': a.url, 'mezcla': '60 % predict, 30 % búsqueda, 10 % explicación', 'niveles': rows},
                              ensure_ascii=False, indent=2), encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    u = [r['usuarios'] for r in rows]
    ax.plot(u, [r['p50_ms'] for r in rows], marker='o', label='Mediana')
    ax.plot(u, [r['p95_ms'] for r in rows], marker='s', label='Percentil 95')
    ax.axhline(1000, color='#c26a2b', ls='--', label='Meta RNF-06 (1 s)')
    ax.set_xlabel('Usuarios concurrentes'); ax.set_ylabel('Latencia (ms)'); ax.set_xscale('log'); ax.set_xticks(u, [str(x) for x in u])
    ax2 = ax.twinx(); ax2.bar(u, [r['por_segundo'] for r in rows], width=[x * .25 for x in u], alpha=.2, color='gray', label='Solicitudes/s')
    ax2.set_ylabel('Solicitudes por segundo')
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc='upper left')
    fig.tight_layout(); fig.savefig(ROOT / 'results/figures/23_prueba_carga.png', dpi=180); plt.close(fig)


if __name__ == '__main__':
    main()
