"""Prueba de carga del backend (RNF-05 y RNF-06): usuarios concurrentes contra la meta de 1 s.

Cada usuario virtual repite, durante el tiempo indicado, una mezcla de consultas parecida al
uso real de la interfaz: 60 % clasificaciones (POST /predict con 1 a 8 tags al azar),
30 % búsquedas por nombre (GET /games?q=...) y 10 % explicaciones de un juego del catálogo
(GET /explain/{appid}). Se mide la latencia de punta a punta vista por el cliente.

El cliente usa sockets de asyncio directamente. Hasta la fase 3 usaba httpx, pero al medir con catálogos
más grandes vimos que con 50 usuarios o más el que se saturaba era el generador: contra un servidor vacío
llegaba a un percentil 95 de 3 s. tests/prueba_catalogo.py --parte generador
comprueba, contra ese mismo servidor vacío, que el generador ya no es el límite.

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
from urllib.parse import urlencode, urlsplit

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORDS = ['portal', 'counter', 'stardew', 'dark', 'space', 'zombie', 'farm', 'city', 'war', 'puzzle', 'love', 'racing']


class Client:
    """Conexión HTTP/1.1 persistente mínima: una por usuario virtual."""

    def __init__(self, host, port):
        self.host, self.port, self.reader, self.writer = host, port, None, None

    async def request(self, method, path, params=None, body=None):
        if params:
            path += '?' + urlencode(params, doseq=True)
        data = json.dumps(body).encode() if body is not None else b''
        head = f'{method} {path} HTTP/1.1\r\nHost: {self.host}\r\nContent-Length: {len(data)}\r\nContent-Type: application/json\r\n\r\n'
        for attempt in range(2):
            fresh = self.writer is None
            try:
                if fresh:
                    self.reader, self.writer = await asyncio.open_connection(self.host, self.port)
                self.writer.write(head.encode() + data)
                header = (await self.reader.readuntil(b'\r\n\r\n')).decode('latin-1').lower()
                await self.reader.readexactly(int(header.split('content-length:')[1].split('\r\n')[0]))
                return int(header.split(' ', 2)[1])
            except (OSError, asyncio.IncompleteReadError):
                self.close()
                if fresh or attempt:      # si la conexión era reutilizada, el servidor pudo cerrarla por inactividad
                    raise

    async def get(self, path, params=None):
        return await self.request('GET', path, params)

    async def post(self, path, json):
        return await self.request('POST', path, body=json)

    def close(self):
        if self.writer:
            self.writer.close()
        self.reader = self.writer = None


async def catalog_query(client, appids, rng):
    """Mezcla solo de consultas que recorren el catálogo (fase 4): 40 % nombre, 20 % filtros, 15 % portada,
    15 % similares y 10 % mapa. Es más exigente que la de uso, donde 6 de cada 10 son clasificaciones."""
    r = rng.random()
    if r < .4:
        return 'nombre', await client.get('/games', params={'q': rng.choice(WORDS), 'page_size': 12})
    if r < .6:
        return 'filtros', await client.get('/games', params={'genre': rng.choice(['Action', 'Adventure', 'RPG']), 'exclude_tags': 'Horror',
                                                             'include_tags': rng.sample(['2D', '3D', 'Fantasy', 'Puzzle'], 1), 'page_size': 12})
    if r < .75:
        return 'portada', await client.get('/games', params={'page_size': 12})
    if r < .9:
        return 'similares', await client.get(f'/games/{rng.choice(appids)}/similar', params={'limit': 12})
    return 'mapa', await client.get('/map/points', params={'limit': 2500})


async def user(client, vocab, appids, until, log, rng, mix='uso'):
    while time.perf_counter() < until:
        r = rng.random()
        t0 = time.perf_counter()
        kind = 'error'
        try:
            if mix == 'catalogo':
                kind, status = await catalog_query(client, appids, rng)
            elif r < .6:
                tags = rng.sample(vocab, rng.randint(1, 8))
                status = await client.post('/predict', json={'tags': tags})
                kind = 'predict'
            elif r < .9:
                status = await client.get('/games', params={'q': rng.choice(WORDS), 'page_size': 12})
                kind = 'games'
            else:
                status = await client.get(f'/explain/{rng.choice(appids)}')
                kind = 'explain'
            ok = status == 200
        except (OSError, asyncio.IncompleteReadError):
            ok, kind = False, 'error'
        log.append((kind, time.perf_counter() - t0, ok))


async def level(url, n_users, seconds, vocab, appids, seed, mix='uso'):
    target = urlsplit(url)
    clients = [Client(target.hostname, target.port) for _ in range(n_users)]
    log = []
    t0 = time.perf_counter()
    until = t0 + seconds
    await asyncio.gather(*(user(c, vocab, appids, until, log, random.Random(seed + i), mix) for i, c in enumerate(clients)))
    elapsed = time.perf_counter() - t0
    for c in clients:
        c.close()
    lat = np.array([x[1] for x in log]) * 1000
    ok = np.array([x[2] for x in log])
    by_kind = {}
    for kind in sorted({x[0] for x in log} - {'error'}):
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
    ap.add_argument('--sin-figura', action='store_true', help='solo guarda el JSON (lo usa tests/prueba_catalogo.py)')
    ap.add_argument('--mezcla', choices=['uso', 'catalogo'], default='uso')
    a = ap.parse_args()
    vocab = httpx.get(a.url + '/tags', timeout=30).json()['tags']
    import pandas as pd
    appids = pd.read_csv(ROOT / 'data/catalog_index.csv').query('~adult_content').appid.sample(2000, random_state=42).tolist()
    rows = []
    for n in a.usuarios:
        r = asyncio.run(level(a.url, n, a.segundos, vocab, appids, seed=n, mix=a.mezcla))
        print(json.dumps(r, ensure_ascii=False))
        rows.append(r)
    out = Path(a.salida)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'url': a.url, 'mezcla': {'uso': '60 % predict, 30 % búsqueda, 10 % explicación',
                                                    'catalogo': '40 % nombre, 20 % filtros, 15 % portada, 15 % similares, 10 % mapa'}[a.mezcla], 'niveles': rows},
                              ensure_ascii=False, indent=2), encoding='utf-8')
    if a.sin_figura:
        return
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
