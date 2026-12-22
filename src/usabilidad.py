"""Resultados de la prueba de usabilidad (RNF-01 y RNF-02) a partir de docs/usabilidad/sus_<alias>.csv.

Puntaje SUS (Brooke, 1996): las preguntas impares suman (respuesta - 1), las pares (5 - respuesta) y el
total se multiplica por 2,5; va de 0 a 100. Criterio definido en la fase 3 antes de medir: SUS medio >= 68,
al menos 80 % de tareas logradas y tiempo mediano para clasificar un juego menor a 5 minutos.

Uso: python -m src.usabilidad
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / 'docs/usabilidad'
TAREAS = ['buscar', 'clasificar', 'comparar', 'explicar']


def puntaje_sus(q):
    """q: las diez respuestas de 1 a 5, en orden."""
    q = np.asarray(q, dtype=float)
    if q.shape != (10,) or (q < 1).any() or (q > 5).any():
        raise ValueError('Se esperan diez respuestas entre 1 y 5.')
    return float(((q[0::2] - 1).sum() + (5 - q[1::2]).sum()) * 2.5)


def main():
    files = sorted(DIR.glob('sus_*.csv'))
    if not files:
        raise SystemExit('No hay archivos docs/usabilidad/sus_<alias>.csv')
    rows = []
    for i, f in enumerate(files, 1):   # en los resultados cada persona es P1, P2…; el alias no se guarda
        s = pd.read_csv(f, encoding='utf-8-sig').set_index('campo').valor.astype(float)
        rows.append({'persona': f'P{i}', 'sus': puntaje_sus([s[f'q{j}'] for j in range(1, 11)]),
                     **{f'{t}_ok': int(s[f'{t}_ok']) for t in TAREAS}, **{f'{t}_seg': float(s[f'{t}_seg']) for t in TAREAS}})
    d = pd.DataFrame(rows)
    exito = float(d[[f'{t}_ok' for t in TAREAS]].to_numpy().mean())
    mediana = float(d.clasificar_seg.median())
    res = {'personas': len(d), 'sus_medio': round(float(d.sus.mean()), 1), 'sus_min': float(d.sus.min()), 'sus_max': float(d.sus.max()),
           'tareas_logradas_pct': round(100 * exito, 1),
           'por_tarea': {t: {'logradas': int(d[f'{t}_ok'].sum()), 'mediana_seg': round(float(d[f'{t}_seg'].median()), 1)} for t in TAREAS},
           'mediana_clasificar_seg': round(mediana, 1), 'acepta': bool(d.sus.mean() >= 68 and exito >= .8 and mediana < 300), 'detalle': rows}
    (ROOT / 'results/fase4').mkdir(parents=True, exist_ok=True)
    (ROOT / 'results/fase4/usabilidad.json').write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
