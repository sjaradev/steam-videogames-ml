"""Protocolo de validación de los nombres de las tipologías con personas externas (Mejora 2).

1) Generar el formulario (30 juegos, sin mostrar la tipología que asignó el modelo):
       python -m src.validacion_humana --parte formulario
   Crea docs/validacion/formulario_validacion.csv y docs/validacion/clave_modelo.csv (esta última
   no se entrega a los evaluadores).

2) Cada evaluador responde en docs/validacion/formulario_nombres.html (python -m src.formularios_web) y
   descarga su archivo, o completa a mano la columna "respuesta" del CSV con el número de la tipología que mejor describe
   el juego (o 0 si ninguna lo describe) y guarda su archivo como docs/validacion/respuestas_<nombre>.csv.

3) Calcular el acuerdo:
       python -m src.validacion_humana --parte acuerdo
   Reporta el kappa de Fleiss entre evaluadores (acuerdo más allá del azar) y el porcentaje de juegos
   en que la mayoría coincide con el modelo, o con su segunda tipología más cercana.

Criterio de aceptación definido antes de medir: kappa de Fleiss >= 0,40 (acuerdo moderado según
Landis y Koch, 1977) y coincidencia mayoría-modelo >= 60 %. Si no se cumple, se revisan los nombres.
"""
import argparse
import glob
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import tipologia as tp

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / 'docs/validacion'


def formulario(n_per_group=None, total=30, seed=42):
    m = joblib.load(ROOT / 'artifacts/modelo_tfidf.joblib')
    d = np.load(ROOT / 'data/prepared.npz')
    X, ids = d['X_test'].astype(float), d['id_test'].astype(np.int64)
    T = tp.transform(X, m['idf'])
    dist = tp.distances(T, m['centers'])
    order = np.argsort(dist, 1)
    first, second = order[:, 0], order[:, 1]
    margin = np.take_along_axis(dist, order[:, 1:2], 1)[:, 0] - np.take_along_axis(dist, order[:, :1], 1)[:, 0]
    meta = pd.read_csv(ROOT / 'app_dataset_20260907_20260918.csv', usecols=['appid', 'name', 'total_reviews', 'tags'],
                       low_memory=False).drop_duplicates('appid').set_index('appid')
    df = pd.DataFrame({'appid': ids, 'cluster': first, 'segundo': second, 'margen': margin})
    df = df.join(meta, on='appid')
    df = df[(df.total_reviews >= 500) & ~df.tags.str.contains('Sexual Content|Nudity|Hentai', na=False)]
    rng = np.random.default_rng(seed)
    k = m['k']
    per = n_per_group or int(np.ceil(total / k))
    picks = []
    for g in range(k):
        sub = df[df.cluster == g]
        if sub.empty:
            continue
        # Muestreamos ambos extremos del margen por tipología. La proporción final de casos
        # ambiguos depende del sorteo y del umbral global que se aplica a la muestra.
        hi = sub.nlargest(20, 'margen').sample(min(per - per // 2, len(sub)), random_state=seed)
        lo = sub.nsmallest(20, 'margen').sample(min(per // 2, len(sub)), random_state=seed)
        picks.append(pd.concat([hi, lo]))
    sel = pd.concat(picks).drop_duplicates('appid')
    sel = sel.sample(frac=1, random_state=seed).head(total).reset_index(drop=True)
    DIR.mkdir(parents=True, exist_ok=True)
    form = sel[['appid', 'name', 'tags']].assign(respuesta='')
    form.insert(0, 'item', range(1, len(form) + 1))
    form.to_csv(DIR / 'formulario_validacion.csv', index=False, encoding='utf-8-sig')
    key = sel[['appid', 'cluster', 'segundo', 'margen']].assign(item=range(1, len(sel) + 1))
    key['cluster'] += 1
    key['segundo'] += 1
    key.to_csv(DIR / 'clave_modelo.csv', index=False)
    names = pd.DataFrame({'tipologia': range(1, k + 1), 'nombre_provisional': m['names']})
    names.to_csv(DIR / 'tipologias_para_evaluadores.csv', index=False, encoding='utf-8-sig')
    print(f'{len(form)} juegos en el formulario; {k} tipologías + opción 0 (ninguna).')


def fleiss_kappa(table):
    """table: matriz (ítems × categorías) con el número de evaluadores que eligió cada categoría."""
    table = np.asarray(table, dtype=float)
    n = table.sum(1)[0]
    p_j = table.sum(0) / table.sum()
    P_i = ((table ** 2).sum(1) - n) / (n * (n - 1))
    P_bar, P_e = P_i.mean(), (p_j ** 2).sum()
    return float((P_bar - P_e) / (1 - P_e))


def acuerdo():
    files = sorted(glob.glob(str(DIR / 'respuestas_*.csv')))
    if len(files) < 2:
        raise SystemExit('Se necesitan al menos dos archivos docs/validacion/respuestas_<nombre>.csv')
    key = pd.read_csv(DIR / 'clave_modelo.csv').set_index('item')
    answers = pd.concat([pd.read_csv(f).set_index('item').respuesta.rename(Path(f).stem) for f in files], axis=1)
    cats = sorted(set(np.unique(answers.values)) | set(key.cluster))
    table = np.stack([[int((answers.loc[i] == c).sum()) for c in cats] for i in answers.index])
    kappa = fleiss_kappa(table)
    # Mayoría: la opción que eligió más de la mitad de los evaluadores. Si no la hay (los tres eligen
    # distinto), el juego cuenta como no coincidente en vez de resolver el empate al azar.
    top = answers.apply(lambda r: r.value_counts().iloc[0], axis=1)
    majority = answers.mode(axis=1)[0].where(top > len(files) / 2)
    first = majority == key.cluster.loc[majority.index]
    either = first | (majority == key.segundo.loc[majority.index])
    ambiguous = key.margen.loc[majority.index] < joblib.load(ROOT / 'artifacts/modelo_tfidf.joblib')['ambiguity_threshold']
    hit, hit2 = float(first.mean()), float(either.mean())
    res = {'evaluadores': len(files), 'items': len(answers), 'kappa_fleiss': round(kappa, 3),
           'coincidencia_mayoria_modelo': round(100 * hit, 1), 'coincidencia_con_primera_o_segunda': round(100 * hit2, 1),
           'juegos_sin_mayoria': int(majority.isna().sum()), 'respuestas_ninguna_pct': round(100 * float((answers == 0).to_numpy().mean()), 1),
           'claros': {'juegos': int((~ambiguous).sum()), 'coincide_primera_pct': round(100 * float(first[~ambiguous].mean()), 1)},
           'ambiguos': {'juegos': int(ambiguous.sum()), 'coincide_primera_pct': round(100 * float(first[ambiguous].mean()), 1),
                        'primera_o_segunda_pct': round(100 * float(either[ambiguous].mean()), 1)},
           'por_tipologia': [{'tipologia': int(g), 'juegos': int((key.cluster == g).sum()),
                              'coincide': int(first[key.cluster.loc[first.index] == g].sum())} for g in sorted(key.cluster.unique())],
           'acepta': bool(kappa >= .40 and hit >= .60)}
    (ROOT / 'results/fase4').mkdir(parents=True, exist_ok=True)
    (ROOT / 'results/fase4/validacion_humana.json').write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding='utf-8')
    print(res)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--parte', choices=['formulario', 'acuerdo'], required=True)
    a = ap.parse_args()
    formulario() if a.parte == 'formulario' else acuerdo()
