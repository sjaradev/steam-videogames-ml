"""Figuras del informe final (fase 4) con un mismo estilo: coma decimal, sin título interno y dos colores.

Usa solo resultados ya guardados (results/) y el CSV original, así que no reentrena nada.

Uso: python -m src.figuras_informe            # results/figures/final/*.png y results/fase4/eda_descriptivos.json
"""
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / 'results/figures/final'
F3, F4 = ROOT / 'results/fase3', ROOT / 'results/fase4'
AZUL, NARANJO, GRIS, VERDE = '#1f6f8b', '#c26a2b', '#8a97a5', '#4b8b3b'
plt.rcParams.update({'font.family': [f for f in ('Arial', 'Liberation Sans', 'DejaVu Sans') if f in font_manager.get_font_names()], 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#5b6773', 'axes.grid': True, 'grid.color': '#e3e8ed', 'grid.linewidth': .7, 'axes.axisbelow': True,
                     'legend.frameon': False})


def coma(nd):
    return FuncFormatter(lambda v, _: f'{v:.{nd}f}'.replace('.', ','))


MILES = FuncFormatter(lambda v, _: f'{v:,.0f}'.replace(',', '.'))


def n(v, nd=3):
    """Redondeo hacia arriba en el 5 (0,1365 -> 0,137), igual que en las tablas del informe."""
    return str(Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)).replace('.', ',')


def leer(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def guardar(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / f'{name}.png', dpi=200)
    plt.close(fig)


def barras(ax, names, vals, nd=3, color=AZUL, fmt=None):
    names, vals = list(names)[::-1], list(vals)[::-1]
    colors = color if isinstance(color, str) else list(color)[::-1]
    ax.barh(names, vals, color=colors, height=.68)
    for y, v in enumerate(vals):
        ax.text(v, y, ' ' + (fmt(v) if fmt else n(v, nd)), va='center', fontsize=8)
    ax.grid(axis='y', visible=False)


def exploratorio():
    from src.prepare import parse_tags
    d = pd.read_csv(ROOT / 'app_dataset_20260907_20260918.csv', low_memory=False)
    lanz = d[~d.coming_soon.astype(bool)].copy()
    z = np.load(ROOT / 'data/prepared.npz')
    ids = np.concatenate([z['id_train'], z['id_val'], z['id_test']]).astype('int64')
    mod = lanz[lanz.appid.isin(ids)].copy()

    # faltantes: separa los que se explican por ser próximos lanzamientos
    miss_l, miss_c = lanz.isna().sum(), d[d.coming_soon.astype(bool)].isna().sum()
    order = (miss_l + miss_c).sort_values(ascending=True).index
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    ax.barh(order, miss_c[order], color=GRIS, height=.7, label='Próximos lanzamientos')
    ax.barh(order, miss_l[order], left=miss_c[order], color=NARANJO, height=.7, label='Juegos lanzados')
    ax.xaxis.set_major_formatter(MILES); ax.set_xlabel('Registros sin dato'); ax.grid(axis='y', visible=False); ax.legend(loc='lower right')
    guardar(fig, 'faltantes')

    year = pd.to_numeric(lanz.release_date.str[:4], errors='coerce')
    cnt = year[year.between(2010, 2026)].value_counts().sort_index()
    m10 = year[lanz.total_reviews.ge(10) & year.between(2010, 2026)].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6.6, 2.6))
    ax.bar(cnt.index, cnt, color=GRIS, label='Lanzados')
    ax.bar(m10.index, m10, color=AZUL, label='Con 10 o más reseñas')
    ax.set_xticks(range(2010, 2027, 2)); ax.yaxis.set_major_formatter(MILES); ax.set_xlabel('Año de lanzamiento'); ax.set_ylabel('Juegos')
    ax.grid(axis='x', visible=False); ax.legend(loc='upper left')
    guardar(fig, 'lanzamientos')

    tags = mod.tags.map(parse_tags).map(len)
    ratio = 100 * mod.positive_reviews / mod.total_reviews
    usd = mod.loc[mod.currency.eq('USD'), 'initial_price']
    fig, ax = plt.subplots(2, 2, figsize=(6.8, 4.2))
    ax[0, 0].hist(np.log10(mod.total_reviews), bins=40, color=AZUL); ax[0, 0].set_xticks(range(1, 8), ['10', '100', '1 mil', '10 mil', '100 mil', '1 mill.', '10 mill.'], fontsize=7.5)
    ax[0, 0].set_xlabel('Reseñas (escala logarítmica)')
    ax[0, 1].hist(usd[usd <= 60], bins=40, color=AZUL); ax[0, 1].set_xlabel('Precio inicial en USD (hasta 60)')
    ax[1, 0].hist(ratio, bins=40, color=AZUL); ax[1, 0].set_xlabel('Reseñas positivas (%)')
    ax[1, 1].bar(tags.value_counts().sort_index().index, tags.value_counts().sort_index(), color=AZUL); ax[1, 1].set_xlabel('Tags por juego')
    for a in ax.flat:
        a.yaxis.set_major_formatter(MILES); a.set_ylabel('Juegos'); a.grid(axis='x', visible=False)
    guardar(fig, 'distribuciones')

    cols = {'positive_reviews': 'Reseñas positivas', 'total_reviews': 'Reseñas totales', 'initial_price': 'Precio inicial', 'final_price': 'Precio final', 'discount_percent': 'Descuento'}
    c = mod.loc[mod.currency.eq('USD'), list(cols)].copy()
    c[list(cols)[:4]] = np.log1p(c[list(cols)[:4]])
    C = c.corr().to_numpy()
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    im = ax.imshow(C, cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(5), cols.values(), rotation=30, ha='right'); ax.set_yticks(range(5), cols.values()); ax.grid(False)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, n(C[i, j], 2), ha='center', va='center', fontsize=8, color='white' if abs(C[i, j]) > .6 else 'black')
    fig.colorbar(im, format=coma(1), shrink=.85)
    guardar(fig, 'correlaciones')

    top = leer(ROOT / 'results/eda.json')['top_tags'][:15]
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    barras(ax, [t[0] for t in top], [100 * t[1] / len(mod) for t in top], fmt=lambda v: n(v, 1) + ' %')
    ax.set_xlabel('% de los juegos del modelo que tiene el tag'); ax.set_xlim(0, 74)
    guardar(fig, 'tags')

    def desc(s):
        q1, q3 = s.quantile([.25, .75]); lim = q3 + 1.5 * (q3 - q1); low = q1 - 1.5 * (q3 - q1)
        return {'n': int(s.notna().sum()), 'media': float(s.mean()), 'desv': float(s.std()), 'min': float(s.min()), 'q1': float(q1), 'mediana': float(s.median()),
                'q3': float(q3), 'p95': float(s.quantile(.95)), 'max': float(s.max()), 'atipicos_pct': float(100 * ((s > lim) | (s < low)).mean())}
    y = pd.to_numeric(mod.release_date.str[:4], errors='coerce')
    res = {'modelo': {'resenas': desc(mod.total_reviews), 'positivas_pct': desc(ratio), 'precio_usd': desc(usd), 'tags': desc(tags), 'anio': desc(y[y.between(1980, 2026)])},
           'gratis_pct': float(100 * mod.is_free.mean()), 'positivas_por_tramo': ratio.groupby(pd.cut(mod.total_reviews, [9, 50, 500, 1e8])).median().tolist(),
           'lanzados_por_anio': {int(k): int(v) for k, v in cnt.items()}, 'con_10_por_anio': {int(k): int(v) for k, v in m10.items()},
           'spearman_resenas_precio': float(mod.loc[mod.currency.eq('USD'), ['total_reviews', 'initial_price']].corr('spearman').iloc[0, 1]),
           'precio_faltante_gratis_pct': float(100 * lanz.loc[lanz.initial_price.isna(), 'is_free'].mean()), 'monedas': lanz.currency.value_counts().to_dict(),
           'nombres_repetidos': int(lanz.name.duplicated(keep=False).sum()), 'final_mayor_inicial': int((lanz.final_price > lanz.initial_price).sum()),
           'gratis_con_precio': int((lanz.is_free.astype(bool) & lanz.initial_price.gt(0)).sum()), 'tags_mas_de_20': int((lanz.tags.dropna().map(parse_tags).map(len) > 20).sum())}
    F4.mkdir(exist_ok=True, parents=True)
    (F4 / 'eda_descriptivos.json').write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')


def comparacion():
    c, r, p = leer(F3 / 'comparacion_clasicos.json'), leer(F3 / 'comparacion_redes.json'), leer(F4 / 'comparacion_profundo.json')
    corto = {'Jerárquico (Jaccard, promedio)': 'Jerárquico (Jaccard)', 'Autoencoder compacto + K-Means': 'AE compacto + K-Means',
             'Autoencoder profundo + K-Means': 'AE profundo + K-Means', 'Autoencoder variacional + K-Means': 'AE variacional + K-Means'}
    rows = c['modelos'] + r['modelos'] + p['modelos']
    col = [AZUL] * len(c['modelos']) + [NARANJO] * (len(r['modelos']) + len(p['modelos']))
    ref = c['referencias']
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.9), sharey=True)
    names = [corto.get(x['modelo'], x['modelo']) for x in rows]
    barras(ax[0], names, [x['jaccard_intra'] for x in rows], color=col)
    ax[0].axvline(ref['jaccard_pares_azar'], ls=':', color='#444', lw=1.2, label=f"Pares al azar ({n(ref['jaccard_pares_azar'])})")
    ax[0].axvline(ref['jaccard_nula_kmeans_permutado'], ls='--', color='#111', lw=1.2, label=f"Referencia nula ({n(ref['jaccard_nula_kmeans_permutado'])})")
    ax[0].set_xlim(0, .26); ax[0].xaxis.set_major_formatter(coma(2)); ax[0].set_xlabel('Jaccard dentro del grupo (prueba)')
    ax[0].legend(fontsize=7.5, loc='lower center', bbox_to_anchor=(.42, 1.0), ncol=1)
    barras(ax[1], names, [x['ari_semillas_media'] for x in rows], nd=2, color=col)
    ax[1].axvline(.75, ls='--', color='#111', lw=1.2, label='Meta de RNF-10 (0,75)')
    ax[1].set_xlim(0, 1.18); ax[1].xaxis.set_major_formatter(coma(2)); ax[1].set_xlabel('ARI entre tres semillas')
    ax[1].legend(fontsize=7.5, loc='lower center', bbox_to_anchor=(.5, 1.0))
    guardar(fig, 'comparacion')


def convergencia():
    r, p = leer(F3 / 'comparacion_redes.json')['historial'], leer(F4 / 'comparacion_profundo.json')['historial']
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.7))
    for (k, h), c, name in zip(r.items(), (AZUL, NARANJO, VERDE), ('AE compacto', 'AE profundo', 'AE variacional')):
        x = [e['epoch'] for e in h]
        ax[0].plot(x, [e['val_loss'] for e in h], color=c, lw=1.5, label=name); ax[0].plot(x, [e['train_loss'] for e in h], color=c, lw=1, ls=':')
    ax[0].set_title('Autoencoders', fontsize=9); ax[0].set_ylabel('Pérdida'); ax[0].yaxis.set_major_formatter(coma(2))
    h = p['IDEC']; x = [e['epoch'] for e in h]
    ax[1].plot(x, [e['val_rec'] for e in h], color=AZUL, lw=1.5, label='Reconstrucción'); ax[1].plot(x, [e['train_rec'] for e in h], color=AZUL, lw=1, ls=':')
    j = [e for e in h if 'val_kl' in e]
    ax[1].plot([e['epoch'] for e in j], [e['val_kl'] for e in j], color=NARANJO, lw=1.5, label='Asignación (KL)'); ax[1].plot([e['epoch'] for e in j], [e['train_kl'] for e in j], color=NARANJO, lw=1, ls=':')
    ax[1].axvline(j[0]['epoch'], color='#777', lw=.8, ls='--'); ax[1].set_title('IDEC', fontsize=9); ax[1].yaxis.set_major_formatter(coma(2))
    h = p['CC']; x = [e['epoch'] for e in h]
    ax[2].plot(x, [e['val_loss'] for e in h], color=AZUL, lw=1.5, label='Contrastiva total'); ax[2].plot(x, [e['train_loss'] for e in h], color=AZUL, lw=1, ls=':')
    ax[2].set_title('CC', fontsize=9); ax[2].yaxis.set_major_formatter(coma(2))
    for a in ax:
        a.set_xlabel('Época'); a.legend(fontsize=7)
    guardar(fig, 'convergencia')


def seleccion_k():
    rows = leer(F3 / 'seleccion_k.json')['filas']
    k = [r['k'] for r in rows]
    g = lambda name: [r[name] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5))
    ax[0].plot(k, g('jaccard_intra'), color=AZUL, marker='o', ms=3.5, label='Tipologías')
    ax[0].plot(k, g('jaccard_nula'), color='#333', marker='s', ms=3, ls='--', label='Referencia nula'); ax[0].set_ylabel('Jaccard dentro del grupo'); ax[0].legend(fontsize=7, loc='center right')
    ax[1].plot(k, g('ventaja_vs_nula'), color=AZUL, marker='o', ms=3.5); ax[1].set_ylabel('Ventaja sobre la nula')
    ax[2].plot(k, g('ari_min'), color=NARANJO, marker='o', ms=3.5); ax[2].axhline(.75, color='#111', ls='--', lw=1); ax[2].set_ylabel('ARI mínimo entre semillas')
    for a in ax:
        a.axvline(14, color='#777', ls=':', lw=1); a.set_xlabel('k'); a.yaxis.set_major_formatter(coma(2)); a.set_xticks([8, 12, 16, 20, 25])
    guardar(fig, 'seleccion_k')


def balanceo():
    rows = leer(F3 / 'balanceo_sustituto.json')['filas']
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.0), sharey=True)
    names = [r['estrategia'] for r in rows]
    barras(ax[0], names, [r['f1_macro_test'] for r in rows]); ax[0].set_xlim(.8, .92); ax[0].set_xlabel('F1 macro (prueba)')
    barras(ax[1], names, [r['recall_min_test'] for r in rows], color=NARANJO); ax[1].set_xlim(.7, .82); ax[1].set_xlabel('Recall de la tipología más difícil')
    for a in ax:
        a.xaxis.set_major_formatter(coma(2))
    guardar(fig, 'balanceo')


def tipologias():
    r = leer(F3 / 'modelo_final.json')
    gs = sorted(r['grupos'], key=lambda g: -g['jaccard'])
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    barras(ax, [f"{g['id'] + 1}. {g['nombre']}" for g in gs], [g['jaccard'] for g in gs])
    ax.axvline(r['jaccard_azar'], ls=':', color='#444', lw=1.2, label=f"Pares al azar ({n(r['jaccard_azar'])})")
    ax.axvline(r['jaccard_nula'], ls='--', color='#111', lw=1.2, label=f"Referencia nula ({n(r['jaccard_nula'])})")
    ax.set_xlim(0, .33); ax.xaxis.set_major_formatter(coma(2)); ax.set_xlabel('Jaccard dentro del grupo (prueba)'); ax.legend(fontsize=8, loc='lower right')
    guardar(fig, 'tipologias')


def shap_figuras():
    r = leer(F3 / 'shap.json')
    top = r['global_top20'][:15]
    fig, ax = plt.subplots(figsize=(6.0, 3.3))
    barras(ax, [t['tag'] for t in top], [t['media_abs'] for t in top])
    ax.xaxis.set_major_formatter(coma(2)); ax.set_xlabel('Media de |SHAP| hacia la tipología asignada'); ax.set_xlim(0, max(t['media_abs'] for t in top) * 1.15)
    guardar(fig, 'shap_global')
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={'width_ratios': [1, 1.1]})
    for a, e in zip(ax, r['casos']):
        c = e['aportes'][::-1]
        a.barh([t['tag'] for t in c], [t['aporte'] for t in c], color=[AZUL if t['aporte'] > 0 else NARANJO for t in c], height=.68)
        a.axvline(0, color='#555', lw=.8); a.grid(axis='y', visible=False); a.xaxis.set_major_formatter(coma(2)); a.xaxis.set_major_locator(MultipleLocator(.1 if max(abs(t['aporte']) for t in c) > .2 else .05))
        a.set_title(f"{e['nombre']}: grupo {e['cluster'] + 1} frente al {e['segundo_cluster'] + 1}", fontsize=9); a.set_xlabel('Aporte SHAP al margen')
    guardar(fig, 'shap_casos')


def catalogo():
    a, d = leer(F4 / 'catalogo_antes.json')['tamanos'], leer(F4 / 'catalogo_despues.json')['tamanos']
    x = [r['juegos'] / 1000 for r in a]
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0))
    q = 'Filtros de género y tags'
    for name, c in ((q, NARANJO), ('Búsqueda por nombre', AZUL), ('Juegos similares', VERDE)):
        ax[0].plot(x, [r['consultas'][name]['p95_ms'] for r in a], color=c, ls='--', marker='o', ms=3.5, lw=1.2)
        ax[0].plot(x, [r['consultas'][name]['p95_ms'] for r in d], color=c, marker='o', ms=3.5, lw=1.6, label=name)
    ax[0].axvline(200, color='#777', ls=':', lw=1); ax[0].set_xlabel('Miles de juegos en el catálogo'); ax[0].set_ylabel('p95 con un usuario (ms)'); ax[0].legend(fontsize=7.5)
    for mix, c, name in (('catalogo', NARANJO, 'Solo consultas al catálogo'), ('uso', AZUL, 'Mezcla de uso')):
        A, D = (leer(F4 / f'catalogo_carga_{mix}_{s}.json')['niveles'] for s in ('antes', 'despues'))
        u = [str(r['usuarios']) for r in A]
        ax[1].plot(u, [r['p95_ms'] for r in A], color=c, ls='--', marker='o', ms=3.5, lw=1.2)
        ax[1].plot(u, [r['p95_ms'] for r in D], color=c, marker='o', ms=3.5, lw=1.6, label=name)
    ax[1].axhline(1000, color='#111', ls='--', lw=1); ax[1].text(0, 1080, 'Meta: 1 s', fontsize=7.5)
    ax[1].set_yscale('log'); ax[1].set_yticks([50, 100, 200, 500, 1000, 2000, 5000]); ax[1].yaxis.set_major_formatter(MILES); ax[1].minorticks_off()
    ax[1].set_xlabel('Usuarios concurrentes (200.000 juegos)'); ax[1].set_ylabel('p95 (ms, escala logarítmica)'); ax[1].legend(fontsize=7.5, loc='lower right')
    guardar(fig, 'catalogo')


if __name__ == '__main__':
    exploratorio(); comparacion(); convergencia(); seleccion_k(); balanceo(); tipologias(); shap_figuras(); catalogo()
