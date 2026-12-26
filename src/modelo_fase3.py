"""Fase 3: migración del modelo a TF-IDF con coseno, elección de k, sustituto y explicaciones SHAP.

Partes (ejecutar en este orden desde la raíz del repositorio):
    python -m src.modelo_fase3 --parte coocurrencia   # mapa de calor de los 20 tags más frecuentes
    python -m src.modelo_fase3 --parte seleccion_k    # k de 8 a 25 con Jaccard en VALIDACIÓN
    python -m src.modelo_fase3 --parte final --k 14   # entrena y evalúa en PRUEBA el modelo elegido
    python -m src.modelo_fase3 --parte sustituto      # bosque aleatorio + 3 técnicas de balanceo + línea base
    python -m src.modelo_fase3 --parte shap           # SHAP global (sustituto) y dos casos locales (modelo)

Regla de trabajo: el vocabulario, el IDF y los modelos se ajustan solo con entrenamiento; k se
elige con validación; prueba se usa una sola vez, para el informe.
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

from src import tipologia as tp
from src.jaccard_utils import intra_jaccard, jaccard_distance_matrix, permute_columns, random_jaccard

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/fase3'
FIG = ROOT / 'results/figures'
CSV = ROOT / 'app_dataset_20260907_20260918.csv'
MODEL = ROOT / 'artifacts/modelo_tfidf.joblib'
K_GRID = [8, 10, 12, 14, 16, 18, 20, 22, 25]


def plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as p
    return p


def load():
    d = np.load(ROOT / 'data/prepared.npz')
    vocab = json.loads((ROOT / 'data/vocab.json').read_text(encoding='utf-8'))
    return d, vocab


# ---------------------------------------------------------------- coocurrencia
def cooccurrence():
    d, vocab = load()
    X = d['X_train'].astype(np.float64)
    top = np.argsort(-X.sum(0))[:20]
    S = X[:, top]
    n = len(S)
    p = S.mean(0)
    joint = (S.T @ S) / n
    lift = joint / np.outer(p, p)          # 1 = aparecen juntos lo que se espera por azar
    np.fill_diagonal(lift, np.nan)
    names = [vocab[i] for i in top]
    p_ = plt()
    fig, ax = p_.subplots(figsize=(8.6, 7.4))
    from matplotlib.colors import LogNorm
    im = ax.imshow(lift, cmap='RdBu_r', norm=LogNorm(vmin=1 / 4, vmax=4))
    ax.set_xticks(range(20), names, rotation=60, ha='right', fontsize=8)
    ax.set_yticks(range(20), names, fontsize=8)
    for i in range(20):
        for j in range(20):
            if i != j:
                ax.text(j, i, f'{lift[i, j]:.1f}'.replace('.', ','), ha='center', va='center', fontsize=5.5,
                        color='white' if abs(np.log(lift[i, j])) > .8 else 'black')
    cb = fig.colorbar(im, ax=ax, shrink=.75)
    cb.set_label('Lift de coocurrencia (escala log)')
    cb.ax.minorticks_off()
    cb.set_ticks([.25, .5, 1, 2, 4], labels=['0,25', '0,5', '1', '2', '4'])
    fig.tight_layout(); fig.savefig(FIG / '15_coocurrencia_tags.png', dpi=180); plt().close(fig)
    pairs = [(names[i], names[j], float(lift[i, j]), float(joint[i, j] * n)) for i in range(20) for j in range(i + 1, 20)]
    pairs.sort(key=lambda r: -r[2])
    res = {'tags': names, 'frecuencia_train': [int(S[:, i].sum()) for i in range(20)],
           'pares_mas_asociados': [{'a': a, 'b': b, 'lift': round(l, 2), 'juegos': int(c)} for a, b, l, c in pairs[:8]],
           'pares_menos_asociados': [{'a': a, 'b': b, 'lift': round(l, 2), 'juegos': int(c)} for a, b, l, c in pairs[-8:]]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'coocurrencia.json').write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(res, ensure_ascii=False, indent=1))


# ---------------------------------------------------------------- seleccion de k
def select_k():
    d, vocab = load()
    Xtr, Xva = d['X_train'].astype(np.float64), d['X_val'].astype(np.float64)
    idf = tp.idf_from_binary(Xtr)
    Ttr, Tva = tp.transform(Xtr, idf), tp.transform(Xva, idf)
    rng = np.random.default_rng(42)
    Ptr, Pva = permute_columns(Xtr, rng), permute_columns(Xva, rng)
    keep = Pva.sum(1) > 0
    idf_p = tp.idf_from_binary(Ptr)
    PTtr, PTva = tp.transform(Ptr, idf_p), tp.transform(Pva[keep], idf_p)
    base = random_jaccard(Xva, rng)
    sil_idx = np.random.default_rng(42).choice(len(Xva), 4000, replace=False)
    D = jaccard_distance_matrix(Xva[sil_idx])
    rows = []
    for k in K_GRID:
        t0 = time.perf_counter()
        labs = [KMeans(k, n_init=10, random_state=s).fit(Ttr).predict(Tva) for s in (42, 7, 21)]
        secs = (time.perf_counter() - t0) / 3
        w, per, sizes = intra_jaccard(Xva, labs[0], rng)
        lab_p = KMeans(k, n_init=10, random_state=42).fit(PTtr).predict(PTva)
        wn, _, _ = intra_jaccard(Pva[keep], lab_p, rng)
        aris = [adjusted_rand_score(labs[i], labs[j]) for i in range(3) for j in range(i + 1, 3)]
        row = {'k': k, 'jaccard_intra': round(w, 4), 'jaccard_nula': round(wn, 4), 'ventaja_vs_nula': round(w - wn, 4),
               'jaccard_grupo_min': round(min(per.values()), 4), 'grupos_bajo_nula': int(sum(v <= wn for v in per.values())),
               'grupo_mayor_pct': round(100 * max(sizes.values()) / sum(sizes.values()), 1),
               'silueta_jaccard': round(float(silhouette_score(D, labs[0][sil_idx], metric='precomputed')), 4),
               'ari_media': round(float(np.mean(aris)), 3), 'ari_min': round(float(np.min(aris)), 3),
               'segundos': round(secs, 1)}
        print(json.dumps(row)); rows.append(row)
    (OUT / 'seleccion_k.json').write_text(json.dumps({'jaccard_azar_validacion': base, 'filas': rows}, indent=2), encoding='utf-8')
    plot_k()


def plot_k(chosen=14):
    """Figura de la selección de k (se puede rehacer sin reentrenar)."""
    df = pd.DataFrame(json.loads((OUT / 'seleccion_k.json').read_text(encoding='utf-8'))['filas'])
    p_ = plt()
    fig, ax = p_.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(df.k, df.jaccard_intra, marker='o', label='Tipologías (TF-IDF)')
    ax[0].plot(df.k, df.jaccard_nula, marker='s', ls='--', color='black', label='Referencia nula, mismo k')
    ax[0].set_xlabel('k'); ax[0].set_ylabel('Jaccard dentro del grupo (validación)')
    ax[0].legend(fontsize=8, loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False)
    ax[1].plot(df.k, df.ventaja_vs_nula, marker='o', color='#1f6f8b', label='Ventaja sobre la nula')
    ax[1].set_xlabel('k'); ax[1].set_ylabel('Jaccard real - Jaccard nulo')
    a2 = ax[1].twinx(); a2.plot(df.k, df.ari_min, marker='^', color='#c26a2b', label='ARI mínimo entre semillas')
    a2.axhline(.75, color='#c26a2b', ls=':', lw=1); a2.set_ylabel('ARI mínimo (3 semillas)')
    for a in ax:
        a.set_xticks(df.k)
        a.axvline(chosen, color='gray', lw=.8, ls=':')
    h1, l1 = ax[1].get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    ax[1].legend(h1 + h2, l1 + l2, fontsize=8, loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False)
    fig.tight_layout(); fig.savefig(FIG / '18_seleccion_k.png', dpi=180); p_.close(fig)


# ---------------------------------------------------------------- modelo final
def name_groups(centers, freq, vocab, n=3):
    """Nombre provisional: los tags con más peso en el centro TF-IDF (los más distintivos)."""
    return [' / '.join(vocab[j] for j in np.argsort(-centers[g])[:n]) for g in range(len(centers))]


def final(k):
    d, vocab = load()
    Xtr, Xva, Xte = (d[f'X_{p}'].astype(np.float64) for p in ('train', 'val', 'test'))
    idf = tp.idf_from_binary(Xtr)
    Ttr, Tva, Tte = (tp.transform(X, idf) for X in (Xtr, Xva, Xte))
    t0 = time.perf_counter()
    km = KMeans(k, n_init=10, random_state=42).fit(Ttr)
    secs = time.perf_counter() - t0
    C = km.cluster_centers_
    # comprobación: la regla lineal de tipologia.py coincide con KMeans.predict
    assert (tp.scores(Tte, C).argmax(1) == km.predict(Tte)).all()
    lab_te = km.predict(Tte)
    rng = np.random.default_rng(42)
    base = random_jaccard(Xte, rng)
    w, per, sizes = intra_jaccard(Xte, lab_te, rng)
    Ptr, Pte = permute_columns(Xtr, rng), permute_columns(Xte, rng)
    keep = Pte.sum(1) > 0
    idf_p = tp.idf_from_binary(Ptr)
    lab_p = KMeans(k, n_init=10, random_state=42).fit(tp.transform(Ptr, idf_p)).predict(tp.transform(Pte[keep], idf_p))
    wn, _, _ = intra_jaccard(Pte[keep], lab_p, rng)
    seeds = [42, 7, 21, 99, 123]
    labs = [lab_te] + [KMeans(k, n_init=10, random_state=s).fit(Ttr).predict(Tte) for s in seeds[1:]]
    aris = [adjusted_rand_score(labs[i], labs[j]) for i in range(5) for j in range(i + 1, 5)]
    sil_idx = np.random.default_rng(42).choice(len(Xte), 5000, replace=False)
    sil_j = silhouette_score(jaccard_distance_matrix(Xte[sil_idx]), lab_te[sil_idx], metric='precomputed')
    sil_c = silhouette_score(Tte[sil_idx], lab_te[sil_idx], metric='cosine')
    # binario de la fase 2, para la comparación directa
    old = joblib.load(ROOT / 'artifacts/kmeans.joblib')
    lab_old = old.predict(Xte.astype(np.float32))
    ari_old = adjusted_rand_score(lab_old, lab_te)
    # margen entre el primer y el segundo centro: base para marcar asignaciones ambiguas
    dist = tp.distances(Tte, C)
    srt = np.sort(dist, 1)
    margin = srt[:, 1] - srt[:, 0]
    # Al fijar el umbral en el percentil 10 de prueba, cerca del 10 % de ese conjunto queda ambiguo por diseño.
    thr = float(np.quantile(margin, .10))
    freq = np.stack([Xtr[km.labels_ == g].mean(0) for g in range(k)])
    names = name_groups(C, freq, vocab)
    # casos con pocos tags (Tabla 12 de la fase 2)
    casos = [['Horror', 'First-Person', 'Atmospheric'], ['Visual Novel', 'Story Rich'],
             ['Shooter', 'FPS', 'Multiplayer'], ['Strategy', 'Turn-Based Strategy', 'Fantasy'],
             ['Casual', 'Indie'], ['Puzzle'], ['Sexual Content', 'Nudity', 'Puzzle', 'Casual', 'Indie']]
    idx = {t: i for i, t in enumerate(vocab)}
    old_names = [' / '.join(vocab[j] for j in np.argsort(-old.cluster_centers_[g])[:3]) for g in range(len(old.cluster_centers_))]
    case_rows = []
    for tags in casos:
        x = np.zeros((1, len(vocab)))
        for t in tags:
            x[0, idx[t]] = 1
        g_old = int(old.predict(x.astype(np.float32))[0])
        e = tp.explain(tp.transform(x, idf)[0], C, vocab)
        case_rows.append({'tags': tags, 'binario_fase2': f'{g_old + 1}: {old_names[g_old]}',
                          'tfidf_fase3': f"{e['cluster'] + 1}: {names[e['cluster']]}",
                          'margen': round(e['margen_distancia'], 4), 'ambigua': e['margen_distancia'] < thr})
    # tiempo de una clasificación (sin red): media de 2.000 llamadas
    t0 = time.perf_counter()
    for i in range(2000):
        tp.explain(Tte[i], C, vocab)
    ms = 1000 * (time.perf_counter() - t0) / 2000
    psi_val = psi(Xtr.mean(0), Xva.mean(0))
    psi_te = psi(Xtr.mean(0), Xte.mean(0))
    groups = [{'id': g, 'nombre': names[g], 'n_test': sizes.get(g, 0), 'jaccard': round(per.get(g, np.nan), 4)} for g in range(k)]
    res = {'k': k, 'segundos_entrenamiento': round(secs, 1), 'jaccard_intra': round(w, 4), 'jaccard_azar': round(base, 4),
           'jaccard_nula': round(wn, 4), 'ventaja_vs_azar': round(w / base, 2),
           'grupos_sobre_nula': int(sum(v > wn for v in per.values())),
           'grupo_mayor_pct': round(100 * max(sizes.values()) / sum(sizes.values()), 1),
           'jaccard_grupo_min': round(min(per.values()), 4), 'jaccard_grupo_max': round(max(per.values()), 4),
           'ari_5_semillas_media': round(float(np.mean(aris)), 3), 'ari_5_semillas_min': round(float(np.min(aris)), 3),
           'silueta_jaccard': round(float(sil_j), 4), 'silueta_coseno': round(float(sil_c), 4),
           'ari_vs_binario_fase2': round(float(ari_old), 3),
           'umbral_ambigua_margen_distancia': round(thr, 4), 'pct_ambiguas_test': 10.0,
           'margen_mediano': round(float(np.median(margin)), 4),
           'ms_por_clasificacion_sin_red': round(ms, 3), 'psi_train_vs_val': round(psi_val, 5),
           'psi_train_vs_test': round(psi_te, 5), 'grupos': groups, 'casos_pocos_tags': case_rows}
    joblib.dump({'idf': idf, 'centers': C, 'vocab': vocab, 'k': k, 'names': names,
                 'ambiguity_threshold': thr, 'reference_tag_freq': Xtr.mean(0), 'train_rows': len(Xtr),
                 'version': f'tfidf-k{k}-seed42'}, MODEL, compress=3)
    joblib.dump(km, ROOT / 'artifacts/kmeans_tfidf.joblib', compress=3)
    (OUT / 'modelo_final.json').write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k_: v for k_, v in res.items() if k_ not in ('grupos',)}, ensure_ascii=False, indent=1))
    for g in groups:
        print(g)
    # figura: Jaccard por tipología
    plot_final_groups()


def plot_final_groups():
    """Figura de Jaccard por tipología (se puede rehacer desde modelo_final.json sin reentrenar)."""
    from decimal import Decimal, ROUND_HALF_UP
    res = json.loads((OUT / 'modelo_final.json').read_text(encoding='utf-8'))
    k, base, wn = res['k'], res['jaccard_azar'], res['jaccard_nula']
    fmt3 = lambda v: str(Decimal(str(v)).quantize(Decimal('0.001'), rounding=ROUND_HALF_UP))
    p_ = plt()
    gs = sorted(res['grupos'], key=lambda g: g['jaccard'])
    fig, ax = p_.subplots(figsize=(8, .32 * k + 1.2))
    ax.barh([f"{g['id'] + 1}. {g['nombre']}" for g in gs], [g['jaccard'] for g in gs], color='#1f6f8b')
    ax.axvline(base, ls=':', color='gray', label=f'Pares al azar ({fmt3(base)})')
    ax.axvline(wn, ls='--', color='black', label=f'Referencia nula ({fmt3(wn)})')
    ax.set_xlabel('Jaccard medio dentro del grupo (prueba)'); ax.legend(fontsize=8, loc='lower right')
    ax.tick_params(axis='y', labelsize=8)
    fig.tight_layout(); fig.savefig(FIG / '19_jaccard_tipologias_fase3.png', dpi=180); p_.close(fig)


def psi(p_ref, p_new, eps=1e-4):
    """Índice de estabilidad poblacional sobre la frecuencia de cada tag (presente / ausente)."""
    p_ref = np.clip(p_ref, eps, 1 - eps); p_new = np.clip(p_new, eps, 1 - eps)
    on = (p_new - p_ref) * np.log(p_new / p_ref)
    off = ((1 - p_new) - (1 - p_ref)) * np.log((1 - p_new) / (1 - p_ref))
    return float((on + off).mean())


# ---------------------------------------------------------------- sustituto y balanceo
def surrogate():
    from imblearn.over_sampling import RandomOverSampler
    from imblearn.under_sampling import RandomUnderSampler
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
    d, vocab = load()
    m = joblib.load(MODEL)
    Xtr, Xva, Xte = (d[f'X_{p}'].astype(np.float32) for p in ('train', 'val', 'test'))
    y = {p: tp.scores(tp.transform(X, m['idf']), m['centers']).argmax(1) for p, X in (('tr', Xtr), ('va', Xva), ('te', Xte))}
    counts = np.bincount(y['tr'])
    rows = []
    best = None
    for name, kind in [('Sin balanceo (línea base)', None), ('Sobremuestreo aleatorio', 'over'),
                       ('Submuestreo aleatorio', 'under'), ('Ponderación de clases', 'weight')]:
        XX, yy, cw = Xtr, y['tr'], None
        if kind == 'over':
            XX, yy = RandomOverSampler(random_state=42).fit_resample(Xtr, y['tr'])
        elif kind == 'under':
            XX, yy = RandomUnderSampler(random_state=42).fit_resample(Xtr, y['tr'])
        elif kind == 'weight':
            cw = 'balanced'
        t0 = time.perf_counter()
        clf = RandomForestClassifier(n_estimators=100, max_depth=16, n_jobs=-1, class_weight=cw, random_state=42).fit(XX, yy)
        secs = time.perf_counter() - t0
        pv, pt = clf.predict(Xva), clf.predict(Xte)
        proba = clf.predict_proba(Xte)
        recalls = recall_score(y['te'], pt, average=None)
        row = {'estrategia': name, 'filas_entrenamiento': int(len(XX)), 'segundos': round(secs, 1),
               'f1_macro_val': round(f1_score(y['va'], pv, average='macro'), 4),
               'f1_macro_test': round(f1_score(y['te'], pt, average='macro'), 4),
               'precision_macro_test': round(precision_score(y['te'], pt, average='macro'), 4),
               'recall_macro_test': round(recall_score(y['te'], pt, average='macro'), 4),
               'recall_grupo_menor_test': round(float(recalls[np.argmin(counts)]), 4),
               'recall_min_test': round(float(recalls.min()), 4),
               'auc_macro_ovr_test': round(roc_auc_score(y['te'], proba, multi_class='ovr', average='macro'), 4)}
        print(json.dumps(row, ensure_ascii=False)); rows.append(row)
        if best is None or row['f1_macro_val'] > best[0]:
            best = (row['f1_macro_val'], name, clf)
    joblib.dump(best[2], ROOT / 'artifacts/surrogate_fase3.joblib', compress=3)
    res = {'tamanos_train': counts.tolist(), 'razon_mayor_menor': round(counts.max() / counts.min(), 2),
           'elegida_por_validacion': best[1], 'filas': rows,
           'aviso': 'Las métricas miden cuánto reproduce el sustituto la asignación de K-Means, no si la tipología es correcta.'}
    (OUT / 'balanceo_sustituto.json').write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')
    plot_surrogate()


def plot_surrogate():
    """Figura del balanceo del sustituto (se puede rehacer desde balanceo_sustituto.json sin reentrenar)."""
    rows = json.loads((OUT / 'balanceo_sustituto.json').read_text(encoding='utf-8'))['filas']
    p_ = plt()
    fig, ax = p_.subplots(figsize=(8, 3.4))
    names = [r['estrategia'] for r in rows][::-1]
    ax.barh(names, [r['f1_macro_test'] for r in rows][::-1], color='#1f6f8b', label='F1 macro (prueba)')
    ax.scatter([r['recall_min_test'] for r in rows][::-1], names, color='#c26a2b', zorder=3, label='Recall del grupo más difícil')
    lo = min(min(r['recall_min_test'] for r in rows), min(r['f1_macro_test'] for r in rows))
    ax.set_xlim(lo - .03, 1); ax.set_xlabel('Fidelidad al K-Means')
    ax.legend(fontsize=8, loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False)
    fig.tight_layout(); fig.savefig(FIG / '20_balanceo_fase3.png', dpi=180); p_.close(fig)


# ---------------------------------------------------------------- SHAP
def shap_analysis():
    import shap
    d, vocab = load()
    m = joblib.load(MODEL)
    clf = joblib.load(ROOT / 'artifacts/surrogate_fase3.joblib')
    Xte = d['X_test'].astype(np.float32)
    ids = d['id_test'].astype(np.int64)
    # Global: TreeSHAP del sustituto sobre 400 juegos de prueba, para la clase que predice
    rng = np.random.default_rng(42)
    sel = rng.choice(len(Xte), 400, replace=False)
    ex = shap.TreeExplainer(clf)
    t0 = time.perf_counter()
    sv = np.asarray(ex.shap_values(Xte[sel]))           # (n, tags, clases)
    if sv.shape[0] != len(sel):
        sv = np.moveaxis(sv, 0, -1)
    pred = clf.predict(Xte[sel])
    own = sv[np.arange(len(sel)), :, pred]               # aporte hacia la clase asignada
    mean_abs = np.abs(own).mean(0)
    present = Xte[sel].astype(bool)
    pos_present = np.array([own[present[:, j], j].mean() if present[:, j].any() else 0 for j in range(len(vocab))])
    neg_absent = np.array([own[~present[:, j], j].mean() if (~present[:, j]).any() else 0 for j in range(len(vocab))])
    top = np.argsort(-mean_abs)[:20]
    p_ = plt()
    fig, ax = p_.subplots(figsize=(7.6, 5.4))
    ax.barh([vocab[j] for j in top][::-1], mean_abs[top][::-1], color='#1f6f8b')
    ax.set_xlabel('Media de |SHAP| hacia la tipología asignada (400 juegos de prueba)')
    fig.tight_layout(); fig.savefig(FIG / '21_shap_global.png', dpi=180); p_.close(fig)
    glob = [{'tag': vocab[j], 'media_abs': round(float(mean_abs[j]), 5),
             'media_si_presente': round(float(pos_present[j]), 5), 'media_si_ausente': round(float(neg_absent[j]), 5)}
            for j in top]
    # cuánto del aporte total viene de tags ausentes (comparación con la fase 2)
    share_absent = float(np.abs(own * ~present).sum() / np.abs(own).sum())

    # Local: explicación exacta del modelo principal para dos juegos de prueba
    meta = pd.read_csv(CSV, usecols=['appid', 'name'], low_memory=False).drop_duplicates('appid').set_index('appid').name
    T = tp.transform(Xte, m['idf'])
    dist = tp.distances(T, m['centers'])
    srt = np.sort(dist, 1)
    margin = srt[:, 1] - srt[:, 0]
    cases = []
    want = [1174900]          # caso problemático de la fase 2
    # caso bien asignado: juego conocido con muchas reseñas, margen alto y muchos tags
    reviews = pd.read_csv(CSV, usecols=['appid', 'total_reviews'], low_memory=False).drop_duplicates('appid').set_index('appid').total_reviews
    cand = pd.DataFrame({'appid': ids, 'margin': margin, 'ntags': Xte.sum(1)})
    cand['reviews'] = cand.appid.map(reviews)
    cand = cand[(cand.reviews > 20000) & (cand.ntags >= 15)].sort_values('margin', ascending=False)
    want.append(int(cand.appid.iloc[0]))
    for appid in want:
        i = int(np.where(ids == appid)[0][0])
        e = tp.explain(T[i], m['centers'], vocab, top=10)
        # verificación con la librería shap: modelo lineal del margen y referencia "sin tags"
        b, a = e['cluster'], e['segundo_cluster']
        w = 2 * (m['centers'][b] - m['centers'][a])
        f = lambda Z, w=w, base=e['valor_base']: Z @ w + base
        ke = shap.explainers.Exact(f, shap.maskers.Independent(np.zeros((1, len(vocab)))))
        sv_exact = ke(T[i:i + 1]).values[0] if Xte[i].sum() <= 16 else None
        check = None if sv_exact is None else float(np.abs(sv_exact - 2 * T[i] * (m['centers'][b] - m['centers'][a])).max())
        e.update({'appid': appid, 'nombre': meta.get(appid), 'tags': [vocab[j] for j in np.flatnonzero(Xte[i])],
                  'nombre_grupo': m['names'][b], 'nombre_segundo': m['names'][a],
                  'diferencia_max_con_shap_exact': check, 'ambigua': e['margen_distancia'] < m['ambiguity_threshold']})
        cases.append(e)
    p_ = plt()
    fig, axes = p_.subplots(1, 2, figsize=(11, 4.2))
    for ax, e in zip(axes, cases):
        c = e['aportes'][::-1]
        ax.barh([r['tag'] for r in c], [r['aporte'] for r in c], color=['#1f6f8b' if r['aporte'] > 0 else '#c26a2b' for r in c])
        ax.axvline(0, color='gray', lw=.8)
        ax.set_title(f"{e['nombre']} → grupo {e['cluster'] + 1}\n(frente al grupo {e['segundo_cluster'] + 1})", fontsize=9)
        ax.set_xlabel('Aporte SHAP al margen'); ax.tick_params(axis='y', labelsize=8)
    fig.tight_layout(); fig.savefig(FIG / '22_shap_casos.png', dpi=180); p_.close(fig)
    res = {'global_top20': glob, 'proporcion_aporte_tags_ausentes': round(share_absent, 3),
           'segundos_treeshap_400': round(time.perf_counter() - t0, 1), 'casos': cases}
    (OUT / 'shap.json').write_text(json.dumps(res, ensure_ascii=False, indent=2, default=float), encoding='utf-8')
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float)[:6000])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--parte', required=True, choices=['coocurrencia', 'seleccion_k', 'figura_k', 'final', 'figura_final', 'sustituto', 'figura_sustituto', 'shap'])
    ap.add_argument('--k', type=int, default=14)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {'coocurrencia': cooccurrence, 'seleccion_k': select_k, 'figura_k': plot_k, 'final': lambda: final(a.k),
     'figura_final': plot_final_groups, 'sustituto': surrogate, 'figura_sustituto': plot_surrogate,
     'shap': shap_analysis}[a.parte]()
