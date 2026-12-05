"""Fase 3: comparación de técnicas con el mismo presupuesto de datos y una tabla común de métricas.

Responde a la retroalimentación de la fase 2:
  * Todas las técnicas que pueden entrenarse con los 57.853 juegos de entrenamiento lo hacen,
    incluidas las tres redes (antes usaban 10.000) y ahora con parada temprana.
  * Se agregan dos métodos pensados para datos binarios: K-Modes y agrupamiento jerárquico
    con distancia de Jaccard.
  * Todas las agrupaciones se miden igual en el conjunto de prueba: Jaccard dentro del grupo,
    ventaja sobre la referencia nula, silueta con distancia de Jaccard, Davies-Bouldin,
    Calinski-Harabasz, estabilidad entre semillas (ARI), tamaño del grupo mayor y tiempo.

Uso (desde la raíz del repositorio):
    python -m src.comparacion_fase3 --parte clasicos
    python -m src.comparacion_fase3 --parte redes       # entrena lo que falte y resume
    python -m src.comparacion_fase3 --parte red --tipo VAE --semilla 7   # opcional: una sola red
    python -m src.comparacion_fase3 --parte figuras

Las salidas quedan en results/fase3/.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score

from src.jaccard_utils import intra_jaccard, jaccard_distance_matrix, permute_columns, random_jaccard

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/fase3'
K = 12                    # mismo k de la fase 2, para que la comparación sea directa
SEEDS = [42, 7, 21]       # tres semillas por técnica para medir estabilidad
N_EVAL = 5000             # juegos de prueba para silueta, Davies-Bouldin y Calinski-Harabasz
N_HIER = 8000             # muestra para los métodos jerárquicos (memoria cuadrática)


def load():
    d = np.load(ROOT / 'data/prepared.npz')
    return (d['X_train'].astype(np.float32), d['X_val'].astype(np.float32), d['X_test'].astype(np.float32))


def metrics(name, labels_by_seed, Xte, D_eval, eval_idx, rng, base, null_value, seconds, n_train, extra=None):
    """Mismas métricas para todas las técnicas, siempre en el conjunto de prueba."""
    lab = labels_by_seed[0]
    w, per, sizes = intra_jaccard(Xte, lab, rng)
    sub = lab[eval_idx]
    ok = len(np.unique(sub)) > 1
    aris = [adjusted_rand_score(labels_by_seed[i], labels_by_seed[j])
            for i in range(len(labels_by_seed)) for j in range(i + 1, len(labels_by_seed))]
    row = {
        'modelo': name, 'filas_entrenamiento': n_train, 'segundos_por_ajuste': round(seconds, 1),
        'grupos_con_juegos': len(sizes), 'jaccard_intra': round(w, 4), 'ventaja_vs_azar': round(w / base, 2),
        'ventaja_vs_nula': round(w - null_value, 4),
        'jaccard_grupo_min': round(min(per.values()), 4),
        'grupo_mayor_pct': round(100 * max(sizes.values()) / sum(sizes.values()), 1),
        'silueta_jaccard': round(float(silhouette_score(D_eval, sub, metric='precomputed')), 4) if ok else None,
        'davies_bouldin': round(float(davies_bouldin_score(Xte[eval_idx], sub)), 3) if ok else None,
        'calinski_harabasz': round(float(calinski_harabasz_score(Xte[eval_idx], sub)), 1) if ok else None,
        'ari_semillas_media': round(float(np.mean(aris)), 3) if aris else None,
        'ari_semillas_min': round(float(np.min(aris)), 3) if aris else None,
    }
    if extra:
        row.update(extra)
    print(json.dumps(row, ensure_ascii=False))
    return row


def common(Xte):
    rng = np.random.default_rng(42)
    base = random_jaccard(Xte, rng)
    eval_idx = np.random.default_rng(42).choice(len(Xte), N_EVAL, replace=False)
    D_eval = jaccard_distance_matrix(Xte[eval_idx])
    return rng, base, eval_idx, D_eval


def null_reference(Xtr, Xte, rng):
    """K-Means sobre tags permutados: cuánta 'estructura' aparece en datos que no la tienen."""
    Ptr, Pte = permute_columns(Xtr, rng), permute_columns(Xte, rng)
    keep = Pte.sum(1) > 0
    lab = KMeans(K, n_init=10, random_state=42).fit(Ptr).predict(Pte[keep])
    w, _, sizes = intra_jaccard(Pte[keep], lab, rng)
    return w, random_jaccard(Pte[keep], rng)


def nearest_centroid(X, C):
    return np.argmin(((X[:, None, :] - C[None, :, :]) ** 2).sum(2), axis=1)


def hierarchical_jaccard(Xtr, Xte, seed):
    """Jerárquico de enlace promedio con distancia de Jaccard sobre una muestra.

    No tiene predict: cada juego de prueba se asigna al grupo con mayor similitud de
    Jaccard media con los juegos de la muestra (la misma regla que usa el enlace promedio).
    """
    idx = np.random.default_rng(seed).choice(len(Xtr), N_HIER, replace=False)
    S = Xtr[idx]
    D = jaccard_distance_matrix(S)
    lab_s = AgglomerativeClustering(n_clusters=K, metric='precomputed', linkage='average').fit_predict(D)
    del D
    inter = Xte @ S.T
    union = Xte.sum(1)[:, None] + S.sum(1)[None, :] - inter
    sim = inter / np.maximum(union, 1)
    score = np.stack([sim[:, lab_s == g].mean(1) for g in range(K)], axis=1)
    return score.argmax(1), np.bincount(lab_s, minlength=K)


def run_classics():
    Xtr, Xva, Xte = load()
    rng, base, eval_idx, D_eval = common(Xte)
    null_value, null_base = null_reference(Xtr, Xte, rng)
    print('azar', base, 'nula', null_value)
    rows = []

    # 1. K-Means binario (modelo de la fase 2)
    labs, t = [], []
    for s in SEEDS:
        t0 = time.perf_counter(); m = KMeans(K, n_init=10, random_state=s).fit(Xtr); t.append(time.perf_counter() - t0)
        labs.append(m.predict(Xte))
    rows.append(metrics('K-Means binario', labs, Xte, D_eval, eval_idx, rng, base, null_value, np.mean(t), len(Xtr)))

    # 2. PCA (72 componentes, 80 % de varianza) + K-Means
    labs, t = [], []
    for s in SEEDS:
        t0 = time.perf_counter(); p = PCA(72, random_state=s).fit(Xtr)
        m = KMeans(K, n_init=10, random_state=s).fit(p.transform(Xtr)); t.append(time.perf_counter() - t0)
        labs.append(m.predict(p.transform(Xte)))
    rows.append(metrics('PCA + K-Means', labs, Xte, D_eval, eval_idx, rng, base, null_value, np.mean(t), len(Xtr)))

    # 3. Ward (euclidiana) sobre una muestra; prueba asignada al centro más cercano
    labs, t = [], []
    for s in SEEDS:
        idx = np.random.default_rng(s).choice(len(Xtr), N_HIER, replace=False)
        t0 = time.perf_counter(); w = AgglomerativeClustering(K, linkage='ward').fit(Xtr[idx]); t.append(time.perf_counter() - t0)
        C = np.stack([Xtr[idx][w.labels_ == g].mean(0) for g in range(K)])
        labs.append(nearest_centroid(Xte, C))
    rows.append(metrics('Ward (euclidiana)', labs, Xte, D_eval, eval_idx, rng, base, null_value, np.mean(t), N_HIER,
                        {'nota': 'muestra de 8.000 juegos; prueba asignada al centro más cercano'}))

    # 4. K-Modes: modas en vez de medias y distancia de coincidencias, pensado para datos categóricos
    from kmodes.kmodes import KModes
    labs, t = [], []
    for s in SEEDS:
        t0 = time.perf_counter()
        m = KModes(n_clusters=K, init='Huang', n_init=3, random_state=s, n_jobs=1).fit(Xtr.astype(np.uint8))
        t.append(time.perf_counter() - t0)
        labs.append(m.predict(Xte.astype(np.uint8)))
    rows.append(metrics('K-Modes', labs, Xte, D_eval, eval_idx, rng, base, null_value, np.mean(t), len(Xtr)))

    # 5. Jerárquico con distancia de Jaccard (enlace promedio)
    labs, t, sizes = [], [], None
    for s in SEEDS:
        t0 = time.perf_counter(); lab, sz = hierarchical_jaccard(Xtr, Xte, s); t.append(time.perf_counter() - t0)
        labs.append(lab); sizes = sizes if sizes is not None else sz.tolist()
    rows.append(metrics('Jerárquico (Jaccard, promedio)', labs, Xte, D_eval, eval_idx, rng, base, null_value,
                        np.mean(t), N_HIER, {'tamanos_en_muestra': sizes,
                                             'nota': 'muestra de 8.000 juegos; prueba asignada por Jaccard medio'}))

    # 6. K-Means sobre TF-IDF normalizado (equivale a trabajar con coseno)
    tf = TfidfTransformer(norm='l2').fit(Xtr)
    Ttr, Tte = tf.transform(Xtr).toarray(), tf.transform(Xte).toarray()
    labs, t = [], []
    for s in SEEDS:
        t0 = time.perf_counter(); m = KMeans(K, n_init=10, random_state=s).fit(Ttr); t.append(time.perf_counter() - t0)
        labs.append(m.predict(Tte))
    rows.append(metrics('K-Means TF-IDF (coseno)', labs, Xte, D_eval, eval_idx, rng, base, null_value, np.mean(t), len(Xtr)))

    OUT.mkdir(parents=True, exist_ok=True)
    ref = {'jaccard_pares_azar': round(base, 4), 'jaccard_nula_kmeans_permutado': round(null_value, 4),
           'jaccard_azar_en_datos_permutados': round(null_base, 4), 'k': K, 'semillas': SEEDS,
           'muestra_metricas_internas': N_EVAL}
    (OUT / 'comparacion_clasicos.json').write_text(json.dumps({'referencias': ref, 'modelos': rows}, ensure_ascii=False, indent=2), encoding='utf-8')


KINDS = [('AE_compacto', 'Autoencoder compacto + K-Means'), ('AE_profundo', 'Autoencoder profundo + K-Means'),
         ('VAE', 'Autoencoder variacional + K-Means')]
RUNS = ROOT / 'results/fase3/redes'


def train_network(kind, seed, max_epochs=150, patience=8):
    """Entrena una red con los 57.853 juegos y parada temprana; guarda etiquetas de prueba e historial.

    Cada combinación (red, semilla) queda en results/fase3/redes/ para poder retomar la ejecución.
    """
    import torch
    from src.experiment import AE
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    Xtr, Xva, Xte = load()
    torch.set_num_threads(2)

    def loss_fn(x, out, mu, lv):
        bce = nn.functional.binary_cross_entropy(out, x, reduction='mean')
        if lv is None:
            return bce
        return bce + .001 * (-.5 * (1 + lv - mu.square() - lv.exp()).sum(1).mean())

    torch.manual_seed(seed)
    net = AE(Xtr.shape[1], kind)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(torch.as_tensor(Xtr)), batch_size=512, shuffle=True, generator=gen)
    xv = torch.as_tensor(Xva)
    best, best_state, wait, hist = np.inf, None, 0, []
    t0 = time.perf_counter()
    for epoch in range(max_epochs):
        net.train(); tot = 0.
        for (x,) in loader:
            opt.zero_grad(); out, mu, lv = net(x); loss = loss_fn(x, out, mu, lv); loss.backward(); opt.step()
            tot += float(loss.detach()) * len(x)
        net.eval()
        with torch.no_grad():
            out, mu, lv = net(xv); val = float(loss_fn(xv, out, mu, lv))
        hist.append({'epoch': epoch + 1, 'train_loss': tot / len(Xtr), 'val_loss': val})
        if val < best - 1e-4:
            best, wait = val, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:   # parada temprana: 8 épocas sin mejorar en validación
                break
    net.load_state_dict(best_state)
    Ztr, Zte = net.embedding(Xtr), net.embedding(Xte)
    km = KMeans(K, n_init=10, random_state=seed).fit(Ztr)
    secs = time.perf_counter() - t0
    RUNS.mkdir(parents=True, exist_ok=True)
    labels = km.predict(Zte)
    eval_idx = np.random.default_rng(42).choice(len(Xte), N_EVAL, replace=False)
    lat_sil = float(silhouette_score(Zte[eval_idx], labels[eval_idx]))
    np.savez_compressed(RUNS / f'{kind}_{seed}.npz', labels=labels)
    (RUNS / f'{kind}_{seed}.json').write_text(json.dumps({'segundos': secs, 'silueta_latente': lat_sil, 'historial': hist}), encoding='utf-8')
    if seed == SEEDS[0]:
        torch.save({'kind': kind, 'n_features': Xtr.shape[1], 'state_dict': net.state_dict()}, ROOT / f'artifacts/{kind}_fase3.pt')
    print(kind, seed, 'épocas', len(hist), 'mejor val', round(best, 4), 'seg', round(secs, 1))


def run_networks():
    """Entrena lo que falte y resume las tres redes con las mismas métricas que los modelos clásicos."""
    for kind, _ in KINDS:
        for s in SEEDS:
            if not (RUNS / f'{kind}_{s}.npz').exists():
                train_network(kind, s)
    Xtr, Xva, Xte = load()
    rng, base, eval_idx, D_eval = common(Xte)
    null_value = json.loads((OUT / 'comparacion_clasicos.json').read_text(encoding='utf-8'))['referencias']['jaccard_nula_kmeans_permutado']
    rows, histories = [], {}
    for kind, label in KINDS:
        labs = [np.load(RUNS / f'{kind}_{s}.npz')['labels'] for s in SEEDS]
        info = [json.loads((RUNS / f'{kind}_{s}.json').read_text(encoding='utf-8')) for s in SEEDS]
        hist0 = info[0]['historial']
        histories[kind] = hist0
        best_epoch = int(np.argmin([h['val_loss'] for h in hist0])) + 1
        rows.append(metrics(label, labs, Xte, D_eval, eval_idx, rng, base, null_value,
                            float(np.mean([i['segundos'] for i in info])), len(Xtr),
                            {'epocas_entrenadas': [len(i['historial']) for i in info], 'mejor_epoca': best_epoch,
                             'perdida_val_mejor': round(min(h['val_loss'] for h in hist0), 4),
                             'perdida_train_en_mejor': round(hist0[best_epoch - 1]['train_loss'], 4),
                             'silueta_latente': round(info[0]['silueta_latente'], 4)}))
    (OUT / 'comparacion_redes.json').write_text(json.dumps({'modelos': rows, 'historial': histories,
                                                            'config': {'max_epocas': 150, 'paciencia': 8,
                                                                       'lote': 512, 'tasa_aprendizaje': 1e-3}},
                                                           ensure_ascii=False, indent=2), encoding='utf-8')


def figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    c = json.loads((OUT / 'comparacion_clasicos.json').read_text(encoding='utf-8'))
    r = json.loads((OUT / 'comparacion_redes.json').read_text(encoding='utf-8'))
    rows = c['modelos'] + r['modelos']
    ref = c['referencias']
    fig_dir = ROOT / 'results/figures'
    names = [x['modelo'] for x in rows][::-1]
    vals = [x['jaccard_intra'] for x in rows][::-1]
    colors = ['#1f6f8b' if 'Autoencoder' not in n else '#c26a2b' for n in names]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.barh(names, vals, color=colors)
    ax.axvline(ref['jaccard_pares_azar'], ls=':', color='gray', label=f"Pares al azar ({ref['jaccard_pares_azar']:.3f})")
    ax.axvline(ref['jaccard_nula_kmeans_permutado'], ls='--', color='black', label=f"Referencia nula ({ref['jaccard_nula_kmeans_permutado']:.3f})")
    for y, v in enumerate(vals):
        ax.text(v + .002, y, f'{v:.3f}', va='center', fontsize=8)
    ax.set_xlabel('Jaccard medio dentro del grupo (conjunto de prueba)')
    ax.set_xlim(0, max(vals) + .04)
    ax.legend(fontsize=8, loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)
    fig.tight_layout(); fig.savefig(fig_dir / '16_comparacion_fase3.png', dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for kind, h in r['historial'].items():
        ax.plot([x['epoch'] for x in h], [x['val_loss'] for x in h], label=f'{kind} (validación)')
        ax.plot([x['epoch'] for x in h], [x['train_loss'] for x in h], ls=':', alpha=.7, label=f'{kind} (entrenamiento)')
    ax.set_xlabel('Época'); ax.set_ylabel('Pérdida (BCE; + KL en VAE)'); ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(fig_dir / '17_convergencia_fase3.png', dpi=180); plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--parte', choices=['clasicos', 'red', 'redes', 'figuras'], required=True)
    ap.add_argument('--tipo', choices=[k for k, _ in KINDS])
    ap.add_argument('--semilla', type=int)
    a = ap.parse_args()
    if a.parte == 'red':          # una sola red y semilla (útil para entrenar por partes)
        train_network(a.tipo, a.semilla)
    else:
        {'clasicos': run_classics, 'redes': run_networks, 'figuras': figures}[a.parte]()
