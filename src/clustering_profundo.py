"""Fase 4: dos arquitecturas de agrupamiento profundo distintas de los autoencoders de la fase 3.

Los tres autoencoders de la fase 3 se entrenan para reconstruir (o generar) los tags y solo después
se agrupa con K-Means. Aquí el agrupamiento es parte del entrenamiento:

  * IDEC (agrupamiento profundo con objetivo de asignación; Xie et al., 2016; Guo et al., 2017).
    Un codificador con una capa de agrupamiento: k centros entrenables y una asignación blanda con
    kernel t de Student. La pérdida combina la reconstrucción de los tags con la divergencia KL entre
    la asignación y una versión más definida de ella misma.
  * CC (agrupamiento contrastivo; Li et al., 2021). No tiene decodificador ni K-Means: la red ve dos
    versiones del mismo juego con tags quitados al azar y aprende a darles la misma tipología. La
    salida es directamente un softmax de k grupos.

Mismas condiciones que la comparación de la fase 3: 57.853 juegos de entrenamiento, tres semillas,
k = 12 y la misma tabla de métricas en prueba. La entrada es TF-IDF normalizado, como quedó propuesto.
Los hiperparámetros se eligen solo con validación.

Criterio definido en la fase 3 antes de medir: superar a K-Means TF-IDF en Jaccard con el mismo k y
mantener el ARI entre semillas sobre 0,75.

Uso:
    python -m src.clustering_profundo --parte ajuste      # hiperparámetros con validación (semilla 42)
    python -m src.clustering_profundo --parte entrenar    # tres semillas con la configuración elegida
    python -m src.clustering_profundo --parte resumen     # métricas de prueba, tabla y figuras
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import silhouette_score

from src.comparacion_fase3 import K, N_EVAL, SEEDS, common, load, metrics
from src.jaccard_utils import intra_jaccard

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/fase4'
RUNS = OUT / 'redes'
BATCH, LR = 512, 1e-3
GRID = {'IDEC': [{'gamma': .1}, {'gamma': 1.}], 'CC': [{'quitar': .2}, {'quitar': .4}]}
LABELS = {'IDEC': 'IDEC (asignación)', 'CC': 'CC (contrastivo)'}


def tfidf(Xtr, *others):
    tf = TfidfTransformer(norm='l2').fit(Xtr)
    return [tf.transform(X).toarray().astype(np.float32) for X in (Xtr, *others)], tf.idf_.astype(np.float32)


def batches(n, gen, torch):
    perm = torch.randperm(n, generator=gen)
    for i in range(0, n - BATCH + 1, BATCH):
        yield perm[i:i + BATCH]


# ---------------------------------------------------------------- IDEC
def build_idec(p, k, latent=16):
    import torch
    from torch import nn

    class IDEC(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(nn.Linear(p, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, latent))
            self.decoder = nn.Sequential(nn.Linear(latent, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, p))
            self.centers = nn.Parameter(torch.zeros(k, latent))

        def q(self, z):   # asignación blanda: kernel t de Student con un grado de libertad
            d = ((z[:, None, :] - self.centers[None, :, :]) ** 2).sum(2)
            q = 1.0 / (1.0 + d)
            return q / q.sum(1, keepdim=True)
    return IDEC()


def train_idec(seed, gamma, k=K, pre_epochs=60, epochs=60, tol=.001, patience=8):
    import torch
    from torch import nn
    torch.manual_seed(seed); torch.set_num_threads(2)
    Xtr, Xva, Xte = load()
    (Ttr, Tva, Tte), _ = tfidf(Xtr, Xva, Xte)
    T, V, E = map(torch.as_tensor, (Ttr, Tva, Tte))
    B, BV = torch.as_tensor(Xtr), torch.as_tensor(Xva)
    bce = nn.functional.binary_cross_entropy_with_logits
    net, gen, hist = build_idec(T.shape[1], k), torch.Generator().manual_seed(seed), []
    t0 = time.perf_counter()
    # 1) preentrenamiento como autoencoder, con parada temprana en validación
    opt = torch.optim.Adam([*net.encoder.parameters(), *net.decoder.parameters()], lr=LR)
    best, state, wait = np.inf, None, 0
    for ep in range(pre_epochs):
        tot = n = 0
        for ix in batches(len(T), gen, torch):
            opt.zero_grad(); loss = bce(net.decoder(net.encoder(T[ix])), B[ix]); loss.backward(); opt.step()
            tot += float(loss.detach()) * len(ix); n += len(ix)
        with torch.no_grad():
            val = float(bce(net.decoder(net.encoder(V)), BV))
        hist.append({'etapa': 'preentrenamiento', 'epoch': len(hist) + 1, 'train_rec': tot / n, 'val_rec': val})
        if val < best - 1e-4:
            best, wait, state = val, 0, {a: b.clone() for a, b in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(state)
    # 2) centros iniciales con K-Means en el espacio latente y entrenamiento conjunto
    with torch.no_grad():
        Z = net.encoder(T).numpy()
        km = KMeans(k, n_init=10, random_state=seed).fit(Z)
        net.centers.copy_(torch.as_tensor(km.cluster_centers_))
        init_val = net.q(net.encoder(V)).argmax(1).numpy()
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    prev = km.labels_
    for ep in range(epochs):
        with torch.no_grad():                      # objetivo P: asignación reforzada, una vez por época
            Q = net.q(net.encoder(T)); W = Q ** 2 / Q.sum(0); P = W / W.sum(1, keepdim=True)
            now = Q.argmax(1).numpy()
        change = float((now != prev).mean()); prev = now
        if ep and change < tol:                    # converge cuando menos del 0,1 % cambia de grupo
            break
        rec = kl = n = 0
        for ix in batches(len(T), gen, torch):
            opt.zero_grad(); z = net.encoder(T[ix]); q = net.q(z)
            l_rec = bce(net.decoder(z), B[ix])
            l_kl = (P[ix] * (P[ix].clamp_min(1e-9).log() - q.clamp_min(1e-9).log())).sum(1).mean()
            (l_rec + gamma * l_kl).backward(); opt.step()
            rec += float(l_rec.detach()) * len(ix); kl += float(l_kl.detach()) * len(ix); n += len(ix)
        with torch.no_grad():
            zv = net.encoder(V); qv = net.q(zv); wv = qv ** 2 / qv.sum(0); pv = wv / wv.sum(1, keepdim=True)
            vkl = float((pv * (pv.clamp_min(1e-9).log() - qv.clamp_min(1e-9).log())).sum(1).mean())
            vrec = float(bce(net.decoder(zv), BV))
        hist.append({'etapa': 'conjunto', 'epoch': len(hist) + 1, 'train_rec': rec / n, 'val_rec': vrec,
                     'train_kl': kl / n, 'val_kl': vkl, 'cambio': change})
    secs = time.perf_counter() - t0
    with torch.no_grad():
        ze = net.encoder(E)
        out = {'val': net.q(net.encoder(V)).argmax(1).numpy(), 'test': net.q(ze).argmax(1).numpy(),
               'latente': ze.numpy(), 'val_inicial': init_val}
    return net, out, hist, secs


# ---------------------------------------------------------------- CC
def build_cc(p, k):
    from torch import nn

    class CC(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(nn.Linear(p, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU())
            self.instance = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 64))
            self.cluster = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, k), nn.Softmax(1))
    return CC()


def ntxent(a, b, t, torch):
    """Pérdida contrastiva: cada fila de a debe parecerse a su par en b más que a cualquier otra."""
    z = torch.nn.functional.normalize(torch.cat([a, b]), dim=1)
    s = z @ z.T / t
    s.fill_diagonal_(-1e9)
    n = len(a)
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(n)])
    return torch.nn.functional.cross_entropy(s, target)


def train_cc(seed, quitar, k=K, max_epochs=80, patience=8):
    import torch
    torch.manual_seed(seed); torch.set_num_threads(2)
    Xtr, Xva, Xte = load()
    (Ttr, Tva, Tte), idf = tfidf(Xtr, Xva, Xte)
    B, BV, IDF = torch.as_tensor(Xtr), torch.as_tensor(Xva), torch.as_tensor(idf)
    net, gen, hist = build_cc(B.shape[1], k), torch.Generator().manual_seed(seed), []

    def view(x, g):   # vista aumentada: quita una fracción de los tags y vuelve a normalizar
        v = x * (torch.rand(x.shape, generator=g) > quitar) * IDF
        return v / v.norm(dim=1, keepdim=True).clamp_min(1e-6)

    def loss_fn(x, g):
        ha, hb = net.encoder(view(x, g)), net.encoder(view(x, g))
        ca, cb = net.cluster(ha), net.cluster(hb)
        ent = sum((p * p.clamp_min(1e-9).log()).sum() for p in (ca.mean(0), cb.mean(0)))  # evita que todo caiga en un grupo
        return ntxent(net.instance(ha), net.instance(hb), .5, torch), ntxent(ca.T, cb.T, 1., torch) + ent

    opt = torch.optim.Adam(net.parameters(), lr=LR)
    best, state, wait = np.inf, None, 0
    t0 = time.perf_counter()
    for ep in range(max_epochs):
        net.train(); tot = n = 0
        for ix in batches(len(B), gen, torch):
            opt.zero_grad(); li, lc = loss_fn(B[ix], gen); loss = li + lc; loss.backward(); opt.step()
            tot += float(loss.detach()); n += 1
        net.eval(); gv = torch.Generator().manual_seed(0)      # mismas vistas de validación en cada época
        with torch.no_grad():
            vals = [sum(map(float, loss_fn(BV[i:i + BATCH], gv))) for i in range(0, len(BV) - BATCH + 1, BATCH)]
        val = float(np.mean(vals))
        hist.append({'etapa': 'conjunto', 'epoch': ep + 1, 'train_loss': tot / n, 'val_loss': val})
        if val < best - 1e-3:
            best, wait, state = val, 0, {a: b.clone() for a, b in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(state); net.eval()
    secs = time.perf_counter() - t0
    with torch.no_grad():
        he = net.encoder(torch.as_tensor(Tte))
        out = {'val': net.cluster(net.encoder(torch.as_tensor(Tva))).argmax(1).numpy(),
               'test': net.cluster(he).argmax(1).numpy(), 'latente': he.numpy()}
    return net, out, hist, secs


TRAIN = {'IDEC': train_idec, 'CC': train_cc}


def val_jaccard(lab):
    Xva = load()[1]
    w, _, sizes = intra_jaccard(Xva, lab, np.random.default_rng(42))
    return round(w, 4), len(sizes)


def ajuste():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for kind, grid in GRID.items():
        rows = []
        for cfg in grid:
            _, out, hist, secs = TRAIN[kind](42, **cfg)
            w, g = val_jaccard(out['val'])
            rows.append({**cfg, 'jaccard_val': w, 'grupos': g, 'epocas': len(hist), 'segundos': round(secs, 1)})
            print(kind, rows[-1], flush=True)
        best = max(rows, key=lambda r: r['jaccard_val'])
        res[kind] = {'pruebas': rows, 'elegido': {a: best[a] for a in grid[0]}}
    (OUT / 'ajuste_redes.json').write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding='utf-8')


def entrenar(k=K):
    import torch
    RUNS.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((OUT / 'ajuste_redes.json').read_text(encoding='utf-8'))
    eval_idx = np.random.default_rng(42).choice(12399, N_EVAL, replace=False)
    for kind in TRAIN:
        for s in SEEDS:
            f = RUNS / f'{kind}_k{k}_{s}'
            if f.with_suffix('.json').exists():
                continue
            net, out, hist, secs = TRAIN[kind](s, k=k, **cfg[kind]['elegido'])
            np.savez_compressed(f.with_suffix('.npz'), labels=out['test'].astype(np.int8))
            info = {'segundos': secs, 'historial': hist, 'jaccard_val': val_jaccard(out['val'])[0],
                    'silueta_latente': float(silhouette_score(out['latente'][eval_idx], out['test'][eval_idx]))}
            if 'val_inicial' in out:   # misma red antes de afinar los centros: mide cuánto aporta el objetivo de asignación
                info['jaccard_val_antes_de_afinar'] = val_jaccard(out['val_inicial'])[0]
            f.with_suffix('.json').write_text(json.dumps(info), encoding='utf-8')
            if s == SEEDS[0] and k == K:
                torch.save({'kind': kind, 'state_dict': net.state_dict()}, ROOT / f'artifacts/{kind}_fase4.pt')
            print(kind, k, s, 'épocas', len(hist), 'jaccard val', info['jaccard_val'], info.get('jaccard_val_antes_de_afinar'), round(secs, 1), flush=True)


def resumen():
    Xtr, _, Xte = load()
    rng, base, eval_idx, D = common(Xte)
    clasicos = json.loads((ROOT / 'results/fase3/comparacion_clasicos.json').read_text(encoding='utf-8'))
    nula = clasicos['referencias']['jaccard_nula_kmeans_permutado']
    ref = next(r for r in clasicos['modelos'] if 'TF-IDF' in r['modelo'])
    rows, hists = [], {}
    for kind, name in LABELS.items():
        labs = [np.load(RUNS / f'{kind}_k{K}_{s}.npz')['labels'].astype(int) for s in SEEDS]
        info = [json.loads((RUNS / f'{kind}_k{K}_{s}.json').read_text(encoding='utf-8')) for s in SEEDS]
        hists[kind] = info[0]['historial']
        extra = {'epocas_entrenadas': [len(i['historial']) for i in info], 'silueta_latente': round(info[0]['silueta_latente'], 4),
                 'jaccard_test_por_semilla': [round(intra_jaccard(Xte, l, np.random.default_rng(42))[0], 4) for l in labs],
                 'jaccard_val_por_semilla': [i['jaccard_val'] for i in info]}
        if 'jaccard_val_antes_de_afinar' in info[0]:
            extra['jaccard_val_antes_de_afinar'] = [i['jaccard_val_antes_de_afinar'] for i in info]
        r = metrics(name, labs, Xte, D, eval_idx, rng, base, nula, float(np.mean([i['segundos'] for i in info])), len(Xtr), extra)
        r['supera_kmeans_tfidf'] = r['jaccard_intra'] > ref['jaccard_intra']
        r['cumple_ari'] = r['ari_semillas_media'] >= .75
        r['acepta'] = r['supera_kmeans_tfidf'] and r['cumple_ari']
        rows.append(r)
    (OUT / 'comparacion_profundo.json').write_text(json.dumps(
        {'criterio': {'jaccard_kmeans_tfidf': ref['jaccard_intra'], 'ari_minimo': .75}, 'modelos': rows, 'historial': hists},
        ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--parte', choices=['ajuste', 'entrenar', 'resumen'], required=True)
    ap.add_argument('--k', type=int, default=K)
    a = ap.parse_args()
    entrenar(a.k) if a.parte == 'entrenar' else {'ajuste': ajuste, 'resumen': resumen}[a.parte]()
