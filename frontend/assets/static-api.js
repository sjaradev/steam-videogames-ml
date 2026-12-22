// Versión estática de la API para GitHub Pages.
// Responde las mismas rutas que api/main.py y api/catalog.py usando los JSON generados por
// src/build_static.py. La clasificación y su explicación replican src/tipologia.py.

const DATA = 'data/';
let state = null;

class ApiError extends Error {}
const fail = message => { throw new ApiError(message); };

function normalizeName(value) {
  const plain = String(value).normalize('NFKD').toLowerCase().replace(/\p{M}/gu, '');
  return plain.replace(/[^\p{L}\p{N}_\s]/gu, ' ').split(/\s+/).filter(Boolean).join(' ');
}

async function load() {
  if (state) return state;
  const [catalog, model, profiles] = await Promise.all(
    ['catalogo.json', 'modelo.json', 'perfiles.json'].map(file => fetch(DATA + file).then(r => {
      if (!r.ok) throw new ApiError('No se pudieron cargar los datos del sitio.');
      return r.json();
    })));
  const c = catalog.cols;
  const n = c.appid.length;
  const vocabIndex = new Map(model.vocab.map((tag, i) => [tag, i]));
  const tagToVocab = catalog.tags.map(tag => vocabIndex.has(tag) ? vocabIndex.get(tag) : -1);
  const words = Math.ceil(model.vocab.length / 32);
  const bits = new Uint32Array(n * words);
  const counts = new Uint16Array(n);
  const rowsById = new Map();
  const search = new Array(n);
  for (let r = 0; r < n; r++) {
    rowsById.set(c.appid[r], r);
    search[r] = normalizeName(c.name[r]);
    const seen = new Set();
    for (const t of c.tags[r]) {
      const v = tagToVocab[t];
      if (v >= 0 && !seen.has(v)) { seen.add(v); bits[r * words + (v >> 5)] |= 1 << (v & 31); counts[r]++; }
    }
  }
  const centers = model.centers;
  const centerSq = centers.map(row => row.reduce((s, v) => s + v * v, 0));
  const centerNorm = centerSq.map(Math.sqrt);
  state = {catalog, model, profiles, c, n, words, bits, counts, rowsById, search, vocabIndex, centerSq, centerNorm};
  return state;
}

function popcount(x) {
  x -= (x >>> 1) & 0x55555555;
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  return (((x + (x >>> 4)) & 0x0F0F0F0F) * 0x01010101) >>> 24;
}

function shared(s, a, b) {
  let total = 0;
  for (let w = 0; w < s.words; w++) total += popcount(s.bits[a * s.words + w] & s.bits[b * s.words + w]);
  return total;
}

function sharedTags(s, a, b) {
  const out = [];
  for (let v = 0; v < s.model.vocab.length; v++) {
    const w = v >> 5, m = 1 << (v & 31);
    if ((s.bits[a * s.words + w] & m) && (s.bits[b * s.words + w] & m)) out.push(s.model.vocab[v]);
  }
  return out;
}

function similarity(s, a, b, metric) {
  const inter = shared(s, a, b);
  const den = metric === 'jaccard' ? s.counts[a] + s.counts[b] - inter : Math.sqrt(s.counts[a] * s.counts[b]);
  return den > 0 ? inter / den : NaN;
}

function ratio(s, r) {
  const total = s.c.reviews[r], pos = s.c.positive[r];
  return total > 0 && pos != null && pos >= 0 && pos <= total ? pos / total : null;
}

function game(s, r, compact = false) {
  const c = s.c;
  const item = {
    appid: c.appid[r], name: c.name[r], cluster: c.cluster[r], adult_content: Boolean(c.adult[r]),
    is_free: Boolean(c.free[r]), total_reviews: c.reviews[r], genres: c.genres[r].map(g => s.catalog.genres[g]),
    release_year: c.year[r], final_price: c.price[r],
    currency: c.currency[r] >= 0 ? s.catalog.currencies[c.currency[r]] : null,
    positive_reviews: c.positive[r], positive_ratio: ratio(s, r),
  };
  if (!compact) item.tags = c.tags[r].map(t => s.catalog.tags[t]);
  return item;
}

function rowOf(s, appid, hideAdult) {
  const r = s.rowsById.get(Number(appid));
  if (r === undefined || (hideAdult && s.c.adult[r])) fail('Juego no disponible con los filtros actuales.');
  return r;
}

const flag = (value, fallback) => value == null || value === '' ? fallback : String(value) !== 'false';
const relevance = (name, q) => name === q ? 0 : name.startsWith(q) ? 1 : name.includes(q) ? 2 : 3;

function matches(name, q) {
  if (!q) return false;
  return q.split(' ').every(word => name.includes(word));
}

function compareValues(a, b) {
  if (a == null && b == null) return 0;
  if (a == null) return 1;   // na_position='last'
  if (b == null) return -1;
  return a < b ? -1 : a > b ? 1 : 0;
}

function searchGames(s, p, asRows = false) {
  const get = key => p.get(key);
  if (get('query') != null) {
    const q = normalizeName(get('query'));
    const limit = Number(get('limit') ?? 20), offset = Number(get('offset') ?? 0);
    const hide = flag(get('hide_adult'), false);
    let rows = [];
    for (let r = 0; r < s.n; r++) if (matches(s.search[r], q) && !(hide && s.c.adult[r])) rows.push(r);
    rows.sort((a, b) => relevance(s.search[a], q) - relevance(s.search[b], q)
      || (s.c.reviews[b] ?? -1) - (s.c.reviews[a] ?? -1) || s.c.name[a].localeCompare(s.c.name[b]) || s.c.appid[a] - s.c.appid[b]);
    const page = rows.slice(Math.min(offset, rows.length), offset + limit);
    return {matches: rows.length, results: page.map(r => ({appid: s.c.appid[r], name: s.c.name[r], cluster: s.c.cluster[r],
      total_reviews: s.c.reviews[r], is_free: Boolean(s.c.free[r]), adult_content: Boolean(s.c.adult[r])})),
      has_more: offset + limit < rows.length};
  }
  const num = key => get(key) == null || get(key) === '' ? null : Number(get(key));
  const yearMin = num('year_min'), yearMax = num('year_max'), priceMin = num('price_min'), priceMax = num('price_max');
  if (yearMin != null && yearMax != null && yearMin > yearMax) fail('El mínimo debe ser menor o igual que el máximo.');
  if (priceMin != null && priceMax != null && priceMin > priceMax) fail('El mínimo debe ser menor o igual que el máximo.');
  const sort = get('sort') || 'relevance', order = get('order') || 'asc';
  const currency = get('currency') ? get('currency').toUpperCase() : null;
  if ((priceMin != null || priceMax != null || sort === 'price') && !currency) fail('Selecciona una moneda para filtrar u ordenar por precio.');
  const genre = get('genre') || null;
  const cluster = num('cluster_id');
  if (genre != null && !s.catalog.genres.includes(genre)) fail('Valor desconocido para genres.');
  if (cluster != null && !s.catalog.clusters.includes(cluster)) fail('Valor desconocido para clusters.');
  if (currency != null && !s.catalog.currencies.includes(currency)) fail('Valor desconocido para currencies.');
  const tagIndex = new Map(s.catalog.tags.map((t, i) => [t, i]));
  const include = p.getAll('include_tags'), exclude = p.getAll('exclude_tags');
  if ([...include, ...exclude].some(t => !tagIndex.has(t))) fail('Alguna etiqueta del filtro no está en el catálogo.');
  const inc = include.map(t => tagIndex.get(t)), exc = exclude.map(t => tagIndex.get(t));
  const genreIx = genre != null ? s.catalog.genres.indexOf(genre) : -1;
  const curIx = currency != null ? s.catalog.currencies.indexOf(currency) : -1;
  const term = normalizeName(get('q') || '');
  const hide = flag(get('hide_adult'), true);
  const free = get('is_free') == null || get('is_free') === '' ? null : get('is_free') === 'true';
  const minRatio = num('min_positive_ratio');
  const c = s.c;
  const rows = [];
  for (let r = 0; r < s.n; r++) {
    if (term && !matches(s.search[r], term)) continue;
    if (hide && c.adult[r]) continue;
    if (cluster != null && c.cluster[r] !== cluster) continue;
    if (curIx >= 0 && c.currency[r] !== curIx) continue;
    if (free != null && Boolean(c.free[r]) !== free) continue;
    const y = c.year[r], pr = c.price[r];
    if (yearMin != null && !(y != null && y >= yearMin)) continue;
    if (yearMax != null && !(y != null && y <= yearMax)) continue;
    if (priceMin != null && !(pr != null && pr >= priceMin)) continue;
    if (priceMax != null && !(pr != null && pr <= priceMax)) continue;
    if (minRatio != null) { const q = ratio(s, r); if (!(q != null && q >= minRatio)) continue; }
    if (genreIx >= 0 && !c.genres[r].includes(genreIx)) continue;
    if (inc.length || exc.length) {
      const tags = new Set(c.tags[r]);
      if (!inc.every(t => tags.has(t)) || exc.some(t => tags.has(t))) continue;
    }
    rows.push(r);
  }
  const dir = order === 'asc' ? 1 : -1;
  if (sort === 'relevance' && term) {
    rows.sort((a, b) => dir * (relevance(s.search[a], term) - relevance(s.search[b], term))
      || compareValues(c.reviews[b], c.reviews[a]) || c.appid[a] - c.appid[b]);
  } else if (sort === 'relevance') {
    const revDir = order === 'desc' ? 1 : -1;
    rows.sort((a, b) => (c.reviews[a] == null || c.reviews[b] == null ? compareValues(c.reviews[a], c.reviews[b])
      : revDir * (c.reviews[a] - c.reviews[b])) || c.appid[a] - c.appid[b]);
  } else {
    const value = {name: r => s.search[r], year: r => c.year[r], price: r => c.price[r], reviews: r => ratio(s, r)}[sort];
    rows.sort((a, b) => {
      const va = value(a), vb = value(b);
      if (va == null || vb == null) return compareValues(va, vb) || c.appid[a] - c.appid[b];
      return dir * compareValues(va, vb) || c.appid[a] - c.appid[b];
    });
  }
  if (asRows) return rows;
  const page = Math.max(1, Number(get('page') ?? 1));
  const size = Math.min(100, Math.max(1, Number(get('page_size') ?? 25)));
  const start = Math.min((page - 1) * size, rows.length);
  return {items: rows.slice(start, start + size).map(r => game(s, r)), total: rows.length, page, page_size: size,
    model_version: s.model.model_version_hash};
}

// Mismas columnas que /games/export en el backend.
function exportCsv(s, p) {
  const cell = v => { const t = v == null ? '' : String(v); return /[",\n\r]/.test(t) ? `"${t.replaceAll('"', '""')}"` : t; };
  const lines = [['appid', 'nombre', 'tipologia', 'nombre_tipologia', 'anio', 'precio', 'moneda', 'gratis', 'resenas', 'proporcion_positivas', 'generos', 'tags'].join(',')];
  for (const r of searchGames(s, p, true)) {
    const g = game(s, r);
    lines.push([g.appid, /^[=+\-@\t\r]/.test(g.name) ? `'${g.name}` : g.name, g.cluster + 1, s.model.names[g.cluster], g.release_year,
      g.final_price, g.currency, g.is_free ? 'si' : 'no', g.total_reviews, g.positive_ratio == null ? null : Math.round(g.positive_ratio * 1000) / 1000,
      g.genres.join('; '), g.tags.join('; ')].map(cell).join(','));
  }
  return lines.join('\n') + '\n';
}

function similar(s, appid, p) {
  const hide = flag(p.get('hide_adult'), true);
  const metric = p.get('metric') || 'jaccard', scope = p.get('scope') || 'all';
  const limit = Math.min(100, Number(p.get('limit') ?? 20));
  const ref = rowOf(s, appid, hide);
  if (!s.counts[ref]) fail('El juego de referencia carece de etiquetas del modelo.');
  const scored = [];
  for (let r = 0; r < s.n; r++) {
    if (r === ref || !s.counts[r] || (hide && s.c.adult[r])) continue;
    if (scope === 'same_cluster' && s.c.cluster[r] !== s.c.cluster[ref]) continue;
    scored.push([similarity(s, ref, r, metric), r]);
  }
  scored.sort((a, b) => b[0] - a[0] || s.c.appid[a[1]] - s.c.appid[b[1]]);
  const items = scored.slice(0, limit).map(([score, r]) => ({...game(s, r, true), similarity: score, shared_tags: sharedTags(s, ref, r)}));
  return {reference_appid: Number(appid), metric, scope, model_version: s.model.model_version_hash, items};
}

function compare(s, p) {
  const ids = p.getAll('ids').map(Number);
  const hide = flag(p.get('hide_adult'), true);
  const metric = p.get('metric') || 'jaccard';
  if (ids.length < 2 || ids.length > 3 || new Set(ids).size !== ids.length || Math.min(...ids) <= 0) {
    fail('Selecciona dos o tres identificadores positivos y distintos.');
  }
  const rows = ids.map(id => rowOf(s, id, hide));
  const games = rows.map(r => game(s, r));
  const sets = games.map(g => new Set(g.tags));
  const pairs = [];
  for (let i = 0; i < rows.length; i++) for (let j = i + 1; j < rows.length; j++) {
    const score = similarity(s, rows[i], rows[j], metric);
    pairs.push({appid_a: ids[i], appid_b: ids[j], similarity: Number.isFinite(score) ? score : null,
      same_cluster: games[i].cluster === games[j].cluster, shared_tags: sharedTags(s, rows[i], rows[j])});
  }
  const common = [...sets[0]].filter(t => sets.every(set => set.has(t))).sort();
  const unique = {};
  ids.forEach((id, i) => { unique[id] = [...sets[i]].filter(t => sets.every((set, j) => j === i || !set.has(t))).sort(); });
  return {games, metric, common_tags: common, unique_tags_by_game: unique, pairwise_similarity: pairs,
    model_version: s.model.model_version_hash};
}

function mapPoints(s, p) {
  const hide = flag(p.get('hide_adult'), true);
  const cluster = p.get('cluster_id') == null || p.get('cluster_id') === '' ? null : Number(p.get('cluster_id'));
  const limit = Math.min(5000, Number(p.get('limit') ?? 2500));
  if (cluster != null && !s.catalog.clusters.includes(cluster)) fail('Tipología desconocida.');
  const rows = s.c.map_order.filter(r => !(hide && s.c.adult[r]) && (cluster == null || s.c.cluster[r] === cluster));
  let chosen = rows;
  if (rows.length > limit) {
    const sizes = new Map();
    for (const r of rows) sizes.set(s.c.cluster[r], (sizes.get(s.c.cluster[r]) || 0) + 1);
    const keys = [...sizes.keys()].sort((a, b) => a - b);
    const quota = new Map(keys.map(k => [k, sizes.get(k) * (limit / rows.length)]));
    const alloc = new Map(keys.map(k => [k, Math.floor(quota.get(k))]));
    let rest = limit - [...alloc.values()].reduce((a, b) => a + b, 0);
    const byFraction = [...keys].sort((a, b) => (quota.get(b) - alloc.get(b)) - (quota.get(a) - alloc.get(a)) || keys.indexOf(a) - keys.indexOf(b));
    for (const k of byFraction) { if (rest-- <= 0) break; alloc.set(k, alloc.get(k) + 1); }
    const seen = new Map();
    chosen = rows.filter(r => {
      const k = s.c.cluster[r];
      const count = seen.get(k) || 0;
      seen.set(k, count + 1);
      return count < alloc.get(k);
    });
  }
  return {projection: 'PCA', model_version: s.model.model_version_hash, total_matching: rows.length,
    sample_size: chosen.length, points: chosen.map(r => point(s, r))};
}

const point = (s, r) => ({appid: s.c.appid[r], name: s.c.name[r], cluster_id: s.c.cluster[r], x: s.c.x[r], y: s.c.y[r]});

// ---- Modelo: misma regla y explicación que src/tipologia.py
function explainVector(s, x) {
  const m = s.model;
  const t = x.map((v, i) => v * m.idf[i]);
  const norm = Math.hypot(...t);
  const xhat = t.map(v => norm > 0 ? v / norm : 0);
  const score = m.centers.map((c, k) => 2 * c.reduce((acc, v, i) => acc + v * xhat[i], 0) - s.centerSq[k]);
  const order = score.map((v, k) => [v, k]).sort((a, b) => b[0] - a[0]).map(v => v[1]);
  const [b, a] = order;
  const dist = score.map(v => Math.sqrt(Math.max(1 - v, 0)));
  const contributions = [];
  xhat.forEach((v, i) => { if (v > 0) contributions.push({tag: m.vocab[i], aporte: Math.round(2 * v * (m.centers[b][i] - m.centers[a][i]) * 1e5) / 1e5}); });
  contributions.sort((p, q) => Math.abs(q.aporte) - Math.abs(p.aporte));
  const cosine = k => m.centers[k].reduce((acc, v, i) => acc + v * xhat[i], 0) / s.centerNorm[k];
  return {
    cluster: b, name: m.names[b], second_cluster: a, second_name: m.names[a], distance_to_centroid: dist[b],
    margin: dist[a] - dist[b], ambiguous: dist[a] - dist[b] < m.ambiguity_threshold, contributions: contributions.slice(0, 8),
    alternatives: order.slice(0, 3).map(k => ({cluster: k, nombre: m.names[k], distancia: Math.round(dist[k] * 1e4) / 1e4,
      similitud_coseno: Math.round(cosine(k) * 1e4) / 1e4})),
    model_version: m.version,
  };
}

function monitorLog() {
  try { return JSON.parse(localStorage.getItem('steam-monitor') || '[]'); } catch { return []; }
}

function predict(s, body) {
  const tags = JSON.parse(body || '{}').tags || [];
  if (!Array.isArray(tags) || tags.length < 1 || tags.length > 20) fail('Selecciona entre 1 y 20 etiquetas.');
  const bad = tags.filter(t => !s.vocabIndex.has(t));
  if (bad.length) fail(`Tags desconocidos o no incluidos en vocabulario: ${bad.join(', ')}`);
  const t0 = performance.now();
  const x = new Array(s.model.vocab.length).fill(0);
  for (const t of tags) x[s.vocabIndex.get(t)] = 1;
  const e = explainVector(s, x);
  const ms = Math.round((performance.now() - t0) * 1000) / 1000;
  const profile = s.profiles.find(p => p.id === e.cluster);
  const log = monitorLog();
  log.push({c: e.cluster, ms, d: e.distance_to_centroid, a: e.ambiguous ? 1 : 0});
  try { localStorage.setItem('steam-monitor', JSON.stringify(log.slice(-1000))); } catch { /* monitoreo solo en memoria */ }
  return {...e, latency_ms: ms, cluster_top_tags: (profile?.tags || []).slice(0, 5).map(t => ({tag: t.tag, cluster_frequency: t.frequency_in_cluster})),
    warning: 'Los aportes explican la decisión del modelo frente al segundo grupo más cercano; no son causas.'};
}

function explainGame(s, appid, p) {
  const r = rowOf(s, appid, flag(p.get('hide_adult'), true));
  if (!s.counts[r]) fail('El juego no tiene tags del vocabulario del modelo.');
  const x = new Array(s.model.vocab.length).fill(0);
  for (let v = 0; v < x.length; v++) if (s.bits[r * s.words + (v >> 5)] & (1 << (v & 31))) x[v] = 1;
  return {appid: Number(appid), ...explainVector(s, x)};
}

function monitor(s) {
  const log = monitorLog();
  const out = {calls: log.length, counts: {}, mean_latency_ms: null, p95_latency_ms: null, ambiguous_pct: null,
    mean_distance: null, psi_clusters: null, psi_status: 'Se calcula con al menos 50 clasificaciones.',
    model_version: s.model.version, scope: 'navegador'};
  if (!log.length) return out;
  for (const item of log) out.counts[item.c] = (out.counts[item.c] || 0) + 1;
  const lat = log.map(i => i.ms).sort((a, b) => a - b);
  out.mean_latency_ms = Math.round(lat.reduce((a, b) => a + b, 0) / lat.length * 1000) / 1000;
  out.p95_latency_ms = lat[Math.min(lat.length - 1, Math.ceil(.95 * lat.length) - 1)];
  out.ambiguous_pct = Math.round(1000 * log.reduce((a, i) => a + i.a, 0) / log.length) / 10;
  out.mean_distance = Math.round(1e4 * log.reduce((a, i) => a + i.d, 0) / log.length) / 1e4;
  if (log.length >= 50) {
    const total = s.profiles.reduce((a, p) => a + p.n_games, 0);
    let psi = 0;
    for (const p of s.profiles) {
      const ref = Math.max(p.n_games / total, 1e-4), now = Math.max((out.counts[p.id] || 0) / log.length, 1e-4);
      psi += (now - ref) * Math.log(now / ref);
    }
    out.psi_clusters = Math.round(psi * 1e4) / 1e4;
    out.psi_status = psi < .1 ? 'estable' : psi < .25 ? 'revisar' : 'alerta: cambio importante';
  }
  return out;
}

export async function handle(path, params = null, options = {}) {
  const s = await load();
  const p = params instanceof URLSearchParams ? params : new URLSearchParams(params || {});
  const parts = path.split('?')[0].split('/').filter(Boolean);
  try {
    if (parts[0] === 'games' && parts.length === 1) return searchGames(s, p);
    if (parts[0] === 'games' && parts[1] === 'export') return exportCsv(s, p);
    if (parts[0] === 'games' && parts[1] === 'facets') {
      return {genres: s.catalog.genres, tags: s.catalog.tags, clusters: s.catalog.clusters, currencies: s.catalog.currencies};
    }
    if (parts[0] === 'games' && parts.length === 2) return game(s, rowOf(s, parts[1], flag(p.get('hide_adult'), true)));
    if (parts[0] === 'games' && parts[2] === 'similar') return similar(s, parts[1], p);
    if (parts[0] === 'compare') return compare(s, p);
    if (parts[0] === 'map' && parts.length === 2) return mapPoints(s, p);
    if (parts[0] === 'map' && parts.length === 3) {
      return {projection: 'PCA', model_version: s.model.model_version_hash, point: point(s, rowOf(s, parts[2], flag(p.get('hide_adult'), true)))};
    }
    if (parts[0] === 'profiles') return s.profiles;
    if (parts[0] === 'tags') return {tags: [...s.model.vocab], count: s.model.vocab.length};
    if (parts[0] === 'predict') return predict(s, options.body);
    if (parts[0] === 'explain') return explainGame(s, parts[1], p);
    if (parts[0] === 'monitor') return monitor(s);
  } catch (error) {
    if (error instanceof ApiError) throw error;
    throw new ApiError('No se pudo completar la solicitud. Revisa los valores e inténtalo nuevamente.');
  }
  throw new ApiError('Ruta no disponible en la versión estática.');
}
