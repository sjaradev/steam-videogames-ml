import {button, download, el, gameLink, group, hideAdult, node, number, option, percent, request, setStatus} from './ui.js';
import {setupMap} from './map.js';

const form = el('search-form');
const map = setupMap();
const filters = {include_tags: new Set(), exclude_tags: new Set()};
const selection = new Map();
const storageKey = 'steam-comparison-ids';
const pageSize = 12;
const filterLabels = {
  q: 'Nombre', genre: 'Género', cluster_id: 'Tipología', is_free: 'Disponibilidad',
  year_min: 'Año desde', year_max: 'Año hasta', positive_percent: 'Reseñas positivas mín.',
  currency: 'Moneda', price_min: 'Precio desde', price_max: 'Precio hasta',
};
const requests = new Map();
let profiles = [];
let catalogTags = new Set();
let currentGame = null;
let view = 'explore';
let page = 1;
let searchTimer;

function cancel(key) {
  requests.get(key)?.abort();
  requests.delete(key);
}

function start(key) {
  cancel(key);
  const controller = new AbortController();
  requests.set(key, controller);
  return controller.signal;
}

function price(game) {
  if (game.final_price != null && game.currency) return `${number(game.final_price)} ${game.currency}`;
  return game.is_free ? 'Gratis' : 'Sin datos';
}

function descriptors(game) {
  return `${group(game.cluster)} · ${game.release_year ?? 'Año sin datos'} · ${price(game)}`;
}

function tagsList(tags) {
  const list = node('div');
  for (const tag of tags) list.append(node('span', tag, 'tag'));
  if (!tags.length) list.textContent = 'Sin etiquetas';
  return list;
}

function comparisonButton(game) {
  const control = button('', () => toggleComparison(game));
  control.dataset.compareId = game.appid;
  updateComparisonButton(control);
  return control;
}

function updateComparisonButton(control) {
  const selected = selection.has(Number(control.dataset.compareId));
  control.textContent = selected ? 'Quitar de la comparación' : 'Añadir a la comparación';
}

function card(game, similar = false) {
  const article = node('article', '', 'card');
  const title = node('h3');
  title.append(gameLink(game));
  const ratio = game.positive_ratio == null ? 'Proporción de reseñas: sin datos' : `${percent(game.positive_ratio)} de reseñas positivas`;
  const reviews = game.total_reviews == null ? 'Total de reseñas: sin datos' : `${number(game.total_reviews)} reseñas`;
  article.append(title, node('p', descriptors(game)), node('p', `${ratio} · ${reviews}`, 'muted'));
  if (similar) {
    article.append(node('p', `Similitud: ${percent(game.similarity)}`),
      node('p', `Etiquetas compartidas: ${game.shared_tags.join(', ') || 'ninguna'}`));
  } else {
    article.append(tagsList(game.tags.slice(0, 4)));
  }
  const actions = node('div', '', 'toolbar');
  actions.append(gameLink(game, 'Ver similares', '/similar'), comparisonButton(game));
  article.append(actions);
  return article;
}

function renderFilterChips() {
  const chips = el('active-filters');
  chips.replaceChildren();
  for (const [name, value] of new FormData(form)) {
    if (!value.trim() || !filterLabels[name]) continue;
    const field = form.elements.namedItem(name);
    const label = field instanceof HTMLSelectElement ? field.selectedOptions[0].textContent : value;
    chips.append(button(`${filterLabels[name]} · ${label} ×`, () => {
      field.value = '';
      search();
    }));
  }
  for (const [name, tags] of Object.entries(filters)) {
    for (const tag of tags) {
      chips.append(button(`${name === 'include_tags' ? 'Incluir' : 'Excluir'} · ${tag} ×`, () => {
        tags.delete(tag);
        search();
      }));
    }
  }
}

function addTag(kind) {
  const input = el(`${kind}-tag`);
  const value = input.value.trim();
  const name = `${kind}_tags`;
  if (!catalogTags.has(value)) {
    setStatus('filter-error', 'Elige una etiqueta de la lista.');
    return;
  }
  if (filters[name].size >= 30 && !filters[name].has(value)) {
    setStatus('filter-error', 'Puedes seleccionar hasta 30 etiquetas de cada tipo.');
    return;
  }
  filters[name].add(value);
  input.value = '';
  search();
}

function searchParams() {
  const params = new URLSearchParams({hide_adult: hideAdult(), page, page_size: pageSize});
  for (const [key, value] of new FormData(form)) {
    if (value.trim()) params.set(key === 'positive_percent' ? 'min_positive_ratio' : key,
      key === 'positive_percent' ? Number(value) / 100 : value.trim());
  }
  for (const [key, tags] of Object.entries(filters)) {
    for (const tag of tags) params.append(key, tag);
  }
  return params;
}

async function exportCsv() {
  const control = el('export-csv');
  control.disabled = true;
  control.textContent = 'Preparando archivo…';
  try {
    const params = searchParams();
    params.delete('page');
    params.delete('page_size');
    download('juegos_steam.csv', await request('/games/export', params));
  } catch (error) {
    setStatus('search-status', error.message);
  } finally {
    control.disabled = false;
    control.textContent = 'Descargar resultados (CSV)';
  }
}

function resetSearchOutput() {
  el('export-csv').hidden = true;
  el('pagination').hidden = true;
  el('search-results').replaceChildren();
}

async function search(nextPage = 1, focusResults = false) {
  clearTimeout(searchTimer);
  const signal = start('search');
  page = nextPage;
  resetSearchOutput();
  renderFilterChips();
  setStatus('filter-error');
  if (!form.checkValidity()) {
    setStatus('search-status', 'Revisa los valores de los filtros.');
    return;
  }
  const params = searchParams();
  if (!params.get('currency') && (params.has('price_min') || params.has('price_max') || params.get('sort') === 'price')) {
    setStatus('search-status', 'Elige una moneda para filtrar u ordenar por precio.');
    return;
  }
  setStatus('search-status', 'Buscando juegos…');
  try {
    const result = await request('/games', params, {signal});
    if (signal.aborted) return;
    const pages = Math.ceil(result.total / pageSize);
    setStatus('search-status', result.total ? `${number(result.total)} ${result.total === 1 ? 'juego encontrado' : 'juegos encontrados'}` : 'No hay juegos con estos filtros.');
    el('search-results').append(...result.items.map(game => card(game)));
    el('export-csv').hidden = !result.total;
    el('pagination').hidden = pages < 2;
    el('previous').disabled = page === 1;
    el('next').disabled = page >= pages;
    setStatus('page-number', `Página ${number(page)} de ${number(pages)}`);
    if (focusResults && view === 'explore') el('search-results').focus();
  } catch (error) {
    if (!signal.aborted) setStatus('search-status', error.message);
  }
}

function profileContent() {
  const profile = profiles.find(item => String(item.id) === el('cluster-profile').value);
  if (!profile) return;
  el('cluster-content').replaceChildren(node('h3', profile.name_provisional),
    node('p', `${number(profile.n_games)} juegos · ${number(profile.percentage)} % del catálogo`),
    tagsList(profile.tags.map(tag => `${tag.tag} · ${percent(tag.frequency_in_cluster)}`)),
    node('p', 'Los nombres de las tipologías son provisionales. Las etiquetas resumen su frecuencia en el grupo.', 'muted'));
}

const signed = value => `${value > 0 ? '+' : '−'}${number(Math.abs(Math.round(value * 1000) / 1000))}`;

// Muestra la tipología asignada, si es ambigua, las alternativas y el aporte de cada etiqueta.
// Los aportes son valores SHAP exactos del margen entre el grupo asignado y el segundo más cercano.
function explanationView(result) {
  const box = node('div', '', 'explanation');
  const name = result.name || profiles.find(p => p.id === result.cluster)?.name_provisional || '';
  box.append(node('p', `${group(result.cluster)} · ${name}`, 'verdict'));
  if (result.ambiguous) {
    box.append(node('p', `Asignación ambigua: el juego queda casi a la misma distancia del ${group(result.second_cluster)} (${result.second_name}). Conviene revisar las dos tipologías.`, 'warning'));
  }
  const contributions = result.contributions || [];
  if (contributions.length) {
    box.append(node('p', `Etiquetas que más pesaron frente al ${group(result.second_cluster)}`, 'subtitle'));
    const max = Math.max(...contributions.map(item => Math.abs(item.aporte)), 1e-9);
    const list = node('ul', '', 'bars');
    for (const item of contributions) {
      const row = node('li');
      const bar = node('span', '', `bar ${item.aporte >= 0 ? 'pos' : 'neg'}`);
      bar.style.width = `${Math.max(4, 100 * Math.abs(item.aporte) / max)}%`;
      const target = item.aporte >= 0 ? group(result.cluster) : group(result.second_cluster);
      row.append(node('span', item.tag, 'bar-label'), node('span', '', 'bar-track'), node('span', `${signed(item.aporte)} · ${target}`, 'bar-value'));
      row.children[1].append(bar);
      list.append(row);
    }
    box.append(list);
  }
  if (result.alternatives?.length) {
    box.append(node('p', 'Tipologías más cercanas', 'subtitle'));
    const alt = node('ol', '', 'alternatives');
    for (const item of result.alternatives) {
      alt.append(node('li', `${group(item.cluster)} · ${item.nombre} · similitud ${percent(item.similitud_coseno)}`));
    }
    box.append(alt);
  }
  box.append(node('p', 'Azul: empuja hacia la tipología asignada. Naranjo: empuja hacia la segunda. Solo cuentan las etiquetas que el juego tiene.', 'hint'));
  return box;
}

async function monitor() {
  try {
    const data = await request('/monitor');
    const parts = [`${number(data.calls)} clasificaciones registradas${data.scope === 'navegador' ? ' en este navegador' : ''}`];
    if (data.mean_latency_ms != null) parts.push(`latencia media ${number(data.mean_latency_ms)} ms (p95 ${number(data.p95_latency_ms)} ms)`);
    if (data.ambiguous_pct != null) parts.push(`${number(data.ambiguous_pct)} % ambiguas`);
    parts.push(data.psi_clusters == null ? `Deriva: ${data.psi_status}` : `Deriva de tipologías (PSI): ${number(data.psi_clusters)} · ${data.psi_status}`);
    setStatus('monitor', parts.join(' · '));
  } catch (error) {
    setStatus('monitor', error.message);
  }
}

async function classify() {
  const tags = [...el('model-tags').selectedOptions].map(value => value.value);
  if (tags.length < 1 || tags.length > 20) {
    setStatus('prediction', 'Selecciona entre 1 y 20 etiquetas.');
    return;
  }
  el('classify').disabled = true;
  try {
    const result = await request('/predict', null, {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({tags}),
    });
    el('prediction').replaceChildren(explanationView(result));
    el('cluster-profile').value = result.cluster;
    profileContent();
    monitor();
  } catch (error) {
    setStatus('prediction', error.message);
  } finally {
    el('classify').disabled = false;
  }
}

async function loadGame(appid, showSimilar) {
  cancel('similar');
  const signal = start('game');
  currentGame = null;
  el('game-content').hidden = true;
  el('game-meta').replaceChildren();
  el('similar-panel').hidden = true;
  el('similar-results').replaceChildren();
  setStatus('game-title', 'Detalle del juego');
  setStatus('game-status', 'Cargando juego…');
  try {
    const game = await request(`/games/${appid}`, {hide_adult: hideAdult()}, {signal});
    if (signal.aborted) return;
    currentGame = game;
    setStatus('game-title', game.name);
    setStatus('game-status');
    const profile = profiles.find(value => value.id === game.cluster);
    const meta = el('game-meta');
    meta.replaceChildren(node('p', descriptors(game)),
      node('p', `Géneros: ${game.genres.join(', ') || 'Sin datos'} · Reseñas positivas: ${percent(game.positive_ratio)}`),
      node('p', `Tipología: ${profile ? `${group(game.cluster)} · ${profile.name_provisional}` : group(game.cluster)}`));
    if (profile) meta.append(node('p', 'Etiquetas más frecuentes de la tipología'),
      tagsList(profile.tags.map(tag => `${tag.tag} · ${percent(tag.frequency_in_cluster)}`)));
    meta.append(node('p', 'Etiquetas del juego'), tagsList(game.tags));
    const why = node('details', '', 'why');
    why.append(node('summary', '¿Por qué está en esta tipología?'));
    meta.append(why);
    request(`/explain/${game.appid}`, {hide_adult: hideAdult()}, {signal})
      .then(result => { if (!signal.aborted) why.append(explanationView(result)); })
      .catch(error => { if (!signal.aborted) why.append(node('p', error.message)); });
    el('game-actions').replaceChildren(comparisonButton(game),
      button('Ver similares', () => {
        if (el('similar-panel').hidden) location.hash = `game/${game.appid}/similar`;
        else el('similar-title').focus();
      }));
    el('game-content').hidden = false;
    if (showSimilar) {
      el('similar-panel').hidden = false;
      el('similar-title').focus();
      loadSimilar();
    }
  } catch (error) {
    if (!signal.aborted) setStatus('game-status', error.message);
  }
}

async function loadSimilar() {
  if (!currentGame) return;
  const signal = start('similar');
  const params = {metric: el('similar-metric').value, scope: el('similar-scope').value, limit: 12, hide_adult: hideAdult()};
  el('similar-results').replaceChildren();
  setStatus('similar-status', 'Calculando similitud…');
  try {
    const data = await request(`/games/${currentGame.appid}/similar`, params, {signal});
    if (signal.aborted) return;
    setStatus('similar-status', data.items.length ? '' : 'No hay juegos similares con los filtros actuales.');
    el('similar-results').append(...data.items.map(game => card(game, true)));
  } catch (error) {
    if (!signal.aborted) setStatus('similar-status', error.message);
  }
}

function saveSelection() {
  try { localStorage.setItem(storageKey, JSON.stringify([...selection.keys()])); } catch { /* Selection is still usable in memory. */ }
}

async function restoreSelection() {
  const signal = start('restore');
  let ids;
  try { ids = JSON.parse(localStorage.getItem(storageKey)); } catch { return; }
  if (!Array.isArray(ids)) return;
  const results = await Promise.allSettled(ids.filter(id => Number.isSafeInteger(id) && id > 0).slice(0, 3)
    .map(id => request(`/games/${id}`, {hide_adult: hideAdult()}, {signal})));
  if (signal.aborted) return;
  for (const result of results) if (result.status === 'fulfilled') selection.set(result.value.appid, result.value);
  selectionChanged();
}

function toggleComparison(game) {
  cancel('restore');
  if (selection.delete(game.appid)) {
    setStatus('selection-status', `${game.name} se quitó de la comparación.`);
  } else if (selection.size < 3) {
    selection.set(game.appid, game);
    setStatus('selection-status', `${game.name} se añadió a la comparación.`);
  } else {
    setStatus('selection-status', 'Ya hay tres juegos. Quita uno para añadir otro.');
    el('compare-link').focus();
    return;
  }
  selectionChanged();
}

function selectionChanged() {
  saveSelection();
  el('compare-link').textContent = selection.size ? `Comparador (${selection.size}/3)` : 'Comparador';
  document.querySelectorAll('[data-compare-id]').forEach(updateComparisonButton);
  if (view === 'compare') loadComparison();
}

function comparisonTable(title, games, fields) {
  const container = node('div', '', 'table-scroll');
  const table = node('table');
  table.append(node('caption', title));
  const head = table.createTHead().insertRow();
  for (const label of ['Atributo', ...games.map(game => game.name)]) {
    const cell = node('th', label);
    cell.scope = 'col';
    head.append(cell);
  }
  const body = table.createTBody();
  for (const [name, value] of fields) {
    const row = body.insertRow();
    const label = node('th', name);
    label.scope = 'row';
    row.append(label);
    for (const game of games) row.insertCell().textContent = value(game);
  }
  container.append(table);
  return container;
}

async function loadComparison() {
  const signal = start('compare');
  el('compare-results').replaceChildren();
  el('compare-selection').replaceChildren(...[...selection.values()]
    .map(game => button(`${game.name} ×`, () => toggleComparison(game))));
  el('clear-selection').disabled = selection.size === 0;
  if (selection.size < 2) {
    setStatus('compare-status', 'Selecciona al menos dos juegos para compararlos.');
    return;
  }
  const params = new URLSearchParams({metric: el('compare-metric').value, hide_adult: hideAdult()});
  for (const id of selection.keys()) params.append('ids', id);
  setStatus('compare-status', 'Comparando juegos…');
  try {
    const data = await request('/compare', params, {signal});
    if (signal.aborted) return;
    setStatus('compare-status');
    const games = data.games;
    const results = el('compare-results');
    results.append(comparisonTable('Ficha de los juegos', games, [
      ['Géneros', game => game.genres.join(', ') || 'Sin datos'], ['Tipología', game => group(game.cluster)],
      ['Año', game => game.release_year ?? 'Sin datos'], ['Disponibilidad', game => game.is_free ? 'Gratis' : 'De pago'],
      ['Precio', price], ['Reseñas positivas', game => percent(game.positive_ratio)],
      ['Etiquetas exclusivas', game => data.unique_tags_by_game[game.appid].join(', ') || 'Ninguna'],
    ]), node('p', `Etiquetas comunes a todos: ${data.common_tags.join(', ') || 'ninguna'}`),
    node('h3', 'Similitud por pares'));
    const pairs = node('ul');
    const names = new Map(games.map(game => [game.appid, game.name]));
    for (const pair of data.pairwise_similarity) {
      const cluster = pair.same_cluster ? 'Misma tipología' : 'Tipologías distintas';
      pairs.append(node('li', `${names.get(pair.appid_a)} y ${names.get(pair.appid_b)} · ${percent(pair.similarity)} · ${cluster} · Etiquetas del modelo en común: ${pair.shared_tags.join(', ') || 'ninguna'}`));
    }
    results.append(pairs);
    const membership = node('details');
    membership.append(node('summary', 'Ver pertenencia de etiquetas'));
    const tags = [...new Set(games.flatMap(game => game.tags))].sort();
    const tagsByGame = new Map(games.map(game => [game.appid, new Set(game.tags)]));
    membership.append(comparisonTable('Etiquetas del catálogo', games,
      tags.map(tag => [tag, game => tagsByGame.get(game.appid).has(tag) ? 'Sí' : '—'])));
    results.append(membership);
  } catch (error) {
    if (!signal.aborted) setStatus('compare-status', error.message);
  }
}

function route(focus = true) {
  const [requested, appid, action] = location.hash.slice(1).split('/');
  view = ['compare', 'map'].includes(requested) || (requested === 'game' && /^\d+$/.test(appid)) ? requested : 'explore';
  for (const section of document.querySelectorAll('[data-view]')) section.hidden = section.dataset.view !== view;
  for (const link of document.querySelectorAll('nav a')) {
    if (link.hash === `#${view === 'game' ? 'explore' : view}`) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  if (focus) el({explore: 'search-title', game: 'game-title', compare: 'compare-title', map: 'map-title'}[view]).focus();
  if (view !== 'game') { cancel('game'); cancel('similar'); }
  if (view === 'game') loadGame(appid, action === 'similar');
  if (view === 'compare') loadComparison();
  if (view === 'map') map.open();
}

function syncAdultFilter() {
  cancel('restore');
  setStatus('selection-status');
  if (hideAdult()) {
    for (const [id, game] of selection) if (game.adult_content) selection.delete(id);
  }
  el('compare-results').replaceChildren();
  selectionChanged();
  map.resetVisibility(view === 'map');
  if (view === 'game') route(false);
  search();
}

async function init() {
  request('/games/facets').then(data => {
    for (const genre of data.genres) option(el('genre'), genre);
    for (const cluster of data.clusters) {
      option(el('search-cluster'), cluster, group(cluster));
      option(el('map-cluster'), cluster, group(cluster));
    }
    for (const currency of data.currencies) option(el('currency'), currency);
    catalogTags = new Set(data.tags);
    el('catalog-tags').append(...data.tags.map(tag => new Option(tag)));
  }).catch(error => setStatus('filter-error', error.message));
  request('/profiles').then(data => {
    profiles = data;
    for (const profile of data) option(el('cluster-profile'), profile.id, `${group(profile.id)} · ${profile.name_provisional}`);
    profileContent();
  }).catch(error => setStatus('cluster-content', error.message));
  request('/tags').then(data => {
    for (const tag of data.tags.sort()) option(el('model-tags'), tag);
  }).catch(error => setStatus('prediction', error.message));
  route(false);
  restoreSelection();
  search();
  monitor();
}

form.addEventListener('submit', event => { event.preventDefault(); search(); });
form.addEventListener('reset', () => {
  for (const tags of Object.values(filters)) tags.clear();
  queueMicrotask(() => {
    if (hideAdult()) search();
    else {
      el('hide-adult').checked = true;
      syncAdultFilter();
    }
  });
});
form.addEventListener('change', event => { if (event.target.name && event.target.id !== 'query') search(); });
el('query').addEventListener('input', () => {
  clearTimeout(searchTimer);
  cancel('search');
  resetSearchOutput();
  setStatus('search-status', 'Buscando juegos…');
  searchTimer = setTimeout(search, 300);
});
for (const kind of ['include', 'exclude']) {
  el(`add-${kind}`).addEventListener('click', () => addTag(kind));
  el(`${kind}-tag`).addEventListener('keydown', event => {
    if (event.key === 'Enter') { event.preventDefault(); addTag(kind); }
  });
}
el('export-csv').addEventListener('click', exportCsv);
el('previous').addEventListener('click', () => search(page - 1, true));
el('next').addEventListener('click', () => search(page + 1, true));
el('hide-adult').addEventListener('change', syncAdultFilter);
el('cluster-profile').addEventListener('change', profileContent);
el('classify').addEventListener('click', classify);
el('refresh-monitor').addEventListener('click', monitor);
el('similar-metric').addEventListener('change', loadSimilar);
el('similar-scope').addEventListener('change', loadSimilar);
el('compare-metric').addEventListener('change', loadComparison);
el('clear-selection').addEventListener('click', () => {
  selection.clear();
  setStatus('selection-status', 'Se limpió la selección.');
  selectionChanged();
});
window.addEventListener('hashchange', () => route());
init();
