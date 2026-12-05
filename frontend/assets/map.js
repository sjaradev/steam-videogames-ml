import {button, el, gameLink, group, hideAdult, node, number, request, setStatus} from './ui.js';

const colors = ['#1f5d9b', '#a1412e', '#31734e', '#7048a3', '#9b6a06', '#087f90',
  '#a83871', '#586673', '#596423', '#834d20', '#4f54ad', '#1e756e'];
const color = cluster => colors[cluster % colors.length];
const pageSize = 10;

export function setupMap() {
  const canvas = el('map-canvas');
  const context = canvas.getContext('2d');
  const cluster = el('map-cluster');
  let sample = null;
  let selected = null;
  let bounds = null;
  let tablePage = 0;
  let view = {zoom: 1, x: 0, y: 0};
  let drag = null;
  let mapRequest;
  let searchRequest;
  let pointRequest;

  function mapRows() {
    if (!selected || sample.points.some(point => point.appid === selected.appid)) return sample.points;
    return [selected, ...sample.points];
  }

  function renderTable(reset = false) {
    if (reset) tablePage = 0;
    const points = mapRows();
    const pages = Math.ceil(points.length / pageSize);
    const table = el('map-table');
    table.replaceChildren();
    for (const point of points.slice(tablePage * pageSize, (tablePage + 1) * pageSize)) {
      const row = table.insertRow();
      row.insertCell().append(gameLink(point));
      row.insertCell().textContent = group(point.cluster_id);
      row.insertCell().textContent = number(Math.round(point.x * 1000) / 1000);
      row.insertCell().textContent = number(Math.round(point.y * 1000) / 1000);
    }
    setStatus('map-table-page', pages ? `Página ${number(tablePage + 1)} de ${number(pages)}` : 'Sin puntos');
    el('map-previous').disabled = tablePage === 0;
    el('map-next').disabled = tablePage + 1 >= pages;
  }

  function scale(width, height, state = view) {
    const spanX = Math.max(bounds.maxX - bounds.minX, .1);
    const spanY = Math.max(bounds.maxY - bounds.minY, .1);
    const factor = Math.min((width - 70) / spanX, (height - 62) / spanY) * state.zoom;
    return {
      x: value => width / 2 + state.x + (value - (bounds.maxX + bounds.minX) / 2) * factor,
      y: value => height / 2 + state.y - (value - (bounds.maxY + bounds.minY) / 2) * factor,
    };
  }

  function paint() {
    if (!sample || !context || !canvas.clientWidth) return;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = width * ratio;
    canvas.height = height * ratio;
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    const axes = scale(width, height);
    context.strokeStyle = '#bdcddd';
    context.beginPath();
    context.moveTo(axes.x(0), 0);
    context.lineTo(axes.x(0), height);
    context.moveTo(0, axes.y(0));
    context.lineTo(width, axes.y(0));
    context.stroke();
    context.globalAlpha = .6;
    for (const point of sample.points) {
      context.fillStyle = color(point.cluster_id);
      context.beginPath();
      context.arc(axes.x(point.x), axes.y(point.y), 3, 0, 2 * Math.PI);
      context.fill();
    }
    context.globalAlpha = 1;
    if (selected) {
      context.beginPath();
      context.arc(axes.x(selected.x), axes.y(selected.y), 6, 0, 2 * Math.PI);
      context.fillStyle = color(selected.cluster_id);
      context.fill();
      context.strokeStyle = '#17243a';
      context.lineWidth = 2;
      context.stroke();
    }
    context.fillStyle = '#425772';
    context.font = '13px system-ui';
    context.fillText('CP1', width - 33, height - 10);
    context.fillText('CP2', 10, 18);
  }

  function renderSelection() {
    const container = el('map-selection');
    container.replaceChildren();
    if (selected) {
      const info = node('p');
      info.append(gameLink(selected), ` · ${group(selected.cluster_id)}`);
      container.append(info);
    }
  }

  function setSelected(point, center = false) {
    selected = point;
    if (center && canvas.clientWidth) {
      const axes = scale(canvas.clientWidth, canvas.clientHeight, {zoom: view.zoom, x: 0, y: 0});
      view.x = canvas.clientWidth / 2 - axes.x(point.x);
      view.y = canvas.clientHeight / 2 - axes.y(point.y);
    }
    renderSelection();
    renderTable(true);
    paint();
  }

  async function load() {
    mapRequest?.abort();
    const controller = new AbortController();
    mapRequest = controller;
    const params = {hide_adult: hideAdult()};
    if (cluster.value) params.cluster_id = cluster.value;
    sample = null;
    selected = null;
    el('map-body').hidden = true;
    setStatus('map-status', 'Cargando puntos…');
    try {
      const data = await request('/map/points', params, {signal: controller.signal});
      if (controller.signal.aborted) return false;
      sample = data;
      bounds = {minX: 0, maxX: 0, minY: 0, maxY: 0};
      const clusters = new Set();
      for (const point of sample.points) {
        bounds.minX = Math.min(bounds.minX, point.x);
        bounds.maxX = Math.max(bounds.maxX, point.x);
        bounds.minY = Math.min(bounds.minY, point.y);
        bounds.maxY = Math.max(bounds.maxY, point.y);
        clusters.add(point.cluster_id);
      }
      view = {zoom: 1, x: 0, y: 0};
      el('map-legend').replaceChildren();
      for (const id of [...clusters].sort((a, b) => a - b)) {
        const item = node('span');
        const swatch = node('i');
        swatch.style.backgroundColor = color(id);
        item.append(swatch, group(id));
        el('map-legend').append(item);
      }
      renderSelection();
      renderTable(true);
      const {sample_size: size, total_matching: total} = sample;
      setStatus('map-status', size < total ? `Muestra PCA de ${number(size)} de ${number(total)} juegos.` : `${number(total)} juegos en el mapa PCA.`);
      el('map-body').hidden = !size;
      paint();
      return true;
    } catch (error) {
      if (!controller.signal.aborted) setStatus('map-status', error.message);
      return false;
    } finally {
      if (mapRequest === controller) mapRequest = null;
    }
  }

  async function locate(game) {
    pointRequest?.abort();
    const controller = new AbortController();
    pointRequest = controller;
    setStatus('map-search-status', 'Localizando juego…');
    try {
      const {point} = await request(`/map/points/${game.appid}`, {hide_adult: hideAdult()}, {signal: controller.signal});
      if (controller.signal.aborted) return;
      if (cluster.value && Number(cluster.value) !== point.cluster_id) {
        cluster.value = String(point.cluster_id);
        await load();
      } else if (!sample) {
        await load();
      }
      if (sample && !controller.signal.aborted) {
        setSelected(point, true);
        setStatus('map-search-status', `${point.name} está señalado en el mapa.`);
      }
    } catch (error) {
      if (!controller.signal.aborted) setStatus('map-search-status', error.message);
    }
  }

  async function search(event) {
    event.preventDefault();
    searchRequest?.abort();
    pointRequest?.abort();
    const controller = new AbortController();
    searchRequest = controller;
    el('map-search-results').replaceChildren();
    const query = el('map-query').value.trim();
    if (!query) {
      setStatus('map-search-status', 'Escribe un nombre para buscar.');
      return;
    }
    setStatus('map-search-status', 'Buscando juegos…');
    try {
      const data = await request('/games', {q: query, page_size: 8, hide_adult: hideAdult()}, {signal: controller.signal});
      if (controller.signal.aborted) return;
      setStatus('map-search-status', data.items.length ? 'Selecciona un juego para localizarlo.' : 'No se encontraron juegos.');
      el('map-search-results').append(...data.items.map(game => button(game.name, () => locate(game))));
    } catch (error) {
      if (!controller.signal.aborted) setStatus('map-search-status', error.message);
    }
  }

  function closest(event) {
    const rect = canvas.getBoundingClientRect();
    const axes = scale(canvas.clientWidth, canvas.clientHeight);
    let nearest = null;
    let best = 8 ** 2;
    for (const point of mapRows()) {
      const distance = (axes.x(point.x) - event.clientX + rect.left) ** 2 + (axes.y(point.y) - event.clientY + rect.top) ** 2;
      if (distance < best) {
        nearest = point;
        best = distance;
      }
    }
    return nearest;
  }

  function zoom(multiplier) {
    view.zoom = Math.max(.5, Math.min(12, view.zoom * multiplier));
    paint();
  }

  canvas.addEventListener('pointerdown', event => {
    if (event.button !== 0 || !sample) return;
    canvas.setPointerCapture(event.pointerId);
    drag = {pointer: event.pointerId, x: event.clientX, y: event.clientY, offsetX: view.x, offsetY: view.y, moved: false};
  });
  canvas.addEventListener('pointermove', event => {
    if (!sample) return;
    if (!drag) {
      const point = closest(event);
      canvas.title = point ? `${point.name} · ${group(point.cluster_id)}` : '';
      return;
    }
    if (drag.pointer !== event.pointerId) return;
    const dx = event.clientX - drag.x;
    const dy = event.clientY - drag.y;
    drag.moved ||= Math.hypot(dx, dy) > 4;
    if (drag.moved) {
      view.x = drag.offsetX + dx;
      view.y = drag.offsetY + dy;
      paint();
    }
  });
  canvas.addEventListener('pointerup', event => {
    if (drag?.pointer !== event.pointerId) return;
    if (!drag.moved && sample) {
      const point = closest(event);
      if (point) setSelected(point);
    }
    drag = null;
  });
  canvas.addEventListener('lostpointercapture', () => { drag = null; });
  canvas.addEventListener('keydown', event => {
    const offsets = {ArrowUp: [0, 25], ArrowDown: [0, -25], ArrowLeft: [25, 0], ArrowRight: [-25, 0]};
    if (event.key === '+' || event.key === '=') zoom(1.4);
    else if (event.key === '-' || event.key === '−') zoom(1 / 1.4);
    else if (offsets[event.key]) {
      const [dx, dy] = offsets[event.key];
      view.x += dx;
      view.y += dy;
      paint();
    } else return;
    event.preventDefault();
  });
  el('zoom-in').addEventListener('click', () => zoom(1.4));
  el('zoom-out').addEventListener('click', () => zoom(1 / 1.4));
  el('zoom-reset').addEventListener('click', () => { view = {zoom: 1, x: 0, y: 0}; paint(); });
  el('map-previous').addEventListener('click', () => { tablePage--; renderTable(); });
  el('map-next').addEventListener('click', () => { tablePage++; renderTable(); });
  cluster.addEventListener('change', () => { pointRequest?.abort(); setStatus('map-search-status'); load(); });
  el('map-search-form').addEventListener('submit', search);
  new ResizeObserver(paint).observe(canvas);

  return {
    open() {
      if (!sample && !mapRequest) load();
      else paint();
    },
    resetVisibility(active) {
      mapRequest?.abort();
      searchRequest?.abort();
      pointRequest?.abort();
      mapRequest = null;
      sample = null;
      selected = null;
      canvas.title = '';
      el('map-body').hidden = true;
      el('map-table').replaceChildren();
      el('map-search-results').replaceChildren();
      el('map-selection').replaceChildren();
      setStatus('map-search-status');
      if (active) load();
    },
  };
}
