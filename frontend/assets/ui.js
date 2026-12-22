export const el = id => document.getElementById(id);
export const number = value => Number(value).toLocaleString('es-CL');
export const percent = value => value == null ? 'Sin datos' : `${number(Math.round(value * 1000) / 10)} %`;
export const group = id => `Grupo ${id + 1}`;

export function node(tag, text = '', className = '') {
  const element = document.createElement(tag);
  element.textContent = text;
  element.className = className;
  return element;
}

export function button(text, action) {
  const element = node('button', text, 'secondary');
  element.type = 'button';
  element.addEventListener('click', action);
  return element;
}

export function gameLink(game, text = game.name, suffix = '') {
  const link = node('a', text);
  link.href = `#game/${game.appid}${suffix}`;
  return link;
}

export function option(select, value, label = value) {
  select.add(new Option(label, value));
}

export function setStatus(id, message = '') {
  el(id).textContent = message;
}

// En GitHub Pages no hay backend: data-mode="static" hace que las rutas se respondan en el navegador.
export const staticMode = document.documentElement.dataset.mode === 'static';

export async function request(path, params = null, options) {
  if (staticMode) {
    const api = await import('./static-api.js');
    return api.handle(path, params, options);
  }
  const response = await fetch(params ? `${path}?${new URLSearchParams(params)}` : path, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === 'string' ? body.detail : 'No se pudo completar la solicitud. Revisa los valores e inténtalo nuevamente.');
  }
  return response.headers.get('content-type')?.startsWith('text/csv') ? response.text() : response.json();
}

export const hideAdult = () => el('hide-adult').checked;

export function download(name, text) {
  const link = node('a');
  link.href = URL.createObjectURL(new Blob(['\ufeff', text.replace(/^\ufeff/, '')], {type: 'text/csv;charset=utf-8'}));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
