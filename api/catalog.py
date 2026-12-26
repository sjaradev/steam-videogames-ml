"""Consultas del catálogo y similitud sobre los vectores binarios del modelo."""

import hashlib
import json
import logging
import os
import re
import unicodedata
from bisect import bisect_right
from functools import lru_cache
from itertools import accumulate, combinations
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Path as PathParam, Query, Response

from src.prepare import parse_tags

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / 'data/catalog_index.csv'
SOURCE = ROOT / 'app_dataset_20260907_20260918.csv'
PREPARED = ROOT / 'data/prepared.npz'
VOCAB = ROOT / 'data/vocab.json'
MODEL = ROOT / 'artifacts/modelo_tfidf.joblib'
PCA = ROOT / 'artifacts/pca.joblib'
TEST_CATALOG = os.getenv('ACIF_CATALOGO_PRUEBA')
GAME_COLUMNS = ('appid', 'name', 'cluster', 'adult_content', 'is_free', 'total_reviews', 'genres', 'release_year',
                'final_price', 'currency', 'positive_reviews', 'positive_ratio', 'tags')
ADULT_TAGS = {'Sexual Content', 'Nudity', 'Hentai'}
Metric = Literal['jaccard', 'cosine']
router = APIRouter()
catalog = None
log = logging.getLogger(__name__)


def normalize_name(value):
    decomposed = unicodedata.normalize('NFKD', str(value).casefold())
    plain = ''.join(char for char in decomposed if not unicodedata.combining(char))
    return ' '.join(re.sub(r'[^\w\s]', ' ', plain).split())


@lru_cache(maxsize=1)
def load_index(modified_ns):
    # De los 82.649 juegos del modelo, el catálogo muestra 82.648 porque uno carece de nombre en el CSV.
    frame = pd.read_csv(INDEX).dropna(subset=['name'])
    return frame.assign(_search=frame.name.map(normalize_name))


def index():
    try:
        return load_index(INDEX.stat().st_mtime_ns)
    except FileNotFoundError as error:
        raise HTTPException(503, 'Falta el índice del catálogo.') from error


def match_names(frame, query):
    names = frame['_search']
    mask = pd.Series(bool(query), index=names.index)
    for word in query.split():
        mask &= names.str.contains(word, regex=False)
    return mask


def relevance(names, query):
    return np.select(
        [names.eq(query), names.str.startswith(query), names.str.contains(query, regex=False)],
        [0, 1, 2], default=3,
    )


def legacy_search(query, limit, offset, hide_adult):
    frame = index()
    normalized = normalize_name(query)
    matches = frame.loc[match_names(frame, normalized)]
    if hide_adult:
        matches = matches.loc[~matches.adult_content]
    matches = matches.assign(_rank=relevance(matches['_search'], normalized)).sort_values(
        ['_rank', 'total_reviews', 'name', 'appid'], ascending=[True, False, True, True],
    )
    start = min(offset, len(matches))
    page = matches.iloc[start:start + limit].drop(columns=['_search', '_rank'])
    return {'matches': len(matches), 'results': page.to_dict('records'), 'has_more': offset + limit < len(matches)}


class NameIndex:
    """Búsqueda de texto sobre todos los nombres unidos en una sola cadena.

    Recorrer los nombres uno por uno con pandas cuesta decenas de milisegundos con 200.000 juegos. Sobre una
    sola cadena, str.find lo hace en código nativo; cada coincidencia se traduce a su fila por posición.
    """

    def __init__(self, names):
        self.names = names
        self.text = '\n'.join(names) + '\n'
        self.starts = [0, *accumulate(len(name) + 1 for name in names)]

    def rows(self, term):
        """Filas cuyo nombre contiene todas las palabras del término, en orden de fila."""
        words = sorted(term.split(), key=len, reverse=True)
        if not words:
            return np.empty(0, dtype=np.int64)
        found, position = [], self.text.find(words[0])
        while position >= 0:
            row = bisect_right(self.starts, position) - 1
            found.append(row)
            position = self.text.find(words[0], self.starts[row + 1])   # sigue en el nombre siguiente
        for word in words[1:]:
            found = [row for row in found if word in self.names[row]]
        return np.array(found, dtype=np.int64)

    def rank(self, row, term):
        name = self.names[row]
        return 0 if name == term else 1 if name.startswith(term) else 2 if term in name else 3


def similarity_scores(vectors, counts, reference, rows, metric):
    active = np.flatnonzero(vectors[reference])
    shared = vectors[np.ix_(rows, active)].sum(axis=1, dtype=np.int32)
    if metric == 'jaccard':
        denominator = counts[reference] + counts[rows] - shared
    else:
        denominator = np.sqrt(counts[reference] * counts[rows])
    return np.divide(shared, denominator, out=np.full(len(rows), np.nan), where=denominator > 0)


def inverted_index(lists):
    """Para cada etiqueta, las filas que la tienen."""
    rows = {}
    for row, values in enumerate(lists):
        for value in values:
            rows.setdefault(value, []).append(row)
    return {value: np.array(found, dtype=np.int32) for value, found in rows.items()}


def plain(value, column):
    """Valor de una celda listo para JSON (los faltantes van como null)."""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or value is pd.NA or value != value:
        return None
    return int(value) if column == 'release_year' else value


class Catalog:
    def __init__(self, frame, vectors, vocabulary, model_version, coordinates, names=()):
        self.frame = frame
        self.vectors = vectors
        self.counts = vectors.sum(axis=1, dtype=np.int32)
        self.vocabulary = np.asarray(vocabulary)
        self.model_version = model_version
        self.coordinates = coordinates
        self.names = dict(enumerate(names))
        self.rows_by_id = {appid: row for row, appid in enumerate(frame.appid)}
        self.map_order = np.random.default_rng(42).permutation(len(frame))
        self.facets = {
            'genres': sorted({genre for genres in frame.genres for genre in genres}),
            'tags': sorted({tag for tags in frame.tags for tag in tags}),
            'clusters': sorted(int(cluster) for cluster in frame.cluster.unique()),
            'currencies': sorted(frame.currency.dropna().unique()),
        }
        self.facet_values = {key: set(values) for key, values in self.facets.items()}
        # Índices en memoria (fase 4): evitan copiar el catálogo completo en cada consulta.
        self.columns = {column: frame[column].to_numpy() for column in GAME_COLUMNS}
        self.columns['release_year'] = frame.release_year.astype('Float64').to_numpy(dtype=float, na_value=np.nan)
        self.adult = frame.adult_content.to_numpy(dtype=bool)
        self.name_index = NameIndex(frame['_search'].tolist())
        self.by_tag = inverted_index(frame.tags)
        self.by_genre = inverted_index(frame.genres)
        self.tag_rows = np.ascontiguousarray(vectors.T)   # un renglón por tag: sumar los tags de un juego es secuencial
        self.orders = {}
        self.maps = {}

    def order(self, column, ascending):
        """Filas del catálogo completo ordenadas por una columna; se calcula una vez y se reutiliza."""
        key = (column, ascending)
        if key not in self.orders:
            self.orders[key] = self.frame.sort_values([column, 'appid'], ascending=[ascending, True],
                                                      na_position='last').index.to_numpy()
        return self.orders[key]

    def row(self, appid, hide_adult):
        row = self.rows_by_id.get(appid)
        if row is None or (hide_adult and self.frame.at[row, 'adult_content']):
            raise HTTPException(404, 'Juego no disponible con los filtros actuales.')
        return row

    def games(self, rows, *, compact=False):
        columns = [column for column in GAME_COLUMNS if column != 'tags' or not compact]
        return [{column: plain(self.columns[column][row], column) for column in columns} for row in rows]

    def csv(self, rows):
        """CSV con los juegos pedidos; la tipología va con el mismo número que muestra la interfaz."""
        page = self.frame.loc[rows]
        out = pd.DataFrame({
            'appid': page.appid, 'nombre': page.name, 'tipologia': page.cluster + 1,
            'nombre_tipologia': page.cluster.map(self.names), 'anio': page.release_year,
            'precio': page.final_price, 'moneda': page.currency, 'gratis': page.is_free.map({True: 'si', False: 'no'}),
            'resenas': page.total_reviews.astype('Int64'), 'proporcion_positivas': page.positive_ratio.round(3),
            'generos': page.genres.map('; '.join), 'tags': page.tags.map('; '.join)})
        # Un nombre que empieza con = + - @ se interpretaría como fórmula al abrirlo en Excel.
        risky = out.nombre.astype(str).str.match(r'[=+\-@\t\r]')
        out['nombre'] = out.nombre.where(~risky, "'" + out.nombre.astype(str))
        return ('\ufeff' + out.to_csv(index=False)).encode('utf-8')

    def score(self, reference, rows, metric):
        return similarity_scores(self.vectors, self.counts, reference, rows, metric)

    def score_all(self, reference, metric):
        """Igual que score, para todo el catálogo a la vez."""
        shared = self.tag_rows[np.flatnonzero(self.vectors[reference])].sum(axis=0, dtype=np.uint8).astype(np.int32)
        if metric == 'jaccard':
            denominator = self.counts[reference] + self.counts - shared
        else:
            denominator = np.sqrt(self.counts[reference] * self.counts)
        return np.divide(shared, denominator, out=np.zeros(len(shared)), where=denominator > 0)

    def shared_tags(self, left, right):
        return self.vocabulary[(self.vectors[left] & self.vectors[right]).astype(bool)].tolist()

    def map_points(self, rows):
        if self.coordinates is None:
            raise HTTPException(503, 'Proyección PCA no disponible.')
        points = self.frame.loc[rows, ['appid', 'name', 'cluster']].rename(columns={'cluster': 'cluster_id'})
        points[['x', 'y']] = self.coordinates[rows]
        return points.to_dict('records')


@lru_cache(maxsize=1)
def build_catalog(revision):
    base = index().reset_index(drop=True)
    fields = ['appid', 'genres', 'tags', 'release_date', 'final_price', 'currency', 'positive_reviews']
    metadata = pd.read_csv(SOURCE, usecols=fields).drop_duplicates('appid')
    frame = base.merge(metadata, on='appid', how='left', validate='one_to_one')
    frame['genres'] = frame.genres.map(lambda value: tuple(sorted(set(parse_tags(value)))))
    frame['tags'] = frame.tags.map(lambda value: tuple(dict.fromkeys(parse_tags(value))))
    frame['adult_content'] = frame.adult_content | frame.tags.map(lambda tags: bool(ADULT_TAGS.intersection(tags)))
    frame['release_year'] = pd.to_datetime(frame.release_date, format='%Y-%m-%d', errors='coerce').dt.year.astype('Int64')
    valid_reviews = frame.total_reviews.gt(0) & frame.positive_reviews.between(0, frame.total_reviews)
    frame['positive_ratio'] = frame.positive_reviews.div(frame.total_reviews.where(valid_reviews))

    with np.load(PREPARED) as data:
        partitions = ('train', 'val', 'test')
        ids = np.concatenate([data[f'id_{part}'].astype(np.int64) for part in partitions])
        matrix = np.concatenate([data[f'X_{part}'] for part in partitions])
    vocabulary = json.loads(VOCAB.read_text(encoding='utf-8'))
    rows = pd.Index(ids).get_indexer(frame.appid)
    if (rows < 0).any() or matrix.shape[1] != len(vocabulary):
        raise ValueError('El índice y los vectores preparados son incompatibles.')
    vectors = matrix[rows]
    coordinates = None
    if PCA.exists():
        try:
            projection = joblib.load(PCA)
            # Solo las dos primeras componentes del PCA ajustado con entrenamiento.
            coordinates = (vectors - projection.mean_) @ projection.components_[:2].T
        except (OSError, ValueError, AttributeError):
            log.exception('No se pudo cargar la proyección PCA del catálogo.')
    model_version = hashlib.sha256(MODEL.read_bytes() + VOCAB.read_bytes()).hexdigest()[:16]
    return Catalog(frame, vectors, vocabulary, model_version, coordinates, joblib.load(MODEL)['names'])


def warm_catalog():
    global catalog
    catalog = None
    try:
        if TEST_CATALOG:      # solo para medir con catálogos más grandes (tests/prueba_catalogo.py)
            catalog = joblib.load(TEST_CATALOG)
            return
        paths = (INDEX, SOURCE, PREPARED, VOCAB, MODEL, PCA)
        revision = tuple(path.stat().st_mtime_ns if path.exists() else None for path in paths)
        catalog = build_catalog(revision)
    except (OSError, ValueError, HTTPException):
        log.exception('El catálogo avanzado no está disponible.')


def current_catalog():
    if catalog is None:
        raise HTTPException(503, 'Catálogo avanzado no disponible. Comprueba sus datos y artefactos.')
    return catalog


def filtered_games(
    query: str | None = Query(None, min_length=1, max_length=100),
    q: str | None = Query(None, max_length=100),
    genre: str | None = Query(None, max_length=100),
    include_tags: list[str] | None = Query(None, max_length=30),
    exclude_tags: list[str] | None = Query(None, max_length=30),
    cluster_id: int | None = Query(None, ge=0),
    year_min: int | None = Query(None, ge=1, le=9999),
    year_max: int | None = Query(None, ge=1, le=9999),
    price_min: float | None = Query(None, ge=0, allow_inf_nan=False),
    price_max: float | None = Query(None, ge=0, allow_inf_nan=False),
    currency: str | None = Query(None, min_length=3, max_length=3),
    min_positive_ratio: float | None = Query(None, ge=0, le=1),
    is_free: bool | None = None,
    hide_adult: bool | None = None,
    sort: Literal['relevance', 'name', 'year', 'price', 'reviews'] = 'relevance',
    order: Literal['asc', 'desc'] = 'asc',
):
    """Filtros y orden comunes a la búsqueda y a la exportación. Devuelve (catálogo, filas ordenadas)."""
    if query is not None:     # búsqueda simple de la fase 2: no usa estos filtros
        return None, None
    for minimum, maximum in ((year_min, year_max), (price_min, price_max)):
        if minimum is not None and maximum is not None and minimum > maximum:
            raise HTTPException(422, 'El mínimo debe ser menor o igual que el máximo.')
    if (price_min is not None or price_max is not None or sort == 'price') and currency is None:
        raise HTTPException(422, 'Selecciona una moneda para filtrar u ordenar por precio.')

    data = current_catalog()
    include = set(include_tags or [])
    exclude = set(exclude_tags or [])
    currency = currency.upper() if currency else None
    for facet, value in (('genres', genre), ('clusters', cluster_id), ('currencies', currency)):
        if value is not None and value not in data.facet_values[facet]:
            raise HTTPException(422, f'Valor desconocido para {facet}.')
    if not (include | exclude) <= data.facet_values['tags']:
        raise HTTPException(422, 'Alguna etiqueta del filtro no está en el catálogo.')

    term = normalize_name(q or '')
    keep = np.ones(len(data.frame), dtype=bool)
    found = None
    if q and q.strip():
        found = data.name_index.rows(term)
        keep[:] = False
        keep[found] = True
    if hide_adult is not False:
        keep &= ~data.adult
    values = data.columns
    for column, value in (('cluster', cluster_id), ('currency', currency), ('is_free', is_free)):
        if value is not None:
            keep &= values[column] == value
    for column, value, compare in (
        ('release_year', year_min, np.greater_equal), ('release_year', year_max, np.less_equal),
        ('final_price', price_min, np.greater_equal), ('final_price', price_max, np.less_equal),
        ('positive_ratio', min_positive_ratio, np.greater_equal),
    ):
        if value is not None:
            keep &= compare(values[column], value)      # un dato faltante (NaN) nunca cumple el filtro
    required = [data.by_genre[genre]] if genre is not None else []
    required += [data.by_tag[tag] for tag in include]
    for rows in required:
        has = np.zeros(len(keep), dtype=bool)
        has[rows] = True
        keep &= has
    for tag in exclude:
        keep[data.by_tag[tag]] = False

    if sort == 'relevance':
        ordered = data.order('total_reviews', order == 'desc' and not term)
    else:
        column = {'name': '_search', 'year': 'release_year', 'price': 'final_price', 'reviews': 'positive_ratio'}[sort]
        ordered = data.order(column, order == 'asc')
    rows = ordered[keep[ordered]]
    if sort == 'relevance' and term:
        rank = np.array([data.name_index.rank(row, term) for row in rows], dtype=np.int64)
        rows = rows[np.argsort(rank if order == 'asc' else -rank, kind='stable')]
    return data, rows


@router.get('/games')
def search_games(
    query: str | None = Query(None, min_length=1, max_length=100),
    limit: int = Query(20, ge=1, le=50),
    offset: int = Query(0, ge=0),
    page: int = Query(1, ge=1),
    page_size: int = Query(25, ge=1, le=100),
    q: str | None = Query(None, max_length=100),
    hide_adult: bool | None = None,
    selected=Depends(filtered_games),
):
    if query is not None:
        if q is not None:
            raise HTTPException(422, 'Usa query o q para la búsqueda.')
        return legacy_search(query, limit, offset, bool(hide_adult))
    data, rows = selected
    start = min((page - 1) * page_size, len(rows))
    return {'items': data.games(rows[start:start + page_size]), 'total': len(rows), 'page': page,
            'page_size': page_size, 'model_version': data.model_version}


@router.get('/games/export')
def export_games(selected=Depends(filtered_games)):
    """Descarga en CSV los juegos que cumplen los filtros activos, con su tipología (RF-11)."""
    data, rows = selected
    if data is None:
        raise HTTPException(422, 'Usa q para exportar.')
    return Response(data.csv(rows), media_type='text/csv; charset=utf-8',
                    headers={'Content-Disposition': 'attachment; filename="juegos_steam.csv"'})


@router.get('/games/facets')
def facets():
    return current_catalog().facets


@router.get('/games/{appid}')
def game(appid: int = PathParam(gt=0), hide_adult: bool = True):
    data = current_catalog()
    return data.games([data.row(appid, hide_adult)])[0]


@router.get('/games/{appid}/similar')
def similar_games(
    appid: int = PathParam(gt=0), metric: Metric = 'jaccard',
    scope: Literal['all', 'same_cluster'] = 'all', limit: int = Query(20, ge=1, le=100),
    hide_adult: bool = True,
):
    data = current_catalog()
    reference = data.row(appid, hide_adult)
    if not data.counts[reference]:
        raise HTTPException(422, 'El juego de referencia carece de etiquetas del modelo.')
    cluster = data.columns['cluster']
    mask = data.counts > 0
    mask[reference] = False
    if hide_adult:
        mask &= ~data.adult
    if scope == 'same_cluster':
        mask &= cluster == cluster[reference]
    scores = np.where(mask, data.score_all(reference, metric), -1.0)
    limit = min(limit, int(mask.sum()))
    rows = np.empty(0, dtype=np.int64)
    if limit:
        cut = np.partition(scores, len(scores) - limit)[len(scores) - limit]   # puntaje del último que entra
        rows = np.flatnonzero(scores >= cut)
        rows = rows[np.lexsort((data.columns['appid'][rows], -scores[rows]))][:limit]
    items = data.games(rows, compact=True)
    for item, row, score in zip(items, rows, scores[rows]):
        item.update(similarity=float(score), shared_tags=data.shared_tags(reference, row))
    return {'reference_appid': appid, 'metric': metric, 'scope': scope,
            'model_version': data.model_version, 'items': items}


@router.get('/compare')
def compare_games(ids: list[int] = Query(min_length=2, max_length=3), metric: Metric = 'jaccard', hide_adult: bool = True):
    if len(set(ids)) != len(ids) or min(ids) <= 0:
        raise HTTPException(422, 'Selecciona dos o tres identificadores positivos y distintos.')
    data = current_catalog()
    rows = [data.row(appid, hide_adult) for appid in ids]
    games = data.games(rows)
    tag_sets = [set(game['tags']) for game in games]
    pairs = []
    for first, second in combinations(range(len(ids)), 2):
        left, right = rows[first], rows[second]
        score = data.score(left, np.array([right]), metric)[0]
        pairs.append({'appid_a': ids[first], 'appid_b': ids[second],
                      'similarity': float(score) if np.isfinite(score) else None,
                      'same_cluster': games[first]['cluster'] == games[second]['cluster'],
                      'shared_tags': data.shared_tags(left, right)})
    return {'games': games, 'metric': metric, 'common_tags': sorted(set.intersection(*tag_sets)),
            'unique_tags_by_game': {appid: sorted(tags.difference(*(other for other in tag_sets if other is not tags)))
                                   for appid, tags in zip(ids, tag_sets)},
            'pairwise_similarity': pairs, 'model_version': data.model_version}


@router.get('/map/points')
def map_points(cluster_id: int | None = Query(None, ge=0), hide_adult: bool = True, limit: int = Query(2500, ge=1, le=5000)):
    data = current_catalog()
    key = (cluster_id, hide_adult, limit)
    if key in data.maps:      # la muestra es la misma para todos: se calcula y serializa una sola vez
        return Response(data.maps[key], media_type='application/json')
    frame = data.frame.iloc[data.map_order]
    if hide_adult:
        frame = frame.loc[~frame.adult_content]
    if cluster_id is not None:
        if cluster_id not in data.facet_values['clusters']:
            raise HTTPException(422, 'Tipología desconocida.')
        frame = frame.loc[frame.cluster.eq(cluster_id)]
    total = len(frame)
    if total > limit:
        groups = frame.groupby('cluster', sort=True)
        quotas = groups.size() * (limit / total)
        allocated = quotas.astype(int)
        for cluster in (quotas - allocated).nlargest(limit - allocated.sum()).index:
            allocated.loc[cluster] += 1
        rows = frame.index[groups.cumcount().lt(frame.cluster.map(allocated))]
    else:
        rows = frame.index
    body = json.dumps({'projection': 'PCA', 'model_version': data.model_version, 'total_matching': total,
                       'sample_size': len(rows), 'points': data.map_points(rows)},
                      ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    if len(data.maps) < 64:
        data.maps[key] = body
    return Response(body, media_type='application/json')


@router.get('/map/points/{appid}')
def map_point(appid: int = PathParam(gt=0), hide_adult: bool = True):
    data = current_catalog()
    return {'projection': 'PCA', 'model_version': data.model_version,
            'point': data.map_points([data.row(appid, hide_adult)])[0]}
