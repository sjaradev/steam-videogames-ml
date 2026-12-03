"""Consultas del catálogo y similitud sobre los vectores binarios del modelo."""

import hashlib
import json
import logging
import re
import unicodedata
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Path as PathParam, Query

from src.prepare import parse_tags

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / 'data/catalog_index.csv'
SOURCE = ROOT / 'app_dataset_20260907_20260918.csv'
PREPARED = ROOT / 'data/prepared.npz'
VOCAB = ROOT / 'data/vocab.json'
MODEL = ROOT / 'artifacts/modelo_tfidf.joblib'
PCA = ROOT / 'artifacts/pca.joblib'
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


def similarity_scores(vectors, counts, reference, rows, metric):
    active = np.flatnonzero(vectors[reference])
    shared = vectors[np.ix_(rows, active)].sum(axis=1, dtype=np.int32)
    if metric == 'jaccard':
        denominator = counts[reference] + counts[rows] - shared
    else:
        denominator = np.sqrt(counts[reference] * counts[rows])
    return np.divide(shared, denominator, out=np.full(len(rows), np.nan), where=denominator > 0)


class Catalog:
    def __init__(self, frame, vectors, vocabulary, model_version, coordinates):
        self.frame = frame
        self.vectors = vectors
        self.counts = vectors.sum(axis=1, dtype=np.int32)
        self.vocabulary = np.asarray(vocabulary)
        self.model_version = model_version
        self.coordinates = coordinates
        self.rows_by_id = {appid: row for row, appid in enumerate(frame.appid)}
        self.map_order = np.random.default_rng(42).permutation(len(frame))
        self.facets = {
            'genres': sorted({genre for genres in frame.genres for genre in genres}),
            'tags': sorted({tag for tags in frame.tags for tag in tags}),
            'clusters': sorted(int(cluster) for cluster in frame.cluster.unique()),
            'currencies': sorted(frame.currency.dropna().unique()),
        }
        self.facet_values = {key: set(values) for key, values in self.facets.items()}

    def row(self, appid, hide_adult):
        row = self.rows_by_id.get(appid)
        if row is None or (hide_adult and self.frame.at[row, 'adult_content']):
            raise HTTPException(404, 'Juego no disponible con los filtros actuales.')
        return row

    def games(self, rows, *, compact=False):
        columns = ['appid', 'name', 'cluster', 'adult_content', 'is_free', 'total_reviews',
                   'genres', 'release_year', 'final_price', 'currency', 'positive_reviews', 'positive_ratio']
        if not compact:
            columns.append('tags')
        page = self.frame.loc[rows, columns].astype(object)
        return page.where(page.notna(), None).to_dict('records')

    def score(self, reference, rows, metric):
        return similarity_scores(self.vectors, self.counts, reference, rows, metric)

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
    return Catalog(frame, vectors, vocabulary, model_version, coordinates)


def warm_catalog():
    global catalog
    catalog = None
    try:
        paths = (INDEX, SOURCE, PREPARED, VOCAB, MODEL, PCA)
        revision = tuple(path.stat().st_mtime_ns if path.exists() else None for path in paths)
        catalog = build_catalog(revision)
    except (OSError, ValueError, HTTPException):
        log.exception('El catálogo avanzado no está disponible.')


def current_catalog():
    if catalog is None:
        raise HTTPException(503, 'Catálogo avanzado no disponible. Comprueba sus datos y artefactos.')
    return catalog


@router.get('/games')
def search_games(
    query: str | None = Query(None, min_length=1, max_length=100),
    limit: int = Query(20, ge=1, le=50),
    offset: int = Query(0, ge=0),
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
    page: int = Query(1, ge=1),
    page_size: int = Query(25, ge=1, le=100),
    sort: Literal['relevance', 'name', 'year', 'price', 'reviews'] = 'relevance',
    order: Literal['asc', 'desc'] = 'asc',
):
    if query is not None:
        if q is not None:
            raise HTTPException(422, 'Usa query o q para la búsqueda.')
        return legacy_search(query, limit, offset, bool(hide_adult))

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

    frame = data.frame
    term = normalize_name(q or '')
    if q and q.strip():
        frame = frame.loc[match_names(frame, term)]
    if hide_adult is not False:
        frame = frame.loc[~frame.adult_content]
    for column, value in (('cluster', cluster_id), ('currency', currency), ('is_free', is_free)):
        if value is not None:
            frame = frame.loc[frame[column].eq(value)]
    for column, value, method in (
        ('release_year', year_min, 'ge'), ('release_year', year_max, 'le'),
        ('final_price', price_min, 'ge'), ('final_price', price_max, 'le'),
        ('positive_ratio', min_positive_ratio, 'ge'),
    ):
        if value is not None:
            frame = frame.loc[getattr(frame[column], method)(value)]
    if genre is not None:
        frame = frame.loc[frame.genres.map(lambda genres: genre in genres).astype(bool)]
    if include or exclude:
        frame = frame.loc[frame.tags.map(lambda tags: include.issubset(tags) and exclude.isdisjoint(tags)).astype(bool)]

    if sort == 'relevance' and term:
        frame = frame.assign(_rank=relevance(frame['_search'], term)).sort_values(
            ['_rank', 'total_reviews', 'appid'], ascending=[order == 'asc', False, True],
        )
    elif sort == 'relevance':
        frame = frame.sort_values(['total_reviews', 'appid'], ascending=[order == 'desc', True], na_position='last')
    else:
        column = {'name': '_search', 'year': 'release_year', 'price': 'final_price', 'reviews': 'positive_ratio'}[sort]
        frame = frame.sort_values([column, 'appid'], ascending=[order == 'asc', True], na_position='last')
    start = min((page - 1) * page_size, len(frame))
    rows = frame.index[start:start + page_size]
    return {'items': data.games(rows), 'total': len(frame), 'page': page, 'page_size': page_size,
            'model_version': data.model_version}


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
    frame = data.frame
    mask = frame.appid.ne(appid) & (data.counts > 0)
    if hide_adult:
        mask &= ~frame.adult_content
    if scope == 'same_cluster':
        mask &= frame.cluster.eq(frame.at[reference, 'cluster'])
    rows = frame.index[mask].to_numpy()
    scores = data.score(reference, rows, metric)
    order = np.lexsort((frame.loc[rows, 'appid'].to_numpy(), -scores))[:limit]
    items = data.games(rows[order], compact=True)
    for item, row, score in zip(items, rows[order], scores[order]):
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
    return {'projection': 'PCA', 'model_version': data.model_version, 'total_matching': total,
            'sample_size': len(rows), 'points': data.map_points(rows)}


@router.get('/map/points/{appid}')
def map_point(appid: int = PathParam(gt=0), hide_adult: bool = True):
    data = current_catalog()
    return {'projection': 'PCA', 'model_version': data.model_version,
            'point': data.map_points([data.row(appid, hide_adult)])[0]}
