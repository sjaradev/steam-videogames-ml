"""Pruebas reproducibles del prototipo local con modelos preentrenados."""
import numpy as np
import pytest
from fastapi.testclient import TestClient
from api.catalog import similarity_scores
from api.main import app

def test_health_and_profiles():
 with TestClient(app) as c:
  assert c.get('/health').json()['model_loaded'] is True
  assert len(c.get('/profiles').json()) == 12
  assert len(c.get('/tags').json()['tags']) == 150

def test_prediction_and_validation():
 with TestClient(app) as c:
  response=c.post('/predict',json={'tags':['Action','FPS','Shooter']})
  assert response.status_code == 200
  payload=response.json()
  assert 0<=payload['cluster']<12
  assert payload['distance_to_centroid']>=0
  assert c.post('/predict',json={'tags':['NOT_IN_VOCABULARY']}).status_code == 422
  assert c.post('/predict',json={'tags':[]}).status_code == 422

def test_search_interface_and_monitor():
 with TestClient(app) as c:
  assert c.get('/games?query=Counter-Strike').status_code==200
  assert c.get('/ui').status_code==200
  assert c.get('/map.png').status_code==200
  assert c.get('/metrics').status_code==200
  assert c.get('/monitor').status_code==200

def test_search_ranking_normalization_and_pagination():
 with TestClient(app) as c:
  response=c.get('/games',params={'query':'  COUNTER strike  ','limit':1})
  assert response.status_code==200
  first=response.json()
  assert first['results'][0]['name']=='Counter-Strike'
  assert first['has_more'] is True
  second=c.get('/games',params={'query':'counter-strike','limit':1,'offset':1}).json()
  assert second['matches']==first['matches']
  assert second['results'][0]['appid']!=first['results'][0]['appid']
  assert c.get('/games',params={'query':'   '}).json()['results']==[]
  assert c.get('/games',params={'query':'***'}).json()['results']==[]
  hidden=c.get('/games',params={'query':'love','hide_adult':True}).json()
  assert all(not g['adult_content'] for g in hidden['results'])


def test_advanced_search_applies_filters_before_pagination():
    params = {'q': 'portal', 'include_tags': ['Puzzle', 'First-Person'], 'exclude_tags': ['Horror'],
              'year_min': 2000, 'price_max': 15, 'currency': 'USD', 'min_positive_ratio': .8,
              'sort': 'name', 'page_size': 1}
    with TestClient(app) as client:
        first = client.get('/games', params=params).json()
        second = client.get('/games', params={**params, 'page': 2}).json()
        assert first['total'] == second['total'] >= 2
        assert first['items'][0]['appid'] != second['items'][0]['appid']
        for game in first['items'] + second['items']:
            assert {'Puzzle', 'First-Person'} <= set(game['tags'])
            assert 'Horror' not in game['tags'] and not game['adult_content']
            assert game['currency'] == 'USD' and game['final_price'] <= 15
            assert game['release_year'] >= 2000 and game['positive_ratio'] >= .8
        assert client.get('/games?price_max=10').status_code == 422
        assert client.get('/games?year_min=2010&year_max=2009').status_code == 422
        assert client.get('/games?include_tags=not-a-catalog-tag').status_code == 422
        assert client.get('/games?q=___nothing_matches_9f4___&genre=Action&include_tags=Puzzle').json()['items'] == []


def test_binary_similarity_including_zero_vectors():
    vectors = np.array([[1, 1, 0], [0, 1, 1], [0, 0, 1], [0, 0, 0]], dtype=np.uint8)
    counts = vectors.sum(axis=1, dtype=np.int32)
    rows = np.arange(len(vectors))
    np.testing.assert_allclose(similarity_scores(vectors, counts, 0, rows, 'jaccard'), [1, 1 / 3, 0, 0])
    np.testing.assert_allclose(similarity_scores(vectors, counts, 0, rows, 'cosine'), [1, .5, 0, np.nan])
    assert np.isnan(similarity_scores(vectors, counts, 3, np.array([3]), 'jaccard')[0])


def test_similarity_and_comparison_agree_for_catalog_games():
    with TestClient(app) as client:
        reference = client.get('/games/620').json()
        result = client.get('/games/620/similar?scope=same_cluster&limit=10').json()
        assert len(result['items']) == 10
        scores = [game['similarity'] for game in result['items']]
        assert scores == sorted(scores, reverse=True)
        assert all(0 <= score <= 1 for score in scores)
        assert all(game['cluster'] == reference['cluster'] and game['appid'] != 620 for game in result['items'])
        other = result['items'][0]
        ids = [620, other['appid'], 10]
        comparison = client.get('/compare', params={'ids': ids}).json()
        assert [game['appid'] for game in comparison['games']] == ids
        assert len(comparison['pairwise_similarity']) == 3
        pair = comparison['pairwise_similarity'][0]
        assert pair['similarity'] == pytest.approx(other['similarity'])
        assert pair['same_cluster'] and pair['shared_tags'] == other['shared_tags']
        tag_sets = {game['appid']: set(game['tags']) for game in comparison['games']}
        assert set(comparison['common_tags']) == set.intersection(*tag_sets.values())
        assert set(comparison['unique_tags_by_game']['620']) == tag_sets[620] - tag_sets[ids[1]] - tag_sets[10]
        assert client.get('/compare?ids=620&ids=620').status_code == 422


def test_map_is_reproducible_and_adult_filter_applies_to_direct_routes():
    with TestClient(app) as client:
        params = {'cluster_id': 2, 'limit': 19}
        first = client.get('/map/points', params=params).json()
        assert first == client.get('/map/points', params=params).json()
        assert first['projection'] == 'PCA' and first['total_matching'] > first['sample_size'] == 19
        assert all(point['cluster_id'] == 2 for point in first['points'])
        assert len({point['appid'] for point in first['points']}) == 19
        assert all(np.isfinite([point['x'], point['y']]).all() for point in first['points'])
        point = first['points'][0]
        assert client.get(f"/map/points/{point['appid']}").json()['point'] == point

        unfiltered = client.get('/games', params={'include_tags': 'Nudity', 'hide_adult': False}).json()
        adult_game = next(game for game in unfiltered['items'] if game['adult_content'])
        appid = adult_game['appid']
        for path in (f'/games/{appid}', f'/games/{appid}/similar', f'/map/points/{appid}', f'/compare?ids=620&ids={appid}'):
            assert client.get(path).status_code == 404
        assert client.get(f'/map/points/{appid}?hide_adult=false').status_code == 200
        assert client.get('/games?include_tags=Nudity').json()['total'] == 0
