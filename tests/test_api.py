"""Pruebas reproducibles del prototipo local con modelos preentrenados."""
import numpy as np
import pytest
from fastapi.testclient import TestClient
from api.catalog import similarity_scores
from api.main import app

def test_health_and_profiles():
 with TestClient(app) as c:
  health=c.get('/health').json()
  assert health['model_loaded'] is True and health['model_version'].startswith('tfidf')
  profiles=c.get('/profiles').json()
  assert len(profiles) == len(c.get('/clusters').json()) >= 8
  assert sum(p['n_games'] for p in profiles) == 82649
  assert len(c.get('/tags').json()['tags']) == 150

def test_prediction_explanation_and_validation():
 with TestClient(app) as c:
  response=c.post('/predict',json={'tags':['Action','FPS','Shooter']})
  assert response.status_code == 200
  payload=response.json()
  k=len(c.get('/profiles').json())
  assert 0<=payload['cluster']<k and payload['second_cluster']!=payload['cluster']
  assert payload['distance_to_centroid']>=0 and payload['margin']>=0
  # la explicación solo habla de tags presentes y la tipología asignada es la primera alternativa
  assert {x['tag'] for x in payload['contributions']} <= {'Action','FPS','Shooter'}
  assert payload['alternatives'][0]['cluster']==payload['cluster']
  assert c.post('/predict',json={'tags':['NOT_IN_VOCABULARY']}).status_code == 422
  assert c.post('/predict',json={'tags':[]}).status_code == 422
  assert c.post('/predict',json={'tags':['Action']*21}).status_code == 422

def test_explain_catalog_game_matches_catalog_cluster():
 with TestClient(app) as c:
  game=c.get('/games/620').json()
  explanation=c.get('/explain/620').json()
  assert explanation['cluster']==game['cluster']
  assert all(x['tag'] in game['tags'] for x in explanation['contributions'])

def test_admin_route_requires_token():
 with TestClient(app) as c:
  assert c.post('/admin/reload').status_code in (401,403)
  assert c.post('/admin/reload',headers={'X-Admin-Token':'incorrecto'}).status_code in (401,403)

def test_linear_rule_and_exact_shap_match_kmeans():
 import joblib
 from pathlib import Path
 from src import tipologia as tp
 root=Path(__file__).resolve().parents[1]
 m=joblib.load(root/'artifacts/modelo_tfidf.joblib')
 km=joblib.load(root/'artifacts/kmeans_tfidf.joblib')
 X=np.load(root/'data/prepared.npz')['X_test'][:500].astype(float)
 T=tp.transform(X,m['idf'])
 assert (tp.scores(T,m['centers']).argmax(1)==km.predict(T)).all()
 for row in T[:50]:
  e=tp.explain(row,m['centers'],m['vocab'],top=200)
  # suma de aportes + valor base = margen entre el grupo asignado y el segundo (propiedad de SHAP)
  assert abs(sum(x['aporte'] for x in e['aportes'])+e['valor_base']-e['margen_puntaje'])<1e-3

def test_search_interface_and_monitor():
 with TestClient(app) as c:
  assert c.get('/games?query=Counter-Strike').status_code==200
  assert c.get('/ui').status_code==200
  assert c.get('/map.png').status_code==200
  assert c.get('/metrics').status_code==200
  monitor=c.get('/monitor').json()
  assert {'calls','p95_latency_ms','ambiguous_pct','psi_clusters','psi_status'} <= set(monitor)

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


def test_export_csv_uses_active_filters():
    import csv
    import io
    params = {'q': 'portal', 'include_tags': 'Puzzle', 'sort': 'name'}
    with TestClient(app) as client:
        search = client.get('/games', params={**params, 'page_size': 100}).json()
        response = client.get('/games/export', params=params)
        assert response.status_code == 200 and response.headers['content-type'].startswith('text/csv')
        rows = list(csv.DictReader(io.StringIO(response.content.decode('utf-8-sig'))))
        assert len(rows) == search['total'] >= 2
        assert [int(row['appid']) for row in rows[:100]] == [game['appid'] for game in search['items']]
        assert int(rows[0]['tipologia']) == search['items'][0]['cluster'] + 1
        assert all('Puzzle' in row['tags'].split('; ') for row in rows)
        assert client.get('/games/export?include_tags=not-a-catalog-tag').status_code == 422


def test_sus_score_and_fleiss_kappa():
    from src.usabilidad import puntaje_sus
    from src.validacion_humana import fleiss_kappa
    assert puntaje_sus([5, 1] * 5) == 100 and puntaje_sus([3] * 10) == 50 and puntaje_sus([1, 5] * 5) == 0
    assert fleiss_kappa([[3, 0], [0, 3], [3, 0], [0, 3]]) == pytest.approx(1)
    # ejemplo de referencia habitual, 14 evaluadores y 5 categorías: kappa = 0,210
    table = [[0, 0, 0, 0, 14], [0, 2, 6, 4, 2], [0, 0, 3, 5, 6], [0, 3, 9, 2, 0], [2, 2, 8, 1, 1],
             [7, 7, 0, 0, 0], [3, 2, 6, 3, 0], [2, 5, 3, 2, 2], [6, 5, 2, 1, 0], [0, 2, 2, 3, 7]]
    assert fleiss_kappa(table) == pytest.approx(.210, abs=.001)


def test_every_classification_is_logged():
    with TestClient(app) as client:
        before = client.get('/monitor').json()['calls']
        for _ in range(5):
            assert client.post('/predict', json={'tags': ['Horror', 'First-Person']}).status_code == 200
        assert client.get('/monitor').json()['calls'] == before + 5
