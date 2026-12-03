# ACIF104 · Semana 9 · Grupo 11

**Mapa de tipologías de videojuegos de Steam**. Proyecto del Grupo 11 para ACIF104 (UNAB). Agrupamos los juegos de Steam según sus tags para descubrir tipologías más específicas que los géneros oficiales, y las mostramos en una aplicación web que explica cada clasificación.

- Sitio publicado (versión estática): https://sjaradev.github.io/steam-videogames-ml/
- Integrantes: Fernando Flores Tobar, Mario Toro Muñoz y Sergio Jara Astete.

## Qué cambió en la fase 3

| Tema | Fase 2 | Fase 3 |
|---|---|---|
| Modelo principal | K-Means binario, k = 12 | K-Means sobre TF-IDF normalizado (coseno), k = 14 elegido con Jaccard en validación |
| Comparación | Redes con 10.000 juegos y 20 épocas | Todas las técnicas con 57.853 juegos; redes con parada temprana; se suman K-Modes y jerárquico con Jaccard |
| Explicación | SHAP solo en el informe | Aporte SHAP exacto de cada tag en la interfaz (`/predict` y `/explain/{appid}`) |
| Monitoreo | Conteo y latencia media | Latencia p95, asignaciones ambiguas y deriva de tipologías (PSI) |
| Escalabilidad | Argumentada | Prueba de carga con hasta 100 usuarios concurrentes (`tests/prueba_carga.py`) |
| Balanceo | 3 técnicas sobre 25.000 juegos | Línea base sin balanceo + 3 técnicas, con todo el conjunto de entrenamiento |
| Repositorio | Versiones mínimas (`>=`), sustituto de 60 MB y registros versionados | Versiones exactas, sustitutos y registros fuera de Git (`.gitignore`) |

## Datos originales y reproducibilidad

El CSV original está en la raíz del repositorio: `app_dataset_20260907_20260918.csv`. Su SHA-256 es:

`45930a2ab0eefd8349ae2932ea56bcf0443da65ee632640d7fb467decfefb18d`

Esquema (15 columnas): `appid, name, genres, positive_reviews, total_reviews, tags, coming_soon, release_date, release_date_raw, is_free, currency, initial_price, final_price, discount_percent, fetched_at`.

- Archivo original: 187.115 registros.
- Filtro: juegos lanzados, al menos 10 reseñas y tags válidos del vocabulario.
- Matriz final: 82.649 videojuegos × 150 tags.
- Partición con semilla 42: 57.853 entrenamiento; 12.397 validación; 12.399 prueba.
- El vocabulario y el IDF se calculan solo con entrenamiento; k se elige con validación; prueba se usa una sola vez.
- **No** se usan los géneros como verdad de terreno; los nombres de las tipologías son provisionales.

## Instalación

Python 3.13 (los resultados se generaron con esa versión; se requiere 3.11 o superior). Las versiones de `requirements.txt` son exactas para que los resultados y los modelos guardados se puedan reproducir.

Windows (PowerShell):

```powershell
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Linux o macOS:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

No se necesita GPU: todo corre en CPU.

## Reproducir los resultados

Desde la raíz del proyecto. Los pasos 1 a 3 son los de la fase 2 y dejan los datos y los modelos de referencia; los pasos 4 a 9 son los de la fase 3.

```bash
# 1-3. Preparación, análisis exploratorio y modelos de la fase 2
python -m src.prepare --csv app_dataset_20260907_20260918.csv --tags-column tags --reviews-column total_reviews --coming-soon-column coming_soon --id-column appid --n-tags 150 --min-reviews 10
python -m src.eda --csv app_dataset_20260907_20260918.csv
python -m src.experiment --k 12 --epochs 20 --max-train-dl 10000 --seed 42

# 4. Comparación de 6 técnicas clásicas y 3 redes con el mismo presupuesto de datos (≈ 20 min)
python -m src.comparacion_fase3 --parte clasicos
python -m src.comparacion_fase3 --parte redes
python -m src.comparacion_fase3 --parte figuras

# 5. Coocurrencia de tags, elección de k y modelo final TF-IDF + coseno
python -m src.modelo_fase3 --parte coocurrencia
python -m src.modelo_fase3 --parte seleccion_k
python -m src.modelo_fase3 --parte final --k 14

# 6. Clasificador sustituto con balanceo y explicaciones SHAP
python -m src.modelo_fase3 --parte sustituto
python -m src.modelo_fase3 --parte shap

# 7. Catálogo y perfiles de las tipologías
python -m src.build_catalog --csv app_dataset_20260907_20260918.csv

# 8. Formulario para validar los nombres con personas externas
python -m src.validacion_humana --parte formulario

# 9. Sitio estático para GitHub Pages (carpeta site/)
python -m src.build_static
```

Las salidas quedan en `results/fase3/` (JSON con todas las métricas) y `results/figures/` (figuras 15 a 23). Los artefactos livianos del modelo (`artifacts/modelo_tfidf.joblib`, `artifacts/kmeans_tfidf.joblib`) están en el repositorio para probar la aplicación sin reentrenar. Los sustitutos (`artifacts/surrogate*.joblib`) pesan más de 60 MB y no se versionan: los crea el paso 6.

**Advertencias metodológicas.** Las métricas del bosque aleatorio sustituto miden cuánto reproduce la asignación de K-Means, no si las tipologías son correctas. El jerárquico (Ward y Jaccard) se entrena con 8.000 juegos porque su memoria crece con el cuadrado de las filas. SHAP global se calcula sobre el sustituto; la explicación de cada juego en la interfaz es exacta para el modelo principal porque su margen de decisión es lineal en los tags ponderados (ver `src/tipologia.py`).

## Aplicación web (backend FastAPI)

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

- Interfaz: http://127.0.0.1:8000/ui
- Documentación OpenAPI: http://127.0.0.1:8000/docs

La interfaz permite buscar juegos con filtros, ver juegos similares, comparar hasta tres juegos, explorar las tipologías, clasificar un juego nuevo por sus tags y ver por qué quedó en esa tipología (aporte de cada tag, tipologías alternativas y aviso si la asignación es ambigua), un mapa interactivo y el monitoreo.

Rutas principales: `GET /health`, `/tags`, `/clusters`, `/profiles`, `/games`, `/games/facets`, `/games/{appid}`, `/games/{appid}/similar`, `/compare`, `/explain/{appid}`, `/map/points`, `/metrics`, `/monitor`, `/ui` y `POST /predict`. `POST /admin/reload` recarga un modelo reentrenado y exige el encabezado `X-Admin-Token` con el valor de la variable de entorno `ACIF_ADMIN_TOKEN`.

El monitoreo registra en SQLite cada clasificación (tipología, distancia al centro, margen, si fue ambigua, número de tags, versión del modelo y latencia) y `/monitor` resume latencia media y p95, porcentaje de asignaciones ambiguas y el PSI de la distribución de tipologías frente a la del catálogo (estable < 0,10; revisar 0,10–0,25; alerta > 0,25).

Seguridad: las entradas se validan con Pydantic (1 a 20 tags del vocabulario; error 422 si no), no se guardan datos personales y la ruta administrativa exige token. Para exponer el backend a Internet hay que ponerlo detrás de HTTPS.

## Versión estática en GitHub Pages

GitHub Pages solo sirve archivos y no puede ejecutar FastAPI. Por eso `src/build_static.py` exporta el catálogo, los perfiles y el modelo (14 centros × 150 tags y el IDF) a JSON, y `frontend/assets/static-api.js` responde las mismas rutas dentro del navegador. La interfaz es la misma; el monitoreo en esa versión queda guardado solo en el navegador de quien la usa.

El flujo `.github/workflows/pages.yml` genera y publica el sitio en cada push que cambie el frontend o el modelo. Configuración única en GitHub: **Settings → Pages → Source: GitHub Actions**. Para publicar desde la rama `test`, agregarla en **Settings → Environments → github-pages → Deployment branches**.

Para probar el sitio en local:

```bash
python -m src.build_static
python -m http.server 8090 --directory site      # abrir http://127.0.0.1:8090/
```

## Pruebas

```bash
pytest -q                                          # 11 pruebas de la API y del modelo
uvicorn api.main:app --port 8000 --workers 2       # en otra terminal, para la prueba de carga
python tests/prueba_carga.py --url http://127.0.0.1:8000 --usuarios 1 10 25 50 100 --segundos 30
```

Las pruebas automáticas cubren carga del modelo, perfiles y vocabulario, clasificación y su explicación, validación de entradas, ruta administrativa sin token, búsqueda avanzada, similitud, comparador, mapa y filtro de contenido adulto. También comprueban que la regla de `src/tipologia.py` da la misma tipología que `KMeans.predict` y que la suma de los aportes SHAP más el valor base es igual al margen.

## Estructura

```
app_dataset_20260907_20260918.csv  Dataset original de Steam (187.115 registros)
api/main.py                        Backend FastAPI: clasificación, explicación, monitoreo y administración
api/catalog.py                     Búsqueda avanzada, similares, comparador y mapa
frontend/index.html                Interfaz (servida en /ui y en GitHub Pages)
frontend/assets/                   app.js, map.js, ui.js, styles.css y static-api.js (modo estático)
frontend/app.py                    Frontend Streamlit alternativo (opcional)
src/prepare.py                     Filtros, particiones y vocabulario
src/eda.py                         Calidad de datos, atípicos y visualizaciones
src/experiment.py                  Modelos de la fase 2 y arquitectura de los autoencoders
src/jaccard_utils.py               Jaccard dentro del grupo, referencia nula y distancias
src/comparacion_fase3.py           Comparación de 9 técnicas con la misma tabla de métricas
src/modelo_fase3.py                Coocurrencia, selección de k, modelo final, balanceo y SHAP
src/tipologia.py                   Regla de asignación y explicación SHAP exacta del modelo principal
src/build_catalog.py               Perfiles de las tipologías y catálogo de consulta
src/build_static.py                Sitio estático para GitHub Pages
src/validacion_humana.py           Formulario de validación y kappa de Fleiss
src/validez_tipologias.py          Validez de la fase 2 (referencias nulas, TF-IDF y LDA)
tests/test_api.py                  Pruebas automáticas
tests/prueba_carga.py              Prueba de carga con usuarios concurrentes
docs/                              Capturas de la interfaz y formulario de validación
data/                              Catálogo indexado, vocabulario y matrices procesadas
artifacts/                         Modelos entrenados
results/                           Métricas (JSON), figuras 01 a 23 y perfiles
.github/workflows/pages.yml        Publicación automática en GitHub Pages
```
