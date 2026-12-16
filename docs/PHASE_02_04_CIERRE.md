# Cierre de fases 02–04 — extracción, entrenamiento y evaluación

Ejecución local: 15 de diciembre de 2026. No se modificaron las particiones publicadas ni se usó `test` para seleccionar características, hiperparámetros, modelo o umbral. Los archivos de datos, modelos y resultados se mantienen locales y excluidos de Git.

## 1. Auditoría de datos y particiones

El manifiesto reconstruido desde el archivo extraído contiene 279,716 rutas únicas e imágenes legibles en 21 clases. La clase escrita en el nombre del archivo coincide con la carpeta para todas las filas revisadas. La partición original se mantuvo exactamente:

| Partición | Filas | Participantes |
|---|---:|---|
| `train` | 252,097 | S1–S17 y S19 |
| `test` | 27,619 | S18 y S20 |

No existe participante compartido entre particiones. `train` tiene 1,131 combinaciones existentes de participante/clase/grupo `A/B/C`; el origen carece de las tres combinaciones de S9/N, y el muestreo conserva esa ausencia sin imputación. El test exportado contiene 126 combinaciones de participante/clase/grupo.

El manifiesto de origen tuvo SHA-256 `be0c31d6bc1fb7cb1eb3c52ae1d688c5c8c482b7029789570e4fdca1afcb9768`. El manifiesto de test reproducido, con S18 y S20 únicamente, tiene SHA-256 `07cf3fdceb7f32889299f190624fc03ebe7ac05d5feef477e4ac0019a5922ff5` y está en `results/phase02_04/test_manifest_27619.csv`.

El piloto estratificado de 210 imágenes de `train` produjo 207 detecciones `ok` y 3 `no_hand`. Los 207 vectores tienen exactamente 63 valores finitos; todos reportaron handedness `Left`. El piloto sirvió para validar el extractor, no para entrenar ni medir desempeño.

## 2. Muestreo y extracción de características

Los tres niveles se generaron con semilla 42, sin reemplazo y de forma anidada: 6, 16 y hasta 30 imágenes por cada combinación existente. Cada fila sigue perteneciendo a la partición original `train`.

| Nivel | Filas seleccionadas | Detecciones válidas | Rechazos | Cobertura del extractor | Detección `no_hand` | `ambiguous_hands` |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 6,786 | 6,697 | 89 | 98.69% | 86 | 3 |
| 16 | 18,096 | 17,856 | 240 | 98.67% | 234 | 6 |
| 30 | 33,930 | 33,460 | 470 | 98.61% | 454 | 16 |

El nivel 30 incluye 33,930 de las 252,097 filas de `train` (13.46%). Sus 33,460 vectores `ok` tienen exactamente 63 componentes finitos; hubo 0 vectores de dimensión incorrecta y 0 no finitos. En detecciones válidas, 33,227 fueron `Left` y 233 `Right`. La cobertura fue 99.36% en grupo A, 98.37% en B y 98.11% en C. Se cronometraron 1,228.1 s de extracción acumulada con reuso verificable de las muestras anidadas; 27.63 imágenes/s y pico RSS muestreado de 506,404,864 bytes. El reuso exige coincidencia de ruta, configuración, normalización y hash de modelo.

La extracción final del test procesó las 27,619 filas en 987.7 s (27.96 imágenes/s), con pico RSS de 332,615,680 bytes. Obtuvo 27,286 detecciones válidas y 333 rechazos (318 `no_hand`, 15 `ambiguous_hands`), cobertura 98.79%, 0 vectores mal dimensionados y 0 no finitos. Hubo 26,936 detecciones `Left` y 350 `Right`. SHA-256 del CSV extraído: `26b69a63b0c99075f14421474300529f2ad05ec0243055f9e5566f076bece9b1`.

Los manifiestos de muestra, conteos por clase/participante/grupo/combinación y resúmenes de extracción están en `results/phase02_04/`. Cada lote es reanudable por checkpoints; los rechazos se conservan como filas sin vector.

## 3. Entrenamiento y selección

Se compararon SVM RBF (`Pipeline(StandardScaler, SVC)`) y Random Forest en tres folds deterministas agrupados por participante, usando exclusivamente detecciones de `train`. Los mismos participantes por fold se usaron en los dos modelos y los tres tamaños:

| Fold | Participantes de validación | Filas ajuste/validación en nivel 30 |
|---:|---|---:|
| 1 | S3, S9, S10, S14, S16, S17 | 22,292 / 11,168 |
| 2 | S1, S2, S6, S7, S13, S15 | 22,261 / 11,199 |
| 3 | S4, S5, S8, S11, S12, S19 | 22,367 / 11,093 |

En cada fold no hubo participante compartido entre ajuste y validación; los 21 rótulos estuvieron presentes en ambos lados. Para SVM se exploraron `C ∈ {1, 5}` y `class_weight ∈ {None, balanced}`. Para Random Forest se probaron profundidad `None/24` y ponderación `None/balanced_subsample`, con 100 árboles y `max_features=sqrt`. La selección usó F1 macro promedio entre folds.

| Muestra por combinación | Modelo | Parámetros seleccionados por CV | Accuracy media | Precision macro | Recall macro | F1 macro (DE entre folds) |
|---:|---|---|---:|---:|---:|---:|
| 6 | SVM | C=5, sin pesos | 0.90354 | 0.90591 | 0.90401 | 0.90386 (0.00917) |
| 6 | Random Forest | 100 árboles, sin límite de profundidad, `sqrt`, `balanced_subsample` | 0.86650 | 0.87027 | 0.86722 | 0.86746 (0.01276) |
| 16 | SVM | C=5, sin pesos | 0.91901 | 0.92096 | 0.91934 | 0.91924 (0.00726) |
| 16 | Random Forest | 100 árboles, profundidad 24, `sqrt`, `balanced_subsample` | 0.88368 | 0.88664 | 0.88415 | 0.88434 (0.00937) |
| 30 | SVM | C=5, pesos balanceados | 0.92921 | 0.93058 | 0.92956 | 0.92945 (0.00730) |
| 30 | Random Forest | 100 árboles, profundidad 24, `sqrt`, `balanced_subsample` | 0.89558 | 0.89821 | 0.89602 | 0.89618 (0.00809) |

La ganancia de F1 macro SVM fue 0.01537 de 6 a 16 y 0.01021 de 16 a 30. Se eligió el nivel 30 porque superó el criterio de 0.01 fijado para considerar su costo adicional. Los dos modelos del nivel 30 se congelaron antes de extraer el test. El SVM fue el ganador por CV y es el modelo predeterminado de la app.

Artefacto SVM: `results/phase02_04/training_30/model_artifacts/svm_v1.joblib`, SHA-256 `444f6fefdbaec86fdcce3b091b4de230ad9924d71ee3164be8649686a3cccd09`. Copia local para la aplicación: `models/selected_v1.joblib`, mismo hash. Random Forest: `results/phase02_04/training_30/model_artifacts/random_forest_v1.joblib`, SHA-256 `25a0d0348f64adcaa582c4dbb82e705b26a1c98643908bcb4ee38f96fd131347`.

### Comandos de reproducción en PowerShell

Con el entorno virtual instalado y la extracción auditada en `D:\LSM-Vision-data`:

```powershell
$pythonExe = '.\.venv\Scripts\python.exe'
$manifestPath = 'D:\LSM-Vision-data\audit_extracted\manifest.csv'
$datasetRoot = 'D:\LSM-Vision-data\extracted_7zip'

& $pythonExe scripts\sample_manifest.py --manifest $manifestPath --output results\phase02_04\training_sample_30.csv --per-combination 30 --seed 42
& $pythonExe scripts\extract_features.py --manifest results\phase02_04\training_sample_30.csv --root $datasetRoot --output results\phase02_04\training_features_30.csv --model models\hand_landmarker.task --checkpoint-every 100
& $pythonExe scripts\train_models.py --features results\phase02_04\training_features_30.csv --output results\phase02_04\training_30 --seed 42 --selected-model-output models\selected_v1.joblib
& $pythonExe scripts\split_manifest.py --manifest $manifestPath --partition test --output results\phase02_04\test_manifest_27619.csv --expected-rows 27619
& $pythonExe scripts\extract_features.py --manifest results\phase02_04\test_manifest_27619.csv --root $datasetRoot --output results\phase02_04\test_features_27619.csv --model models\hand_landmarker.task --checkpoint-every 100
& $pythonExe scripts\evaluate_models.py --features results\phase02_04\test_features_27619.csv --svm results\phase02_04\training_30\model_artifacts\svm_v1.joblib --random-forest results\phase02_04\training_30\model_artifacts\random_forest_v1.joblib --output results\phase02_04\test_evaluation --expected-rows 27619 --trust-local-models
```

Para rehacer la comparación, repetir muestreo, extracción y entrenamiento para `06` y `16` usando `--per-combination 6/16` y rutas `training_sample_06/16.csv`, `training_features_06/16.csv` y `training_06/16`. La opción `--reuse-features` puede acelerar muestras anidadas, pero solo reutiliza filas cuando coinciden hashes y configuración.

## 4. Evaluación final en test

Esta evaluación se ejecutó una vez después de congelar los dos artefactos. `test_used_for_model_selection=false`. Las métricas **condicionales** usan únicamente las 27,286 filas detectadas; las métricas **extremo a extremo** usan las 27,619 filas de test, y cada rechazo cuenta como predicción incorrecta. Las medias macro usan las 21 clases.

| Modelo | Denominador | Accuracy | Precision macro | Recall macro | F1 macro |
|---|---|---:|---:|---:|---:|
| SVM | detecciones válidas (n=27,286) | 0.93037 | 0.93270 | 0.92978 | 0.92996 |
| SVM | todas las filas (n=27,619) | 0.91915 | 0.93270 | 0.91876 | 0.92440 |
| Random Forest | detecciones válidas (n=27,286) | 0.90284 | 0.90407 | 0.90248 | 0.90243 |
| Random Forest | todas las filas (n=27,619) | 0.89196 | 0.90407 | 0.89175 | 0.89708 |

### SVM por clase

La cobertura mide detecciones válidas sobre todas las filas de cada clase. F1 extremo a extremo cuenta rechazos como errores. El CSV incluye precisión, recall, F1 y soporte condicional y extremo a extremo para los dos modelos.

| Clase | n | Rechazos | Cobertura | F1 extremo a extremo |
|---|---:|---:|---:|---:|
| A | 1,423 | 4 | 99.72% | 0.9492 |
| B | 1,338 | 13 | 99.03% | 0.9279 |
| C | 1,300 | 1 | 99.92% | 0.9923 |
| D | 1,406 | 56 | 96.02% | 0.9258 |
| E | 1,367 | 71 | 94.81% | 0.8772 |
| F | 1,395 | 2 | 99.86% | 0.9553 |
| G | 1,229 | 3 | 99.76% | 0.9449 |
| H | 1,300 | 10 | 99.23% | 0.9559 |
| I | 1,335 | 10 | 99.25% | 0.9242 |
| L | 1,361 | 6 | 99.56% | 0.9806 |
| M | 1,256 | 15 | 98.81% | 0.8891 |
| N | 1,292 | 17 | 98.68% | 0.9064 |
| O | 1,391 | 23 | 98.35% | 0.9079 |
| P | 1,300 | 6 | 99.54% | 0.9673 |
| R | 1,303 | 11 | 99.16% | 0.8890 |
| S | 1,273 | 49 | 96.15% | 0.9109 |
| T | 1,301 | 33 | 97.46% | 0.9176 |
| U | 1,241 | 0 | 100.00% | 0.8458 |
| V | 1,254 | 0 | 100.00% | 0.8560 |
| W | 1,288 | 2 | 99.84% | 0.9528 |
| Y | 1,266 | 1 | 99.92% | 0.9362 |

### SVM por grupo y participante

| Segmento | n | Cobertura | F1 condicional | F1 extremo a extremo |
|---|---:|---:|---:|---:|
| Grupo A | 9,439 | 99.77% | 0.9975 | 0.9963 |
| Grupo B | 8,841 | 99.76% | 0.9536 | 0.9525 |
| Grupo C | 9,339 | 96.89% | 0.8334 | 0.8205 |
| S18 | 13,086 | 98.58% | 0.9417 | 0.9349 |
| S20 | 14,533 | 98.99% | 0.9199 | 0.9154 |

Por handedness, las detecciones de test fueron 26,936 `Left` y 350 `Right`. El F1 macro condicional SVM fue 0.9346 para `Left` y 0.5709 para `Right`; el subconjunto `Right` es pequeño y desbalanceado entre clases, por lo que no permite inferir una causa ni generalizar su cifra. En `train` también predominó `Left` (33,227 frente a 233). MediaPipe advierte que el etiquetado Left/Right depende de la orientación de entrada, especialmente si la imagen está reflejada; el pipeline no refleja ni rota imágenes ([documentación de MediaPipe Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker?tab=Python)).

Los rechazos no se ocultan: en este test fueron 318 `no_hand` y 15 `ambiguous_hands`. Los archivos con matriz de confusión condicional y extremo a extremo para cada modelo, junto con tablas completas, son:

- [Resultados por clase](../results/phase02_04/test_evaluation/test_results_by_class.csv), [por grupo](../results/phase02_04/test_evaluation/test_results_by_group.csv), [por participante](../results/phase02_04/test_evaluation/test_results_by_participant.csv) y [por handedness](../results/phase02_04/test_evaluation/test_results_by_handedness.csv).
- [Resumen JSON de evaluación](../results/phase02_04/test_evaluation/test_evaluation_summary.json).
- Matrices SVM: [condicional CSV](../results/phase02_04/test_evaluation/svm_test_conditional_confusion.csv), [condicional PNG](../results/phase02_04/test_evaluation/svm_test_conditional_confusion.png), [extremo a extremo CSV](../results/phase02_04/test_evaluation/svm_test_end_to_end_confusion.csv), [extremo a extremo PNG](../results/phase02_04/test_evaluation/svm_test_end_to_end_confusion.png).
- Matrices Random Forest: [condicional PNG](../results/phase02_04/test_evaluation/random_forest_test_conditional_confusion.png) y [extremo a extremo PNG](../results/phase02_04/test_evaluation/random_forest_test_end_to_end_confusion.png); sus CSV también están en `results/phase02_04/test_evaluation/`.

## 5. Verificación de inferencia y cámara

- Una imagen de `train` (clase A) devolvió `ok`, etiqueta A y 21 landmarks; el overlay anotado se ve legible en `results/phase02_04/inference_smoke_annotated.png`.
- Se generó un video local de 30 frames repitiendo esa misma imagen de `train`: se leyeron e infirieron 30/30 frames, todos con etiqueta A; latencia total media aproximada 41.1 ms por frame. Esto comprueba decodificación continua y el flujo de inferencia, pero no movimiento ni variación temporal de una seña.
- Una imagen `no_hand` de `train` fue rechazada como `no_hand`. Ninguna imagen de test se usó en estos smoke tests.
- La cámara index 0 con backend MSMF se abrió a 640×480 y procesó 120 frames en 4.26 s (28.15 FPS), sin lecturas fallidas. La vista disponible durante esa prueba no contenía una mano, así que los 120 estados fueron `no_hand`; no se registraron imágenes.
- La app de cámara quedó abierta para revisión manual. La validación de que los landmarks y la etiqueta se actualicen al poner una seña real frente a la cámara queda pendiente de confirmación visual del usuario.

## 6. Alcance, límites y archivos

- El clasificador usa landmarks normalizados de 63 valores para señas estáticas. No es un modelo de señas dinámicas ni de frases.
- Solo 13.46% de las filas originales de `train` participaron en la muestra final de ajuste; el test contiene dos participantes (S18 y S20). La evaluación es evidencia para esta partición, no garantía de generalización fuera de ella.
- `Left/Right` no se refleja ni se usa como característica; el subconjunto `Right` es muy escaso. El siguiente paso metodológico es conseguir más ejemplos representativos de ambas lateralidades y revisar el rendimiento por clase/grupo.
- El SVM produce un `decision_function_score`; Random Forest produce una fracción de votos no calibrada. Ninguna se presenta como probabilidad. No se calibraron probabilidades ni se fijó umbral de rechazo.
- La selección y las métricas macro respetan sus denominadores; se proporcionan archivos completos por clase, grupo, participante y handedness. Los segmentos de test no se usaron para cambiar el modelo.
- El binario MediaPipe y los Joblib locales se cargan solo desde archivos locales confiables. Las carpetas `models/` y `results/` continúan ignoradas por Git; no se preparó un paquete con el dataset o artefactos pesados.

Pruebas finales: `pytest -q` — 18 aprobadas y 14 avisos de deprecación de Matplotlib/pyparsing; `compileall` — aprobado. No se realizó commit, push ni merge.
