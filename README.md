# LSM-Vision static v0.1

Aplicación para reconocer 21 señas estáticas de la Lengua de Señas Mexicana (LSM), usando MediaPipe Hand Landmarker y un SVM RBF ya entrenado. Acepta imagen, video y webcam. Esta versión no reconoce señas dinámicas.

## Requisitos e instalación

Se requiere Python 3.11. El proyecto funciona con CPU y no necesita descargar el dataset de entrenamiento ni reentrenar el SVM.

### Windows (PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts\download_hand_model.py
```

### Linux (bash)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/download_hand_model.py
```

En Linux, si falta `venv`, instálalo con el gestor de paquetes de tu distribución (por ejemplo, `python3.11-venv` en Debian/Ubuntu). OpenCV necesita acceso a cámara para el modo webcam; concede ese permiso al usuario que ejecuta la aplicación.

El modelo binario de MediaPipe no se distribuye aquí. Revisa primero sus condiciones actuales en [models/README.md](models/README.md). El descargador obtiene el archivo desde la URL oficial y valida el SHA-256 antes de guardarlo.

## Ejecución

Ejecuta desde la raíz del repositorio. Los ejemplos usan el entorno virtual ya activado.

Windows:

```powershell
python scripts\run_app.py --image ruta\imagen.jpg --trust-local-classifier
python scripts\run_app.py --video ruta\video.mp4 --trust-local-classifier
python scripts\run_app.py --camera 0 --backend any --trust-local-classifier
```

Linux:

```bash
python scripts/run_app.py --image ruta/imagen.jpg --trust-local-classifier
python scripts/run_app.py --video ruta/video.mp4 --trust-local-classifier
python scripts/run_app.py --camera 0 --backend any --trust-local-classifier
```

El backend `any` usa `cv2.CAP_ANY`, opción admitida en Windows y Linux; OpenCV selecciona el backend disponible. En Linux también se puede probar `--backend v4l2` si `any` no abre la cámara. Para cerrar, usa X, Q o Esc. La aplicación libera la cámara al salir o al ocurrir un error. El clasificador Joblib sólo se carga con `--trust-local-classifier`, porque los archivos Joblib pueden ejecutar código.

## Arquitectura

MediaPipe detecta 21 puntos de la mano. `src/data_pipeline/features.py` los normaliza a 63 características; `src/inference/engine.py` valida y ejecuta el SVM; `src/app/runner.py` gestiona imagen, video y webcam. El modelo incluido está en `models/selected_v1.joblib`.

SHA-256 del SVM incluido: `444f6fefdbaec86fdcce3b091b4de230ad9924d71ee3164be8649686a3cccd09`.

## Resultados académicos

El SVM RBF con StandardScaler obtuvo F1 macro promedio de 0.92945 (desviación entre folds 0.00730) en validación cruzada agrupada por participante. El informe de cierre, incluida la evaluación independiente y sus limitaciones, está en [docs/PHASE_02_04_CIERRE.md](docs/PHASE_02_04_CIERRE.md). Estas métricas no garantizan el mismo resultado para cada persona o cámara.

## Limitaciones y atribución

El sistema clasifica las 21 clases estáticas del dataset; no interpreta movimiento, frases ni contexto. Iluminación, orientación, encuadre y ejecución pueden afectar las predicciones. No es una herramienta clínica ni un traductor conversacional.

Dataset: [Mexican Sign Language Alphabet (static signs only), Zenodo record 10067509](https://zenodo.org/records/10067509), distribuido bajo CC BY 4.0. Los datos no se incluyen. Consulta el registro para la atribución completa y sus condiciones.

## Pruebas

Con el entorno virtual activo, en Windows o Linux:

```bash
python -m pytest -q
```
