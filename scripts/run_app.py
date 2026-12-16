"""Launch the local OpenCV hand-visualization app."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.app.runner import CaptureError, run_app
from src.data_pipeline.features import HandFeatureExtractor
from src.inference.engine import InferenceEngine, load_model_bundle


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--backend", choices=["any", "dshow", "msmf", "v4l2"], default="any")
    parser.add_argument("--hand-model", type=Path, default=project_root / "models" / "hand_landmarker.task")
    parser.add_argument("--classifier", type=Path, default=project_root / "models" / "selected_v1.joblib")
    parser.add_argument("--trust-local-classifier", action="store_true", help="Explicitly trust this local Joblib file")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--threshold-validated", action="store_true")
    args = parser.parse_args()
    if args.image and args.video:
        parser.error("choose either --image or --video")
    if not args.hand_model.is_file():
        parser.error(f"MediaPipe hand model missing: {args.hand_model}")
    bundle = None
    if args.classifier.exists():
        if args.trust_local_classifier:
            bundle = load_model_bundle(args.classifier, trusted_local=True)
        else:
            print("Classifier present but not loaded. Pass --trust-local-classifier only for a trusted local file.")
    else:
        print(f"Clasificador no disponible: no se encontró el modelo local {args.classifier}.")
    detector = HandFeatureExtractor(args.hand_model)
    try:
        engine = InferenceEngine(detector, bundle, rejection_threshold=args.threshold,
                                 threshold_validated=args.threshold_validated)
        return run_app(engine, image=args.image, video=args.video, camera=args.camera, backend=args.backend)
    except KeyboardInterrupt:
        return 130
    except (CaptureError, FileNotFoundError) as exc:
        print(f"No se pudo iniciar la entrada: {exc}")
        return 2
    finally:
        detector.close()


if __name__ == "__main__":
    raise SystemExit(main())
