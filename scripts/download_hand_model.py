from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
EXPECTED = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccfbcf3607cde1"
DEST = Path(__file__).resolve().parents[1] / "models" / "hand_landmarker.task"


def main():
    DEST.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(URL, timeout=60) as response:
        payload = response.read()
    actual = sha256(payload).hexdigest()
    if actual != EXPECTED:
        raise SystemExit(f"SHA-256 mismatch: {actual}")
    DEST.write_bytes(payload)
    print(f"Verified {DEST} ({len(payload)} bytes), SHA-256 {actual}")


if __name__ == "__main__":
    main()
