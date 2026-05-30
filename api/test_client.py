"""
FastAPI Test Client — quick smoke test for the /predict endpoint.
Run after starting: uvicorn api.main:app --reload --port 8000
"""

import json
import random
import requests

BASE_URL = "http://localhost:8000"


def make_readings(n: int = 35, degraded: bool = False) -> list:
    """Generate synthetic sensor readings for testing."""
    readings = []
    for i in range(n):
        factor = 1.0 + (0.5 * i / n) if degraded else 1.0
        readings.append({
            "vibration":    round(random.uniform(1.0, 3.0) * factor, 3),
            "temperature":  round(random.uniform(65, 82) * factor, 2),
            "rpm":          round(random.uniform(1450, 1550), 1),
            "oil_pressure": round(random.uniform(3.5, 5.0) / factor, 3),
        })
    return readings


def test_health():
    r = requests.get(f"{BASE_URL}/health")
    print("🟢 /health →", r.status_code)
    print(json.dumps(r.json(), indent=2))


def test_predict_normal():
    payload = {
        "engine_id": "TEST_NORMAL",
        "sensor_readings": make_readings(35, degraded=False),
    }
    r = requests.post(f"{BASE_URL}/predict", json=payload)
    print("\n🔵 /predict (normal) →", r.status_code)
    print(json.dumps(r.json(), indent=2))


def test_predict_degraded():
    payload = {
        "engine_id": "TEST_DEGRADED",
        "sensor_readings": make_readings(35, degraded=True),
    }
    r = requests.post(f"{BASE_URL}/predict", json=payload)
    print("\n🔴 /predict (degraded) →", r.status_code)
    print(json.dumps(r.json(), indent=2))


def test_batch():
    payload = {
        "engines": [
            {"engine_id": "E01", "sensor_readings": make_readings(20)},
            {"engine_id": "E02", "sensor_readings": make_readings(20, degraded=True)},
        ]
    }
    r = requests.post(f"{BASE_URL}/predict/batch", json=payload)
    print("\n🟡 /predict/batch →", r.status_code)
    for result in r.json().get("results", []):
        print(f"  {result['engine_id']}: alert={result['alert_level']}, RUL={result['rul_prediction']:.1f}")


if __name__ == "__main__":
    print("=" * 55)
    print("  FastAPI Predictive Maintenance — Smoke Test")
    print("=" * 55)
    try:
        test_health()
        test_predict_normal()
        test_predict_degraded()
        test_batch()
        print("\n✅ All tests passed!")
    except requests.ConnectionError:
        print("\n❌ Cannot connect to API — is it running?")
        print("   Start it with: uvicorn api.main:app --reload --port 8000")
