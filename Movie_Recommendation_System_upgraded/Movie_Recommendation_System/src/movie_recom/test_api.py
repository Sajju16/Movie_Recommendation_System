from __future__ import annotations

import json

import requests

BASE = "http://127.0.0.1:5000"


def main() -> None:
    print("=== Personalized recommendations (warm user) ===")
    resp = requests.post(f"{BASE}/recommend", json={"user_id": 1, "topk": 5}, timeout=10)
    resp.raise_for_status()
    print(json.dumps(resp.json(), indent=2))

    print("\n=== Cold-start recommendations (unknown user) ===")
    resp = requests.post(f"{BASE}/recommend", json={"user_id": 999999, "topk": 5}, timeout=10)
    resp.raise_for_status()
    print(json.dumps(resp.json(), indent=2))

    print("\n=== Trending ===")
    resp = requests.get(f"{BASE}/trending?topk=5", timeout=10)
    resp.raise_for_status()
    print(json.dumps(resp.json(), indent=2))

    print("\n=== Similar movies (movieId=1, Toy Story) ===")
    resp = requests.get(f"{BASE}/similar/1?topk=5", timeout=10)
    resp.raise_for_status()
    print(json.dumps(resp.json(), indent=2))


if __name__ == "__main__":
    main()
