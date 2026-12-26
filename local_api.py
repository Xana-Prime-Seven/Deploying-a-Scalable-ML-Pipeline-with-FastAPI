"""Send real HTTP requests to the running local FastAPI service."""

import httpx

BASE_URL = "http://127.0.0.1:8000"

data = {
    "age": 37,
    "workclass": "Private",
    "fnlgt": 178356,
    "education": "HS-grad",
    "education-num": 10,
    "marital-status": "Married-civ-spouse",
    "occupation": "Prof-specialty",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 0,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States",
}


def main():
    """Print the server's actual greeting and inference response."""
    with httpx.Client(timeout=15.0, trust_env=False) as client:
        response = client.get(f"{BASE_URL}/")
        print(f"GET / status code: {response.status_code}")
        response.raise_for_status()
        print(f"Welcome message: {response.json()['message']}")

        response = client.post(f"{BASE_URL}/data/", json=data)
        print(f"POST /data/ status code: {response.status_code}")
        response.raise_for_status()
        print(f"Prediction result: {response.json()['result']}")


if __name__ == "__main__":
    main()
