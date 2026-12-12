
import json
import urllib.request


BASE_URL = "http://localhost:8080"

# Получаем метаданные модели
with urllib.request.urlopen(
    f"{BASE_URL}/v2/models/mnist"
) as response:
    metadata = json.load(response)

input_info = metadata["inputs"][0]

# Формируем запрос
payload = {
    "id": "test-001",
    "inputs": [
        {
            "name": input_info["name"],
            "shape": input_info["shape"],
            "datatype": input_info["datatype"],
            "data": [0.0] * 784
        }
    ]
}

request = urllib.request.Request(
    url=f"{BASE_URL}/v2/models/mnist/infer",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
    method="POST"
)

# Отправляем запрос
with urllib.request.urlopen(request) as response:
    result = json.load(response)

print("Server response:")
print(json.dumps(result, indent=4))

scores = result["outputs"][0]["data"]

prediction = max(
    range(len(scores)),
    key=lambda i: scores[i]
)

print("Predicted digit:", prediction)
