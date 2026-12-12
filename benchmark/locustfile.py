
import math
import random

from locust import HttpUser, task, constant
from locust.exception import StopUser


class MNISTUser(HttpUser):

    wait_time = constant(0)

    def on_start(self):
        # Получаем сигнатуру модели
        response = self.client.get(
            "/v2/models/mnist",
            name="Model metadata",
            timeout=10
        )

        if response.status_code != 200:
            raise StopUser()

        metadata = response.json()
        input_info = metadata["inputs"][0]

        self.output_info = metadata["outputs"][0]

        size = math.prod(input_info["shape"])

        # Генерируем тестовое изображение
        self.payload = {
            "inputs": [
                {
                    "name": input_info["name"],
                    "datatype": input_info["datatype"],
                    "shape": input_info["shape"],
                    "data": [
                        random.random()
                        for _ in range(size)
                    ]
                }
            ]
        }

    @task
    def inference(self):

        with self.client.post(
            "/v2/models/mnist/infer",
            json=self.payload,
            name="MNIST inference",
            catch_response=True,
            timeout=30
        ) as response:

            if response.status_code != 200:
                response.failure(
                    f"HTTP {response.status_code}"
                )
                return

            try:
                result = response.json()
                output = result["outputs"][0]

                if (
                    result["model_name"] != "mnist"
                    or output["name"] != self.output_info["name"]
                    or output["datatype"] != "FP32"
                    or output["shape"] != [1, 10]
                    or len(output["data"]) != 10
                    or not all(
                        math.isfinite(x)
                        for x in output["data"]
                    )
                ):
                    response.failure("Invalid model output")
                    return

                response.success()

            except (ValueError, KeyError, TypeError, IndexError):
                response.failure("Invalid response format")
