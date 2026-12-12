
from pathlib import Path
from threading import Lock

import numpy as np
from onnx.reference import ReferenceEvaluator


MODEL_NAME = "mnist"
MODEL_VERSION = "1"

MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "mnist.onnx"
)


class MNISTModel:

    def __init__(self):
        self.model = ReferenceEvaluator(str(MODEL_PATH))

        self.input_name = self.model.input_names[0]
        self.output_name = self.model.output_names[0]

        self.input_shape = [1, 1, 28, 28]
        self.output_shape = [1, 10]

        self.datatype = "FP32"
        self.lock = Lock()

    def predict(self, data):

        array = np.asarray(data, dtype=np.float32)
        array = array.reshape(self.input_shape)

        with self.lock:
            outputs = self.model.run(
                None,
                {self.input_name: array}
            )

        return outputs[0]

    def metadata(self):

        return {
            "name": MODEL_NAME,
            "versions": [MODEL_VERSION],
            "platform": "onnx_onnxv1",
            "inputs": [
                {
                    "name": self.input_name,
                    "datatype": self.datatype,
                    "shape": self.input_shape
                }
            ],
            "outputs": [
                {
                    "name": self.output_name,
                    "datatype": self.datatype,
                    "shape": self.output_shape
                }
            ]
        }
