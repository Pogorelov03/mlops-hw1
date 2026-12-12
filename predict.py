
import numpy as np
from onnx.reference import ReferenceEvaluator

# Загружаем модель
model = ReferenceEvaluator("models/mnist.onnx")

# Создаём тестовое изображение
image = np.zeros((1, 1, 28, 28), dtype=np.float32)

# Получаем имя входного тензора
input_name = model.input_names[0]

# Выполняем inference
outputs = model.run(None, {input_name: image})

scores = outputs[0]

print("Input shape:", image.shape)
print("Output shape:", scores.shape)
print("Scores:", scores)
print("Predicted digit:", np.argmax(scores))
