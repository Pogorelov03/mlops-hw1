
import onnx

model = onnx.load("models/mnist.onnx")

# Проверяем корректность модели
onnx.checker.check_model(model)

print("Model is valid")

# Исключаем веса модели из списка входных тензоров
initializer_names = {
    item.name for item in model.graph.initializer
}

print("\nINPUTS:")
for item in model.graph.input:
    if item.name not in initializer_names:
        print(item)

print("\nOUTPUTS:")
for item in model.graph.output:
    print(item)
