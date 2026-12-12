# MLOps HW1 — MNIST Inference Service

## Описание проекта

Веб-сервис машинного обучения для классификации рукописных цифр, реализованный в соответствии с Open Inference Protocol V2 REST.

Проект выполнен в рамках домашнего задания по MLOps и включает контейнеризацию модели, автоматизированное тестирование, CI/CD и публикацию Docker-образа в публичном OCI Registry.

## Модель

- Hugging Face: https://huggingface.co/onnxmodelzoo/mnist-8
- Задача: Image Classification.
- Формат: ONNX.
- Входной тензор: [1, 1, 28, 28].
- Выходной тензор: [1, 10].
- Тип данных: FP32.
- Механизм исполнения: ONNX ReferenceEvaluator.

## Технологический стек

- Python 3.12
- FastAPI
- Uvicorn
- ONNX
- NumPy
- Docker
- GitHub Actions
- GitHub Container Registry
- Locust

Locust используется только для нагрузочного тестирования и не входит в итоговый Docker-образ.

## Запуск сервиса

Публичный Docker-образ:

`ghcr.io/pogorelov03/mlops-hw1:latest`

Скачивание образа:

```bash
docker pull --platform linux/amd64 ghcr.io/pogorelov03/mlops-hw1:latest
```

Запуск контейнера:

```bash
docker run --rm \
  --platform linux/amd64 \
  --cpus=4 \
  --memory=16g \
  -p 8080:8080 \
  ghcr.io/pogorelov03/mlops-hw1:latest
```

Сервис доступен по адресу http://localhost:8080.

На компьютерах Apple Silicon образ запускается с использованием эмуляции AMD64. Ограничения ресурсов контейнера могут быть адаптированы под возможности Docker-хоста.

Модель и необходимые зависимости включены в Docker-образ. Дополнительное скачивание модели при запуске не требуется.

## API

Спецификация: https://github.com/kserve/open-inference-protocol

| Method | Endpoint | Description |
|---|---|---|
| GET | /v2 | Server metadata |
| GET | /v2/health/live | Liveness |
| GET | /v2/health/ready | Readiness |
| GET | /v2/models/mnist | Model metadata |
| GET | /v2/models/mnist/ready | Model readiness |
| POST | /v2/models/mnist/infer | Model inference |

Также поддерживаются версионные эндпоинты модели с версией 1.

Swagger UI: http://localhost:8080/docs

Получение метаданных модели:

```bash
curl http://localhost:8080/v2/models/mnist
```

Проверка inference:

```bash
python3 test_request.py
```

Клиентский скрипт автоматически получает сигнатуру модели и формирует соответствующий запрос.

## Тестирование

Для проверки корректности API и устойчивости к некорректным входным данным реализованы автоматизированные тесты на основе unittest.

```bash
python3 tests/test_fuzzing.py
```

Проверяются:

- Health и Metadata API.
- Корректные и случайные входные данные.
- Некорректные размерности тензоров.
- Некорректные типы данных.
- Отсутствующие поля.
- NaN и Infinity.
- Несуществующие модели и версии.
- Случайные мутации входных тензоров.
- Работоспособность сервера после ошибочных запросов.

Локальная проверка исправленного Docker-образа: 20 из 20 тестовых методов успешно пройдены, включая проверку parameters и формата ошибок при некорректном UTF-8.

## CI/CD

GitHub Actions автоматически выполняет:

1. Получение исходного кода.
2. Сборку Docker-образа linux/amd64.
3. Проверку ограничения размера образа.
4. Запуск тестового контейнера.
5. Проверку готовности сервиса.
6. Проверку совместимости Python-зависимостей.
7. Inference и fuzzing-тестирование.
8. Публикацию образа в GitHub Container Registry при успешном прохождении проверок.

Конфигурация: `.github/workflows/ci-cd.yml`.

Docker-образ публикуется с тегом latest и тегом, соответствующим SHA коммита.

## Нагрузочное тестирование

Нагрузочное тестирование проведено с использованием Locust 2.48.0.

| Users | RPS | Avg, ms | P95, ms | P99, ms | Errors |
|---:|---:|---:|---:|---:|---:|
| 1 | 101.04 | 9.77 | 12 | 16 | 0 |
| 10 | 139.96 | 71.27 | 87 | 130 | 0 |
| 50 | 147.52 | 333.21 | 350 | 370 | 0 |
| 100 | 146.68 | 654.32 | 700 | 700 | 0 |
| 200 | 138.03 | 1317.24 | 1900 | 3600 | 0 |

Всего выполнено 40 577 inference-запросов без ошибок.

Максимальная измеренная пропускная способность составляет 147,52 RPS.

Испытания проводились на Apple M2 с эмуляцией AMD64. Результаты характеризуют производительность в данном окружении.

Подробный отчёт: [BENCHMARK.md](BENCHMARK.md).

Сценарий тестирования: `benchmark/locustfile.py`.

Первичные результаты: `benchmark/results/`.

## Структура проекта

- `app/main.py` — реализация REST API.
- `app/model.py` — загрузка модели и inference.
- `models/mnist.onnx` — предобученная модель.
- `tests/test_fuzzing.py` — автоматизированное тестирование.
- `benchmark/` — нагрузочные испытания.
- `.github/workflows/ci-cd.yml` — CI/CD pipeline.
- `Dockerfile` — описание сборки контейнера.
- `requirements.txt` — Python-зависимости.
- `BENCHMARK.md` — отчёт о нагрузочном тестировании.

## Репозиторий

https://github.com/Pogorelov03/mlops-hw1