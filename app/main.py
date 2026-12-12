
import numpy as np

from fastapi import FastAPI, Body, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.model import (
    MNISTModel,
    MODEL_NAME,
    MODEL_VERSION
)


app = FastAPI(
    title="MNIST Inference Server",
    version="1.0.0"
)

model = MNISTModel()


# Обработка ошибок в формате Open Inference Protocol

@app.exception_handler(StarletteHTTPException)
async def http_error_handler(request: Request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": str(exc.detail)}
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc):
    return JSONResponse(
        status_code=400,
        content={"error": "Invalid request body"}
    )


def check_model(model_name, model_version):

    if model_name != MODEL_NAME:
        raise HTTPException(
            status_code=404,
            detail="Model not found"
        )

    if model_version != MODEL_VERSION:
        raise HTTPException(
            status_code=404,
            detail="Model version not found"
        )


# SERVER METADATA

@app.get("/v2")
def server_metadata():
    return {
        "name": "mnist-inference-server",
        "version": "1.0.0",
        "extensions": []
    }


# HEALTH API

@app.get("/v2/health/live")
def server_live():
    return {"live": True}


@app.get("/v2/health/ready")
def server_ready():
    return {"live": True}


@app.get("/v2/models/{model_name}/ready")
@app.get(
    "/v2/models/{model_name}/versions/{model_version}/ready"
)
def model_ready(
    model_name: str,
    model_version: str = MODEL_VERSION
):
    check_model(model_name, model_version)

    return {
    "name": MODEL_NAME,
    "ready": True
}


# MODEL METADATA

@app.get("/v2/models/{model_name}")
@app.get(
    "/v2/models/{model_name}/versions/{model_version}"
)
def model_metadata(
    model_name: str,
    model_version: str = MODEL_VERSION
):
    check_model(model_name, model_version)

    return model.metadata()

def validate_parameters(obj):
    if "parameters" not in obj:
        return

    parameters = obj["parameters"]

    if not isinstance(parameters, dict):
        raise HTTPException(400, "Invalid parameters")

    for value in parameters.values():
        if type(value) not in (str, int, float, bool):
            raise HTTPException(400, "Invalid parameter value")

        if type(value) is float and not np.isfinite(value):
            raise HTTPException(400, "Invalid parameter value")
# INFERENCE API

@app.post("/v2/models/{model_name}/infer")
@app.post(
    "/v2/models/{model_name}/versions/{model_version}/infer"
)
def infer(
    model_name: str,
    payload: dict = Body(...),
    model_version: str = MODEL_VERSION
):
    check_model(model_name, model_version)
    validate_parameters(payload)

    request_id = payload.get("id", "")

    if not isinstance(request_id, str):
        raise HTTPException(400, "Invalid request id")

    inputs = payload.get("inputs")

    if not isinstance(inputs, list) or len(inputs) != 1:
        raise HTTPException(
            400, "Exactly one input tensor is required"
        )

    tensor = inputs[0]

    if not isinstance(tensor, dict):
        raise HTTPException(400, "Invalid input tensor")

    validate_parameters(tensor)

    if tensor.get("name") != model.input_name:
        raise HTTPException(400, "Invalid input name")

    if tensor.get("datatype") != model.datatype:
        raise HTTPException(400, "Invalid datatype")

    shape = tensor.get("shape")

    if (
        not isinstance(shape, list)
        or any(type(dim) is not int for dim in shape)
        or shape != model.input_shape
    ):
        raise HTTPException(400, "Invalid input shape")

    data = tensor.get("data")

    if not isinstance(data, list):
        raise HTTPException(400, "Invalid tensor data")

    try:
        raw = np.asarray(data, dtype=object)

        # Поддержка плоских и многомерных массивов
        if raw.shape not in (
            (784,),
            tuple(model.input_shape)
        ):
            raise ValueError("Invalid data shape")

        if any(
            type(value) not in (int, float)
            for value in raw.flat
        ):
            raise ValueError("Invalid numeric value")

        with np.errstate(over="ignore", invalid="ignore"):
            array = raw.astype(np.float32)

        if not np.isfinite(array).all():
            raise ValueError("Non-finite input values")

    except (ValueError, TypeError, OverflowError):
        raise HTTPException(400, "Invalid tensor data")

    # Проверяем запрошенные выходные тензоры
    if "outputs" in payload:
        requested = payload["outputs"]

        if (
            not isinstance(requested, list)
            or len(requested) != 1
            or not isinstance(requested[0], dict)
            or requested[0].get("name") != model.output_name
        ):
            raise HTTPException(
                400, "Invalid requested outputs"
            )

        validate_parameters(requested[0])

    # Выполняем inference
    with np.errstate(over="ignore", invalid="ignore"):
        result = model.predict(array)

    if not np.isfinite(result).all():
        raise HTTPException(
            400, "Input produces non-finite output"
        )

    return {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "id": request_id,
        "outputs": [
            {
                "name": model.output_name,
                "datatype": model.datatype,
                "shape": list(result.shape),
                "data": result.flatten().tolist()
            }
        ]
    }
