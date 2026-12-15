""""""

from fastapi import HTTPException, Request, status

from triagent.models.baseline import BaselineModel


def get_model(request: Request) -> BaselineModel:
    """The loaded model, or 503 Service Unavailable if there is none."""
    model: BaselineModel | None = request.app.state.model
    if model is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail="Model not loaded")
    return model
