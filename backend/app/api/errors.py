"""One error shape for every endpoint:

    {"error": {"code": "not_logged_in", "message": "Log in first."}}

React can always read error.code to decide what to do, and error.message to
show. FastAPI's own shape ({"detail": ...}) is replaced too: for validation errors,
for its built-in 404 and 405, and for crashes (500), so there is only ever one
shape.
"""

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException


class ApiError(Exception):
    """Raise this from any endpoint or dependency to answer with an error."""

    def __init__(self, status: int, code: str, message: str,
                 headers: dict[str, str] | None = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.headers = headers      # e.g. Retry-After on a 429


def error_body(code: str, message: str) -> dict[str, dict[str, str]]:
    return {"error": {"code": code, "message": message}}


def install(app: FastAPI) -> None:
    """Register the handlers that turn errors into the shape above."""

    @app.exception_handler(ApiError)
    async def api_error(request: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse(error_body(exc.code, exc.message), status_code=exc.status,
                            headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def bad_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        # A body or query string that doesn't match: missing field, wrong
        # type, an extra field. 400 with the first problem, in plain words.
        first = exc.errors()[0]
        if first["type"] == "json_invalid":
            # Its loc is ("body", <character position>): no field to name.
            return JSONResponse(error_body("invalid_request", "The body is not valid JSON."),
                                status_code=400)
        # loc is ("body", "password") or ("query", "service_id"): drop where it
        # came from, keep the field's name.
        where = ".".join(str(part) for part in first["loc"][1:])
        message = f"{where}: {first['msg']}" if where else first["msg"]
        return JSONResponse(error_body("invalid_request", message), status_code=400)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        # FastAPI's own errors: an unknown path (404), a wrong method (405).
        codes = {404: "not_found", 405: "method_not_allowed"}
        return JSONResponse(error_body(codes.get(exc.status_code, "http_error"), str(exc.detail)),
                            status_code=exc.status_code, headers=getattr(exc, "headers", None))

    @app.exception_handler(Exception)
    async def crash(request: Request, exc: Exception) -> JSONResponse:
        # A bug or the database down. The traceback still goes to the server
        # log; the browser gets no details, only the shape.
        return JSONResponse(error_body("internal_error", "Something went wrong on our side."),
                            status_code=500)
