"""FastAPI backend for the AI Statistical Analyst Chat Assistant."""

from __future__ import annotations

import importlib.util
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .ai_analyst import run_ai_analyst
from .auth_store import auth_store
from .config import FRONTEND_DIR, config
from .dashboard_builder import build_dataset_dashboard
from .data_manager import data_manager
from .explainer import build_chat_response
from .method_selector import select_analysis_plan
from .models import (
    ChatRequest,
    ChatResponse,
    DatasetProfile,
    LoginRequest,
    RegisterRequest,
    SettingsUpdateRequest,
    StatusResponse,
)
from .stats_engine import execute_plan

SESSION_COOKIE_NAME = "statpilot_session"


def _extract_token(request: Request) -> str | None:
    auth_header = request.headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    return request.cookies.get(SESSION_COOKIE_NAME)


def _current_user(request: Request) -> dict[str, Any] | None:
    return auth_store.get_user_by_token(_extract_token(request))


def _require_user(request: Request) -> dict[str, Any]:
    user = _current_user(request)
    if not user:
        raise HTTPException(status_code=401, detail="Please sign in to access your chat history.")
    return user


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=30 * 24 * 60 * 60,
        httponly=True,
        samesite="lax",
    )

app = FastAPI(
    title="AI Statistical Analyst Assistant",
    description="Evidence-based business statistics, probability, inference, and predictive analytics chat API.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _check_lib(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


@app.get("/api/status", response_model=StatusResponse)
def get_status() -> StatusResponse:
    provider, _, active_model, _ = config.active_provider_info()
    return StatusResponse(
        status="ok",
        openai_configured=config.has_ai(),
        openai_model=active_model,
        ai_provider=provider,
        ai_configured=config.has_ai(),
        ai_model=active_model,
        default_alpha=config.default_alpha,
        loaded_datasets=len(data_manager.list_datasets()),
        available_libraries={
            "pandas": _check_lib("pandas"),
            "numpy": _check_lib("numpy"),
            "scipy": _check_lib("scipy"),
            "statsmodels": _check_lib("statsmodels"),
            "scikit_learn": _check_lib("sklearn"),
            "shap": _check_lib("shap"),
            "plotly": _check_lib("plotly"),
            "openai": _check_lib("openai"),
        },
    )


@app.post("/api/settings")
def update_settings(payload: SettingsUpdateRequest) -> dict[str, Any]:
    api_key = payload.api_key if payload.api_key is not None else payload.openai_api_key
    model = payload.model if payload.model is not None else payload.openai_model
    config.update_ai(
        provider=payload.provider,
        api_key=api_key,
        model=model,
        base_url=payload.base_url,
    )
    provider, _, active_model, _ = config.active_provider_info()
    return {
        "openai_configured": config.has_ai(),
        "openai_model": active_model,
        "ai_provider": provider,
        "ai_configured": config.has_ai(),
        "ai_model": active_model,
    }


@app.get("/api/datasets")
def list_datasets() -> list[dict[str, Any]]:
    return data_manager.list_datasets()


@app.get("/api/datasets/{dataset_id}", response_model=DatasetProfile)
def get_dataset(dataset_id: str) -> DatasetProfile:
    try:
        return data_manager.get_profile(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/datasets/{dataset_id}/dashboard")
def get_dataset_dashboard(dataset_id: str) -> dict[str, Any]:
    try:
        df = data_manager.get_df(dataset_id)
        profile = data_manager.get_profile(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return build_dataset_dashboard(df, profile)


@app.post("/api/datasets/upload", response_model=DatasetProfile)
async def upload_dataset(
    file: UploadFile = File(...),
    sheet_name: str | None = Form(default=None),
) -> DatasetProfile:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")
    raw = await file.read()
    max_bytes = config.max_upload_mb * 1024 * 1024
    if len(raw) > max_bytes:
        raise HTTPException(status_code=413, detail=f"File exceeds {config.max_upload_mb} MB limit.")
    try:
        return data_manager.load_upload(file.filename, raw, sheet_name=sheet_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to parse uploaded file: {exc}") from exc


@app.post("/api/datasets/{dataset_id}/sheet", response_model=DatasetProfile)
def switch_sheet(dataset_id: str, payload: dict[str, str]) -> DatasetProfile:
    sheet_name = (payload.get("sheet_name") or "").strip()
    if not sheet_name:
        raise HTTPException(status_code=400, detail="sheet_name is required.")
    try:
        return data_manager.switch_excel_sheet(dataset_id, sheet_name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/datasets/{dataset_id}")
def delete_dataset(dataset_id: str) -> dict[str, Any]:
    if dataset_id == "sample-retail":
        raise HTTPException(status_code=400, detail="The built-in sample dataset cannot be deleted.")
    deleted = data_manager.delete_dataset(dataset_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")
    return {"deleted": True, "dataset_id": dataset_id}


@app.post("/api/auth/register")
def register(payload: RegisterRequest, response: Response) -> dict[str, Any]:
    try:
        user, token = auth_store.register_user(payload.name, payload.email, payload.password)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _set_session_cookie(response, token)
    return {"user": user, "token": token}


@app.post("/api/auth/login")
def login(payload: LoginRequest, response: Response) -> dict[str, Any]:
    try:
        user, token = auth_store.authenticate_user(payload.email, payload.password)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    _set_session_cookie(response, token)
    return {"user": user, "token": token}


@app.post("/api/auth/logout")
def logout(request: Request, response: Response) -> dict[str, bool]:
    auth_store.revoke_session(_extract_token(request))
    response.delete_cookie(SESSION_COOKIE_NAME)
    return {"ok": True}


@app.get("/api/auth/me")
def get_me(request: Request) -> dict[str, Any]:
    return {"user": _current_user(request)}


@app.get("/api/conversations")
def list_conversations(request: Request) -> list[dict[str, Any]]:
    user = _require_user(request)
    return auth_store.list_conversations(user["id"])


@app.get("/api/conversations/{conversation_id}")
def get_conversation(conversation_id: str, request: Request) -> dict[str, Any]:
    user = _require_user(request)
    conv = auth_store.get_conversation(user["id"], conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return conv


@app.delete("/api/conversations/{conversation_id}")
def delete_conversation(conversation_id: str, request: Request) -> dict[str, Any]:
    user = _require_user(request)
    deleted = auth_store.delete_conversation(user["id"], conversation_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"deleted": True, "conversation_id": conversation_id}


@app.post("/api/chat", response_model=ChatResponse)
def chat_analyze(payload: ChatRequest, request: Request) -> ChatResponse:
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        df = data_manager.get_df(payload.dataset_id)
        profile = data_manager.get_profile(payload.dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    try:
        # 1-4: Intelligent Statistical Method Selection
        plan = select_analysis_plan(question=question, dataset_id=payload.dataset_id, df=df)

        # For open-ended/exploratory/advisory questions, let the connected AI Data Analyst write & run safe Pandas code first!
        ai_response = None
        if config.has_ai() and plan.category in ("exploratory_qa", "business_advisory", "data_limitation"):
            ai_response = run_ai_analyst(question=question, dataset_id=payload.dataset_id, df=df)

        if ai_response is not None:
            response = ai_response
        else:
            # 5-6: Exact Python Calculation & Assumption Validation
            bundle = execute_plan(
                df=df,
                plan=plan,
                alpha=payload.alpha,
                customer_features=payload.customer_features,
            )
            # 7: Structured 7-Part Explanation & Business Recommendation
            response = build_chat_response(
                question=question,
                dataset_id=payload.dataset_id,
                plan=plan,
                bundle=bundle,
            )
    except Exception as exc:
        # Never return raw plain-text 500 — return a clean structured limitation response!
        from .models import AnalysisPlan as _AP
        from .stats_engine import _make_limitation_bundle

        lim_bundle = _make_limitation_bundle(
            f"Could not complete that exact calculation ({type(exc).__name__}: {exc}).",
            [
                f"Available columns: {', '.join(df.columns.tolist())}",
                "Try rephrasing your question or connect an OpenAI/Gemini API key in Settings for free-form AI Q&A.",
            ],
            len(df),
        )
        response = build_chat_response(
            question=question,
            dataset_id=payload.dataset_id,
            plan=_AP(category="data_limitation", method="data_limitation", intent_summary="Error safeguard"),
            bundle=lim_bundle,
        )

    # Persist into signed-in user's chat history
    user = _current_user(request)
    if user:
        conv_id = auth_store.save_exchange(
            user_id=user["id"],
            question=question,
            report_dict=response.model_dump(),
            dataset_id=payload.dataset_id,
            dataset_name=profile.filename,
            conversation_id=payload.conversation_id,
        )
        response.conversation_id = conv_id

    return response


# Prevent stale browser caching of HTML/CSS/JS during development
@app.middleware("http")
async def add_no_cache_headers(request: Request, call_next):
    resp = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        resp.headers["Pragma"] = "no-cache"
    return resp


# Mount frontend assets
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index():
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        return {"message": "AI Statistical Analyst API is running. Visit /docs for OpenAPI documentation."}
    return FileResponse(str(index_file))
