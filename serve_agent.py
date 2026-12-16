"""Authenticated localhost API for accuracy_bench. Independent of serve_reports."""
import argparse
import hmac
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPBearer

from accuracy_checker.agent_contract import (
    Diagnosis, JobId, Registry, Rejected, cached_layers, inspect_model, plan,
)
from accuracy_checker.agent_jobs import JobQueue
from accuracy_checker.agent_results import read_result


def _public(state):
    return {**state, "metadata": {key: value for key, value in state["metadata"].items()
                                  if not key.endswith("_hash")}}


def create_app(registry: Registry, root: Path, token: str, *, python=sys.executable, script=None):
    if not token.isascii() or len(token) < 32 or any(c.isspace() for c in token):
        raise ValueError("ACCURACY_BENCH_TOKEN 需使用至少 32 个非空白 ASCII 字符")
    # serve_reports exposes the repository tree. Keep private runs outside it.
    root = root.expanduser()
    if root.resolve().is_relative_to(Path(__file__).resolve().parent):
        raise ValueError("Agent 数据目录必须在仓库之外")
    bearer = HTTPBearer(auto_error=False)

    def authorize(auth=Depends(bearer)):
        if not auth or not hmac.compare_digest(auth.credentials.encode(), token.encode()):
            raise HTTPException(401, "需要有效访问令牌", headers={"WWW-Authenticate": "Bearer"})

    @asynccontextmanager
    async def lifespan(app):
        app.state.queue = JobQueue(root, python=python, script=script)
        try:
            yield
        finally:
            app.state.queue.close()

    app = FastAPI(title="Accuracy Bench", version="1.0.0", lifespan=lifespan,
                  dependencies=[Depends(authorize)], docs_url=None, redoc_url=None,
                  openapi_url=None)

    @app.middleware("http")
    async def limit(request: Request, call_next):
        if request.method == "POST":
            size = request.headers.get("content-length", "")
            if ("transfer-encoding" in request.headers or not size.isdigit()
                    or len(size) > 9 or int(size) > 1024**2):
                return JSONResponse({"detail": "请发送带长度的 JSON，请求上限 1 MiB"}, status_code=413)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        # FastAPI includes submitted values in validation errors by default.
        problems = [{"field": "request" if err["type"] in {"extra_forbidden", "json_invalid"} else
                      ".".join(str(k) for k in err["loc"])[:96],
                     "reason": err["msg"] if err["type"] == "value_error" else err["type"]}
                    for err in exc.errors()[:8]]
        return JSONResponse({"detail": problems}, status_code=422)

    @app.exception_handler(Rejected)
    async def rejected(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @app.exception_handler(KeyError)
    async def missing(request, exc):
        return JSONResponse({"detail": "未知任务"}, status_code=404)

    @app.get("/openapi.json", include_in_schema=False)
    def openapi():
        return app.openapi()

    @app.get("/v1/models", operation_id="list_models")
    def models():
        """Registered text models, capture aliases and permitted modes. No inference."""
        entries = {}
        for key, profile in registry.models.items():
            try:
                info, _ = inspect_model(profile)
                entries[key] = dict(ready=True, **info)
            except Rejected as exc:
                entries[key] = dict(ready=False, reason=str(exc))
        return {"models": entries, "limits": {"request_bytes": 1024**2, "active_jobs": 1},
                "scope": "本地配置和文件检查。实际算子覆盖和数值有效性请查看任务结果。"}

    @app.post("/v1/preflight", operation_id="preflight")
    def preflight(task: Diagnosis):
        """Check task parameters and local files without running the model."""
        _, _, metadata = plan(task, registry, app.state.queue)
        return {"ok": True, **_public({"metadata": metadata}),
                "checks": "结构、输入、目录和已有缓存。未加载模型，未检查显存和设备可用性。"}

    @app.post("/v1/jobs", operation_id="submit_diagnosis", status_code=202)
    def submit(task: Diagnosis):
        """Enqueue one task. Poll the returned ID instead of submitting again."""
        queue = app.state.queue
        args, text, metadata = plan(task, registry, queue)
        try:
            return _public(queue.submit(args, text, metadata, cache_id=metadata.get("parent_id")))
        except RuntimeError:
            raise HTTPException(503, "队列已满或正在关闭，请稍后重试") from None

    @app.get("/v1/jobs", operation_id="list_jobs")
    def jobs(limit: int = Query(20, ge=1, le=100)):
        return {"jobs": [_public(s) for s in app.state.queue.list(limit)]}

    @app.get("/v1/jobs/{job_id}", operation_id="job_status")
    def status(job_id: JobId):
        """succeeded means artifacts were created. Check result.valid separately."""
        return _public(app.state.queue.get(job_id))

    @app.post("/v1/jobs/{job_id}/cancel", operation_id="cancel_job")
    def cancel(job_id: JobId):
        return _public(app.state.queue.cancel(job_id))

    def finished(job_id):
        queue = app.state.queue
        if queue.get(job_id)["status"] != "succeeded":
            raise HTTPException(409, "任务尚未成功生成报告")
        return queue.root / job_id

    @app.get("/v1/jobs/{job_id}/result", operation_id="diagnostic_result")
    def result(job_id: JobId):
        """Bounded evidence and next steps. Use only cached_layers for L2."""
        folder = finished(job_id)
        try:
            summary = read_result(folder / "report")
        except (OSError, ValueError):
            raise HTTPException(409, "报告不可用") from None
        return {**summary, "id": job_id, "cached_layers": cached_layers(folder),
                "report_endpoint": f"/v1/jobs/{job_id}/report"}

    @app.get("/v1/jobs/{job_id}/report", operation_id="download_report", response_class=FileResponse)
    def report(job_id: JobId):
        """Sensitive HTML including model inputs. Download only for a human reviewer."""
        file = finished(job_id) / "report" / "product_report.html"
        if file.parent.is_symlink() or file.is_symlink() or not file.is_file():
            raise HTTPException(404, "本次没有可下载的 HTML 报告")
        return FileResponse(file, media_type="application/octet-stream",
                            filename=f"accuracy-{job_id}.html")
    return app


if __name__ == "__main__":
    import uvicorn
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True, help="仅由管理员维护的本地模型注册表")
    parser.add_argument("--root", type=Path, default=Path.home()/".accuracy_bench"/"jobs")
    parser.add_argument("--python", default=sys.executable, help="执行诊断的 Python 解释器")
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    if args.registry.resolve().is_relative_to(Path(__file__).resolve().parent):
        parser.error("请复制注册表示例至仓库之外，避免被报告服务公开")
    registry = Registry.model_validate_json(args.registry.read_bytes())
    app = create_app(registry, args.root, os.environ.get("ACCURACY_BENCH_TOKEN", ""), python=args.python)
    uvicorn.run(app, host="127.0.0.1", port=args.port, proxy_headers=False, access_log=False)
