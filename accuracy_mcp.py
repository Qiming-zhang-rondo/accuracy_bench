"""stdio MCP client for one running localhost API. No shell or path tools."""
import os
from typing import Annotated, Any

import httpx
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import Field, TypeAdapter, ValidationError

from accuracy_checker.agent_contract import Diagnosis, JobId


class PrivateMCP(FastMCP):
    async def call_tool(self, name, arguments):
        # The SDK wraps Pydantic errors with a repr of the submitted payload.
        try:
            return await super().call_tool(name, arguments)
        except ToolError as exc:
            if isinstance(exc.__cause__, ValidationError):
                raise ToolError("参数不符合工具 schema，请核对模式、输入和字段类型。") from None
            raise


mcp = PrivateMCP("accuracy_bench", instructions=(
    "Start with list_models and preflight. Submit once, then poll job_status. "
    "A completed job can be inconclusive. Check diagnostic_result and limitations. "
    "For L2 use the same model, the completed L1 parent_id and only its cached_layers. "
    "Do not infer cache quantization from a checkpoint name."))
_identifier = TypeAdapter(JobId)


def _call(path, *, post=False, body=None):
    token = os.environ["ACCURACY_BENCH_TOKEN"]
    port = int(os.getenv("ACCURACY_BENCH_PORT", "8767"))
    try:
        response = httpx.request(
            "POST" if post else "GET", f"http://127.0.0.1:{port}/v1/{path}",
            json=body, headers={"Authorization": "Bearer " + token},
            timeout=30, trust_env=False, follow_redirects=False)
    except httpx.HTTPError:
        raise RuntimeError("Agent API 无响应。若正在提交任务，先用 list_jobs 确认是否已入队。") from None
    if not response.is_success:
        message = response.json().get("detail") if response.headers.get("content-type", "").startswith("application/json") else ""
        raise ValueError(f"API HTTP {response.status_code} {message}")
    return response.json()


@mcp.tool()
def list_models() -> dict[str, Any]:
    """获取管理员注册的模型别名、支持的诊断模式及偶现现场别名。"""
    return _call("models")


@mcp.tool()
def preflight(task: Diagnosis) -> dict[str, Any]:
    """提交前检查参数、结构和父任务缓存。不会启动推理。"""
    return _call("preflight", post=True, body=task.model_dump(exclude_none=True))


@mcp.tool()
def submit_diagnosis(task: Diagnosis) -> dict[str, Any]:
    """执行一次异步精度诊断。返回 id 后轮询状态，切勿重复提交。"""
    return _call("jobs", post=True, body=task.model_dump(exclude_none=True))


@mcp.tool()
def list_jobs(limit: Annotated[int, Field(ge=1, le=100)] = 20) -> dict[str, Any]:
    """查找最近任务，包括因网络中断未收到回执的任务。"""
    return _call(f"jobs?limit={limit}")


@mcp.tool()
def job_status(job_id: JobId) -> dict[str, Any]:
    """查询任务状态与可用的数值进度。succeeded 仅表示生成了报告。"""
    return _call(f"jobs/{_identifier.validate_python(job_id)}")


@mcp.tool()
def diagnostic_result(job_id: JobId) -> dict[str, Any]:
    """读取诊断摘要、证据局限、实际缓存层和后续实验建议。"""
    return _call(f"jobs/{_identifier.validate_python(job_id)}/result")


@mcp.tool()
def cancel_job(job_id: JobId) -> dict[str, Any]:
    """取消指定排队或运行中的任务，保留已有归档。"""
    return _call(f"jobs/{_identifier.validate_python(job_id)}/cancel", post=True)


if __name__ == "__main__":
    mcp.run(transport="stdio")
