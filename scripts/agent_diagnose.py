"""Example REST agent. Feed one UTF-8 prompt on stdin. Stdout is JSON Lines."""
import argparse
import json
import os
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener


def call(route, payload=None):
    port = int(os.environ.get("ACCURACY_BENCH_PORT", "8767"))
    request = Request(f"http://127.0.0.1:{port}/v1/{route}",
                      data=None if payload is None else json.dumps(payload, ensure_ascii=False).encode(),
                      headers={"Authorization": "Bearer " + os.environ["ACCURACY_BENCH_TOKEN"],
                               "Content-Type": "application/json"})
    try:
        with build_opener(ProxyHandler({})).open(request, timeout=30) as response:
            return json.load(response)
    except HTTPError as error:
        raise SystemExit(f"HTTP {error.code} {error.read(2048).decode(errors='replace')}") from None
    except (URLError, TimeoutError):
        raise SystemExit("连接失败。提交可能已入队，请先查 /v1/jobs，避免重复运行。") from None


def emit(data):
    print(json.dumps(data, ensure_ascii=False), flush=True)


def run(task):
    call("preflight", task)
    status = call("jobs", task)
    url = "jobs/" + status["id"]
    emit(status)
    last = None
    while status["status"] in {"queued", "running"}:
        time.sleep(3)
        status = call(url)
        progress = (status["status"], status.get("progress"))
        if progress != last:
            emit(status)
            last = progress
    if status["status"] != "succeeded":
        raise SystemExit("任务未完成，请核对返回的任务状态。")
    result = call(url + "/result")
    emit(result)
    return result


def followup(model, result):
    # The largest drop alone may be negligible, even between identical runs.
    stats = result.get("l1", {})
    candidate = stats.get("first_divergence_layer", stats.get("first_threshold_crossing_layer"))
    if (result.get("valid") is True and type(candidate) is int
            and candidate in result.get("cached_layers", [])):
        return {"model": model, "mode": "l2", "parent_id": result["id"], "target_layers": [candidate]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="registered alias")
    parser.add_argument("--chat-template-mode", choices=["auto", "never", "always"], default="auto")
    parser.add_argument("--activation-quant", action="store_true")
    args = parser.parse_args()
    info = call("models")["models"].get(args.model, {})
    if "l1" not in info.get("modes", []):
        raise SystemExit("该别名无法提交 L1，请先检查模型注册和目录。")
    first = run({"model": args.model, "mode": "l1", "prompt": sys.stdin.read(),
                 "chat_template_mode": args.chat_template_mode,
                 "activation_profile": True, "activation_quant": args.activation_quant})
    task = followup(args.model, first)
    if task and "l2" in info["modes"]:
        run(task)
    else:
        emit({"action": "stop", "reason": "未确认同时有显著候选、有效缓存和 L2 能力，保留 L1 结果。"})


if __name__ == "__main__":
    main()
