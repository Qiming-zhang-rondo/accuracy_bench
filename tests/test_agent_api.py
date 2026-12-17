"""Optional Agent API regression. Requires requirements-agent.txt, not torch."""
import json
import sys
import time

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from serve_agent import Registry, create_app

TOKEN = "ab" * 32

# Exercise the real queue, pipe, report and parent-cache contracts without
# executing a checkpoint or requiring accelerators on the API host.
WORKER = """
import json, os, sys
from pathlib import Path
assert os.getenv('ACCURACY_BENCH_PRIVATE_RUN') == '1'
assert 'ACCURACY_BENCH_TOKEN' not in os.environ
assert 'SECRET' not in str(sys.argv)
def opt(key):
    return sys.argv[sys.argv.index('--'+key)+1]
text = sys.stdin.read()
mode = opt('mode')
if mode == 'l2':
    assert '--lm_head_activation_quant' not in sys.argv
else:
    assert opt('lm_head_activation_quant') in ('auto', 'on', 'off')
report, cache = Path(opt('output_dir')), Path(opt('cache_dir'))
assert not list(report.iterdir())
if mode == 'boundary':
    if '--captured_logits_json' in sys.argv:
        assert not text and '--prompt_stdin' not in sys.argv and '--request_json_stdin' not in sys.argv
    else:
        assert json.loads(text)['temperature'] == 0.8 and '--request_json_stdin' in sys.argv
else:
    assert 'SECRET' in text and '--messages_stdin' in sys.argv
    if mode == 'l1':
        (cache/'latest_l1_test.json').write_text(json.dumps(dict(
            layers=[0,1], ref_model_hash='aaa', quant_model_hash='bbb', prompt_hash='ccc')))
        for key in ['aaa_ccc_s4_L1_ref_4_2_dequantize.pt','bbb_ccc_s4_L1_quant_4_2_dequantize.pt']:
            (cache/key).touch()
    else:
        assert opt('target_layers') == '1' and (cache/'latest_l1_test.json').exists()
doc = dict(overview=dict(prompt=text, input_mode='messages'), run_mode=mode,
           l1_layers=[dict(layer_idx=1,cos_sim=0.91,rel_l2=0.1)] if mode=='l1' else [])
if mode != 'l2':
    doc['model_evidence'] = {'execution': {'lm_head': {
        'activation_applied': opt('lm_head_activation_quant') == 'on'}}}
(report/'report_data.json').write_text(json.dumps(doc))
(report/'product_report.html').write_text('<html>human review</html>')
"""


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("ACCURACY_BENCH_TOKEN", TOKEN)
    for name in ["ref", "quant"]:
        p = tmp_path / name
        p.mkdir()
        (p / "config.json").write_text('{"model_type":"deepseek_v41","num_hidden_layers":2}')
        (p / "test.safetensors").touch()
    (tmp_path / "captured.json").write_text("{}")
    worker = tmp_path / "worker.py"
    worker.write_text(WORKER)
    profile = dict(ref_model=str(tmp_path/"ref"), quant_model=str(tmp_path/"quant"),
                   devices="cpu", ref_devices="cpu", quant_devices="cpu", dtype="float32",
                   captures={"case": dict(logits=str(tmp_path/"captured.json"))})
    app = create_app(Registry(models={"demo": profile}), tmp_path/"jobs", TOKEN,
                     python=sys.executable, script=worker)
    with TestClient(app) as c:
        assert c.get("/v1/models").status_code == 401
        assert c.get("/openapi.json").status_code == 401
        c.headers["Authorization"] = "Bearer " + TOKEN
        yield c


def submit(client, **task):
    task["model"] = "demo"
    response = client.post("/v1/preflight", json=task)
    assert response.status_code == 200
    rsp = client.post("/v1/jobs", json=task)
    assert rsp.status_code == 202
    link = "/v1/jobs/" + rsp.json()["id"]
    for _ in range(200):
        status = client.get(link).json()
        if status["status"] not in ("running", "queued"):
            break
        time.sleep(.02)
    assert status["status"] == "succeeded", status
    response = client.get(link + "/result")
    assert response.status_code == 200 and "SECRET" not in response.text
    return response.json()


def test_agent_parent_and_privacy(client, tmp_path):
    info = client.get("/v1/models")
    assert info.json()["models"]["demo"]["ready"] and str(tmp_path) not in info.text
    spec = client.get("/openapi.json").json()
    assert "/v1/jobs/{job_id}/result" in spec["paths"]
    assert "/v1/jobs" in spec["paths"]
    result = submit(client, mode="l1", messages=[dict(role="user", content="SECRET" * 30000)])
    assert result["cached_layers"] == [1]  # L0 listed but missing both files
    assert "input_hash" not in client.get("/v1/jobs").text
    assert b"human review" in client.get(result["report_endpoint"]).content
    task = dict(mode="l2", parent_id=result["id"], target_layers=[1])
    submit(client, **task)
    task["model"] = "demo"
    assert client.post("/v1/jobs", json=dict(task, target_layers=[0])).status_code == 422
    # Checkpoints sometimes get replaced under the same directory name.
    weights = tmp_path / "quant" / "test.safetensors"
    weights.write_bytes(b"new calibration")
    reply = client.post("/v1/preflight", json=task)
    assert reply.status_code == 422 and "父任务" in reply.text


def test_edited_report_rejected(client, tmp_path):
    result = submit(client, mode="l1", messages=[dict(role="user", content="SECRET")])
    task = dict(model="demo", mode="l2", parent_id=result["id"], target_layers=[1])
    # Even an edited report cannot silently replace the exact parent input.
    folder = tmp_path/"jobs"/result["id"]/"report"
    (folder/"report_data.json").write_text('{"overview":{"prompt":"other","input_mode":"prompt"}}')
    assert client.post("/v1/jobs", json=task).status_code == 422
    (folder/"product_report.html").unlink()
    (folder/"product_report.html").symlink_to(tmp_path / "worker.py")
    assert client.get(result["report_endpoint"]).status_code == 404


def test_agent_boundary(client):
    submit(client, mode="boundary", messages=[dict(role="user", content="SECRET")],
           temperature=.8, sampling_trace_steps=4)
    submit(client, mode="intermittent", capture="case")


@pytest.mark.parametrize("mode,setting", [
    ("l1", "on"), ("boundary", "off"), ("intermittent", "on"),
])
def test_head_mode_is_independent_and_persisted(client, mode, setting):
    fields = ({"capture": "case"} if mode == "intermittent"
              else {"messages": [dict(role="user", content="SECRET")]})
    if mode == "boundary":
        fields["temperature"] = .8
    result = submit(client, mode=mode, lm_head_activation_quant=setting, **fields)
    assert result["lm_head"]["activation_applied"] is (setting == "on")
    meta = client.get("/v1/jobs/" + result["id"]).json()["metadata"]
    assert meta["lm_head_activation_quant"] == setting and not meta.get("activation_quant")


@pytest.mark.parametrize("invalid", [
    {"mode": "l1", "prompt": "SECRET", "lm_head_activation_quant": "SECRET"},
    {"mode": "l2", "parent_id": "a" * 32, "target_layers": [1], "lm_head_activation_quant": "on"},
    {"mode": "l1", "quant_model": "/tmp/untrusted", "prompt": "SECRET"},
    {"mode": "l1", "prompt": "SECRET", "messages": [dict(role="user", content="SECRET")]},
    {"mode": "l1", "chat_template_mode": "never", "messages": [dict(role="user", content="SECRET")]},
    {"mode": "l2", "parent_id": "../files", "target_layers": [0]},
    {"mode": "boundary", "num_runs": 2, "concurrency": 3, "prompt": "SECRET"},
    {"mode": "boundary", "temperature": 1, "prompt": "SECRET"},
    {"mode": "boundary", "temperature": 0, "top_k": 5, "messages": [dict(role="user", content="SECRET")]},
    {"mode": "boundary", "seed": 10, "num_runs": 2, "concurrency": 2,
     "messages": [dict(role="user", content="SECRET")]},
    {"mode": "intermittent", "capture": "case", "prompt": "SECRET"},
    {"mode": "intermittent", "capture": "missing"},
])
def test_rejections_never_launch_or_echo(client, invalid):
    reply = client.post("/v1/jobs", json={"model": "demo", **invalid})
    assert reply.status_code == 422 and "SECRET" not in reply.text
    assert client.get("/v1/jobs").json()["jobs"] == []


def test_limit_and_token(client, tmp_path):
    assert client.post("/v1/jobs", content=b"x"*(1024**2+1)).status_code == 413
    assert client.get("/v1/jobs/"+"a"*32).status_code == 404
    with pytest.raises(ValueError, match="TOKEN"):
        create_app(None, tmp_path, "")


def test_mcp_has_structured_tools():
    pytest.importorskip("mcp")
    import asyncio
    from accuracy_mcp import mcp
    tools = asyncio.run(mcp.list_tools())
    assert {t.name for t in tools} == {
        "preflight", "list_models", "submit_diagnosis", "job_status",
        "list_jobs", "diagnostic_result", "cancel_job",
    }
    assert all(t.outputSchema for t in tools)


def test_multi_cuda_indices_and_boundary_rotation(client, tmp_path):
    from accuracy_checker.agent_contract import plan, Compare, Generate
    p = tmp_path / "quant"
    matrix = tmp_path / "R.pt"
    matrix.touch()
    table = Registry(models={"gpu": dict(quant_model=str(p), ref_model=str(p),
                     rotation_matrix=str(matrix), devices="cuda:0,1,2,3",
                     ref_devices="cuda:0,1", quant_devices="cuda:2,3")})
    cmd, _, _ = plan(Generate(model="gpu", mode="boundary", prompt="x"), table, None)
    assert "cuda:0,cuda:1,cuda:2,cuda:3" in cmd and "--rotation_matrix" not in cmd
    cmd, _, _ = plan(Compare(model="gpu", mode="l1", prompt="x"), table, None)
    assert "cuda:0,cuda:1" in cmd and "cuda:2,cuda:3" in cmd and "--rotation_matrix" in cmd
    assert cmd[cmd.index("--lm_head_activation_quant") + 1] == "auto"
    cmd, _, _ = plan(Compare(model="gpu", mode="full", prompt="x", activation_quant=True,
                             lm_head_activation_quant="off"), table, None)
    assert "--activation_quant" in cmd and cmd[cmd.index("--lm_head_activation_quant") + 1] == "off"

def test_mcp_validation_does_not_echo_prompt():
    pytest.importorskip("mcp")
    import asyncio
    from accuracy_mcp import mcp, ToolError
    bad = {"task": {"mode": "l1", "model": "demo", "prompt": "PRIVATE",
                    "messages": [{"role": "user", "content": "PRIVATE"}]}}
    with pytest.raises(ToolError) as error:
        asyncio.run(mcp.call_tool("preflight", bad))
    assert "PRIVATE" not in str(error.value)


def test_automatic_followup_requires_significance_and_cached_layer():
    from scripts.agent_diagnose import followup
    result = {"valid": True, "id": "a"*32, "cached_layers": [0, 3],
              "l1": {"drop_layer": 3}}
    assert followup("demo", result) is None
    result["l1"]["first_threshold_crossing_layer"] = 0
    assert followup("demo", result)["target_layers"] == [0]
    result["l1"]["first_divergence_layer"] = 2
    assert followup("demo", result) is None
    result["cached_layers"].append(2)
    assert followup("demo", result)["parent_id"] == result["id"]
    result["valid"] = False
    assert followup("demo", result) is None
