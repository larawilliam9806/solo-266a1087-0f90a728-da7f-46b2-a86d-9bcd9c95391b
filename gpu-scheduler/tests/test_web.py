"""Flask API 层测试。"""

import time

import pytest

from app import create_app
from app.scheduler import Scheduler


@pytest.fixture()
def client():
    app = create_app(Scheduler())
    app.testing = True
    return app.test_client()


def test_index_renders(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "GPU 排程台".encode() in resp.data


def test_state_snapshot_shape(client):
    resp = client.get("/api/state")
    assert resp.status_code == 200
    state = resp.get_json()["state"]
    assert {m["id"] for m in state["machines"]} == {"m1", "m2"}
    assert all(len(m["gpus"]) == 2 for m in state["machines"])
    assert state["summary"]["total"] == 0


def test_submit_and_extend_flow(client):
    r1 = client.post("/api/jobs", json={"name": "训练A", "gpus": 2, "duration": 30})
    assert r1.status_code == 200
    job = r1.get_json()["job"]
    assert job["id"] == "J001" and job["status"] == "running"
    assert job["machine"] == "m1"

    r2 = client.post("/api/jobs", json={"gpus": 2, "duration": 10})
    assert r2.get_json()["job"]["machine"] == "m2"

    r3 = client.post("/api/jobs", json={"gpus": 1, "duration": 5})
    body = r3.get_json()
    assert body["job"]["status"] == "waiting"
    state = body["job"]["state"]
    assert state["queue"][0]["job_id"] == "J003"
    assert state["head_eta_in_sec"] == 10

    # 续时会推迟队首 ETA -> 400，且还卡时刻不变
    bad = client.post("/api/jobs/J002/extend", json={"extra": 60})
    assert bad.status_code == 400
    assert "队首" in bad.get_json()["error"]

    ok = client.post("/api/jobs/J001/extend", json={"extra": 60})
    assert ok.status_code == 200
    assert ok.get_json()["job"]["extensions"] == 1


def test_validation_errors(client):
    assert client.post("/api/jobs", json={"gpus": 3, "duration": 10}).status_code == 400
    assert client.post("/api/jobs", json={"gpus": 1, "duration": 0}).status_code == 400
    assert client.post("/api/jobs", json={"gpus": "x", "duration": 10}).status_code == 400
    assert client.post("/api/jobs/J999/extend", json={"extra": 5}).status_code == 400


def test_reset(client):
    client.post("/api/jobs", json={"gpus": 2, "duration": 30})
    resp = client.post("/api/reset", json={})
    assert resp.status_code == 200
    state = resp.get_json()["state"]
    assert state["summary"]["total"] == 0
    assert all(not g["busy"] for m in state["machines"] for g in m["gpus"])


def test_auto_release_end_to_end(client):
    client.post("/api/jobs", json={"gpus": 2, "duration": 1})   # m1
    client.post("/api/jobs", json={"gpus": 2, "duration": 10})  # m2
    head = client.post("/api/jobs", json={"gpus": 2, "duration": 10}).get_json()["job"]
    assert head["status"] == "waiting"
    time.sleep(1.3)
    state = client.get("/api/state").get_json()["state"]
    assert state["summary"]["running"] == 2
    running = next(j for j in state["jobs"] if j["id"] == head["id"])
    assert running["status"] == "running"
    assert running["machine"] == "m1"
