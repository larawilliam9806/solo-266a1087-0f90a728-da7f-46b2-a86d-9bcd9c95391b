"""Flask API 层测试。"""

import time

import pytest

from app import create_app
from app.scheduler import Scheduler


class FakeClock:
    """可控时钟：与真实时间脱钩，进程内 threading.Timer 永远不会在测试期间触发，
    因此调度补齐只能由请求处理路径（snapshot/submit/extend）完成。"""

    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t

    def advance(self, sec):
        self.t += sec


@pytest.fixture()
def client():
    app = create_app(Scheduler())
    app.testing = True
    return app.test_client()


@pytest.fixture()
def fake_app():
    clk = FakeClock()
    app = create_app(Scheduler(clock=clk))
    app.testing = True
    return app, clk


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


def test_state_refresh_alone_runs_catch_up(fake_app):
    """没有定时器帮忙：仅凭 GET /api/state 刷新，还卡后的等卡作业也必须接班，
    且页面占卡与等待队列对应同一时刻。"""
    app, clk = fake_app
    c = app.test_client()
    c.post("/api/jobs", json={"gpus": 2, "duration": 10})  # m1，t+10 还
    c.post("/api/jobs", json={"gpus": 2, "duration": 20})  # m2，t+20 还
    head = c.post("/api/jobs", json={"gpus": 2, "duration": 5}).get_json()["job"]
    assert head["status"] == "waiting"

    clk.advance(35)  # 真实墙钟几乎没动，进程内 Timer 不会触发
    state = c.get("/api/state").get_json()["state"]

    # 多轮还卡 + 接班全部补齐：head 已在 t+10 接班并于 t+15 完成
    head_view = next(j for j in state["jobs"] if j["id"] == head["id"])
    assert head_view["status"] == "done"
    assert state["queue"] == []
    # 占卡视图与队列同一时刻：没有残留“卡已空闲但作业仍排队”的状态
    assert all(
        g["job_id"] not in {q["job_id"] for q in state["queue"]}
        for m in state["machines"] for g in m["gpus"]
    )


def test_extend_expired_job_returns_400(fake_app):
    """已到期还卡的作业再申请续时：HTTP 400，作业保持已完成，不被续时救活。"""
    app, clk = fake_app
    c = app.test_client()
    job = c.post("/api/jobs", json={"gpus": 1, "duration": 10}).get_json()["job"]

    clk.advance(10)
    resp = c.post(f"/api/jobs/{job['id']}/extend", json={"extra": 5})
    assert resp.status_code == 400
    assert "运行中" in resp.get_json()["error"]

    state = c.get("/api/state").get_json()["state"]
    view = next(j for j in state["jobs"] if j["id"] == job["id"])
    assert view["status"] == "done"
    assert view["extensions"] == 0
    assert all(not g["busy"] for m in state["machines"] for g in m["gpus"])


def test_extend_uses_schedule_as_of_processing_time(fake_app):
    """补齐之后才按当前队首 ETA 判定续时：会推迟此刻队首开跑的申请被拒。"""
    app, clk = fake_app
    c = app.test_client()
    a = c.post("/api/jobs", json={"gpus": 2, "duration": 20}).get_json()["job"]
    c.post("/api/jobs", json={"gpus": 2, "duration": 10})  # m2，t+10 还
    c.post("/api/jobs", json={"gpus": 2, "duration": 100})  # t+10 在 m2 接班
    k = c.post("/api/jobs", json={"gpus": 2, "duration": 5}).get_json()["job"]

    clk.advance(12)  # 不触发任何定时器，下一次请求才补齐
    snap = c.get("/api/state").get_json()["state"]
    assert [q["job_id"] for q in snap["queue"]] == [k["id"]]
    assert snap["head_eta_in_sec"] == 8  # 新队首等 m1，t+20 可开跑

    bad = c.post(f"/api/jobs/{a['id']}/extend", json={"extra": 5})
    assert bad.status_code == 400
