"""核心调度引擎测试：用 FakeClock 精确控制还卡时刻。"""

import threading

import pytest

from app.scheduler import Scheduler, SchedulerError


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def advance(self, sec):
        self.t += sec


@pytest.fixture()
def sched():
    clk = FakeClock()
    return Scheduler(clock=clk), clk


def test_basic_allocation_and_auto_release(sched):
    s, clk = sched
    j1 = s.submit("a", 2, 30)
    j2 = s.submit("b", 2, 10)
    assert j1["status"] == "running" and j1["machine"] == "m1"
    assert j2["status"] == "running" and j2["machine"] == "m2"

    snap = s.snapshot()
    assert all(g["busy"] for m in snap["machines"] for g in m["gpus"])

    # 未到时不还卡
    clk.advance(9)
    s.tick()
    assert s.jobs[j2["id"]]["status"] == "running"

    # j2 到时自动还卡，每次还卡后立即调度
    clk.advance(1)
    s.tick()
    assert s.jobs[j2["id"]]["status"] == "done"
    snap = s.snapshot()
    m2 = next(m for m in snap["machines"] if m["id"] == "m2")
    assert all(not g["busy"] for g in m2["gpus"])

    # j1 到时后也自动还卡
    clk.advance(20)
    s.tick()
    assert all(
        not g["busy"] for m in s.snapshot()["machines"] for g in m["gpus"]
    )


def test_gpus_must_come_from_same_machine(sched):
    s, clk = sched
    s.submit("a", 1, 30)   # m1-gpu0
    s.submit("b", 2, 30)   # m2 两张占满 -> 两台机器都凑不齐 2 张
    j = s.submit("c", 2, 10)
    assert j["status"] == "waiting"
    snap = s.snapshot()
    assert len(snap["queue"]) == 1
    assert snap["head_eta_in_sec"] == 30
    assert s.jobs[j["id"]]["machine"] is None

    clk.advance(30)
    s.tick()
    assert s.jobs[j["id"]]["status"] == "running"
    assert s.jobs[j["id"]]["machine"] == "m1"


def test_head_eta_uses_committed_release_times(sched):
    s, clk = sched
    s.submit("a", 2, 30)   # m1，30s 后还
    s.submit("b", 1, 10)   # m2-gpu0，10s 后还
    head = s.submit("c", 2, 5)  # 队首等卡
    snap = s.snapshot()
    # m2: gpu0 10s 后还、gpu1 现在空闲 -> 10s 后凑齐 2 张，早于 m1 的 30s
    assert snap["head_eta_in_sec"] == 10
    assert s.jobs[head["id"]]["status"] == "waiting"

    clk.advance(10)
    s.tick()
    got = s.jobs[head["id"]]
    assert got["status"] == "running" and got["machine"] == "m2"


def test_backfill_allowed_when_head_eta_protected(sched):
    s, clk = sched
    s.submit("big", 2, 30)      # 占满 m1
    s.submit("long", 1, 30)     # 占 m2-gpu0；两台机器都凑不齐 2 张
    s.submit("head", 2, 5)      # 队首 ETA = 30s
    assert s.snapshot()["head_eta_in_sec"] == 30
    # m2-gpu1 空着，插跑一个 10s 的 1 卡作业：10s 后还卡，早于 ETA，允许
    short = s.submit("short", 1, 10)
    assert short["status"] == "running" and short["machine"] == "m2"
    assert s.snapshot()["head_eta_in_sec"] == 30

    clk.advance(10)
    s.tick()  # 插跑作业还卡，队首仍在等其余卡
    assert s.jobs[short["id"]]["status"] == "done"
    assert s.snapshot()["head_eta_in_sec"] == 20


def test_backfill_rejected_when_it_delays_head(sched):
    s, clk = sched
    s.submit("big1", 2, 30)  # m1 占满，30s 还
    s.submit("big2", 1, 20)  # m2-gpu0，20s 还
    head = s.submit("head", 2, 5)  # 队首：m2 的 gpu1 空闲，gpu0 20s 还 -> ETA 20s
    assert s.snapshot()["head_eta_in_sec"] == 20

    # 想在 m2-gpu1 上插跑一个 30s 的 1 卡作业，会把 m2 凑齐时间推到 30s，拒绝
    blocked = s.submit("blocked", 1, 30)
    assert blocked["status"] == "waiting"
    snap = s.snapshot()
    assert [q["job_id"] for q in snap["queue"]] == [head["id"], blocked["id"]]
    assert snap["head_eta_in_sec"] == 20  # ETA 没被推迟

    # 同样的卡给一个 20s 内结束的作业则允许（20s 时它正好还卡，不影响队首）
    ok = s.submit("ok", 1, 20)
    assert ok["status"] == "running" and ok["machine"] == "m2"

    clk.advance(20)
    s.tick()
    assert s.jobs[head["id"]]["status"] == "running"
    assert s.jobs[head["id"]]["machine"] == "m2"
    assert s.jobs[blocked["id"]]["status"] == "waiting"


def test_extend_rejected_when_head_eta_delayed(sched):
    s, clk = sched
    s.submit("big1", 2, 30)       # m1
    long = s.submit("long", 1, 20)  # m2-gpu0
    s.submit("head", 2, 5)        # ETA 20s（m2 先凑齐）
    assert s.snapshot()["head_eta_in_sec"] == 20

    # m2-gpu0 续时到 25s 会让队首在 m2 推迟到 25s；m1 要 30s，无可行安排 -> 拒绝
    with pytest.raises(SchedulerError):
        s.extend(long["id"], 5)
    assert s.jobs[long["id"]]["release_at"] == clk.t + 20  # 还卡时刻未变
    assert s.snapshot()["head_eta_in_sec"] == 20

    # m1 上的作业续时不影响队首（队首走 m2），获准后才改还卡时刻
    big1 = s.jobs["J001"]
    new_release = s.extend(big1["id"], 100)["release_at"]
    assert new_release == clk.t + 130
    assert len(big1["extensions"]) == 1


def test_extend_allowed_when_another_machine_keeps_eta(sched):
    s, clk = sched
    a = s.submit("a", 2, 15)      # m1 15s 还
    b = s.submit("b", 1, 20)      # m2-gpu0 20s 还
    h = s.submit("h", 2, 5)       # ETA = min(m1:15, m2:20) = 15
    assert s.snapshot()["head_eta_in_sec"] == 15

    # b 续到 25s：m2 推迟到 25s，但 m1 仍在 15s 可开跑 -> 获准，ETA 保持 15
    s.extend(b["id"], 5)
    assert s.snapshot()["head_eta_in_sec"] == 15
    assert s.jobs[h["id"]]["status"] == "waiting"

    clk.advance(15)
    s.tick()
    assert s.jobs[h["id"]]["status"] == "running"
    assert s.jobs[h["id"]]["machine"] == "m1"
    assert s.jobs[a["id"]]["status"] == "done"


def test_reschedule_runs_after_every_release(sched):
    s, clk = sched
    s.submit("a", 1, 5)
    s.submit("b", 1, 10)
    s.submit("c", 1, 15)
    s.submit("d", 1, 20)
    waiting = s.submit("e", 1, 5)
    assert waiting["status"] == "waiting"

    # 第一次还卡（a，5s）后立即重新调度，e 立刻拿到空卡
    clk.advance(5)
    s.tick()
    assert s.jobs[waiting["id"]]["status"] == "running"


def test_validation(sched):
    s, _ = sched
    with pytest.raises(SchedulerError):
        s.submit("x", 0, 10)
    with pytest.raises(SchedulerError):
        s.submit("x", 3, 10)  # 单机只有 2 卡
    with pytest.raises(SchedulerError):
        s.submit("x", 1, 0)
    with pytest.raises(SchedulerError):
        s.submit("x", 1, 86401)
    j = s.submit("x", 1, 10)
    with pytest.raises(SchedulerError):
        s.extend(j["id"], 0)


def test_concurrent_submissions_keep_head_eta():
    clk = FakeClock()
    s = Scheduler(clock=clk)
    s.submit("seed", 2, 30)  # m1 占满，30s 还

    def submit_many():
        for i in range(20):
            s.submit(f"t{i}", 1, 60)

    threads = [threading.Thread(target=submit_many) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    snap = s.snapshot()
    # m2 只有两张空卡：前两个提交者作为当时队首直接占用，
    # 之后空卡耗尽，其余 78 个全部排队，且队首 ETA 始终是 m1 的 30s
    assert snap["summary"]["running"] == 3
    assert snap["summary"]["waiting"] == 78
    assert snap["head_eta_in_sec"] == 30

    # 30s 后队首（队列第一个等待作业）必须能在 m1 准时开跑
    head_id = snap["queue"][0]["job_id"]
    clk.advance(30)
    s.tick()
    assert s.jobs[head_id]["status"] == "running"
    assert s.jobs[head_id]["machine"] == "m1"
    assert s.jobs[head_id]["start_at"] == clk.t


def test_late_wake_catches_up_missed_schedules_at_due_times(sched):
    """定时器/刷新晚到：错过的多轮还卡必须逐跳补齐，接班时刻按各次应还卡时刻。"""
    s, clk = sched  # clk.t = 1000
    a = s.submit("a", 2, 10)    # m1，1010 还
    b = s.submit("b", 2, 20)    # m2，1020 还
    head = s.submit("head", 2, 15)  # 队首，ETA 1010；接班后占到 1025
    c = s.submit("c", 1, 100)       # 两台机器都满，排在队首后面
    assert s.snapshot()["head_eta_in_sec"] == 10

    # 一次跳过两个还卡时刻，期间不做任何 tick（模拟定时器晚醒 + 网页才刷新）
    clk.advance(35)  # 1035
    snap = s.snapshot()  # 仅刷新就必须补齐全部调度

    # 1010：a 还卡，head 在 m1 接班，时长从 1010 算起 -> 1025 还
    assert s.jobs[a["id"]]["status"] == "done"
    h = s.jobs[head["id"]]
    assert h["status"] == "done"
    assert h["start_at"] == 1010
    assert h["release_at"] == 1025
    # 1020：b 还卡，c 在该时刻接班，运行时长从 1020 算起 -> 1120 还
    assert s.jobs[b["id"]]["status"] == "done"
    cj = s.jobs[c["id"]]
    assert cj["status"] == "running"
    assert cj["start_at"] == 1020
    assert cj["release_at"] == 1120

    # 占卡情况与等待队列对应同一时刻：只剩 c 在跑，队列为空
    assert snap["queue"] == []
    assert snap["summary"] == {"total": 4, "running": 1, "waiting": 0, "done": 3}
    busy_gpus = [
        (m["id"], g["gpu_id"], g["job_id"])
        for m in snap["machines"] for g in m["gpus"] if g["busy"]
    ]
    assert busy_gpus == [(cj["machine"], g, c["id"]) for g in cj["gpu_ids"]]


def test_snapshot_alone_runs_waiting_head_after_release(sched):
    """网页刷新（不依赖定时器线程）也必须让等卡作业在还卡后立刻接班。"""
    s, clk = sched
    s.submit("a", 2, 10)       # m1，1010 还
    s.submit("b", 2, 20)       # m2，1020 还
    head = s.submit("head", 2, 5)

    clk.advance(10)  # 到时但定时器没拿到锁/没运行，只靠页面刷新
    snap = s.snapshot()
    h = s.jobs[head["id"]]
    assert h["status"] == "running"
    assert h["machine"] == "m1"
    assert h["start_at"] == clk.t          # 就在应还卡时刻接班
    assert h["release_at"] == clk.t + 5    # 时长从该次开跑算起
    # 页面上的占用与队列同一时刻：head 已不在队列，m1 两张卡都是它
    assert all(q["job_id"] != head["id"] for q in snap["queue"])
    m1 = next(m for m in snap["machines"] if m["id"] == "m1")
    assert all(g["job_id"] == head["id"] for g in m1["gpus"])


def test_catch_up_chain_with_backfill(sched):
    """补调度时插跑作业也按原规则在各自的应还卡时刻接班。"""
    s, clk = sched
    s.submit("a", 2, 10)            # m1 占满，1010 还
    s.submit("b", 1, 10)            # m2-gpu0，1010 还
    head = s.submit("head", 2, 5)   # ETA 1010
    short = s.submit("short", 1, 5)  # 插跑 m2-gpu1，1005 还，不挡 ETA
    assert s.jobs[short["id"]]["status"] == "running"
    assert s.jobs[short["id"]]["release_at"] == 1005

    clk.advance(30)  # 直接跳到 1030，中间不 tick
    s.tick()

    assert s.jobs[short["id"]]["start_at"] == 1000
    assert s.jobs[short["id"]]["release_at"] == 1005
    h = s.jobs[head["id"]]
    assert h["start_at"] == 1010          # 1010 一到就接班
    assert h["release_at"] == 1015
    assert h["status"] == "done"
    assert all(
        not g["busy"] for m in s.snapshot()["machines"] for g in m["gpus"]
    )


def test_timer_fired_late_still_catches_up(sched):
    """定时器线程晚醒：_timer_fired 入口也要补齐错过的调度。"""
    s, clk = sched
    a = s.submit("a", 2, 10)       # m1，1010 还
    s.submit("b", 2, 20)           # m2，1020 还
    head = s.submit("head", 2, 5)  # 两台机器都满 -> 排队，ETA 1010
    deadline = s._timer_deadline   # 武装到最早还卡时刻 1010
    assert deadline == 1010

    clk.advance(25)  # 定时器现在才拿到锁，已晚了 15s
    s._timer_fired(deadline)

    h = s.jobs[head["id"]]
    assert h["status"] == "done"
    assert h["start_at"] == 1010
    assert h["release_at"] == 1015
    assert all(
        not g["busy"] for m in s.snapshot()["machines"] for g in m["gpus"]
    )


def test_extend_rejected_for_expired_job(sched):
    """已到期（已自动还卡）的作业拒绝续时，且状态不会被续时救活。"""
    s, clk = sched
    j = s.submit("j", 1, 10)
    assert j["status"] == "running"

    clk.advance(10)  # 恰好到期
    with pytest.raises(SchedulerError):
        s.extend(j["id"], 5)
    assert s.jobs[j["id"]]["status"] == "done"
    assert s.jobs[j["id"]]["extensions"] == []
    assert s.jobs[j["id"]]["release_at"] == 1010

    # 再晚一点同样拒绝
    clk.advance(50)
    with pytest.raises(SchedulerError):
        s.extend(j["id"], 5)


def test_extend_judged_by_head_eta_at_processing_time(sched):
    """续时判定以补齐之后、处理时刻应有的队首 ETA 为准。"""
    s, clk = sched
    a = s.submit("a", 2, 20)        # m1，1020 还
    s.submit("b", 2, 10)            # m2，1010 还
    s.submit("head", 2, 100)        # 1010 在 m2 接班，占到 1110
    k = s.submit("k", 2, 5)         # 队尾；head 接班后成为队首

    # 跳到 1012 不 tick：续时申请先补齐 -> head 已在 1010 开跑，
    # k 成为队首，ETA = min(m1:1020, m2:1110) = 1020
    clk.advance(12)
    snap = s.snapshot()
    assert [q["job_id"] for q in snap["queue"]] == [k["id"]]
    assert snap["head_eta_in_sec"] == 8  # 1020 - 1012

    # a 续到 1025 会越过当前队首 ETA 1020，且 m2 要到 1110 才空 -> 无可行安排，拒绝
    with pytest.raises(SchedulerError):
        s.extend(a["id"], 5)
    assert s.jobs[a["id"]]["release_at"] == 1020  # 还卡时刻不变
