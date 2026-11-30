"""GPU 排程核心引擎。

规则要点：
- 两台模拟双卡机器，作业必须一次拿齐同一台机器上的卡。
- 队首作业等卡时，按运行中作业“已定的还卡时刻”推算最早开跑时间（ETA）。
- 后到作业插跑（backfill）或运行中作业续时，只要存在一种安排能保住队首 ETA 就准许，
  否则拒绝；续时只有获准后才修改还卡时刻。
- 作业到时自动还卡，每次还卡后立即重新调度。
- 所有公开方法都在同一把锁内完成“检查 + 修改”，并发申请同样守住队首 ETA。

时间推进（catch-up）：
- 任何对外操作（刷新/提交/续时/定时器）都先把状态推进到处理时刻：按时间顺序逐个
  处理错过的还卡事件，并在“那次应还卡的时刻”立即接班分卡，作业运行时长从该次
  开跑时刻算起。因此定时器线程晚醒也能补齐全部错过的调度，页面上的占卡情况与
  等待队列始终对应同一时刻，不会出现“卡已归还但等卡作业还没开跑”。
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Optional

# 内置两台模拟的双卡机器
MACHINES = [
    {"id": "m1", "name": "机器 1", "gpu_ids": ["0", "1"]},
    {"id": "m2", "name": "机器 2", "gpu_ids": ["0", "1"]},
]

MAX_GPUS_PER_JOB = max(len(m["gpu_ids"]) for m in MACHINES)
MAX_DURATION = 24 * 3600


@dataclass
class Machine:
    id: str
    name: str
    gpu_ids: list[str]
    # gpu_id -> 占用该卡的作业 id，None 表示空闲
    occupant: dict[str, Optional[str]]


class SchedulerError(ValueError):
    """输入或操作不合法（映射为 HTTP 400）。"""


class Scheduler:
    def __init__(self, clock: Optional[Callable[[], float]] = None) -> None:
        self._clock = clock or time.monotonic
        self.machines: dict[str, Machine] = {
            m["id"]: Machine(
                id=m["id"],
                name=m["name"],
                gpu_ids=list(m["gpu_ids"]),
                occupant={g: None for g in m["gpu_ids"]},
            )
            for m in MACHINES
        }
        self.jobs: dict[str, dict] = {}
        # 等待队列，保存作业 id，顺序即提交顺序
        self.queue: list[str] = []
        self._seq = 0
        self.lock = threading.RLock()
        self._timer: Optional[threading.Timer] = None
        self._timer_deadline: Optional[float] = None

    # ------------------------------------------------------------------ #
    # 对外操作
    # ------------------------------------------------------------------ #
    def submit(self, name: str, gpus: int, duration: int) -> dict:
        """提交一个新作业，入队后立即尝试调度。"""
        gpus, duration = self._validate_request(gpus, duration)
        with self.lock:
            self._seq += 1
            jid = f"J{self._seq:03d}"
            now = self._clock()
            job = {
                "id": jid,
                "name": (name or "").strip() or jid,
                "gpus": gpus,
                "duration": duration,
                "status": "waiting",
                "machine": None,
                "gpu_ids": [],
                "submitted_at": now,
                "start_at": None,
                "release_at": None,
                "extensions": [],
            }
            self.jobs[jid] = job
            self.queue.append(jid)
            # 先补齐到当前时刻，再让新作业参与本轮调度
            self._pump_locked(now)
            return job

    def extend(self, job_id: str, extra: int) -> dict:
        """运行中的作业申请续时；会推迟队首 ETA 则拒绝，且不改还卡时刻。"""
        if not isinstance(extra, int) or isinstance(extra, bool) or extra <= 0:
            raise SchedulerError("续时时长必须是正整数秒")
        if extra > MAX_DURATION:
            raise SchedulerError(f"续时时长不能超过 {MAX_DURATION} 秒")
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                raise SchedulerError(f"作业 {job_id} 不存在")
            now = self._clock()
            # 先按处理时刻补齐还卡与接班：到期的作业此时已转为已完成，拒绝续时
            self._pump_locked(now)
            if job["status"] != "running":
                raise SchedulerError("只有运行中的作业可以续时（作业已到期还卡，不能续时）")
            new_release = job["release_at"] + extra
            # 以处理时刻应有的调度结果（当前队首 ETA）判定是否准许
            eta = self._head_eta_locked(now)
            if eta is not None and new_release > eta:
                # 续时跨过了队首开跑时间：必须仍能在 eta 把队首安排下去
                feasible = self._head_feasible_at_locked(
                    eta, extra_busy={job["machine"]: job["gpus"]}
                )
                if not feasible:
                    raise SchedulerError(
                        "续时会推迟队首作业的最早开跑时间，已拒绝"
                    )
            # 获准之后才修改还卡时刻
            job["release_at"] = new_release
            job["extensions"].append(
                {"at": now, "extra": extra, "release_at": new_release}
            )
            self._arm_timer_locked(now)
            return job

    def reset(self) -> None:
        """清空全部作业（演示页“重置”按钮使用）。"""
        with self.lock:
            self._cancel_timer_locked()
            self.jobs.clear()
            self.queue.clear()
            self._seq = 0
            for m in self.machines.values():
                for g in m.gpu_ids:
                    m.occupant[g] = None

    def shutdown(self) -> None:
        with self.lock:
            self._cancel_timer_locked()

    def tick(self) -> None:
        """手动推进一轮“到时处理 + 调度”，主要给测试用。"""
        with self.lock:
            self._pump_locked(self._clock())

    # ------------------------------------------------------------------ #
    # 调度主流程
    # ------------------------------------------------------------------ #
    def _pump_locked(self, now: float) -> None:
        """把调度状态推进到 now：补齐期间错过的全部还卡与接班，并武装定时器。

        定时器可能晚醒、网页刷新可能隔了很久，因此不能只在“当前时刻”做一次
        还卡 + 分卡，而要按还卡时刻逐事件回放：每次只释放到时的作业，并在
        “那次应还卡的时刻”立即重新分卡。这样接班作业的运行时长从它实际
        开跑（应开跑）的时刻算起，连环接班也能逐跳补齐。
        """
        while True:
            deadline = self._next_release_locked()
            if deadline is None or deadline > now:
                break
            # 1) 在该还卡时刻释放所有到时作业
            self._expire_locked(deadline)
            # 2) 立即在同一时刻接班调度（新作业 start_at = deadline）
            self._allocate_locked(deadline)
        # 3) 没有错过的事件时，新提交/仍在队首的作业按当前时刻参与一次调度；
        #    若上面刚处理过事件，能在历史时刻开跑的作业已经接班，这里对
        #    剩余作业是空操作（期间没有新释放的卡，能开跑的早就开跑了）。
        self._allocate_locked(now)
        self._arm_timer_locked(now)

    def _next_release_locked(self) -> Optional[float]:
        releases = [
            j["release_at"]
            for j in self.jobs.values()
            if j["status"] == "running" and j["release_at"] is not None
        ]
        return min(releases) if releases else None

    def _expire_locked(self, now: float) -> None:
        """到时自动还卡：释放所有 release_at <= now 的作业。"""
        for job in self.jobs.values():
            if (
                job["status"] == "running"
                and job["release_at"] is not None
                and job["release_at"] <= now
            ):
                machine = self.machines[job["machine"]]
                for g in job["gpu_ids"]:
                    machine.occupant[g] = None
                job["status"] = "done"
                job["gpu_ids"] = []
                job["machine"] = None

    def _allocate_locked(self, now: float) -> None:
        """从队首开始尝试分卡；队首优先，后到作业只能做不影响队首 ETA 的插跑。

        now 是本轮接班时刻（补调度时是历史还卡时刻，而不是处理请求的时刻）。
        """
        allocated = True
        while allocated:
            allocated = False
            head_id = self.queue[0] if self.queue else None
            # 每轮重新计算队首 ETA（插跑只可能让它不变或更早）
            eta = self._head_eta_locked(now)
            for jid in list(self.queue):
                job = self.jobs[jid]
                mid = self._find_machine_locked(job["gpus"], now, extra_busy=None)
                if mid is None:
                    continue
                if jid != head_id:
                    release = now + job["duration"]
                    # 插跑作业在队首开跑前就能还卡，一定安全
                    safe = release <= eta
                    if not safe:
                        # 否则模拟它占住卡，看队首是否仍能在 eta 开跑
                        safe = self._head_feasible_at_locked(
                            eta, extra_busy={mid: job["gpus"]}
                        )
                    if not safe:
                        continue  # 不许插跑，留在队里，继续看后面的作业
                self._place_locked(job, mid, now)
                self.queue.remove(jid)
                allocated = True
                break  # 队首可能已变化，重新扫描

    def _place_locked(self, job: dict, mid: str, now: float) -> None:
        machine = self.machines[mid]
        free_gpus = [g for g in machine.gpu_ids if machine.occupant[g] is None]
        chosen = free_gpus[: job["gpus"]]
        assert len(chosen) == job["gpus"]
        for g in chosen:
            machine.occupant[g] = job["id"]
        job["status"] = "running"
        job["machine"] = mid
        job["gpu_ids"] = chosen
        job["start_at"] = now
        job["release_at"] = now + job["duration"]

    # ------------------------------------------------------------------ #
    # 可行性 / ETA 计算
    # ------------------------------------------------------------------ #
    def _free_gpus_at_locked(
        self, machine: Machine, t: float, extra_busy: Optional[dict[str, int]]
    ) -> int:
        """时刻 t 机器上的空闲卡数；extra_busy 表示假设额外占住的卡数。"""
        free = sum(
            1
            for g in machine.gpu_ids
            if machine.occupant[g] is None
            or self.jobs[machine.occupant[g]]["release_at"] <= t
        )
        if extra_busy:
            free -= extra_busy.get(machine.id, 0)
        return max(0, free)

    def _find_machine_locked(
        self, need: int, t: float, extra_busy: Optional[dict[str, int]]
    ) -> Optional[str]:
        for mid, machine in self.machines.items():
            if len(machine.gpu_ids) < need:
                continue
            if self._free_gpus_at_locked(machine, t, extra_busy) >= need:
                return mid
        return None

    def _head_feasible_at_locked(
        self, t: float, extra_busy: Optional[dict[str, int]]
    ) -> bool:
        """队首作业在时刻 t 是否仍能在某台机器一次拿齐卡。"""
        if not self.queue:
            return True
        need = self.jobs[self.queue[0]]["gpus"]
        return self._find_machine_locked(need, t, extra_busy) is not None

    def _head_eta_locked(self, now: float) -> Optional[float]:
        """队首最早开跑时间：取各台机器凑齐卡的最早时刻的最小值。"""
        if not self.queue:
            return None
        need = self.jobs[self.queue[0]]["gpus"]
        best: Optional[float] = None
        for machine in self.machines.values():
            if len(machine.gpu_ids) < need:
                continue
            releases = sorted(
                self.jobs[machine.occupant[g]]["release_at"]
                for g in machine.gpu_ids
                if machine.occupant[g] is not None
            )
            free_now = len(machine.gpu_ids) - len(releases)
            if free_now >= need:
                return now  # 有机器现在就能跑，全局最早就是 now
            wait_for = need - free_now  # 还需要等多少张卡还回来
            candidate = releases[wait_for - 1]
            best = candidate if best is None else min(best, candidate)
        return best

    # ------------------------------------------------------------------ #
    # 自动还卡定时器
    # ------------------------------------------------------------------ #
    def _arm_timer_locked(self, now: float) -> None:
        deadline = self._next_release_locked()
        if deadline is None:
            self._cancel_timer_locked()
            return
        if self._timer is not None and self._timer_deadline == deadline:
            return
        self._cancel_timer_locked()
        delay = max(0.0, deadline - now)
        timer = threading.Timer(delay, self._timer_fired, args=(deadline,))
        timer.daemon = True
        self._timer = timer
        self._timer_deadline = deadline
        timer.start()

    def _cancel_timer_locked(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
            self._timer_deadline = None

    def _timer_fired(self, deadline: float) -> None:
        with self.lock:
            # 过期定时器（已经被重新武装过）直接忽略
            if self._timer_deadline != deadline:
                return
            # 晚醒也没关系：pump 会按还卡时刻逐事件补齐全部错过的调度
            self._pump_locked(self._clock())

    # ------------------------------------------------------------------ #
    # 输入校验 / 视图快照
    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate_request(gpus, duration) -> tuple[int, int]:
        if isinstance(gpus, bool) or not isinstance(gpus, int):
            raise SchedulerError("卡数必须是整数")
        if not 1 <= gpus <= MAX_GPUS_PER_JOB:
            raise SchedulerError(f"每个作业申请卡数必须在 1~{MAX_GPUS_PER_JOB} 之间")
        if isinstance(duration, bool) or not isinstance(duration, int):
            raise SchedulerError("运行时长必须是整数秒")
        if not 1 <= duration <= MAX_DURATION:
            raise SchedulerError(f"运行时长必须在 1~{MAX_DURATION} 秒之间")
        return gpus, duration

    def snapshot(self) -> dict:
        """返回给网页/API 的可序列化全量视图。"""
        with self.lock:
            now = self._clock()
            # 刷新即补齐：占卡情况与等待队列都按处理时刻应有的调度结果展示，
            # 两者对应同一时刻，不会出现已还卡却未接班的中间态
            self._pump_locked(now)
            wall_now = time.time()

            def wall(t: Optional[float]) -> Optional[str]:
                if t is None:
                    return None
                return datetime.fromtimestamp(wall_now + (t - now)).strftime(
                    "%Y-%m-%d %H:%M:%S"
                )

            def remain(t: Optional[float]) -> Optional[int]:
                if t is None:
                    return None
                return max(0, math.ceil(t - now))

            machines_view = []
            for mid, machine in self.machines.items():
                gpus_view = []
                for g in machine.gpu_ids:
                    jid = machine.occupant[g]
                    job = self.jobs[jid] if jid else None
                    gpus_view.append(
                        {
                            "gpu_id": g,
                            "busy": jid is not None,
                            "job_id": jid,
                            "job_name": job["name"] if job else None,
                            "release_at": remain(job["release_at"]) if job else None,
                            "release_wall": wall(job["release_at"]) if job else None,
                        }
                    )
                machines_view.append(
                    {"id": mid, "name": machine.name, "gpus": gpus_view}
                )

            eta = self._head_eta_locked(now)
            queue_view = []
            for pos, jid in enumerate(self.queue, start=1):
                job = self.jobs[jid]
                queue_view.append(
                    {
                        "position": pos,
                        "job_id": jid,
                        "name": job["name"],
                        "gpus": job["gpus"],
                        "duration": job["duration"],
                        "is_head": pos == 1,
                        "eta_wall": wall(eta) if pos == 1 else None,
                        "eta_in_sec": remain(eta) if pos == 1 else None,
                    }
                )

            jobs_view = []
            for jid, job in sorted(self.jobs.items(), key=lambda kv: kv[1]["submitted_at"]):
                jobs_view.append(
                    {
                        "id": job["id"],
                        "name": job["name"],
                        "gpus": job["gpus"],
                        "duration": job["duration"],
                        "status": job["status"],
                        "machine": job["machine"],
                        "gpu_ids": list(job["gpu_ids"]),
                        "start_wall": wall(job["start_at"]),
                        "release_wall": wall(job["release_at"]),
                        "remaining_sec": remain(job["release_at"])
                        if job["status"] == "running"
                        else None,
                        "extensions": len(job["extensions"]),
                    }
                )

            running = [j for j in jobs_view if j["status"] == "running"]
            return {
                "now_wall": datetime.fromtimestamp(wall_now).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "machines": machines_view,
                "queue": queue_view,
                "jobs": jobs_view,
                "head_eta_wall": wall(eta),
                "head_eta_in_sec": remain(eta),
                "summary": {
                    "total": len(jobs_view),
                    "running": len(running),
                    "waiting": len(queue_view),
                    "done": sum(1 for j in jobs_view if j["status"] == "done"),
                },
            }
