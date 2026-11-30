"""Flask GPU 排程台：页面 + JSON API。"""

from __future__ import annotations

import os

from flask import Flask, jsonify, render_template, request

from .scheduler import Scheduler, SchedulerError


def create_app(scheduler: Scheduler | None = None) -> Flask:
    app = Flask(__name__)
    app.config["JSON_AS_ASCII"] = False
    sched = scheduler or Scheduler()

    def error(message: str, status: int = 400):
        return jsonify({"ok": False, "error": message}), status

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/state")
    def get_state():
        return jsonify({"ok": True, "state": sched.snapshot()})

    @app.post("/api/jobs")
    def submit_job():
        data = request.get_json(silent=True) or request.form
        try:
            name = str(data.get("name", "")).strip()
            gpus = _to_int(data.get("gpus"), "卡数")
            duration = _to_int(data.get("duration"), "运行时长")
            job = sched.submit(name, gpus, duration)
        except SchedulerError as exc:
            return error(str(exc))
        return jsonify({"ok": True, "job": _public_job(job, sched)})

    @app.post("/api/jobs/<job_id>/extend")
    def extend_job(job_id: str):
        data = request.get_json(silent=True) or request.form
        try:
            extra = _to_int(data.get("extra"), "续时时长")
            job = sched.extend(job_id, extra)
        except SchedulerError as exc:
            return error(str(exc))
        return jsonify({"ok": True, "job": _public_job(job, sched)})

    @app.post("/api/reset")
    def reset_all():
        sched.reset()
        return jsonify({"ok": True, "state": sched.snapshot()})

    @app.errorhandler(404)
    def not_found(_):
        return error("接口不存在", 404)

    return app


def _to_int(value, field: str) -> int:
    if isinstance(value, bool):
        raise SchedulerError(f"{field}必须是整数")
    if isinstance(value, int):
        return value
    if value is None or str(value).strip() == "":
        raise SchedulerError(f"缺少参数：{field}")
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        raise SchedulerError(f"{field}必须是整数") from None


def _public_job(job: dict, sched: Scheduler) -> dict:
    """提交/续时后直接返回作业，并顺带给出最新快照方便前端刷新。"""
    return {
        "id": job["id"],
        "name": job["name"],
        "gpus": job["gpus"],
        "duration": job["duration"],
        "status": job["status"],
        "machine": job["machine"],
        "gpu_ids": list(job["gpu_ids"]),
        "release_at": job["release_at"],
        "extensions": len(job["extensions"]),
        "state": sched.snapshot(),
    }


def main() -> None:
    port = int(os.environ.get("PORT", "8000"))
    app = create_app()
    app.run(host="0.0.0.0", port=port, use_reloader=False)


if __name__ == "__main__":
    main()
