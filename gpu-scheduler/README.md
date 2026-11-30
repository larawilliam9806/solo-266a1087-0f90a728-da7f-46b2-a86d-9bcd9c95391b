# GPU 排程台（Flask 模拟版）

给训练组用的 GPU 排程演示台：内置**两台模拟的双卡机器**，工程师在网页填写卡数和运行时长，
查看排队与分卡结果；短作业可以利用空闲卡插跑，同时保证排队的多卡训练能按最早时间开跑。

## 调度规则

1. **同机取卡**：每个作业必须一次拿齐**同一台机器**上的 N 张卡，不允许跨机器拼卡。
2. **到时自动还卡**：作业到达预定还卡时刻后自动释放卡，每次还卡后立即重新调度。
3. **队首 ETA**：队首作业等卡时，页面按运行中作业**已定的还卡时刻**，逐台机器推算
   凑齐卡的最早时刻，取最小值作为最早开跑时间（ETA）并展示。
4. **插跑（backfill）**：后到作业可以使用空闲卡，但只有在**存在一种安排能让队首仍在
   ETA 准时开跑**时才准许；否则留在队列中，队首 ETA 不变。
5. **续时**：运行中的作业可以申请延长运行时长；同样以“是否仍能保住队首 ETA”为准，
   **只有获准后才修改还卡时刻**，被拒绝时还卡时刻保持不变。
6. **并发安全**：所有“检查 + 修改”在同一把线程锁内完成，并发提交/续时申请也不会
   突破队首 ETA。

## 目录结构

```
gpu-scheduler/
├── app/
│   ├── __init__.py        # Flask 应用与 REST API
│   ├── scheduler.py       # 调度核心（机器/队列/ETA/插跑/续时/定时器）
│   ├── templates/index.html
│   └── static/{style.css,app.js}
├── tests/                 # pytest：16 个用例覆盖全部规则与 API
├── wsgi.py                # gunicorn 入口
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## 用 docker compose 启动

```bash
docker compose up --build
# 浏览器打开 http://localhost:8000
```

停止：`docker compose down`。
容器内用 gunicorn **单 worker + 多线程**运行，因为调度状态保存在进程内存中，
不能开多进程。

## 本地开发（无 Docker）

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m flask --app wsgi run --port 8000
# 或：.venv/bin/gunicorn --bind 0.0.0.0:8000 --workers 1 --threads 8 wsgi:app
```

## 跑测试

```bash
.venv/bin/python -m pip install pytest
.venv/bin/python -m pytest tests/ -q
```

## HTTP API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 排程台页面（每秒自动刷新） |
| GET | `/api/state` | 全量快照：机器/卡占用、等待队列（含队首 ETA）、全部作业 |
| POST | `/api/jobs` | 提交作业 `{"name":"可选","gpus":1-2,"duration":秒}`，入队并立即调度 |
| POST | `/api/jobs/<id>/extend` | 续时 `{"extra":秒}`；会推迟队首 ETA 时返回 400 且不改还卡时刻 |
| POST | `/api/reset` | 清空全部作业、归还所有卡（演示重置） |

示例：

```bash
curl -X POST localhost:8000/api/jobs -H 'Content-Type: application/json' \
  -d '{"name":"短作业","gpus":1,"duration":20}'
curl -X POST localhost:8000/api/jobs/J001/extend -H 'Content-Type: application/json' \
  -d '{"extra":60}'
```

## 页面上能看到什么

- **机器与分卡**：两台机器各两张卡，标明空闲/占用、占用作业及还卡倒计时。
- **等待队列**：队首带标记，横幅显示按已定还卡时刻推算的最早开跑时间。
- **全部作业**：状态（运行中/排队中/已完成）、所在机器与卡号、开跑/还卡时刻、
  剩余秒数，运行中作业可点“续时”，被拒原因会在页面提示。

## 一个典型场景

1. 提交 `2 卡 × 30s`（占满机器1）和 `1 卡 × 20s`（占机器2 一张卡）。
2. 再提交一个 `2 卡 × 5s` 的多卡训练：两台机器当前都凑不齐 2 张卡，进入队首，
   页面显示 ETA = 20s（机器2 到时即可凑齐）。
3. 此时想在机器2 空闲卡上插跑 `1 卡 × 30s`：会把机器2 的凑齐时间推到 30s，
   而机器1 也要 30s，没有安排能守住 20s 的 ETA → **拒绝，继续排队**。
4. 改成 `1 卡 × 20s`：20s 准时还卡不影响队首 → **准许插跑**。
5. 给机器1 上的作业续时不影响队首（队首走机器2）→ 准许并更新还卡时刻；
   给机器2 上的作业续时越过 20s → 拒绝，还卡时刻不变。
6. 20s 一到，定时器自动还卡并立即调度，队首在机器2 准时开跑。
