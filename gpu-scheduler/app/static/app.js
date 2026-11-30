/* GPU 排程台前端：每 1 秒轮询一次，自动反映到时还卡和重新调度。 */
(function () {
  const $ = (sel) => document.querySelector(sel);
  const flash = $("#flash");

  function showFlash(text, kind) {
    flash.textContent = text;
    flash.className = "flash " + kind;
    flash.hidden = false;
    setTimeout(() => { flash.hidden = true; }, 4000);
  }

  function esc(s) {
    return String(s ?? "").replace(/[&<>"']/g, (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  async function api(url, body) {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    });
    const data = await resp.json();
    if (!resp.ok || !data.ok) throw new Error(data.error || "请求失败");
    return data;
  }

  function renderMachines(state) {
    $("#machines").innerHTML = state.machines.map((m) => `
      <div class="machine">
        <div class="machine-title">${esc(m.name)} <span class="mono">(${esc(m.id)})</span></div>
        <div class="gpu-row">
          ${m.gpus.map((g) => `
            <div class="gpu ${g.busy ? "busy" : "free"}">
              <div class="gpu-name">GPU ${esc(g.gpu_id)}
                <span class="tag ${g.busy ? "busy" : "free"}">${g.busy ? "占用" : "空闲"}</span>
              </div>
              ${g.busy
                ? `<div>${esc(g.job_name)} <span class="mono">(${esc(g.job_id)})</span></div>
                   <div class="meta">还卡：${esc(g.release_wall)}（${g.release_at}s 后）</div>`
                : `<div class="meta">可分配</div>`}
            </div>`).join("")}
        </div>
      </div>`).join("");
  }

  function renderQueue(state) {
    const etaBox = $("#head-eta");
    if (state.queue.length === 0) {
      etaBox.className = "eta empty";
      etaBox.textContent = "当前没有排队作业";
      $("#queue-body").innerHTML =
        '<tr><td colspan="5" style="color:#94a3b8">队列为空</td></tr>';
      return;
    }
    const head = state.queue[0];
    etaBox.className = "eta";
    etaBox.innerHTML = `队首 <b>${esc(head.name)}</b>（${esc(head.job_id)}，需 ${head.gpus} 卡）
      最早开跑时间：<b>${esc(state.head_eta_wall)}</b>（约 ${state.head_eta_in_sec}s 后，按已定还卡时刻推算）`;
    $("#queue-body").innerHTML = state.queue.map((q) => `
      <tr class="${q.is_head ? "head" : ""}">
        <td>${q.position}${q.is_head ? " 👑" : ""}</td>
        <td>${esc(q.name)} <span class="mono">(${esc(q.job_id)})</span></td>
        <td>${q.gpus}</td>
        <td>${q.duration}s</td>
        <td>${q.is_head ? `${esc(q.eta_wall)}（${q.eta_in_sec}s 后）` : "—"}</td>
      </tr>`).join("");
  }

  function renderJobs(state) {
    const s = state.summary;
    $("#summary").textContent =
      `共 ${s.total} 个 · 运行 ${s.running} · 等待 ${s.waiting} · 完成 ${s.done}`;
    $("#jobs-body").innerHTML = state.jobs.map((j) => `
      <tr>
        <td>${esc(j.name)} <span class="mono">(${esc(j.id)})</span></td>
        <td><span class="status ${j.status}">${
          { running: "运行中", waiting: "排队中", done: "已完成" }[j.status] || j.status
        }</span></td>
        <td>${j.gpus}</td>
        <td>${j.machine ? `${esc(j.machine)} / [${j.gpu_ids.map(esc).join(", ")}]` : "—"}</td>
        <td>${esc(j.start_wall) || "—"}</td>
        <td>${esc(j.release_wall) || "—"}</td>
        <td>${j.remaining_sec != null ? `${j.remaining_sec}s` : "—"}</td>
        <td>${j.status === "running"
          ? `<button class="extend" data-id="${esc(j.id)}">续时</button>
             ${j.extensions ? `<span class="mono">×${j.extensions}</span>` : ""}`
          : (j.extensions ? `已续 ×${j.extensions}` : "—")}</td>
      </tr>`).join("");
  }

  function render(state) {
    $("#now-wall").textContent = state.now_wall;
    renderMachines(state);
    renderQueue(state);
    renderJobs(state);
  }

  async function refresh() {
    try {
      const data = await fetch("/api/state").then((r) => r.json());
      if (data.ok) render(data.state);
    } catch (e) { /* 网络抖动时等下一轮 */ }
  }

  $("#submit-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const fd = new FormData(ev.target);
    try {
      await api("/api/jobs", {
        name: fd.get("name"),
        gpus: Number(fd.get("gpus")),
        duration: Number(fd.get("duration")),
      });
      ev.target.reset();
      ev.target.querySelector('select').value = "2";
      showFlash("作业已提交并完成一轮调度", "ok");
    } catch (e) {
      showFlash(e.message, "error");
    }
    refresh();
  });

  $("#jobs-body").addEventListener("click", async (ev) => {
    const btn = ev.target.closest("button.extend");
    if (!btn) return;
    const input = prompt("续时多少秒？（会推迟队首开跑时间的申请将被拒绝）", "10");
    if (input === null) return;
    try {
      const extra = Number(input);
      const data = await api(`/api/jobs/${encodeURIComponent(btn.dataset.id)}/extend`, { extra });
      render(data.job.state);
      showFlash("续时获准，还卡时刻已更新", "ok");
    } catch (e) {
      showFlash(e.message, "error");
      refresh();
    }
  });

  $("#reset-btn").addEventListener("click", async () => {
    if (!confirm("确定清空全部作业并归还所有卡？")) return;
    try {
      const data = await api("/api/reset", {});
      render(data.state);
      showFlash("已重置", "ok");
    } catch (e) {
      showFlash(e.message, "error");
    }
  });

  refresh();
  setInterval(refresh, 1000);
})();
