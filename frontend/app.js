/* Chat page: intent, visual focus, retrieval charts, and memory strength. */

const $ = (id) => document.getElementById(id);
const hasEcharts = typeof echarts !== "undefined";

let pickedFile = null;
let previewUrl = null;
let forceMode = "auto";
let intentSeq = 0;
let uploadedImage = null;
let charts = {};
let lastViz = null;
let answerRaw = "";
let answerEl = null;
let genStarted = 0;

function initCharts() {
  if (!hasEcharts) return;
  charts.activation = echarts.init($("chartActivation"), "dark");
  charts.energy = echarts.init($("chartEnergy"), "dark");
  charts.memory = echarts.init($("chartMemory"), "dark");
  window.addEventListener("resize", () =>
    Object.values(charts).forEach((c) => c.resize()));
}

document.querySelectorAll(".tab").forEach((t) => {
  t.onclick = () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.remove("active"));
    document.querySelectorAll(".tab-pane").forEach((x) => x.classList.remove("active"));
    t.classList.add("active");
    $("tab-" + t.dataset.tab).classList.add("active");
    if (hasEcharts) setTimeout(() => Object.values(charts).forEach((c) => c.resize()), 60);
  };
});

function setForceMode(mode) {
  forceMode = mode === "teach" || mode === "query" ? mode : "auto";
  document.querySelectorAll(".force-row .mini").forEach((btn) => {
    btn.classList.toggle("on", btn.dataset.force === forceMode);
  });
  const hint = $("forceHint");
  if (forceMode === "teach") {
    hint.textContent = "之后都按教学写入，直到改回自动。";
  } else if (forceMode === "query") {
    hint.textContent = "之后都按提问检索，直到改回自动。";
  } else {
    hint.textContent = "当前按感知器自动判断。";
  }
  showIntent();
}

document.querySelectorAll(".force-row .mini").forEach((btn) => {
  btn.onclick = () => setForceMode(btn.dataset.force);
});
setForceMode("auto");

function clearPickedImage() {
  if (previewUrl) {
    URL.revokeObjectURL(previewUrl);
    previewUrl = null;
  }
  pickedFile = null;
  uploadedImage = null;
  $("imgInput").value = "";
  $("imgPreviewPic").removeAttribute("src");
  $("imgPreview").style.display = "none";
}

$("btnClearImage").onclick = clearPickedImage;

$("imgInput").onchange = (e) => {
  const f = e.target.files[0];
  if (!f) return;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  pickedFile = f;
  previewUrl = URL.createObjectURL(f);
  $("imgPreviewPic").src = previewUrl;
  $("imgPreview").style.display = "block";
  const im = new Image();
  im.onload = () => { uploadedImage = im; };
  im.src = previewUrl;
};

let intentTimer = null;
$("textInput").oninput = () => {
  clearTimeout(intentTimer);
  intentTimer = setTimeout(showIntent, 250);
};

function showIntent() {
  const text = $("textInput").value.trim();
  const tag = $("intentTag");
  if (forceMode === "teach" || forceMode === "query") {
    tag.textContent = forceMode === "query" ? "提问 query · 强制" : "教学 teach · 强制";
    tag.className = "tag " + forceMode;
    $("intentConf").textContent = "已手动指定";
    return;
  }
  if (!text) {
    tag.textContent = "—";
    tag.className = "tag";
    $("intentConf").textContent = "";
    return;
  }
  predictIntent(text);
}

async function predictIntent(text) {
  if (forceMode !== "auto") return;
  const seq = ++intentSeq;
  try {
    const r = await fetch("/intent", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const d = await r.json();
    if (seq !== intentSeq || forceMode !== "auto") return;
    if ($("textInput").value.trim() !== text) return;
    const tag = $("intentTag");
    tag.textContent = d.label === "query" ? "提问 query" : "教学 teach";
    tag.className = "tag " + d.label;
    $("intentConf").textContent = "置信度 " + d.conf.toFixed(2);
  } catch { /* API server is not up yet. */ }
}

function setStage(name, state, ms) {
  const el = document.querySelector(`.stage[data-s="${name}"]`);
  if (!el) return;
  el.classList.remove("active", "done");
  if (state) el.classList.add(state);
  const label = el.dataset.label || name;
  el.textContent = ms != null && state === "done" ? `${label} ${Math.round(ms)}ms` : label;
}

function resetStages() {
  document.querySelectorAll(".stage").forEach((s) => {
    s.classList.remove("active", "done");
    s.textContent = s.dataset.label || s.textContent;
  });
}

function applyTiming(timing) {
  if (!timing) return;
  Object.keys(timing).forEach((name) => {
    if (timing[name] != null) setStage(name, "done", timing[name]);
  });
}

$("btnSend").onclick = send;
$("textInput").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) send();
});

async function send() {
  const text = $("textInput").value.trim();
  if (!text) return;
  const mode = forceMode;
  resetStages();
  const badge = mode === "teach" ? "强制教学" : mode === "query" ? "强制提问" : "";
  addMsg("user", escapeHtml(text) + (badge ? `<div class="meta">${badge}</div>` : ""));
  setStage("intent", "active");
  answerRaw = "";
  answerEl = null;
  lastViz = null;

  const fd = new FormData();
  fd.append("text", text);
  if (mode === "teach" || mode === "query") fd.append("force", mode);
  if (pickedFile) fd.append("image", pickedFile);

  let resp;
  try {
    resp = await fetch("/chat", { method: "POST", body: fd });
  } catch (err) {
    addMsg("empty", "请求失败：" + err);
    return;
  }
  if (!resp.ok || !resp.body) {
    addMsg("empty", "请求失败");
    return;
  }
  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    const parts = buf.split("\n\n");
    buf = parts.pop();
    for (const part of parts) handleEvent(part);
  }
}

function handleEvent(part) {
  const ev = /event: (.+)/.exec(part);
  const dj = /data: (.+)/.exec(part);
  if (!ev || !dj) return false;
  const event = ev[1];
  const data = JSON.parse(dj[1]);

  if (event === "error") {
    addMsg("empty", escapeHtml(data.hint || "处理失败"));
    return false;
  }
  if (event === "empty") {
    applyTiming(data.timing);
    addMsg("empty", escapeHtml(data.hint || ""));
    if (data.viz) renderViz(data.viz, false);
    return true;
  }
  if (event === "learned") {
    applyTiming(data.timing);
    addMsg("teach-ok", `已写入知识库，当前共 ${data.n} 条记忆。`);
    if (data.vis) drawVisual(data.vis);
    clearPickedImage(); // Do not attach this image to the next turn.
    refreshMemory();
    return true;
  }
  if (event === "viz") {
    renderViz(data, true);
    answerEl = addMsg("sys", "");
    answerEl.classList.add("cursor");
    genStarted = performance.now();
    return true;
  }
  if (event === "token") {
    if (!answerEl) answerEl = addMsg("sys", "");
    answerRaw += data.d;
    answerEl.innerHTML = formatAnswer(escapeHtml(answerRaw));
    answerEl.classList.add("cursor");
    return true;
  }
  if (event === "done") {
    if (answerEl) answerEl.classList.remove("cursor");
    setStage("generate", "done", performance.now() - genStarted);
    appendSource(answerEl, data.open ? null : data.citation);
    refreshMemory();
    return true;
  }
  return false;
}

function renderViz(viz, generating) {
  lastViz = viz;
  applyTiming(viz.timing);
  if (generating) setStage("generate", "active");
  drawVisual(viz);
  if (hasEcharts) {
    renderActivation(viz);
    renderEnergy(viz);
  }
}

function formatAnswer(escaped) {
  return escaped.replace(/\s*\[1\]/g, "");
}

function appendSource(el, citation) {
  if (!el || !lastViz || lastViz.open) return;
  const chosen = lastViz.chosen || {};
  const j = lastViz.j;
  const channel = lastViz.channel === "image" ? "图片通道" : "文字通道";
  const tier = lastViz.tier === "mid" ? "最接近的记忆" : "匹配充分";
  const match = typeof lastViz.match === "number" ? lastViz.match.toFixed(3) : "—";
  const img = chosen.image_path
    ? `<img src="/imgfile?path=${encodeURIComponent(chosen.image_path)}" />` : "";
  const strength = (lastViz.strengths || [])[j];
  const metrics = typeof strength === "number"
    ? `<div class="meta">${channel} · ${tier} · 匹配余弦 ${match} · 强度 ${strength.toFixed(3)}</div>`
    : "";
  el.insertAdjacentHTML("beforeend",
    `<div class="src-card">引用来源：${escapeHtml(chosen.text || "")}${metrics}${img}</div>`);
  if (!citation) return;
  if (citation.invalid && citation.invalid.length) {
    el.insertAdjacentHTML("beforeend",
      `<div class="cite-note bad">引用校验未通过：出现了 [1] 以外的编号 ${citation.invalid.join("、")}</div>`);
  } else if (citation.missing) {
    el.insertAdjacentHTML("beforeend",
      `<div class="cite-note bad">引用校验未通过：回答没有标注 [1]</div>`);
  } else {
    el.insertAdjacentHTML("beforeend", `<div class="cite-note ok">引用校验通过</div>`);
  }
}

function drawVisual(viz) {
  const cv = $("visualCanvas");
  const ctx = cv.getContext("2d");
  const base = uploadedImage;
  if (viz.whole) {
    if (!base) return;
    cv.width = base.width;
    cv.height = base.height;
    ctx.clearRect(0, 0, cv.width, cv.height);
    ctx.drawImage(base, 0, 0, cv.width, cv.height);
    $("visualLegend").textContent = "教学时记住整张图，不裁切。";
    return;
  }
  if (!base && viz.sal_b64) {
    const heat = new Image();
    heat.onload = () => {
      cv.width = heat.width;
      cv.height = heat.height;
      ctx.drawImage(heat, 0, 0);
      drawBoxes(ctx, viz);
    };
    heat.src = "data:image/png;base64," + viz.sal_b64;
    return;
  }
  if (!base) return;
  cv.width = base.width;
  cv.height = base.height;
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.drawImage(base, 0, 0, cv.width, cv.height);
  if (viz.sal_b64) {
    const heat = new Image();
    heat.onload = () => {
      ctx.globalAlpha = 0.22;
      ctx.drawImage(heat, 0, 0, cv.width, cv.height);
      ctx.globalAlpha = 1;
      drawBoxes(ctx, viz);
    };
    heat.src = "data:image/png;base64," + viz.sal_b64;
  } else {
    drawBoxes(ctx, viz);
  }
}

function drawBoxes(ctx, viz) {
  const cand = viz.cand || (viz.focus ? [viz.focus] : []);
  cand.forEach((box) => {
    const isFocus = JSON.stringify(box) === JSON.stringify(viz.focus);
    let x = box[0], y = box[1], w = box[2], h = box[3];
    if (isFocus) {
      const inset = Math.max(4, Math.round(ctx.canvas.width * 0.012));
      x += inset;
      y += inset;
      w -= inset * 2;
      h -= inset * 2;
      if (w < 8 || h < 8) {
        x = box[0];
        y = box[1];
        w = box[2];
        h = box[3];
      }
    }
    const width = isFocus
      ? Math.max(4, ctx.canvas.width * 0.008)
      : Math.max(2, ctx.canvas.width * 0.004);
    ctx.setLineDash(isFocus ? [] : [6, 5]);
    ctx.lineWidth = width + 4;
    ctx.strokeStyle = "rgba(2, 6, 23, 0.9)";
    ctx.strokeRect(x, y, w, h);
    ctx.lineWidth = width;
    ctx.strokeStyle = isFocus ? "#fb923c" : "rgba(248,250,252,0.95)";
    ctx.strokeRect(x, y, w, h);
  });
  ctx.setLineDash([]);
  $("visualLegend").textContent =
    "橙框是这次实际编码的区域，白虚线是看见了但没有采用的区域。";
}

function renderActivation(viz) {
  const act = viz.open ? [] : (viz.activation || []);
  charts.activation.setOption({
    backgroundColor: "transparent",
    grid: { left: 50, right: 20, top: 30, bottom: 30 },
    title: { text: "Hopfield 激活度", textStyle: { fontSize: 13, color: "#e2e8f0" } },
    xAxis: { type: "category", data: act.map((_, i) => "记忆" + i) },
    yAxis: { type: "value", max: 1 },
    series: [{
      type: "bar",
      data: act.map((v, i) => ({
        value: v,
        itemStyle: { color: i === viz.j ? "#38bdf8" : "#a78bfa" },
      })),
    }],
  }, true);
}

function renderEnergy(viz) {
  const energy = viz.open ? [] : (viz.energy || []);
  charts.energy.setOption({
    backgroundColor: "transparent",
    title: {
      text: "能量随迭代下降",
      left: 0,
      top: 0,
      textStyle: { fontSize: 13, color: "#e2e8f0" },
    },
    grid: { left: 52, right: 36, top: 36, bottom: 32 },
    xAxis: {
      type: "category",
      name: "步",
      nameLocation: "end",
      nameGap: 8,
      data: energy.map((_, i) => i),
    },
    yAxis: { type: "value", scale: true },
    series: [{
      type: "line", smooth: true, data: energy,
      lineStyle: { color: "#fb923c", width: 3 },
      itemStyle: { color: "#fb923c" },
      areaStyle: { opacity: 0.18, origin: "start" },
    }],
  }, true);
}

async function refreshMemory() {
  try {
    const r = await fetch("/memory");
    if (!r.ok) return null;
    const d = await r.json();
  $("clockNow").textContent = Number(d.now).toFixed(1);
  const thr = d.forget_thr ?? 0.2;
  $("memList").innerHTML = d.items.map((it) => {
    const pct = Math.min(100, it.strength * 100);
    const col = it.strength < thr ? "#f87171" : "#34d399";
    const rehearsed = it.t_rehearse != null ? ` · 复述 t=${Number(it.t_rehearse).toFixed(1)}` : "";
    return `<div class="mem-item">
      <div>${escapeHtml(it.text)}</div>
      <div class="bar" style="width:${pct}%;background:${col}"></div>
      <div class="meta"><span>写入 t=${Number(it.t_create).toFixed(1)}${rehearsed}</span><span>强度 ${it.strength.toFixed(2)}</span></div>
    </div>`;
  }).join("");
  if (hasEcharts) {
    const lam = d.forget_lambda || 0.15;
    const xs = Array.from({ length: 41 }, (_, i) => i);
    const pts = d.items.map((it) => {
      const t0 = it.t_rehearse != null ? it.t_rehearse : it.t_create;
      return [d.now - t0, it.strength];
    });
    charts.memory.setOption({
      backgroundColor: "transparent",
      title: { text: "Ebbinghaus 强度 a(t)=exp(−λΔt)", left: 0, top: 0, textStyle: { fontSize: 13, color: "#e2e8f0" } },
      grid: { left: 44, right: 16, top: 48, bottom: 28 },
      xAxis: { type: "value", name: "天", nameLocation: "end", nameGap: 4 },
      yAxis: { type: "value", max: 1 },
      series: [
        { type: "line", smooth: true, symbol: "none",
          data: xs.map((x) => [x, Math.exp(-lam * x)]),
          lineStyle: { color: "#38bdf8" } },
        { type: "scatter", data: pts, symbolSize: 12, itemStyle: { color: "#fb923c" } },
      ],
    }, true);
  }
    return d;
  } catch { return null; }
}

$("btnAdvance").onclick = async () => {
  const dt = parseFloat($("dt").value) || 1;
  await fetch("/clock/advance", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ dt }),
  });
  refreshMemory();
};
$("btnRefresh").onclick = async () => {
  let resp;
  try {
    resp = await fetch("/reset", { method: "POST" });
  } catch (err) {
    addMsg("empty", "清空失败：" + err);
    return;
  }
  if (!resp.ok) {
    addMsg("empty", "清空失败");
    return;
  }
  $("chat").innerHTML = "";
  $("textInput").value = "";
  setForceMode("auto");
  clearPickedImage();
  lastViz = null;
  answerRaw = "";
  answerEl = null;
  $("visualLegend").innerHTML = "";
  const canvas = $("visualCanvas");
  canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
  resetStages();
  if (hasEcharts) {
    charts.activation.clear();
    charts.energy.clear();
  }
  refreshMemory();
};

$("btnSeed").onclick = async () => {
  const r = await fetch("/seed", { method: "POST" });
  const d = await r.json();
  if (!r.ok) {
    addMsg("empty", escapeHtml(d.detail || "演示知识灌入失败"));
    return;
  }
  addMsg("teach-ok", `演示知识写入 ${d.added} 条，当前共 ${d.n} 条。`);
  refreshMemory();
};

function addMsg(cls, html) {
  const d = document.createElement("div");
  d.className = "msg " + cls;
  d.innerHTML = html;
  $("chat").appendChild(d);
  $("chat").scrollTop = $("chat").scrollHeight;
  return d;
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

async function loadHealth() {
  try {
    const r = await fetch("/health");
    const d = await r.json();
    const el = $("health");
    if (d.encoder && d.ollama) {
      el.textContent = "编码器与 Ollama 就绪";
      el.className = "health ok";
    } else if (d.encoder) {
      el.textContent = "Ollama 未连接";
      el.className = "health warn";
    } else {
      el.textContent = "编码器未就绪";
      el.className = "health warn";
      if (d.encoder_error) addMsg("empty", "图文编码器未就绪：" + escapeHtml(d.encoder_error));
    }
  } catch { /* Opened as a static page, with no API server. */ }
}

initCharts();
refreshMemory();
loadHealth();
