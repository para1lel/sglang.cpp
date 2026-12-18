from __future__ import annotations

import html
import json
from typing import Any

from report_charts import CHART_JS

REPORT_CSS = """
:root {
  --bg: #121212;
  --surface: #131416;
  --surface-alt: #191b1f;
  --surface-hover: #21242a;
  --border: #26282c;
  --text: #f3f4f6;
  --muted: #8b909a;
  --amber: #f0a320;
  --amber-text: #111214;
  --green: #22c55e;
  --red: #ef4444;
  --blue: #3b82f6;
  --purple: #a855f7;
}
* { box-sizing: border-box; }
html, body {
  margin: 0; padding: 0; background: var(--bg); color: var(--text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC",
    "Noto Sans CJK SC", "Microsoft YaHei", sans-serif;
  font-size: 13px; line-height: 1.45;
  font-variant-numeric: tabular-nums;
  -webkit-font-smoothing: antialiased;
}
.page { max-width: 1480px; margin: 0 auto; padding: 20px 24px 56px; }
.topbar {
  display: flex; flex-wrap: wrap; align-items: baseline;
  justify-content: space-between; gap: 12px;
  padding-bottom: 14px; border-bottom: 1px solid var(--border);
}
.title { margin: 0; font-size: 20px; font-weight: 650; letter-spacing: -0.01em; }
.meta-sub { color: var(--muted); font-size: 12px; }
.controls-row {
  display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
  margin-top: 14px;
}
.sort-select, .step-btn, .tab-btn, .seg-btn, .expand-btn, .ms-btn {
  background: var(--surface-alt); color: var(--text);
  border: 1px solid var(--border); border-radius: 6px;
  padding: 5px 10px; font-size: 12px; cursor: pointer;
  transition: background 0.12s, border-color 0.12s, color 0.12s;
}
.sort-select:hover, .step-btn:hover, .tab-btn:hover,
.seg-btn:hover, .expand-btn:hover, .ms-btn:hover {
  background: var(--surface-hover); border-color: #3a3e47;
}
.step-btn:disabled { opacity: 0.4; cursor: default; }
.pills {
  display: flex; flex-wrap: wrap; align-items: center; gap: 6px; flex: 1;
}
.pill {
  background: var(--surface-alt); color: #d1d5db;
  border: 1px solid var(--border); border-radius: 999px;
  padding: 5px 13px; font-size: 12px; font-weight: 550; cursor: pointer;
}
.pill:hover { background: var(--surface-hover); }
.pill.active {
  background: var(--amber); color: var(--amber-text);
  border-color: var(--amber); font-weight: 650;
}
.kpi-strip {
  display: grid; grid-template-columns: repeat(6, minmax(0, 1fr));
  gap: 10px; margin-top: 14px;
}
@media (max-width: 1024px) {
  .kpi-strip { grid-template-columns: repeat(3, minmax(0, 1fr)); }
}
.kpi {
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 8px; padding: 10px 13px;
}
.kpi-label { color: var(--muted); font-size: 11px; margin-bottom: 4px; }
.kpi-val { font-size: 17px; font-weight: 650; color: var(--text); }
.kpi-sub { color: var(--muted); font-size: 11px; margin-top: 2px; }
.status-ok { color: var(--green); }
.status-diag { color: var(--amber); }
.nav-row {
  display: flex; flex-wrap: wrap; align-items: center;
  justify-content: space-between; gap: 12px;
  margin-top: 16px; padding: 10px 0;
  position: sticky; top: 0; z-index: 20;
  background: rgba(18, 18, 18, 0.94); backdrop-filter: blur(6px);
  border-bottom: 1px solid var(--border);
}
.tabs, .stage-bar { display: flex; align-items: center; gap: 6px; }
.stage-lbl { color: var(--muted); font-size: 12px; margin-right: 4px; }
.tab-btn.active, .seg-btn.active {
  background: #272a30; color: #ffffff; border-color: #4b5260; font-weight: 600;
}
.stage-bar .seg-btn.active {
  background: rgba(240, 163, 32, 0.16); color: var(--amber); border-color: var(--amber);
}
.warmup-banner {
  margin-top: 12px; padding: 10px 14px; border-radius: 8px;
  background: rgba(240, 163, 32, 0.09); border: 1px solid rgba(240, 163, 32, 0.35);
  color: #f6d38b; font-size: 12px; display: none;
}
.warmup-banner.show { display: block; }
.chart-grid {
  display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 20px 22px; margin-top: 18px;
}
@media (max-width: 960px) {
  .chart-grid { grid-template-columns: 1fr; }
}
.card {
  background: var(--surface); border-radius: 8px;
  padding: 12px 14px 10px; position: relative;
}
.card-head {
  display: flex; align-items: center; justify-content: space-between;
  gap: 8px; flex-wrap: wrap; min-height: 28px;
}
.card-left { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.card-title { margin: 0; font-size: 13.5px; font-weight: 600; color: var(--text); }
.seg-group { display: inline-flex; gap: 3px; }
.seg-btn { padding: 2px 8px; font-size: 11px; border-radius: 5px; }
.expand-btn { padding: 2px 8px; font-size: 11px; color: var(--muted); }
.expand-btn:hover { color: var(--text); }
.legend {
  display: flex; flex-wrap: wrap; gap: 10px;
  margin: 6px 0 4px; min-height: 16px;
}
.leg-item {
  display: inline-flex; align-items: center; gap: 5px;
  color: var(--muted); font-size: 11px;
}
.leg-swatch.line { width: 12px; height: 2px; border-radius: 1px; }
.leg-swatch.dashed { width: 12px; height: 0; border-top: 2px dashed #fff; }
.leg-swatch.dot { width: 6px; height: 6px; border-radius: 50%; }
.leg-swatch.box { width: 9px; height: 9px; border-radius: 2px; }
.chart-body { width: 100%; min-height: 255px; }
.chart-svg { width: 100%; height: auto; display: block; overflow: visible; }
.grid-h { stroke: var(--border); stroke-width: 1; }
.ax-y { fill: var(--muted); font-size: 10.5px; text-anchor: end; }
.ax-x { fill: var(--muted); font-size: 10.5px; text-anchor: middle; }
.pct-lbl { font-size: 9.8px; font-weight: 600; }
.hline-lbl { font-size: 10.5px; font-weight: 600; }
.crosshair { stroke: #6b7280; stroke-width: 1; stroke-dasharray: 3 3; pointer-events: none; }
.chart-empty {
  height: 240px; display: flex; align-items: center; justify-content: center;
  color: var(--muted); font-size: 12px; border: 1px dashed var(--border); border-radius: 6px;
}
.ms-wrap { position: relative; display: inline-block; }
.ms-menu {
  position: absolute; top: 100%; left: 0; margin-top: 4px; z-index: 30;
  background: #1c1f24; border: 1px solid #353942; border-radius: 6px;
  padding: 6px 8px; min-width: 128px; display: none;
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.55);
}
.ms-menu.open { display: block; }
.ms-opt {
  display: flex; align-items: center; gap: 6px;
  padding: 4px 2px; cursor: pointer; font-size: 12px; color: var(--text);
}
.tooltip {
  position: fixed; display: none; pointer-events: none; z-index: 60;
  background: rgba(17, 19, 23, 0.96); border: 1px solid #383c46;
  border-radius: 6px; padding: 8px 10px; min-width: 145px;
  box-shadow: 0 10px 28px rgba(0, 0, 0, 0.65); font-size: 11.5px;
}
.tip-title { color: #e5e7eb; font-weight: 600; margin-bottom: 5px; }
.tip-row { display: flex; align-items: center; gap: 6px; margin-top: 2px; }
.tip-dot { width: 7px; height: 7px; border-radius: 50%; flex: none; }
.tip-k { color: var(--muted); flex: 1; }
.tip-v { color: var(--text); font-weight: 600; margin-left: 8px; }
.modal-bg {
  position: fixed; inset: 0; background: rgba(0, 0, 0, 0.78); z-index: 50;
  display: none; align-items: center; justify-content: center; padding: 24px;
}
.modal-bg.open { display: flex; }
.modal-box {
  background: var(--surface); border: 1px solid #343842; border-radius: 10px;
  width: min(1180px, 96vw); max-height: 92vh; overflow: auto; padding: 16px 20px 20px;
}
.modal-head {
  display: flex; align-items: center; justify-content: space-between;
  margin-bottom: 8px;
}
.modal-title { font-size: 15px; font-weight: 650; }
.hidden { display: none !important; }
"""

APP_JS = """
const SINGLE_SPECS = [
  { id: "c1", title: "输入序列长度分布", ctrl: "c1" },
  { id: "c2", title: "输出序列长度分布", ctrl: "c2" },
  { id: "c3", title: "交互性随时间变化", ctrl: "c3" },
  { id: "c4", title: "TTFT 随时间变化", ctrl: "c4" },
  { id: "c5", title: "KV cache 利用率随时间变化" },
  { id: "c6", title: "请求队列深度", ctrl: "c6" },
  { id: "c7", title: "每个采样区间的 prefix cache 命中率" },
  { id: "c8", title: "吞吐量\\uff08输入与解码\\uff09", ctrl: "c8" },
  { id: "c9", title: "累计提示 token 的来源构成" },
  { id: "c10", title: "在途请求的去重输入 token 数" }
];

const AGG_SPECS = [
  { id: "a1", title: "输入序列长度分布对比\\uff08ISL\\uff09" },
  { id: "a2", title: "输出序列长度分布对比\\uff08OSL\\uff09" },
  { id: "a3", title: "KV cache 利用率对比\\uff08芯片 HBM 50 点均值\\uff09" },
  { id: "a4", title: "Prefix cache 命中率对比\\uff08实际 HBM vs 理论上限\\uff09" }
];

const state = {
  sortBy: "default",
  selectedId: REPORT_DATA.runs[0] ? REPORT_DATA.runs[0].id : null,
  view: "single",
  stage: "profiling",
  c1: "dist",
  c2: "dist",
  c3: "P90",
  c4Kind: "TTFT",
  c4Pct: "P90",
  c6: "depth",
  c8: new Set(["input", "decode"]),
  modalTarget: null
};

function sortedRuns() {
  const arr = [...REPORT_DATA.runs];
  const topoRank = { tp2: 1, tep2: 2, tp4: 3, tep4: 4, dep4: 5, dep8: 6 };
  if (state.sortBy === "conc_asc") {
    arr.sort((a, b) => a.concurrency - b.concurrency || a.order - b.order);
  } else if (state.sortBy === "topology") {
    arr.sort((a, b) => (topoRank[a.topology] || 9) - (topoRank[b.topology] || 9)
      || a.concurrency - b.concurrency);
  } else if (state.sortBy === "tput_desc") {
    arr.sort((a, b) => (b.kpis.output_tps_per_chip || 0) - (a.kpis.output_tps_per_chip || 0));
  } else if (state.sortBy === "reqs_desc") {
    arr.sort((a, b) => (b.kpis.finalized_requests || 0) - (a.kpis.finalized_requests || 0));
  } else {
    arr.sort((a, b) => a.order - b.order);
  }
  return arr;
}

function currentRun() {
  const runs = sortedRuns();
  return runs.find((r) => r.id === state.selectedId) || runs[0];
}

function renderPillsAndStepper() {
  const runs = sortedRuns();
  const cur = currentRun();
  if (!cur) return;
  state.selectedId = cur.id;
  const idx = runs.findIndex((r) => r.id === cur.id);
  document.getElementById("btn-prev").disabled = idx <= 0;
  document.getElementById("btn-next").disabled = idx >= runs.length - 1;
  const host = document.getElementById("pill-list");
  host.innerHTML = "";
  for (const r of runs) {
    const btn = document.createElement("button");
    btn.className = "pill" + (r.id === cur.id ? " active" : "");
    btn.textContent = r.label;
    btn.onclick = () => { state.selectedId = r.id; renderAll(); };
    host.appendChild(btn);
  }
}

function renderKpis(run) {
  const k = run.kpis;
  const tier = cacheTierLabel(run);
  const theo = k.theo_kv_hit_pct !== null
    ? `理论上限 ${k.theo_kv_hit_pct.toFixed(2)}%` : `${tier} 实际命中`;
  const latSub = k.p90_ttft_ms !== null && k.p90_itl_ms !== null
    ? `P90 TTFT ${fmtLatency(k.p90_ttft_ms)} · ITL ${k.p90_itl_ms.toFixed(1)}ms`
    : "E2E 归一化交互速率";
  const stCls = k.status === "VALID" ? "status-ok" : "status-diag";
  const inSub = `输入 ${fmtNum(k.input_tps_per_chip, 0)} tok/s/chip`;
  const hitLbl = run.lmcache_enabled ? "Prefix 命中率 (HBM + LMCache)" : "芯片 HBM Prefix 命中率";
  const items = [
    {
      lbl: "并行配置 (TP / DP / EP)", val: k.topology_text,
      sub: `${run.chips}x B200 · ${run.engine}`
    },
    { lbl: "并发数 (Concurrency)", val: `c = ${k.concurrency}`, sub: run.label },
    { lbl: hitLbl, val: `${k.kv_hit_pct.toFixed(2)}%`, sub: theo },
    { lbl: "单芯片输出吞吐", val: `${fmtNum(k.output_tps_per_chip, 1)} tok/s`, sub: inSub },
    { lbl: "P90 E2E 交互性", val: `${fmtNum(k.p90_e2e_tok_s_user, 1)} tok/s/u`, sub: latSub },
    {
      lbl: "已完成请求 / 状态", val: fmtNum(k.finalized_requests, 0),
      sub: `<span class="${stCls}">${k.status}</span>`
    }
  ];
  const strip = document.getElementById("kpi-strip");
  strip.innerHTML = items.map((it) => `
    <div class="kpi">
      <div class="kpi-label">${it.lbl}</div>
      <div class="kpi-val">${it.val}</div>
      <div class="kpi-sub">${it.sub}</div>
    </div>
  `).join("");
}

function makeSeg(opts, activeVal, onPick) {
  const grp = document.createElement("div");
  grp.className = "seg-group";
  for (const [val, text] of opts) {
    const b = document.createElement("button");
    b.className = "seg-btn" + (val === activeVal ? " active" : "");
    b.textContent = text;
    b.onclick = () => onPick(val);
    grp.appendChild(b);
  }
  return grp;
}

function makeChart8Control() {
  const wrap = document.createElement("div");
  wrap.className = "ms-wrap";
  const btn = document.createElement("button");
  btn.className = "ms-btn";
  const names = [];
  if (state.c8.has("input")) names.push("输入");
  if (state.c8.has("decode")) names.push("解码");
  btn.textContent = names.join(" + ") + " \\u25be";
  const menu = document.createElement("div");
  menu.className = "ms-menu";
  for (const [key, lbl] of [["input", "输入 (Input)"], ["decode", "解码 (Decode)"]]) {
    const row = document.createElement("label");
    row.className = "ms-opt";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = state.c8.has(key);
    cb.onchange = () => {
      if (cb.checked) state.c8.add(key);
      else if (state.c8.size > 1) state.c8.delete(key);
      else cb.checked = true;
      renderSingleGrid();
      if (state.modalTarget && state.modalTarget.id === "c8") renderModal();
    };
    row.appendChild(cb);
    row.appendChild(document.createTextNode(lbl));
    menu.appendChild(row);
  }
  btn.onclick = (e) => {
    e.stopPropagation();
    menu.classList.toggle("open");
  };
  document.addEventListener("click", () => menu.classList.remove("open"));
  menu.onclick = (e) => e.stopPropagation();
  wrap.appendChild(btn);
  wrap.appendChild(menu);
  return wrap;
}

function buildChartControls(ctrl) {
  const frag = document.createDocumentFragment();
  if (ctrl === "c1") {
    frag.appendChild(makeSeg([["dist", "分布"], ["inflight", "在途请求平均值"]], state.c1, (v) => {
      state.c1 = v; renderSingleGrid();
    }));
  } else if (ctrl === "c2") {
    frag.appendChild(makeSeg([["dist", "分布"], ["inflight", "在途请求平均值"]], state.c2, (v) => {
      state.c2 = v; renderSingleGrid();
    }));
  } else if (ctrl === "c3") {
    frag.appendChild(makeSeg([["P75", "P75"], ["P90", "P90"]], state.c3, (v) => {
      state.c3 = v; renderSingleGrid();
    }));
  } else if (ctrl === "c4") {
    frag.appendChild(makeSeg([["TTFT", "TTFT"], ["E2E", "E2E"]], state.c4Kind, (v) => {
      state.c4Kind = v; renderSingleGrid();
    }));
    frag.appendChild(makeSeg([["P75", "P75"], ["P90", "P90"]], state.c4Pct, (v) => {
      state.c4Pct = v; renderSingleGrid();
    }));
  } else if (ctrl === "c6") {
    frag.appendChild(makeSeg([["depth", "队列深度"], ["done", "已完成"]], state.c6, (v) => {
      state.c6 = v; renderSingleGrid();
    }));
  } else if (ctrl === "c8") {
    frag.appendChild(makeChart8Control());
  }
  return frag;
}

function openModal(mode, spec) {
  state.modalTarget = { mode, id: spec.id, title: spec.title };
  document.getElementById("modal-bg").classList.add("open");
  renderModal();
}

function renderModal() {
  if (!state.modalTarget) return;
  const run = currentRun();
  document.getElementById("modal-title").textContent = state.modalTarget.title;
  const leg = document.getElementById("modal-legend");
  const body = document.getElementById("modal-body");
  if (state.modalTarget.mode === "single") {
    drawSingleChart(
      state.modalTarget.id, run, run.stages[state.stage], state, body, leg,
      { width: 1100, height: 480 }
    );
  } else {
    drawAggregateChart(
      state.modalTarget.id, sortedRuns(), state.stage, body, leg,
      { width: 1100, height: 480 }
    );
  }
}

function renderSingleGrid() {
  const run = currentRun();
  const stageData = run.stages[state.stage];
  const grid = document.getElementById("single-grid");
  grid.innerHTML = "";
  for (const spec of SINGLE_SPECS) {
    const card = document.createElement("section");
    card.className = "card";
    const head = document.createElement("div");
    head.className = "card-head";
    const left = document.createElement("div");
    left.className = "card-left";
    const h = document.createElement("h3");
    h.className = "card-title";
    h.textContent = spec.title;
    left.appendChild(h);
    if (spec.ctrl) left.appendChild(buildChartControls(spec.ctrl));
    const exp = document.createElement("button");
    exp.className = "expand-btn";
    exp.textContent = "展开图表";
    exp.onclick = () => openModal("single", spec);
    head.appendChild(left);
    head.appendChild(exp);
    const leg = document.createElement("div");
    leg.className = "legend";
    const body = document.createElement("div");
    body.className = "chart-body";
    card.appendChild(head);
    card.appendChild(leg);
    card.appendChild(body);
    grid.appendChild(card);
    drawSingleChart(spec.id, run, stageData, state, body, leg);
  }
}

function renderAggregateGrid() {
  const grid = document.getElementById("agg-grid");
  grid.innerHTML = "";
  const runs = sortedRuns();
  for (const spec of AGG_SPECS) {
    const card = document.createElement("section");
    card.className = "card";
    const head = document.createElement("div");
    head.className = "card-head";
    const h = document.createElement("h3");
    h.className = "card-title";
    h.textContent = spec.title;
    const exp = document.createElement("button");
    exp.className = "expand-btn";
    exp.textContent = "展开图表";
    exp.onclick = () => openModal("agg", spec);
    head.appendChild(h);
    head.appendChild(exp);
    const leg = document.createElement("div");
    leg.className = "legend";
    const body = document.createElement("div");
    body.className = "chart-body";
    card.appendChild(head);
    card.appendChild(leg);
    card.appendChild(body);
    grid.appendChild(card);
    drawAggregateChart(spec.id, runs, state.stage, body, leg);
  }
}

function renderAll() {
  renderPillsAndStepper();
  const run = currentRun();
  if (!run) return;
  renderKpis(run);
  document.getElementById("warmup-banner").classList.toggle("show", state.stage === "warmup");
  document.getElementById("single-grid").classList.toggle("hidden", state.view !== "single");
  document.getElementById("agg-grid").classList.toggle("hidden", state.view !== "agg");
  document.querySelectorAll("[data-view]").forEach((el) => {
    el.classList.toggle("active", el.dataset.view === state.view);
  });
  document.querySelectorAll("[data-stage]").forEach((el) => {
    el.classList.toggle("active", el.dataset.stage === state.stage);
  });
  if (state.view === "single") renderSingleGrid();
  else renderAggregateGrid();
}

function initReport() {
  document.getElementById("sort-select").onchange = (e) => {
    state.sortBy = e.target.value;
    renderAll();
  };
  document.getElementById("btn-prev").onclick = () => {
    const runs = sortedRuns();
    const idx = runs.findIndex((r) => r.id === state.selectedId);
    if (idx > 0) { state.selectedId = runs[idx - 1].id; renderAll(); }
  };
  document.getElementById("btn-next").onclick = () => {
    const runs = sortedRuns();
    const idx = runs.findIndex((r) => r.id === state.selectedId);
    if (idx >= 0 && idx < runs.length - 1) { state.selectedId = runs[idx + 1].id; renderAll(); }
  };
  document.querySelectorAll("[data-view]").forEach((el) => {
    el.onclick = () => { state.view = el.dataset.view; renderAll(); };
  });
  document.querySelectorAll("[data-stage]").forEach((el) => {
    el.onclick = () => { state.stage = el.dataset.stage; renderAll(); };
  });
  const closeM = () => {
    state.modalTarget = null;
    document.getElementById("modal-bg").classList.remove("open");
    hideTip();
  };
  document.getElementById("modal-close").onclick = closeM;
  document.getElementById("modal-bg").onclick = (e) => {
    if (e.target.id === "modal-bg") closeM();
  };
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeM(); });
  renderAll();
}

initReport();
"""


def render_html(payload: dict[str, Any], subtitle: str | None = None) -> str:
    safe_title = html.escape(str(payload["title"]))
    run_count = len(payload["runs"])
    date_str = html.escape(str(payload["date"]))
    meta_sub = html.escape(subtitle) if subtitle else f"{run_count} 个配置数据点 · {date_str}"
    data_json = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{safe_title}</title>
<style>{REPORT_CSS}</style>
</head>
<body>
<div class="page">
  <header class="topbar">
    <h1 class="title">{safe_title}</h1>
    <div class="meta-sub">{meta_sub}</div>
  </header>
  <div class="controls-row">
    <select id="sort-select" class="sort-select" aria-label="排序方式">
      <option value="default">默认顺序</option>
      <option value="conc_asc">并发数 ↑</option>
      <option value="topology">并行配置</option>
      <option value="tput_desc">单芯片吞吐量 ↓</option>
      <option value="reqs_desc">请求总数 ↓</option>
    </select>
    <button id="btn-prev" class="step-btn">&lt; Previous</button>
    <button id="btn-next" class="step-btn">Next &gt;</button>
    <div id="pill-list" class="pills"></div>
  </div>
  <section id="kpi-strip" class="kpi-strip"></section>
  <nav class="nav-row">
    <div class="tabs">
      <button class="tab-btn active" data-view="single">单点</button>
      <button class="tab-btn" data-view="agg">跨配置聚合</button>
    </div>
    <div class="stage-bar">
      <span class="stage-lbl">阶段</span>
      <button class="seg-btn active" data-stage="profiling">profiling</button>
      <button class="seg-btn" data-stage="warmup">warmup</button>
    </div>
  </nav>
  <div id="warmup-banner" class="warmup-banner">
    当前处于 warmup 预热阶段\uff1a该阶段用于预热前缀缓存与解码队列\uff0c
    不计入正式 AgentX 评分与吞吐统计\u3002
  </div>
  <main id="single-grid" class="chart-grid"></main>
  <main id="agg-grid" class="chart-grid hidden"></main>
</div>
<div id="modal-bg" class="modal-bg">
  <div class="modal-box">
    <div class="modal-head">
      <div id="modal-title" class="modal-title"></div>
      <button id="modal-close" class="expand-btn">关闭 (ESC)</button>
    </div>
    <div id="modal-legend" class="legend"></div>
    <div id="modal-body" class="chart-body"></div>
  </div>
</div>
<div id="chart-tooltip" class="tooltip"></div>
<script>
const REPORT_DATA = {data_json};
{CHART_JS}
{APP_JS}
</script>
</body>
</html>
"""
