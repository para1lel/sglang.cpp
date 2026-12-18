from __future__ import annotations

CHART_JS = """
const SVG_NS = "http://www.w3.org/2000/svg";
const RANK_COLORS = [
  "#38bdf8", "#a78bfa", "#34d399", "#fbbf24",
  "#fb7185", "#2dd4bf", "#f97316", "#60a5fa"
];
const CFG_COLORS = ["#f0a320", "#38bdf8", "#a855f7", "#22c55e", "#f97316", "#ec4899"];

function cacheTierLabel(run) {
  return run && run.lmcache_enabled ? "HBM + LMCache" : "HBM";
}

function fmtNum(v, digits = 1) {
  if (v === null || v === undefined || !Number.isFinite(v)) return "-";
  const a = Math.abs(v);
  if (a >= 1e9) return (v / 1e9).toFixed(2) + "B";
  if (a >= 1e6) return (v / 1e6).toFixed(2) + "M";
  if (a >= 1e4) return (v / 1e3).toFixed(1) + "k";
  if (a >= 1e3) return Math.round(v).toLocaleString("en-US");
  return Number.isInteger(v) ? String(v) : v.toFixed(digits);
}

function fmtTime(sec) {
  if (!Number.isFinite(sec)) return "-";
  if (sec < 120) return Math.round(sec) + "s";
  const m = Math.floor(sec / 60);
  const s = Math.round(sec % 60);
  return s === 0 ? m + "m" : m + "m" + String(s).padStart(2, "0") + "s";
}

function fmtLatency(ms) {
  if (!Number.isFinite(ms)) return "-";
  return ms >= 1000 ? (ms / 1000).toFixed(2) + "s" : Math.round(ms) + "ms";
}

function fmtPct(v) {
  return Number.isFinite(v) ? v.toFixed(1) + "%" : "-";
}

function niceTicks(minV, maxV, count = 5) {
  if (!Number.isFinite(minV) || !Number.isFinite(maxV) || maxV <= minV) {
    return { lo: 0, hi: Math.max(1, maxV || 1), ticks: [0, Math.max(1, maxV || 1)] };
  }
  const span = maxV - minV;
  const rawStep = span / Math.max(2, count - 1);
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  const step = (norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10) * mag;
  const lo = Math.floor(minV / step) * step;
  const hi = Math.ceil(maxV / step) * step;
  const ticks = [];
  for (let x = lo; x <= hi + step * 1e-6; x += step) ticks.push(Number(x.toFixed(6)));
  return { lo, hi, ticks };
}

function svgEl(tag, attrs = {}, text = "") {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
  if (text) el.textContent = text;
  return el;
}

function showTip(evt, title, rows) {
  const tip = document.getElementById("chart-tooltip");
  let html = `<div class="tip-title">${title}</div>`;
  for (const r of rows) {
    html += `<div class="tip-row"><span class="tip-dot" style="background:${r.color}"></span>`;
    html += `<span class="tip-k">${r.label}</span><span class="tip-v">${r.value}</span></div>`;
  }
  tip.innerHTML = html;
  tip.style.display = "block";
  const pad = 14;
  const rect = tip.getBoundingClientRect();
  let x = evt.clientX + pad;
  let y = evt.clientY - rect.height / 2;
  if (x + rect.width > window.innerWidth - 10) x = evt.clientX - rect.width - pad;
  if (y < 10) y = 10;
  if (y + rect.height > window.innerHeight - 10) y = window.innerHeight - rect.height - 10;
  tip.style.left = x + "px";
  tip.style.top = y + "px";
}

function hideTip() {
  const tip = document.getElementById("chart-tooltip");
  if (tip) tip.style.display = "none";
}

function nearestPt(pts, xVal) {
  if (!pts || !pts.length) return null;
  let lo = 0, hi = pts.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (pts[mid][0] < xVal) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && Math.abs(pts[lo - 1][0] - xVal) < Math.abs(pts[lo][0] - xVal)) return pts[lo - 1];
  return pts[lo];
}

function renderLegend(container, items) {
  container.innerHTML = "";
  for (const item of items) {
    const el = document.createElement("span");
    el.className = "leg-item";
    const sw = document.createElement("span");
    sw.className = "leg-swatch " + (item.kind || "line");
    if (item.kind === "dashed") sw.style.borderTopColor = item.color;
    else sw.style.background = item.color;
    el.appendChild(sw);
    el.appendChild(document.createTextNode(item.label));
    container.appendChild(el);
  }
}

function renderEmpty(host, msg) {
  host.innerHTML = `<div class="chart-empty">${msg}</div>`;
}

function renderLineChart(host, cfg) {
  const W = cfg.width || 620, H = cfg.height || 260;
  const m = { l: 58, r: 18, t: 14, b: 30 };
  const pw = W - m.l - m.r, ph = H - m.t - m.b;
  const allPts = [];
  for (const s of cfg.series || []) for (const p of s.pts || []) allPts.push(p);
  for (const s of cfg.scatters || []) for (const p of s.pts || []) allPts.push(p);
  if (!allPts.length) {
    renderEmpty(host, cfg.emptyText || "\\u6682\\u65e0\\u6570\\u636e");
    return;
  }
  let xMin = cfg.xMin ?? Infinity, xMax = cfg.xMax ?? -Infinity;
  let yMin = cfg.yMin ?? Infinity, yMax = cfg.yMax ?? -Infinity;
  for (const [x, y] of allPts) {
    if (cfg.xMin === undefined && x < xMin) xMin = x;
    if (cfg.xMax === undefined && x > xMax) xMax = x;
    if (cfg.yMin === undefined && y < yMin) yMin = y;
    if (cfg.yMax === undefined && y > yMax) yMax = y;
  }
  for (const h of cfg.hlines || []) {
    if (cfg.yMax === undefined && h.y > yMax) yMax = h.y;
  }
  if (cfg.zeroY !== false) yMin = Math.min(0, yMin);
  if (xMax <= xMin) xMax = xMin + 1;
  const yAxis = cfg.fixedY
    ? { lo: cfg.fixedY[0], hi: cfg.fixedY[1], ticks: cfg.fixedYTicks || [0, 25, 50, 75, 100] }
    : niceTicks(yMin, yMax * 1.06, 5);
  const xAxis = niceTicks(xMin, xMax, 6);
  const sx = (x) => m.l + ((x - xAxis.lo) / Math.max(1e-9, xAxis.hi - xAxis.lo)) * pw;
  const sy = (y) => m.t + ph - ((y - yAxis.lo) / Math.max(1e-9, yAxis.hi - yAxis.lo)) * ph;
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart-svg" });
  const fmtY = cfg.fmtY || ((v) => fmtNum(v, 1));
  const fmtX = cfg.fmtX || fmtTime;
  for (const yt of yAxis.ticks) {
    const py = sy(yt);
    svg.appendChild(svgEl("line", { x1: m.l, x2: W - m.r, y1: py, y2: py, class: "grid-h" }));
    svg.appendChild(svgEl("text", { x: m.l - 8, y: py + 4, class: "ax-y" }, fmtY(yt)));
  }
  for (const xt of xAxis.ticks) {
    const px = sx(xt);
    if (px < m.l - 2 || px > W - m.r + 2) continue;
    svg.appendChild(svgEl("text", { x: px, y: H - 8, class: "ax-x" }, fmtX(xt)));
  }
  for (const sc of cfg.scatters || []) {
    const g = svgEl("g", { fill: sc.color, "fill-opacity": sc.opacity ?? 0.28 });
    for (const [x, y] of sc.pts || []) {
      const cx = sx(x), cy = sy(y);
      if (cy < m.t - 2 || cy > m.t + ph + 2) continue;
      g.appendChild(svgEl("circle", { cx: cx.toFixed(1), cy: cy.toFixed(1), r: sc.r ?? 1.8 }));
    }
    svg.appendChild(g);
  }
  for (const hl of cfg.hlines || []) {
    const py = sy(hl.y);
    if (py >= m.t && py <= m.t + ph) {
      svg.appendChild(svgEl("line", {
        x1: m.l, x2: W - m.r, y1: py, y2: py,
        stroke: hl.color, "stroke-width": 1.6, "stroke-dasharray": "6 4"
      }));
      svg.appendChild(svgEl("text", {
        x: W - m.r - 4, y: Math.max(m.t + 11, py - 5),
        fill: hl.color, "text-anchor": "end", class: "hline-lbl"
      }, hl.label));
    }
  }
  for (const s of cfg.series || []) {
    if (!s.pts || s.pts.length < 2) continue;
    const d = s.pts
      .map((p, i) => (i ? "L" : "M") + sx(p[0]).toFixed(1) + "," + sy(p[1]).toFixed(1))
      .join(" ");
    const attrs = {
      d, fill: "none", stroke: s.color,
      "stroke-width": s.width ?? 1.9, "stroke-linejoin": "round", "stroke-linecap": "round"
    };
    if (s.dash) attrs["stroke-dasharray"] = s.dash;
    if (s.opacity !== undefined) attrs["stroke-opacity"] = s.opacity;
    svg.appendChild(svgEl("path", attrs));
  }
  const cross = svgEl("line", {
    x1: m.l, x2: m.l, y1: m.t, y2: m.t + ph, class: "crosshair", opacity: 0
  });
  svg.appendChild(cross);
  const dot = svgEl("circle", { r: 3.5, fill: "#f3f4f6", opacity: 0 });
  svg.appendChild(dot);
  const overlay = svgEl("rect", { x: m.l, y: m.t, width: pw, height: ph, fill: "transparent" });
  overlay.addEventListener("mousemove", (evt) => {
    const rect = svg.getBoundingClientRect();
    const rx = ((evt.clientX - rect.left) / rect.width) * W;
    const xVal = xAxis.lo + ((rx - m.l) / pw) * (xAxis.hi - xAxis.lo);
    cross.setAttribute("x1", rx);
    cross.setAttribute("x2", rx);
    cross.setAttribute("opacity", "1");
    const rows = [];
    let firstPt = null;
    for (const s of cfg.series || []) {
      const p = nearestPt(s.pts, xVal);
      if (!p) continue;
      if (!firstPt) firstPt = p;
      rows.push({ color: s.color, label: s.label, value: fmtY(p[1]) });
    }
    if (firstPt) {
      dot.setAttribute("cx", sx(firstPt[0]));
      dot.setAttribute("cy", sy(firstPt[1]));
      dot.setAttribute("opacity", "1");
      showTip(evt, fmtX(firstPt[0]), rows);
    }
  });
  overlay.addEventListener("mouseleave", () => {
    cross.setAttribute("opacity", "0");
    dot.setAttribute("opacity", "0");
    hideTip();
  });
  svg.appendChild(overlay);
  host.innerHTML = "";
  host.appendChild(svg);
}

function renderLogHist(host, hist, cfg) {
  const W = cfg.width || 620, H = cfg.height || 260;
  const m = { l: 52, r: 18, t: 30, b: 30 };
  const pw = W - m.l - m.r, ph = H - m.t - m.b;
  if (!hist || !hist.counts || !hist.counts.length) {
    renderEmpty(host, "\\u6682\\u65e0\\u5206\\u5e03\\u6570\\u636e");
    return;
  }
  const lo = hist.edges[0], hi = hist.edges[hist.edges.length - 1];
  const maxC = Math.max(1, ...hist.counts);
  const yAxis = niceTicks(0, maxC * 1.12, 5);
  const sx = (lv) => m.l + ((lv - lo) / Math.max(1e-9, hi - lo)) * pw;
  const sy = (c) => m.t + ph - (c / Math.max(1e-9, yAxis.hi)) * ph;
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart-svg" });
  for (const yt of yAxis.ticks) {
    const py = sy(yt);
    svg.appendChild(svgEl("line", { x1: m.l, x2: W - m.r, y1: py, y2: py, class: "grid-h" }));
    svg.appendChild(svgEl("text", { x: m.l - 8, y: py + 4, class: "ax-y" }, fmtNum(yt, 0)));
  }
  for (let exp = Math.ceil(lo); exp <= Math.floor(hi); exp++) {
    const px = sx(exp);
    const lbl = fmtNum(Math.pow(10, exp), 0);
    svg.appendChild(svgEl("text", { x: px, y: H - 8, class: "ax-x" }, lbl));
  }
  const bars = svgEl("g", {});
  for (let i = 0; i < hist.counts.length; i++) {
    const c = hist.counts[i];
    if (!c) continue;
    const x1 = sx(hist.edges[i]), x2 = sx(hist.edges[i + 1]);
    const y = sy(c);
    const r = svgEl("rect", {
      x: (x1 + 0.6).toFixed(1), y: y.toFixed(1),
      width: Math.max(1, x2 - x1 - 1.2).toFixed(1), height: Math.max(1, m.t + ph - y).toFixed(1),
      fill: cfg.barColor || "#4c8bf5", "fill-opacity": 0.78, rx: 1.2
    });
    const loTok = Math.round(Math.pow(10, hist.edges[i]));
    const hiTok = Math.round(Math.pow(10, hist.edges[i + 1]));
    r.addEventListener("mousemove", (evt) => {
      showTip(evt, `${fmtNum(loTok, 0)} - ${fmtNum(hiTok, 0)} tok`, [
        { color: cfg.barColor || "#4c8bf5", label: "\\u8bf7\\u6c42\\u6570", value: String(c) }
      ]);
    });
    r.addEventListener("mouseleave", hideTip);
    bars.appendChild(r);
  }
  svg.appendChild(bars);
  const pSpecs = [
    ["p50", hist.p50, "#facc15"],
    ["p75", hist.p75, "#fb923c"],
    ["p90", hist.p90, "#f87171"],
    ["p95", hist.p95, "#e879f9"]
  ];
  const rowRight = [-999, -999];
  const rowY = [11, 23];
  for (const [name, val, color] of pSpecs) {
    if (!val || val <= 0) continue;
    const px = sx(Math.log10(val));
    if (px < m.l || px > W - m.r) continue;
    svg.appendChild(svgEl("line", {
      x1: px, x2: px, y1: m.t, y2: m.t + ph,
      stroke: color, "stroke-width": 1.35, "stroke-dasharray": "4 3"
    }));
    const txt = `${name} ${fmtNum(val, 0)}`;
    const hw = txt.length * 3.1 + 4;
    let row = px - hw >= rowRight[0] ? 0 : (px - hw >= rowRight[1] ? 1 : -1);
    if (row < 0) row = rowRight[0] <= rowRight[1] ? 0 : 1;
    const lx = Math.min(W - 4 - hw, Math.max(px, rowRight[row] + hw));
    rowRight[row] = lx + hw;
    svg.appendChild(svgEl("text", {
      x: lx, y: rowY[row], fill: color,
      "text-anchor": "middle", class: "pct-lbl"
    }, txt));
  }
  host.innerHTML = "";
  host.appendChild(svg);
}

function renderStackedArea(host, ps, cfg) {
  const W = cfg.width || 620, H = cfg.height || 260;
  const m = { l: 52, r: 18, t: 14, b: 30 };
  const pw = W - m.l - m.r, ph = H - m.t - m.b;
  if (!ps || !ps.t || ps.t.length < 2) {
    renderEmpty(host, "\\u6682\\u65e0\\u63d0\\u793a token \\u6765\\u6e90\\u6570\\u636e");
    return;
  }
  const xAxis = niceTicks(ps.t[0], ps.t[ps.t.length - 1], 6);
  const sx = (x) => m.l + ((x - xAxis.lo) / Math.max(1e-9, xAxis.hi - xAxis.lo)) * pw;
  const sy = (p) => m.t + ph - (p / 100) * ph;
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart-svg" });
  for (const yt of [0, 25, 50, 75, 100]) {
    const py = sy(yt);
    svg.appendChild(svgEl("line", { x1: m.l, x2: W - m.r, y1: py, y2: py, class: "grid-h" }));
    svg.appendChild(svgEl("text", { x: m.l - 8, y: py + 4, class: "ax-y" }, yt + "%"));
  }
  for (const xt of xAxis.ticks) {
    const px = sx(xt);
    if (px >= m.l - 2 && px <= W - m.r + 2) {
      svg.appendChild(svgEl("text", { x: px, y: H - 8, class: "ax-x" }, fmtTime(xt)));
    }
  }
  const n = ps.t.length;
  const hitTop = ps.t.map((t, i) => `${sx(t).toFixed(1)},${sy(ps.hit_pct[i]).toFixed(1)}`);
  const x0 = sx(ps.t[0]).toFixed(1), x1 = sx(ps.t[n - 1]).toFixed(1);
  const y0 = sy(0).toFixed(1), y100 = sy(100).toFixed(1);
  const hitPoly = `M${x0},${y0} L${hitTop.join(" L")} L${x1},${y0} Z`;
  const missPoly = `M${x0},${y100} L${x1},${y100} L${[...hitTop].reverse().join(" L")} Z`;
  svg.appendChild(svgEl("path", { d: hitPoly, fill: "#3b82f6", "fill-opacity": 0.45 }));
  svg.appendChild(svgEl("path", { d: missPoly, fill: "#f97316", "fill-opacity": 0.55 }));
  svg.appendChild(svgEl("path", {
    d: "M" + hitTop.join(" L"), fill: "none", stroke: "#60a5fa", "stroke-width": 1.6
  }));
  const cross = svgEl("line", {
    x1: m.l, x2: m.l, y1: m.t, y2: m.t + ph, class: "crosshair", opacity: 0
  });
  svg.appendChild(cross);
  const overlay = svgEl("rect", { x: m.l, y: m.t, width: pw, height: ph, fill: "transparent" });
  overlay.addEventListener("mousemove", (evt) => {
    const rect = svg.getBoundingClientRect();
    const rx = ((evt.clientX - rect.left) / rect.width) * W;
    const xVal = xAxis.lo + ((rx - m.l) / pw) * (xAxis.hi - xAxis.lo);
    let idx = 0;
    for (let i = 0; i < n; i++) if (Math.abs(ps.t[i] - xVal) < Math.abs(ps.t[idx] - xVal)) idx = i;
    cross.setAttribute("x1", sx(ps.t[idx]));
    cross.setAttribute("x2", sx(ps.t[idx]));
    cross.setAttribute("opacity", "1");
    const hitLabel = cfg.hitLabel || "cache hit (HBM)";
    showTip(evt, fmtTime(ps.t[idx]), [
      { color: "#f97316", label: "compute (miss)", value: fmtPct(ps.miss_pct[idx]) },
      { color: "#3b82f6", label: hitLabel, value: fmtPct(ps.hit_pct[idx]) }
    ]);
  });
  overlay.addEventListener("mouseleave", () => {
    cross.setAttribute("opacity", "0");
    hideTip();
  });
  svg.appendChild(overlay);
  host.innerHTML = "";
  host.appendChild(svg);
}

function renderGroupedBars(host, groups, metrics, cfg) {
  const W = cfg.width || 620, H = cfg.height || 270;
  const m = { l: 58, r: 18, t: 18, b: 36 };
  const pw = W - m.l - m.r, ph = H - m.t - m.b;
  let maxV = 1;
  for (const g of groups) for (const k of metrics) if (g[k.key] > maxV) maxV = g[k.key];
  const yAxis = cfg.fixedY
    ? { lo: cfg.fixedY[0], hi: cfg.fixedY[1], ticks: [0, 25, 50, 75, 100] }
    : niceTicks(0, maxV * 1.15, 5);
  const sy = (v) => m.t + ph - ((v - yAxis.lo) / Math.max(1e-9, yAxis.hi - yAxis.lo)) * ph;
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart-svg" });
  const fmtY = cfg.fmtY || ((v) => fmtNum(v, 1));
  for (const yt of yAxis.ticks) {
    const py = sy(yt);
    svg.appendChild(svgEl("line", { x1: m.l, x2: W - m.r, y1: py, y2: py, class: "grid-h" }));
    svg.appendChild(svgEl("text", { x: m.l - 8, y: py + 4, class: "ax-y" }, fmtY(yt)));
  }
  const gw = pw / Math.max(1, groups.length);
  const bw = Math.min(28, (gw * 0.72) / Math.max(1, metrics.length));
  groups.forEach((g, gi) => {
    const cx = m.l + gi * gw + gw / 2;
    const startX = cx - (metrics.length * bw) / 2;
    metrics.forEach((mk, mi) => {
      const val = g[mk.key] || 0;
      const y = sy(val);
      const rect = svgEl("rect", {
        x: (startX + mi * bw + 1.5).toFixed(1), y: y.toFixed(1),
        width: Math.max(4, bw - 3).toFixed(1), height: Math.max(1, m.t + ph - y).toFixed(1),
        fill: mk.color, rx: 2
      });
      rect.addEventListener("mousemove", (evt) => {
        showTip(evt, g.label, metrics.map((item) => ({
          color: item.color, label: item.label, value: fmtY(g[item.key] || 0)
        })));
      });
      rect.addEventListener("mouseleave", hideTip);
      svg.appendChild(rect);
    });
    svg.appendChild(svgEl("text", { x: cx, y: H - 10, class: "ax-x" }, g.label));
  });
  host.innerHTML = "";
  host.appendChild(svg);
}

function drawSingleChart(chartId, run, stageData, state, host, legendEl, dims = {}) {
  const w = dims.width || 620, h = dims.height || 255;
  if (!stageData || !stageData.available) {
    renderLegend(legendEl, []);
    renderEmpty(host, "\\u5f53\\u524d\\u9636\\u6bb5\\u65e0\\u8bb0\\u5f55\\u6570\\u636e");
    return;
  }
  if (chartId === "c1") {
    if (state.c1 === "dist") {
      renderLegend(legendEl, [
        { label: "输入长度直方图", color: "#4c8bf5", kind: "box" },
        { label: "p50 / p75 / p90 / p95", color: "#f87171", kind: "dashed" }
      ]);
      renderLogHist(host, stageData.isl_hist, { width: w, height: h, barColor: "#4c8bf5" });
    } else {
      renderLegend(legendEl, [
        { label: "30s 移动平均", color: "#38bdf8" },
        { label: "单请求 ISL", color: "#4c8bf5", kind: "dot" }
      ]);
      renderLineChart(host, {
        width: w, height: h,
        scatters: [{ pts: stageData.inflight_isl.scatter, color: "#4c8bf5", opacity: 0.22 }],
        series: [{
          label: "30s 均值", pts: stageData.inflight_isl.ma30, color: "#38bdf8", width: 2.2
        }],
        fmtY: (v) => fmtNum(v, 0)
      });
    }
    return;
  }
  if (chartId === "c2") {
    if (state.c2 === "dist") {
      renderLegend(legendEl, [
        { label: "输出长度直方图", color: "#2dd4bf", kind: "box" },
        { label: "p50 / p75 / p90 / p95", color: "#f87171", kind: "dashed" }
      ]);
      renderLogHist(host, stageData.osl_hist, { width: w, height: h, barColor: "#2dd4bf" });
    } else {
      renderLegend(legendEl, [
        { label: "30s 回溯移动平均", color: "#34d399" },
        { label: "单请求 OSL", color: "#2dd4bf", kind: "dot" }
      ]);
      renderLineChart(host, {
        width: w, height: h,
        scatters: [{ pts: stageData.inflight_osl.scatter, color: "#2dd4bf", opacity: 0.22 }],
        series: [{
          label: "30s 均值", pts: stageData.inflight_osl.ma30, color: "#34d399", width: 2.2
        }],
        fmtY: (v) => fmtNum(v, 0)
      });
    }
    return;
  }
  if (chartId === "c3") {
    const p = state.c3 === "P75" ? "p75" : "p90";
    const plbl = state.c3;
    renderLegend(legendEl, [
      { label: "单请求 tok/s/user", color: "#60a5fa", kind: "dot" },
      { label: `滚动 50 请求 ${plbl}`, color: "#38bdf8" },
      { label: `1 / cumulative ${plbl} TPOT`, color: "#ef4444" }
    ]);
    renderLineChart(host, {
      width: w, height: h,
      scatters: [{ pts: stageData.interactivity.scatter, color: "#60a5fa", opacity: 0.22 }],
      series: [
        {
          label: `滚动 50 ${plbl}`, pts: stageData.interactivity["roll50_" + p], color: "#38bdf8"
        },
        {
          label: `1 / cum ${plbl} TPOT`, pts: stageData.interactivity["cum_" + p],
          color: "#ef4444", width: 2.3
        }
      ],
      fmtY: (v) => fmtNum(v, 1) + " t/s"
    });
    return;
  }
  if (chartId === "c4") {
    const kind = state.c4Kind === "E2E" ? "e2e" : "ttft";
    const p = state.c4Pct === "P75" ? "p75" : "p90";
    renderLegend(legendEl, [
      { label: `${state.c4Kind} 散点`, color: "#a78bfa", kind: "dot" },
      { label: `滚动 50 请求 ${state.c4Pct}`, color: "#38bdf8" },
      { label: `累计 ${state.c4Pct}`, color: "#ef4444" }
    ]);
    renderLineChart(host, {
      width: w, height: h,
      scatters: [{ pts: stageData.latency[kind + "_scatter"], color: "#a78bfa", opacity: 0.22 }],
      series: [
        {
          label: `滚动 50 ${state.c4Pct}`, pts: stageData.latency[kind + "_roll50_" + p],
          color: "#38bdf8"
        },
        {
          label: `累计 ${state.c4Pct}`, pts: stageData.latency[kind + "_cum_" + p],
          color: "#ef4444", width: 2.3
        }
      ],
      fmtY: fmtLatency
    });
    return;
  }
  if (chartId === "c5") {
    const kv = stageData.kv_util;
    const series = [];
    const leg = [];
    (kv.ranks || []).forEach((rk, i) => {
      const col = RANK_COLORS[i % RANK_COLORS.length];
      series.push({ label: rk.name, pts: rk.pts, color: col, width: 1.3, opacity: 0.72 });
      leg.push({ label: rk.name, color: col });
    });
    const chipLbl = "芯片 HBM\\uff0850 点均值\\uff09";
    if (kv.chip_ma50 && kv.chip_ma50.length) {
      series.push({ label: chipLbl, pts: kv.chip_ma50, color: "#ef4444", width: 2.5 });
      leg.push({ label: chipLbl, color: "#ef4444" });
    }
    renderLegend(legendEl, leg);
    renderLineChart(host, {
      width: w, height: h, series, fixedY: [0, 100], fmtY: fmtPct,
      emptyText: "未采集到 server_metrics.jsonl KV 利用率数据"
    });
    return;
  }
  if (chartId === "c6") {
    const q = stageData.queue;
    if (state.c6 === "depth") {
      renderLegend(legendEl, [
        { label: "Running", color: "#22c55e" },
        { label: "Waiting", color: "#ef4444" },
        { label: "Total (50-pt avg)", color: "#3b82f6" }
      ]);
      renderLineChart(host, {
        width: w, height: h,
        series: [
          { label: "Running", pts: q.running, color: "#22c55e", width: 1.6 },
          { label: "Waiting", pts: q.waiting, color: "#ef4444", width: 1.6 },
          { label: "Total (50-pt avg)", pts: q.total_ma50, color: "#3b82f6", width: 2.2 }
        ],
        fmtY: (v) => fmtNum(v, 0)
      });
    } else {
      renderLegend(legendEl, [{ label: "累计已完成请求", color: "#3b82f6" }]);
      renderLineChart(host, {
        width: w, height: h,
        series: [{ label: "已完成请求", pts: q.completed, color: "#3b82f6", width: 2.2 }],
        fmtY: (v) => fmtNum(v, 0)
      });
    }
    return;
  }
  if (chartId === "c7") {
    const pf = stageData.prefix_hit_interval;
    const tier = cacheTierLabel(run);
    const hitLbl = `芯片\\uff08${tier}\\uff0c50 点均值\\uff09`;
    renderLegend(legendEl, [
      { label: hitLbl, color: "#a855f7" },
      { label: "采样区间原始值", color: "#c084fc", kind: "dot" }
    ]);
    renderLineChart(host, {
      width: w, height: h,
      scatters: [{ pts: pf.raw, color: "#c084fc", opacity: 0.25, r: 1.6 }],
      series: [{ label: hitLbl, pts: pf.ma50, color: "#a855f7", width: 2.4 }],
      fixedY: [0, 100], fmtY: fmtPct
    });
    return;
  }
  if (chartId === "c8") {
    const tp = stageData.throughput;
    const showIn = state.c8.has("input");
    const showDec = state.c8.has("decode");
    const series = [];
    const leg = [];
    if (showIn) {
      series.push({ label: "输入 (Input)", pts: tp.input, color: "#38bdf8", width: 1.8 });
      leg.push({ label: "输入 (Input)", color: "#38bdf8" });
    }
    if (showDec) {
      series.push({ label: "解码 (Decode)", pts: tp.decode, color: "#22c55e", width: 1.9 });
      leg.push({ label: "解码 (Decode)", color: "#22c55e" });
    }
    if (showIn && showDec) {
      const lbl = "总吞吐量平均值\\uff08剔除前 60 秒\\uff09";
      series.push({ label: lbl, pts: tp.total_avg_ex60, color: "#ef4444", width: 2.4 });
      leg.push({ label: lbl, color: "#ef4444" });
    } else if (showDec) {
      const lbl = "解码均值\\uff08剔除前 60 秒\\uff09";
      series.push({ label: lbl, pts: tp.decode_avg_ex60, color: "#ef4444", width: 2.2 });
      leg.push({ label: lbl, color: "#ef4444" });
    } else if (showIn) {
      const lbl = "输入均值\\uff08剔除前 60 秒\\uff09";
      series.push({ label: lbl, pts: tp.input_avg_ex60, color: "#ef4444", width: 2.2 });
      leg.push({ label: lbl, color: "#ef4444" });
    }
    renderLegend(legendEl, leg);
    renderLineChart(host, { width: w, height: h, series, fmtY: (v) => fmtNum(v, 0) + " t/s" });
    return;
  }
  if (chartId === "c9") {
    const hitLabel = `cache hit (${cacheTierLabel(run)})`;
    renderLegend(legendEl, [
      { label: "compute (miss)", color: "#f97316", kind: "box" },
      { label: hitLabel, color: "#3b82f6", kind: "box" }
    ]);
    renderStackedArea(host, stageData.prompt_source, { width: w, height: h, hitLabel });
    return;
  }
  if (chartId === "c10") {
    const dd = stageData.dedup_inflight;
    const hlines = [];
    const leg = [
      { label: "30s \\u79fb\\u52a8\\u5e73\\u5747", color: "#a855f7" },
      { label: "\\u7d2f\\u8ba1\\u5e73\\u5747", color: "#ef4444" },
      { label: "\\u77ac\\u65f6\\u53bb\\u91cd\\u6563\\u70b9", color: "#c084fc", kind: "dot" }
    ];
    if (dd.kv_pool_tokens) {
      const poolLbl = `KV cache \\u6c60 \\u00b7 ${(dd.kv_pool_tokens / 1e6).toFixed(1)}M tok`;
      hlines.push({ y: dd.kv_pool_tokens, color: "#22c55e", label: poolLbl });
      leg.push({ label: poolLbl, color: "#22c55e", kind: "dashed" });
    }
    renderLegend(legendEl, leg);
    renderLineChart(host, {
      width: w, height: h,
      scatters: [{ pts: dd.scatter, color: "#c084fc", opacity: 0.24, r: 1.7 }],
      series: [
        { label: "30s \\u5747\\u503c", pts: dd.ma30, color: "#a855f7", width: 2.1 },
        { label: "\\u7d2f\\u8ba1\\u5747\\u503c", pts: dd.cum_avg, color: "#ef4444", width: 2.2 }
      ],
      hlines, fmtY: (v) => fmtNum(v, 1)
    });
  }
}

function drawAggregateChart(aggId, runs, stageKey, host, legendEl, dims = {}) {
  const w = dims.width || 620, h = dims.height || 275;
  const activeRuns = runs.filter((r) => r.stages[stageKey] && r.stages[stageKey].available);
  if (!activeRuns.length) {
    renderLegend(legendEl, []);
    renderEmpty(host, "\\u5f53\\u524d\\u9636\\u6bb5\\u65e0\\u53ef\\u805a\\u5408\\u6570\\u636e");
    return;
  }
  if (aggId === "a1" || aggId === "a2") {
    const field = aggId === "a1" ? "isl_hist" : "osl_hist";
    const metrics = [
      { key: "p50", label: "p50", color: "#38bdf8" },
      { key: "p75", label: "p75", color: "#a855f7" },
      { key: "p90", label: "p90", color: "#f0a320" },
      { key: "mean", label: "mean", color: "#22c55e" }
    ];
    renderLegend(legendEl, metrics.map((m) => ({ label: m.label, color: m.color, kind: "box" })));
    const groups = activeRuns.map((r) => {
      const hs = r.stages[stageKey][field] || {};
      return {
        label: r.label,
        p50: hs.p50 || 0, p75: hs.p75 || 0, p90: hs.p90 || 0, mean: hs.mean || 0
      };
    });
    renderGroupedBars(host, groups, metrics, { width: w, height: h, fmtY: (v) => fmtNum(v, 0) });
    return;
  }
  if (aggId === "a3") {
    const series = [];
    const leg = [];
    activeRuns.forEach((r, idx) => {
      const col = CFG_COLORS[idx % CFG_COLORS.length];
      const pts = (r.stages[stageKey].kv_util || {}).chip_ma50 || [];
      series.push({ label: r.label, pts, color: col, width: 2.2 });
      leg.push({ label: r.label, color: col });
    });
    renderLegend(legendEl, leg);
    renderLineChart(host, {
      width: w, height: h, series, fixedY: [0, 100], fmtY: fmtPct,
      emptyText: "\\u672a\\u91c7\\u96c6\\u5230 KV cache \\u5229\\u7528\\u7387\\u65f6\\u5e8f"
    });
    return;
  }
  if (aggId === "a4") {
    const anyLm = activeRuns.some((r) => r.lmcache_enabled);
    const allLm = activeRuns.every((r) => r.lmcache_enabled);
    const actualLbl = allLm
      ? "\\u5b9e\\u9645 HBM + LMCache \\u547d\\u4e2d\\u7387"
      : anyLm
        ? "\\u5b9e\\u9645 Prefix \\u547d\\u4e2d\\u7387"
        : "\\u5b9e\\u9645 HBM \\u547d\\u4e2d\\u7387";
    const metrics = [
      { key: "actual", label: actualLbl, color: "#a855f7" },
      { key: "theo", label: "\\u7406\\u8bba\\u4e0a\\u9650\\u547d\\u4e2d\\u7387", color: "#38bdf8" }
    ];
    renderLegend(legendEl, metrics.map((m) => ({ label: m.label, color: m.color, kind: "box" })));
    const groups = activeRuns.map((r) => ({
      label: r.label,
      actual: r.kpis.kv_hit_pct || 0,
      theo: r.kpis.theo_kv_hit_pct ?? r.kpis.kv_hit_pct ?? 0
    }));
    renderGroupedBars(host, groups, metrics, {
      width: w, height: h, fixedY: [0, 100], fmtY: fmtPct
    });
  }
}
"""
