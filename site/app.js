// Charts and the market explorer for the project page.
// Data comes from the pipeline outputs (reports/*.json|csv, models/app_data.json), copied into
// data/ by site/build.sh, so the page always shows the numbers the last pipeline run produced.

const SVGNS = "http://www.w3.org/2000/svg";
const FONT = getComputedStyle(document.body).fontFamily || "system-ui, sans-serif";
const C = {
  s1: "var(--series-1)",
  s2: "var(--series-2)",
  muted: "var(--series-muted)",
  up: "var(--up)",
  down: "var(--down)",
  grid: "var(--grid)",
  axis: "var(--axis)",
  ink: "var(--text-primary)",
  ink2: "var(--text-secondary)",
  surface: "var(--surface)",
  band: "var(--band-fill)",
};

// ---------- formatting ----------
const MINUS = "−";
const nf = (d) => new Intl.NumberFormat("en-GB", { minimumFractionDigits: d, maximumFractionDigits: d });
const fmt = (v, d = 1) => nf(d).format(v).replace("-", MINUS);
const eur = (v, d = 1) => (v < 0 ? MINUS : "") + "€" + nf(d).format(Math.abs(v));
const pct = (v, d = 1) => fmt(v, d) + "%";
const signedPct = (v, d = 1) => (v > 0 ? "+" : "") + pct(v, d);
const int = (v) => nf(0).format(v);

// ---------- small DOM helpers ----------
function svgEl(tag, attrs = {}, parent) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "text") e.textContent = v;
    else if (k === "fill" || k === "stroke") e.style[k] = v; // CSS vars need the style property
    else e.setAttribute(k, v);
  }
  if (parent) parent.appendChild(e);
  return e;
}
function setK(key, text) {
  document.querySelectorAll(`[data-k="${key}"]`).forEach((n) => (n.textContent = text));
}
const measureCtx = document.createElement("canvas").getContext("2d");
function measure(text, size = 13) {
  measureCtx.font = `${size}px ${FONT}`;
  return measureCtx.measureText(text).width;
}
function niceTicks(min, max, count = 5) {
  const span = max - min || 1;
  const raw = span / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => span / s <= count) || 10 * mag;
  const ticks = [];
  for (let t = Math.floor(min / step) * step; t <= max + step * 1e-9; t += step) ticks.push(+t.toFixed(10));
  if (ticks[ticks.length - 1] < max) ticks.push(ticks[ticks.length - 1] + step);
  return ticks;
}
function onWidth(container, render) {
  let last = 0;
  const run = () => {
    const w = Math.round(container.clientWidth);
    if (w && w !== last) {
      last = w;
      render(w);
    }
  };
  new ResizeObserver(run).observe(container);
  run();
  return () => {
    last = 0;
    run();
  };
}

// ---------- tooltip ----------
const tip = document.getElementById("tip");
function showTip(x, y, title, rows) {
  tip.replaceChildren();
  const t = document.createElement("div");
  t.className = "tip-title";
  t.textContent = title;
  tip.append(t);
  for (const r of rows) {
    const row = document.createElement("div");
    row.className = "tip-row";
    if (r.color) {
      const k = document.createElement("i");
      k.className = "tip-key";
      k.style.background = r.color;
      row.append(k);
    }
    const v = document.createElement("strong");
    v.textContent = r.value;
    const l = document.createElement("span");
    l.textContent = r.label;
    row.append(v, l);
    tip.append(row);
  }
  tip.hidden = false;
  const b = tip.getBoundingClientRect();
  let left = x + 14;
  let top = y + 14;
  if (left + b.width > innerWidth - 8) left = x - 14 - b.width;
  if (top + b.height > innerHeight - 8) top = y - 14 - b.height;
  tip.style.left = Math.max(8, left) + "px";
  tip.style.top = Math.max(8, top) + "px";
}
const hideTip = () => (tip.hidden = true);
function hover(node, content) {
  node.setAttribute("tabindex", "0");
  node.classList.add("hit");
  node.addEventListener("pointermove", (e) => {
    const c = content();
    showTip(e.clientX, e.clientY, c.title, c.rows);
  });
  node.addEventListener("pointerleave", hideTip);
  node.addEventListener("focus", () => {
    const r = node.getBoundingClientRect();
    const c = content();
    showTip(r.left + r.width / 2, r.top + r.height / 2, c.title, c.rows);
  });
  node.addEventListener("blur", hideTip);
}

// ---------- table view ----------
function tableView(slotId, headers, rows) {
  const slot = document.getElementById(slotId);
  const d = document.createElement("details");
  d.className = "data";
  const s = document.createElement("summary");
  s.textContent = "Show the data";
  const table = document.createElement("table");
  const thead = table.createTHead().insertRow();
  headers.forEach((h) => {
    const th = document.createElement("th");
    th.textContent = h;
    thead.append(th);
  });
  const tbody = table.createTBody();
  rows.forEach((r) => {
    const tr = tbody.insertRow();
    r.forEach((c) => (tr.insertCell().textContent = c));
  });
  d.append(s, table);
  slot.replaceChildren(d);
}

// ---------- horizontal bar chart (supports negatives, whiskers, highlight) ----------
function barPath(xa, xb, y, h, r) {
  const w = Math.abs(xb - xa);
  if (w < 0.5) return "";
  r = Math.min(r, w, h / 2);
  if (xb >= xa)
    return `M${xa},${y}H${xb - r}A${r},${r} 0 0 1 ${xb},${y + r}V${y + h - r}A${r},${r} 0 0 1 ${xb - r},${y + h}H${xa}Z`;
  return `M${xa},${y}H${xb + r}A${r},${r} 0 0 0 ${xb},${y + r}V${y + h - r}A${r},${r} 0 0 0 ${xb + r},${y + h}H${xa}Z`;
}

function hbar(container, o) {
  const rowH = o.rowH || 30;
  const barH = o.barH || 14;
  return onWidth(container, (W) => {
    container.replaceChildren();
    const rows = o.rows();
    const sideLabelW = Math.min(W * 0.42, Math.max(...rows.map((r) => measure(r.label))) + 14);
    const stacked = W - sideLabelW < 300; // narrow screens: put each label above its bar
    const labelW = stacked ? 0 : sideLabelW;
    const rH = stacked ? rowH + 16 : rowH;
    const valTexts = rows.map((r) => o.valueText(r));
    const valW = Math.max(...valTexts.map((t) => measure(t, 12))) + 10;
    const lows = rows.map((r) => Math.min(r.value, r.lo ?? r.value));
    const highs = rows.map((r) => Math.max(r.value, r.hi ?? r.value));
    const hasNeg = Math.min(...lows) < 0;
    let dmin = o.min ?? Math.min(0, ...lows);
    let dmax = o.max ?? Math.max(0, ...highs);
    const x0 = labelW + (hasNeg ? valW : 4);
    const x1 = W - valW;
    const ticks = niceTicks(dmin, dmax, Math.max(2, Math.min(6, Math.floor((x1 - x0) / 60))));
    dmin = Math.min(dmin, ticks[0]);
    dmax = Math.max(dmax, ticks[ticks.length - 1]);
    const sx = (v) => x0 + ((v - dmin) / (dmax - dmin)) * (x1 - x0);
    const top = 4;
    const plotH = rows.length * rH;
    const H = top + plotH + 26;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.aria }, container);

    for (const t of ticks) {
      svgEl("line", { x1: sx(t), x2: sx(t), y1: top, y2: top + plotH, stroke: t === 0 ? C.axis : C.grid, "stroke-width": 1, "shape-rendering": "crispEdges" }, svg);
      svgEl("text", { x: sx(t), y: top + plotH + 18, "text-anchor": "middle", "font-size": 12, fill: C.ink2, text: o.tickText(t) }, svg);
    }

    rows.forEach((r, i) => {
      const y = top + i * rH;
      const yc = y + rH - rowH / 2;
      const g = svgEl("g", {}, svg);
      svgEl("rect", { class: "hit-bg", x: 0, y, width: W, height: rH, fill: "transparent" }, g);
      svgEl("text", { x: stacked ? 0 : labelW - 10, y: stacked ? y + 14 : yc + 4.5, "text-anchor": stacked ? "start" : "end", "font-size": 13, fill: r.emphasis ? C.ink : C.ink2, "font-weight": r.emphasis ? 600 : 400, text: r.label }, g);
      svgEl("path", { class: "mark", d: barPath(sx(0), sx(r.value), yc - barH / 2, barH, 4), fill: r.color }, g);
      if (r.lo != null && r.hi != null) {
        const ws = { stroke: C.ink2, "stroke-width": 1.5, "stroke-linecap": "round" };
        svgEl("line", { x1: sx(r.lo), x2: sx(r.hi), y1: yc, y2: yc, ...ws }, g);
        svgEl("line", { x1: sx(r.lo), x2: sx(r.lo), y1: yc - 4, y2: yc + 4, ...ws }, g);
        svgEl("line", { x1: sx(r.hi), x2: sx(r.hi), y1: yc - 4, y2: yc + 4, ...ws }, g);
      }
      const pos = r.value >= 0;
      svgEl("text", {
        x: pos ? sx(Math.max(r.value, r.hi ?? r.value)) + 6 : sx(Math.min(r.value, r.lo ?? r.value)) - 6,
        y: yc + 4,
        "text-anchor": pos ? "start" : "end",
        "font-size": 12,
        fill: C.ink2,
        text: valTexts[i],
      }, g);
      g.setAttribute("aria-label", `${r.label}: ${valTexts[i]}`);
      hover(g, () => r.tip);
    });
  });
}

// ---------- 1. model comparison ----------
function modelsChart(m) {
  const chosen = m.chosen_model;
  const rows = m.models.map((d) => ({
    label: d.model,
    value: d.mae_eur,
    color: d.model === chosen ? C.s1 : C.muted,
    emphasis: d.model === chosen,
    tip: {
      title: d.model,
      rows: [
        { value: eur(d.mae_eur), label: "average error / month" },
        { value: pct(d.median_ape_pct), label: "median error" },
        { value: pct(d.within_10pct, 0), label: "within 10% of the rent" },
        { value: fmt(d.r2, 2), label: "R²" },
      ],
    },
  }));
  hbar(document.getElementById("chart-models"), {
    rows: () => rows,
    valueText: (r) => eur(r.value),
    tickText: (t) => "€" + int(t),
    aria: "Bar chart of average error per flat by model",
  });
  tableView(
    "table-models",
    ["Model", "Avg error €", "95% CI", "Median error", "Within 10%", "R²"],
    m.models.map((d) => [d.model, fmt(d.mae_eur), `${fmt(d.mae_ci95[0])}–${fmt(d.mae_ci95[1])}`, pct(d.median_ape_pct), pct(d.within_10pct), fmt(d.r2, 3)])
  );
}

// ---------- 2. hedonic premiums ----------
const HEDONIC = {
  "interior_quality[luxury]": "Luxury interior",
  "era[2010 or later]": "Built 2010 or later",
  "condition[first_time_use]": "First occupancy",
  "condition[first_time_use_after_refurbishment]": "First use after refurb",
  "interior_quality[sophisticated]": "Upscale interior",
  "condition[mint_condition]": "Mint condition",
  fitted_kitchen: "Fitted kitchen",
  "era[1991-2009]": "Built 1991–2009",
  "era[before 1919]": "Built before 1919",
  balcony: "Balcony",
  lift: "Lift",
  garden: "Garden",
  "era[1979-1990]": "Built 1979–1990",
  cellar: "Cellar",
  "interior_quality[simple]": "Simple interior",
  "condition[need_of_renovation]": "Needs renovation",
};
function hedonicChart(rowsCsv) {
  const byKey = Object.fromEntries(rowsCsv.map((r) => [r[""], r]));
  const rows = Object.entries(HEDONIC)
    .filter(([k]) => byKey[k])
    .map(([k, label]) => {
      const r = byKey[k];
      const v = +r.pct;
      return {
        label,
        value: v,
        lo: +r.pct_low,
        hi: +r.pct_high,
        color: v >= 0 ? C.up : C.down,
        tip: {
          title: label,
          rows: [
            { value: signedPct(v), label: "rent per m²" },
            { value: `${signedPct(+r.pct_low)} to ${signedPct(+r.pct_high)}`, label: "95% CI" },
          ],
        },
      };
    })
    .sort((a, b) => b.value - a.value);
  hbar(document.getElementById("chart-hedonic"), {
    rows: () => rows,
    rowH: 26,
    barH: 12,
    valueText: (r) => signedPct(r.value),
    tickText: (t) => (t > 0 ? "+" : "") + fmt(t, 0) + "%",
    aria: "Bar chart of rent premiums per feature, with 95% confidence intervals",
  });
  tableView("table-hedonic", ["Feature", "Premium", "95% CI"], rows.map((r) => [r.label, signedPct(r.value), `${signedPct(r.lo)} to ${signedPct(r.hi)}`]));
}

// ---------- 3. rent index (line + band, crosshair) ----------
const SCRAPES = { Sep18: [2018, 8, "Sep 2018"], May19: [2019, 4, "May 2019"], Oct19: [2019, 9, "Oct 2019"], Feb20: [2020, 1, "Feb 2020"] };
function indexChart(csv) {
  const pts = csv.map((r) => {
    const [y, mo, label] = SCRAPES[r.scrape];
    return { t: y * 12 + mo, label, v: +r.index, lo: +r.ci_low, hi: +r.ci_high };
  });
  const container = document.getElementById("chart-index");
  onWidth(container, (W) => {
    container.replaceChildren();
    const H = Math.round(Math.min(300, Math.max(220, W * 0.5)));
    const m = { l: 40, r: 52, t: 14, b: 30 };
    const tmin = pts[0].t, tmax = pts[pts.length - 1].t;
    const ticks = niceTicks(99, Math.max(...pts.map((p) => p.hi)), 4);
    const ymin = Math.min(99, ticks[0]), ymax = ticks[ticks.length - 1];
    const sx = (t) => m.l + ((t - tmin) / (tmax - tmin)) * (W - m.l - m.r);
    const sy = (v) => H - m.b - ((v - ymin) / (ymax - ymin)) * (H - m.t - m.b);
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Line chart of the hedonic rent index from Sep 2018 to Feb 2020" }, container);
    for (const t of ticks) {
      svgEl("line", { x1: m.l, x2: W - m.r, y1: sy(t), y2: sy(t), stroke: t === ticks[0] ? C.axis : C.grid, "shape-rendering": "crispEdges" }, svg);
      svgEl("text", { x: m.l - 8, y: sy(t) + 4, "text-anchor": "end", "font-size": 12, fill: C.ink2, text: fmt(t, 0) }, svg);
    }
    // x labels: keep the first and last, drop any middle label that would touch a neighbour
    const lab = pts.map((p, i) => {
      const text = W < 420 ? p.label.replace(/ 20/, " ’") : p.label;
      const w = measure(text, 12);
      const anchor = i === 0 ? "start" : i === pts.length - 1 ? "end" : "middle";
      const x = sx(p.t);
      const left = anchor === "start" ? x : anchor === "end" ? x - w : x - w / 2;
      return { text, anchor, x, left, right: left + w, keep: true };
    });
    for (let i = 1; i < lab.length - 1; i++) {
      const prev = lab.slice(0, i).reverse().find((l) => l.keep);
      if (lab[i].left < prev.right + 8 || lab[i].right > lab[lab.length - 1].left - 8) lab[i].keep = false;
    }
    lab.filter((l) => l.keep).forEach((l) => svgEl("text", { x: l.x, y: H - 8, "text-anchor": l.anchor, "font-size": 12, fill: C.ink2, text: l.text }, svg));
    const band = pts.map((p) => `${sx(p.t)},${sy(p.hi)}`).concat([...pts].reverse().map((p) => `${sx(p.t)},${sy(p.lo)}`));
    svgEl("polygon", { points: band.join(" "), fill: C.band }, svg);
    svgEl("polyline", { points: pts.map((p) => `${sx(p.t)},${sy(p.v)}`).join(" "), fill: "none", stroke: C.s1, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
    pts.forEach((p) => svgEl("circle", { cx: sx(p.t), cy: sy(p.v), r: 4, fill: C.s1, stroke: C.surface, "stroke-width": 2 }, svg));
    const last = pts[pts.length - 1];
    svgEl("text", { x: sx(last.t) + 10, y: sy(last.v) + 4, "font-size": 13, "font-weight": 600, fill: C.ink, text: fmt(last.v) }, svg);

    // crosshair layer
    const cross = svgEl("line", { y1: m.t, y2: H - m.b, stroke: C.ink2, "stroke-width": 1, visibility: "hidden" }, svg);
    const ring = svgEl("circle", { r: 6, fill: C.s1, stroke: C.surface, "stroke-width": 2, visibility: "hidden" }, svg);
    const overlay = svgEl("rect", { x: m.l - 12, y: m.t, width: W - m.l - m.r + 24, height: H - m.t - m.b, fill: "transparent", tabindex: 0, "aria-label": "Rent index values; use the arrow keys" }, svg);
    let idx = pts.length - 1;
    const show = (i, cx, cy) => {
      idx = i;
      const p = pts[i];
      cross.setAttribute("x1", sx(p.t));
      cross.setAttribute("x2", sx(p.t));
      ring.setAttribute("cx", sx(p.t));
      ring.setAttribute("cy", sy(p.v));
      cross.setAttribute("visibility", "visible");
      ring.setAttribute("visibility", "visible");
      const rows = [
        { value: fmt(p.v), label: "index", color: C.s1 },
        { value: `${fmt(p.lo)}–${fmt(p.hi)}`, label: "95% CI" },
      ];
      if (cx == null) {
        const b = svg.getBoundingClientRect();
        const k = b.width / W;
        cx = b.left + sx(p.t) * k;
        cy = b.top + sy(p.v) * k;
      }
      showTip(cx, cy, p.label, rows);
    };
    const hide = () => {
      cross.setAttribute("visibility", "hidden");
      ring.setAttribute("visibility", "hidden");
      hideTip();
    };
    overlay.addEventListener("pointermove", (e) => {
      const b = svg.getBoundingClientRect();
      const x = ((e.clientX - b.left) / b.width) * W;
      let best = 0;
      pts.forEach((p, i) => (Math.abs(sx(p.t) - x) < Math.abs(sx(pts[best].t) - x) ? (best = i) : 0));
      show(best, e.clientX, e.clientY);
    });
    overlay.addEventListener("pointerleave", hide);
    overlay.addEventListener("focus", () => show(idx));
    overlay.addEventListener("blur", hide);
    overlay.addEventListener("keydown", (e) => {
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        e.preventDefault();
        show(Math.max(0, Math.min(pts.length - 1, idx + (e.key === "ArrowRight" ? 1 : -1))));
      }
    });
  });
  tableView("table-index", ["Scrape", "Index", "95% CI"], pts.map((p) => [p.label, fmt(p.v), `${fmt(p.lo)}–${fmt(p.hi)}`]));
  setK("index_last", fmt(pts[pts.length - 1].v));
}

// ---------- 4. SHAP importance ----------
const LOCATION = new Set(["District (location)", "Postcode (location)", "City (location)", "State"]);
const SHAP_LABELS = { months_since_start: "Listing date" };
function shapChart(imp) {
  const rows = Object.entries(imp)
    .map(([k, v]) => ({ key: k, label: SHAP_LABELS[k] || k, value: v }))
    .sort((a, b) => b.value - a.value)
    .slice(0, 12)
    .map((r) => {
      const loc = LOCATION.has(r.key);
      return {
        ...r,
        color: loc ? C.s1 : C.s2,
        tip: { title: r.label, rows: [{ value: pct(r.value), label: "average effect on rent per m²", color: loc ? C.s1 : C.s2 }, { value: loc ? "Location" : "Flat and listing", label: "group" }] },
      };
    });
  hbar(document.getElementById("chart-shap"), {
    rows: () => rows,
    rowH: 26,
    barH: 12,
    valueText: (r) => pct(r.value),
    tickText: (t) => fmt(t, 0) + "%",
    aria: "Bar chart of mean absolute SHAP value by feature",
  });
  tableView("table-shap", ["Feature", "Group", "Mean |SHAP|"], Object.entries(imp).sort((a, b) => b[1] - a[1]).map(([k, v]) => [SHAP_LABELS[k] || k, LOCATION.has(k) ? "Location" : "Flat and listing", pct(v, 2)]));
}

// ---------- 5. interval coverage by state (dot plot) ----------
function coverageChart(pi) {
  const data = Object.entries(pi.coverage_by_state_pct).map(([state, v]) => ({ state, v })).sort((a, b) => a.v - b.v);
  const target = pi.target_pct;
  const container = document.getElementById("chart-coverage");
  onWidth(container, (W) => {
    container.replaceChildren();
    const rowH = 22;
    const labelW = Math.max(...data.map((d) => measure(d.state))) + 14;
    const m = { t: 22, r: 16, b: 26 };
    const step = W - labelW - m.r < 260 ? 4 : 2;
    const plotH = data.length * rowH;
    const H = m.t + plotH + m.b;
    const lo = 70, hi = 84;
    const sx = (v) => labelW + ((v - lo) / (hi - lo)) * (W - labelW - m.r);
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Dot plot of prediction-interval coverage by state against the 80% target" }, container);
    for (let t = lo; t <= hi; t += step) {
      svgEl("line", { x1: sx(t), x2: sx(t), y1: m.t, y2: m.t + plotH, stroke: C.grid, "shape-rendering": "crispEdges" }, svg);
      svgEl("text", { x: sx(t), y: m.t + plotH + 18, "text-anchor": "middle", "font-size": 12, fill: C.ink2, text: t + "%" }, svg);
    }
    svgEl("line", { x1: sx(target), x2: sx(target), y1: m.t - 6, y2: m.t + plotH, stroke: C.ink2, "stroke-width": 1.5 }, svg);
    svgEl("text", { x: sx(target), y: m.t - 10, "text-anchor": "middle", "font-size": 12, fill: C.ink2, text: `${fmt(target, 0)}% target` }, svg);
    data.forEach((d, i) => {
      const yc = m.t + i * rowH + rowH / 2;
      const g = svgEl("g", { "aria-label": `${d.state}: ${pct(d.v)}` }, svg);
      svgEl("rect", { class: "hit-bg", x: 0, y: yc - rowH / 2, width: W, height: rowH, fill: "transparent" }, g);
      svgEl("text", { x: labelW - 10, y: yc + 4.5, "text-anchor": "end", "font-size": 13, fill: C.ink2, text: d.state }, g);
      svgEl("line", { x1: sx(Math.min(d.v, target)), x2: sx(Math.max(d.v, target)), y1: yc, y2: yc, stroke: C.axis, "stroke-width": 1 }, g);
      svgEl("circle", { class: "mark", cx: sx(d.v), cy: yc, r: 5, fill: C.s1, stroke: C.surface, "stroke-width": 2 }, g);
      if (i === 0) svgEl("text", { x: sx(d.v) + 10, y: yc + 4, "font-size": 12, fill: C.ink, "font-weight": 600, text: pct(d.v) }, g);
      hover(g, () => ({ title: d.state, rows: [{ value: pct(d.v), label: "of real rents inside the range" }, { value: signedPct(d.v - target), label: "vs target" }] }));
    });
  });
  tableView("table-coverage", ["State", "Coverage"], data.map((d) => [d.state, pct(d.v)]));
}

// ---------- explorer ----------
function explorer(app, m) {
  const states = app.states;
  const cities = [];
  for (const [state, cs] of Object.entries(states))
    for (const [city, c] of Object.entries(cs)) cities.push({ state, city, n: c.n, median: c.median_rent_per_sqm, plz: Object.keys(c.postcodes).length });
  const largest = [...cities].sort((a, b) => b.n - a.n).slice(0, 15);
  const baseline = m.models.find((d) => d.model.startsWith("City median"));

  const selState = document.getElementById("ex-state");
  const selCity = document.getElementById("ex-city");
  const size = document.getElementById("ex-size");
  const collator = new Intl.Collator("de");
  Object.keys(states).sort(collator.compare).forEach((s) => selState.add(new Option(s, s)));
  selState.value = states.Berlin ? "Berlin" : selState.options[0].value;

  const fillCities = () => {
    selCity.replaceChildren();
    cities.filter((c) => c.state === selState.value).sort((a, b) => b.n - a.n).forEach((c) => selCity.add(new Option(`${c.city} (${int(c.n)} listings)`, c.city)));
  };
  const current = () => cities.find((c) => c.state === selState.value && c.city === selCity.value);

  let rerender = null;
  const chartRows = () => {
    const cur = current();
    const set = largest.some((c) => c === cur) ? largest : [...largest, cur];
    return [...set]
      .sort((a, b) => b.median - a.median)
      .map((c) => ({
        label: c.city,
        value: c.median,
        color: c === cur ? C.s1 : C.muted,
        emphasis: c === cur,
        tip: { title: `${c.city}, ${c.state}`, rows: [{ value: eur(c.median, 2), label: "median per m²" }, { value: int(c.n), label: "listings" }] },
      }));
  };

  const update = () => {
    const c = current();
    if (!c) return;
    const m2 = Math.max(10, Math.min(400, +size.value || 65));
    document.getElementById("ex-median").textContent = eur(c.median, 2);
    document.getElementById("ex-count").textContent = `${int(c.n)} listings, ${int(c.plz)} postcodes`;
    document.getElementById("ex-estimate").textContent = eur(Math.round(c.median * m2), 0);
    document.getElementById("ex-estimate-note").textContent = `per month for ${int(m2)} m², base rent`;
    document.getElementById("ex-chart-title").textContent = largest.includes(c)
      ? `${c.city} among Germany's largest rental markets`
      : `${c.city} compared with Germany's largest rental markets`;
    if (rerender) rerender();
    else
      rerender = hbar(document.getElementById("chart-explore"), {
        rows: chartRows,
        rowH: 24,
        barH: 12,
        valueText: (r) => eur(r.value, 2),
        tickText: (t) => "€" + int(t),
        aria: "Bar chart of median rent per square metre in the largest cities and the selected city",
      });
    tableView("table-explore", ["City", "State", "Median €/m²", "Listings"], chartRows().map((r) => {
      const cc = cities.find((x) => `${x.city}, ${x.state}` === r.tip.title);
      return [cc.city, cc.state, fmt(cc.median, 2), int(cc.n)];
    }));
  };
  selState.addEventListener("change", () => {
    fillCities();
    update();
  });
  selCity.addEventListener("change", update);
  size.addEventListener("input", update);
  fillCities();
  update();
  if (baseline) document.getElementById("ex-estimate-note").title = `Baseline average error on unseen flats: ${eur(baseline.mae_eur)} per month`;
}

// ---------- hero numbers, east-west, funnel ----------
function heroNumbers(m, stats) {
  const best = m.models.find((d) => d.model === m.chosen_model);
  const base = m.models.find((d) => d.model.startsWith("City median"));
  setK("median_ape", pct(best.median_ape_pct));
  setK("mae", eur(best.mae_eur));
  setK("mae_note", `per month on unseen flats (baseline ${eur(base.mae_eur, 0)})`);
  setK("r2", fmt(best.r2, 2));
  setK("coverage", pct(m.prediction_interval.coverage_unseen_pct));
  setK("coverage_inline", pct(m.prediction_interval.coverage_unseen_pct));
  setK("n_test", int(m.protocol.n_test_unseen_flats));
  setK("mae_random", eur(m.random_split.lightgbm_mae_random_split, 0));
  setK("mae_honest", eur(m.random_split.lightgbm_mae_honest, 0));
  setK("text_gain", eur(m.text_feature_gain.mae_difference_eur));

  const ew = stats.east_west;
  setK("median_east", eur(ew.median_east, 2));
  setK("median_west", eur(ew.median_west, 2));
  setK("n_east", int(ew.n_east));
  setK("n_west", int(ew.n_west));
  const raw = ew.regression_gap_pct["raw (time only)"];
  const ctrl = ew.regression_gap_pct["+ apartment characteristics"];
  setK("gap_raw", pct(raw.pct, 0));
  setK("gap_raw_ci", `95% CI ${pct(raw.pct_low, 0)} to ${pct(raw.pct_high, 0)}`);
  setK("gap_ctrl", pct(ctrl.pct, 0));
  setK("gap_ctrl_ci", `size, condition, age, amenities held equal; 95% CI ${pct(ctrl.pct_low, 0)} to ${pct(ctrl.pct_high, 0)}`);
  setK("p_east", pct(100 * ew.p_east_cheaper, 0));
}
const FUNNEL = {
  "1_missing_rent_or_space": "Missing rent or size",
  "2_implausible_living_space": "Implausible size",
  "3_implausible_rent": "Implausible rent",
  "4_implausible_rent_per_sqm": "Implausible €/m²",
  "5_implausible_rooms": "Implausible rooms",
  "6_duplicate_repost": "Exact re-posts",
};
function funnel(q) {
  const ol = document.getElementById("funnel");
  const li = (a, b) => {
    const n = document.createElement("li");
    const x = document.createElement("span");
    x.textContent = a;
    const y = document.createElement("span");
    y.textContent = b;
    n.append(x, y);
    ol.append(n);
  };
  li("Raw listings", int(q.raw_rows));
  for (const [k, label] of Object.entries(FUNNEL)) if (q.steps[k] != null) li(label, MINUS + int(q.steps[k]));
  li("Kept", int(q.kept_rows));
}

// ---------- links ----------
function links() {
  const app = document.body.dataset.appUrl;
  const repo = document.body.dataset.repoUrl;
  document.querySelectorAll(".app-link").forEach((a) => {
    if (app) {
      a.href = app;
      a.hidden = false;
    }
  });
  document.querySelectorAll(".app-inline").forEach((s) => {
    const a = document.createElement("a");
    a.href = app || `${repo}#the-app`;
    a.textContent = s.textContent;
    s.replaceWith(a);
  });
}

// ---------- load ----------
async function getJSON(f) {
  const r = await fetch("data/" + f);
  if (!r.ok) throw new Error(`${f}: ${r.status}`);
  return r.json();
}
async function getCSV(f) {
  const r = await fetch("data/" + f);
  if (!r.ok) throw new Error(`${f}: ${r.status}`);
  const [head, ...lines] = (await r.text()).trim().split(/\r?\n/);
  const cols = head.split(",");
  return lines.map((l) => Object.fromEntries(l.split(",").map((v, i) => [cols[i], v])));
}

(async function main() {
  links();
  try {
    const [m, stats, shap, quality, hedonic, index, app] = await Promise.all([
      getJSON("metrics.json"),
      getJSON("stats.json"),
      getJSON("shap_importance.json"),
      getJSON("data_quality.json"),
      getCSV("hedonic_effects.csv"),
      getCSV("rent_index.csv"),
      getJSON("app_data.json"),
    ]);
    heroNumbers(m, stats);
    modelsChart(m);
    hedonicChart(hedonic);
    indexChart(index);
    shapChart(shap);
    coverageChart(m.prediction_interval);
    funnel(quality);
    explorer(app, m);
  } catch (err) {
    console.error(err);
    document.querySelectorAll(".chart").forEach((c) => {
      c.textContent = "The chart data could not be loaded. Open the page through a web server (see site/build.sh).";
    });
  }
})();
