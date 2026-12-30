import "./style.css";
import { lookup, vector, type Row, type ZoneHour } from "./features";
import { drawCity, type Trip } from "./city";
import { Model } from "./model";

interface Check { name: string; value: number; limit: number; ok: boolean; detail: string }
interface Version {
  version: number; label: string; hidden: string; run_id: string;
  metrics: Record<string, number>;
  gate: { passed: boolean; promoted: boolean; checks: Check[]; champion_before: number | null };
}
interface Alert { severity: string; burn_rate: number; long: string; short: string; start: number; end: number }
interface SloWeek {
  step_seconds: number; total: number[]; events: { at: number; what: string }[]; rules: string;
  slos: Record<string, { objective: number; description: string; good_ratio: number; budget_spent: number[]; alerts: Alert[] }>;
}
interface Demo {
  features: string[]; zones: string[]; zone_profile: ZoneHour[]; interval: [number, number];
  champion: number; registry: Version[]; slo: SloWeek; infra: { type: string; name: string }[];
  gate: { absolute: Record<string, number>; relative: Record<string, number> };
  first: { row: Row; int8: number; fp32: number };
  loadtest?: { requests: number; rps: number; p50_ms: number; p95_ms: number; p99_ms: number; failures: number; within_threshold: number };
}

const base = import.meta.env.BASE_URL;
const app = document.getElementById("app")!;
const $ = <T extends HTMLElement>(sel: string) => app.querySelector<T>(sel)!;
const fmt = (n: number, d = 2) => n.toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d });
const pct = (n: number, d = 1) => `${(n * 100).toFixed(d)}%`;

// The page and its first answer need only this file; the model (a 15 MB runtime) loads behind them.
const demo = (await (await fetch(`${base}demo.json`)).json()) as Demo;
const models = Promise.all([Model.load(`${base}model.int8.onnx`), Model.load(`${base}model.onnx`)]);
const champ = demo.registry.find((v) => v.version === demo.champion)!;
const M = champ.metrics;

const tabs: Record<string, () => void> = { predict, registry, quant, slo, infra };
const buttons = [...document.querySelectorAll<HTMLButtonElement>(".tabs button")];
for (const [i, b] of buttons.entries()) {
  b.addEventListener("click", () => show(b.dataset.tab!));
  b.addEventListener("keydown", (e) => {
    const to = e.key === "ArrowRight" ? i + 1 : e.key === "ArrowLeft" ? i - 1 : -1;
    if (e.key.startsWith("Arrow") && buttons[to]) { buttons[to].focus(); show(buttons[to].dataset.tab!); }
  });
}
function show(tab: string) {
  for (const b of buttons) {
    const on = b.dataset.tab === tab;
    b.setAttribute("aria-selected", String(on));
    b.tabIndex = on ? 0 : -1;
    if (on) app.setAttribute("aria-labelledby", b.id);
  }
  history.replaceState(null, "", `#${tab}`);
  app.className = tab === "predict" ? "trip" : "wrap";
  tabs[tab]!();
  scrollTo(0, 0);
}
show(location.hash.slice(1) in tabs ? location.hash.slice(1) : "predict");

// ---------------------------------------------------------------- Delivery map
function predict() {
  const first = demo.first.row;
  app.innerHTML = `
  <section class="map" aria-label="Map of the made-up city"><svg id="city"></svg><p class="hint">Drag the kitchen or the door</p></section>
  <section class="sheet">
    <h1>How long will this delivery take?</h1>
    <div class="answer" aria-live="polite">
      <div class="big" id="mins"></div>
      <div><div class="range" id="range"></div><div class="eta" id="eta"></div></div>
    </div>
    <form id="f">
      <p class="where" id="where"></p>
      <label class="f"><span>Kitchen needs</span><output id="v-prep"></output><input type="range" name="prep" min="4" max="40" step="1" value="${first.prep_minutes}"></label>
      <label class="f"><span>Orders waiting per courier nearby</span><output id="v-load"></output><input type="range" name="load" min="0.5" max="6" step="0.1" value="${first.courier_load}"></label>
      <label class="f"><span>Ordered at</span><output id="v-hour"></output><input type="range" name="hour" min="10" max="23" step="0.5" value="${first.hour_of_day}"></label>
      <div class="toggles">
        <label class="toggle"><input type="checkbox" name="rain"><span>Raining</span></label>
        <label class="toggle"><input type="checkbox" name="weekend"><span>Weekend</span></label>
        <label class="count"><span>Items</span> <input type="number" name="items" min="1" max="12" value="${first.items}"></label>
      </div>
    </form>
    <div class="sooner"><h2>What would get it there sooner</h2><ul id="sooner"><li class="muted">Working it out…</li></ul></div>
    <details class="seen"><summary>What the model saw, and the same call to the API</summary>
      <div id="seen" class="small"></div>
      <p id="cmp" class="small"></p>
      <pre id="curl" tabindex="0"></pre>
    </details>
    <p class="fine">A made-up city with made-up orders. The model is real: the one the pipeline trained and let through its gate, running in your browser.</p>
  </section>`;
  const form = $<HTMLFormElement>("#f");
  let trip: Trip = { zone: first.zone, km: first.distance_km };
  let turn = 0;
  const clock = (h: number, mins = 0) => { const t = Math.round(h * 60 + mins) % 1440; return `${String(Math.floor(t / 60)).padStart(2, "0")}:${String(t % 60).padStart(2, "0")}`; };

  const read = (): Row => {
    const d = new FormData(form);
    const hour = Number(d.get("hour"));
    return {
      zone: trip.zone, distance_km: trip.km, prep_minutes: Number(d.get("prep")), items: Math.min(12, Math.max(1, Number(d.get("items")) || 1)),
      raining: d.get("rain") ? 1 : 0, courier_load: Number(d.get("load")), weekend: d.get("weekend") ? 1 : 0, hour_of_day: hour,
      ...lookup(demo.zone_profile, trip.zone, hour),
    };
  };
  const answer = (row: Row, a: number, b: number) => {
    const m = Math.max(a, 5);
    const [lo, hi] = demo.interval;
    const low = Math.max(Math.round(m + lo), 3), high = Math.round(m + hi);
    $("#mins").innerHTML = `${Math.round(m)}<small> min</small>`;
    $("#range").textContent = `Promise ${low} to ${high} min`;
    $("#eta").textContent = `Ordered ${clock(row.hour_of_day)}, at the door about ${clock(row.hour_of_day, Math.round(m))}`;
    $("#seen").innerHTML = `<p>From the order: ${demo.features.length - 2} numbers. Looked up, as the API does, from what <code>sql/zone_profile.sql</code> builds in BigQuery: deliveries to ${row.zone} took <b>${row.zone_avg_minutes_7d.toFixed(1)} min</b> on average over the last 7 days, and it gets about <b>${Math.round(row.zone_orders_last_hour)} orders</b> an hour at this time.</p>`;
    $("#cmp").innerHTML = `The full-size model says ${b.toFixed(2)} min and the int8 one, half the size, says ${a.toFixed(2)}. The promise covers the model's own error on orders it never trained on: about three in four land inside it.`;
    $("#curl").textContent = `curl -X POST $ETALINE_URL/predict -H 'content-type: application/json' -d '${JSON.stringify({
      zone: row.zone, distance_km: row.distance_km, prep_minutes: row.prep_minutes, items: row.items, raining: !!row.raining, courier_load: row.courier_load,
    })}'`;
  };
  /** The same order with one thing changed, asked of the same model. */
  const changes = (row: Row): [string, Row][] => {
    const all: [string, Row][] = [];
    if (row.prep_minutes >= 9) all.push(["A kitchen 5 minutes quicker", { ...row, prep_minutes: row.prep_minutes - 5 }]);
    if (row.courier_load > 1) all.push(["Twice the couriers nearby", { ...row, courier_load: Math.max(0.5, row.courier_load / 2) }]);
    if (row.raining) all.push(["Dry weather", { ...row, raining: 0 }]);
    if (row.distance_km > 1.2) all.push(["A kitchen 1 km closer", { ...row, distance_km: Math.max(0.3, row.distance_km - 1) }]);
    return all;
  };
  const run = async () => {
    const row = read();
    const mine = ++turn;
    $("#v-prep").textContent = `${row.prep_minutes} min`;
    $("#v-load").textContent = row.courier_load.toFixed(1);
    $("#v-hour").textContent = clock(row.hour_of_day);
    $("#where").innerHTML = `<b>${row.distance_km.toFixed(1)} km</b> to <b>${row.zone}</b>`;
    map.rain(!!row.raining);
    const [int8, fp32] = await models;
    const what = changes(row);
    const a = await int8.predict([row, ...what.map(([, r]) => r)].map((r) => vector(r, demo.zones)));
    const b = await fp32.predict([vector(row, demo.zones)]);
    if (mine !== turn || !form.isConnected) return;
    answer(row, a[0]!, b[0]!);
    const saved = what.map(([name], i) => [name, a[0]! - a[i + 1]!] as const).filter(([, s]) => s >= 0.5).sort((x, y) => y[1] - x[1]);
    const most = saved[0]?.[1] ?? 1;
    $("#sooner").innerHTML = saved.map(([name, s]) => `<li><span>${name}</span><b>${Math.round(s)} min</b><i style="width:${(100 * s) / most}%"></i></li>`).join("") || `<li class="muted">Nothing much: this is about as quick as it gets.</li>`;
    app.dataset.model = "ready";
  };
  // Kitchen in the Old Town, door by the harbour, 2.4 km apart by street.
  const map = drawCity(document.querySelector<SVGSVGElement>("#city")!, { kitchen: [540, 510], door: [450, 660] }, (t) => { trip = t; run(); });
  answer(first, demo.first.int8, demo.first.fp32);
  form.addEventListener("input", run);
  form.addEventListener("submit", (e) => e.preventDefault());
  run();
}

// ---------------------------------------------------------------- Registry
function registry() {
  const g = demo.gate;
  app.innerHTML = `
  <div class="grid">
    <div class="card">
      <h1>A new model ships only if it beats the one in service</h1>
      <p class="muted">Three challengers, in order. Each is a tracked MLflow run: trained on BigQuery features, exported to ONNX, quantized, registered under <span class="chip">etaline-eta</span> with the alias <span class="chip">challenger</span>, and then checked by <span class="chip">etaline promote</span>. Passing moves the <span class="chip">champion</span> alias, which is what the API serves.</p>
      <div class="scroll" tabindex="0"><table>
        <thead><tr><th>Version</th><th>Gate</th><th>Change</th><th class="num">Test MAE</th><th class="num">Within 5 min</th><th class="num">vs rule of thumb</th><th class="num">int8 cost</th></tr></thead>
        <tbody>${demo.registry.map((v) => {
          const m = v.metrics;
          const failed = v.gate.checks.filter((c) => !c.ok);
          return `<tr>
            <td><b>v${v.version}</b> ${v.version === demo.champion ? '<span class="pill ok">champion</span>' : ""}<div class="muted small">MLP ${v.hidden} · run ${v.run_id.slice(0, 8)}</div></td>
            <td>${v.gate.passed ? '<span class="pill ok">passed</span>' : `<span class="pill bad">blocked</span><div class="small" style="margin-top:4px">${failed.map((c) => (c.name === "no regression vs champion" ? `${fmt(c.value)}% worse than the champion; the limit is ${c.limit}%` : `${c.name}: ${fmt(c.value)}, limit ${c.limit}`)).join("<br>")}</div>`}</td>
            <td>${v.label}</td>
            <td class="num">${fmt(m.test_mae!)} min</td>
            <td class="num">${pct(m.test_within_5min!)}</td>
            <td class="num">${Math.round(100 * (1 - m.test_mae! / m.baseline_test_mae!))}% better</td>
            <td class="num" title="How much error int8 adds; below zero, it came out slightly better">${fmt(m.int8_mae_increase_pct!)}%</td>
          </tr>`;
        }).join("")}</tbody>
      </table></div>
      <p class="small muted" style="margin-top:10px">v3 was a quicker retrain. It still beats the rule of thumb easily, but it is more than ${g.relative.test_mae_max_regression_pct}% worse than v2, so v2 stays in production.</p>
    </div>
    <div class="grid cols2">
      <div class="card">
        <h2>The gate (config/gate.yaml)</h2>
        <div class="scroll" tabindex="0"><table><tbody>
          <tr><td>Test MAE at most</td><td class="num">${g.absolute.test_mae_max} min</td></tr>
          <tr><td>Beats "the zone's 7-day average" by at least</td><td class="num">${g.absolute.beats_baseline_by_pct}%</td></tr>
          <tr><td>int8 may cost at most</td><td class="num">${g.absolute.int8_mae_increase_pct_max}% MAE</td></tr>
          <tr><td>int8 model time p99 under</td><td class="num">${g.absolute.int8_p99_ms_max} ms</td></tr>
          <tr><td>Range holds at least</td><td class="num">${pct(g.absolute.interval_coverage_min!, 0)} of orders</td></tr>
          <tr><td>No worse than the champion by more than</td><td class="num">${g.relative.test_mae_max_regression_pct}%</td></tr>
        </tbody></table></div>
      </div>
      <div class="card">
        <h2>Champion v${champ.version} in numbers</h2>
        <div class="grid cols2">
          <div class="kpi"><b>${fmt(M.test_mae!)} min</b><span>mean error on the last 15% of orders</span></div>
          <div class="kpi"><b>${fmt(M.baseline_test_mae!)} min</b><span>the rule of thumb it replaces</span></div>
          <div class="kpi"><b>${fmt(M.test_bias!)} min</b><span>bias (negative: a little early)</span></div>
          <div class="kpi"><b>${pct(M.test_interval_coverage!)}</b><span>of orders inside the range shown</span></div>
        </div>
        <p class="small muted" style="margin-top:10px">Split by time, not at random: training uses the earliest 70% of orders and testing the latest 15%, the way the model is used.</p>
      </div>
    </div>
  </div>`;
}

// ---------------------------------------------------------------- Quantization
function quant() {
  const rows: [string, string, string][] = [
    ["File size", `${fmt(M.fp32_size_kb!, 1)} KB`, `${fmt(M.int8_size_kb!, 1)} KB`],
    ["Test MAE", `${fmt(M.fp32_mae!, 3)} min`, `${fmt(M.int8_mae!, 3)} min`],
    ["Model time p50", `${fmt(M.fp32_p50_ms! * 1000, 0)} µs`, `${fmt(M.int8_p50_ms! * 1000, 0)} µs`],
    ["Model time p99", `${fmt(M.fp32_p99_ms! * 1000, 0)} µs`, `${fmt(M.int8_p99_ms! * 1000, 0)} µs`],
  ];
  app.innerHTML = `
  <div class="grid">
    <div class="card">
      <h1>Half the size, same accuracy</h1>
      <p class="muted">The trained network is exported to ONNX, then quantized with onnxruntime's dynamic quantization: weights stored as 8-bit integers, activations quantized on the fly. The gate measures what that costs instead of assuming it's free. Measured by the pipeline on CPU, one request at a time:</p>
      <div class="scroll" tabindex="0"><table><thead><tr><th>Measure</th><th class="num">fp32 ONNX</th><th class="num">int8 ONNX (served)</th></tr></thead>
      <tbody>${rows.map((r) => `<tr><td>${r[0]}</td><td class="num">${r[1]}</td><td class="num">${r[2]}</td></tr>`).join("")}</tbody></table></div>
      <p class="small muted" style="margin-top:10px">Honest reading: on a network this small, int8 doesn't make one request faster (quantizing activations costs about what the integer matrix multiplies save). What it buys is half the size, which matters for cold starts and for shipping to the edge, as this page does. The win in speed shows up on larger models and batches.</p>
    </div>
    <div class="card">
      <h2>Run it yourself, in this browser</h2>
      <p class="muted small">Scores 2,000 random orders with each model in onnxruntime-web (WebAssembly, one thread).</p>
      <button id="bench" class="go">Run the benchmark</button>
      <div id="bout" style="margin-top:12px"></div>
    </div>
  </div>`;
  $("#bench").addEventListener("click", async () => {
    const out = $("#bout");
    out.textContent = "Running…";
    const [int8, fp32] = await models;
    const rnd = (a: number, b: number) => a + Math.random() * (b - a);
    const rows = Array.from({ length: 2000 }, () => {
      const zone = demo.zones[Math.floor(Math.random() * demo.zones.length)]!;
      const hour = rnd(10, 23);
      return vector({ zone, distance_km: rnd(0.5, 9), prep_minutes: rnd(5, 30), items: 1 + Math.floor(rnd(0, 4)), raining: Math.random() < 0.2 ? 1 : 0,
        courier_load: rnd(0.8, 4), weekend: Math.random() < 0.3 ? 1 : 0, hour_of_day: hour, ...lookup(demo.zone_profile, zone, hour) }, demo.zones);
    });
    const time = async (m: Model) => {
      const t0 = performance.now();
      for (let i = 0; i < rows.length; i += 50) await m.predict(rows.slice(i, i + 50));
      const t = performance.now() - t0;
      return { t, y: await m.predict(rows) };
    };
    const a = await time(fp32);
    const b = await time(int8);
    let diff = 0;
    for (let i = 0; i < rows.length; i++) diff += Math.abs(a.y[i]! - b.y[i]!);
    out.innerHTML = `<div class="scroll" tabindex="0"><table><tbody>
      <tr><td>fp32</td><td class="num">${fmt(a.t, 0)} ms for 2,000 orders</td></tr>
      <tr><td>int8</td><td class="num">${fmt(b.t, 0)} ms for 2,000 orders</td></tr>
      <tr><td>Average difference between the two</td><td class="num">${fmt(diff / rows.length, 3)} min</td></tr></tbody></table></div>`;
  });
}

// ---------------------------------------------------------------- SLOs
function slo() {
  const w = demo.slo;
  const lt = demo.loadtest;
  app.innerHTML = `
  <div class="grid">
    <div class="card">
      <h1>One week, two incidents, and when somebody gets paged</h1>
      <p class="muted">The API exports request counts and a latency histogram to Prometheus. <span class="chip">config/slo.yaml</span> turns them into two objectives over 28 days, and into multi-window burn-rate alerts (Google SRE Workbook): page when the error budget burns 14.4x too fast over 1 hour and still over 5 minutes, or 6x over 6 hours; open a ticket at 1x over 3 days. Below is a simulated week of traffic replayed through the same alert logic the tests check.</p>
      <div class="grid cols2">${Object.entries(w.slos).map(([name, s]) => `
        <div class="card" style="padding:14px">
          <h2>${name[0]!.toUpperCase() + name.slice(1)}: ${pct(s.objective, 1)}</h2>
          <p class="small muted">${s.description}</p>
          <div class="row small"><span>Budget spent this week</span><b style="margin-left:auto">${pct(s.budget_spent.at(-1)!, 0)} of 28 days' budget</b></div>
          <div class="bar"><i style="width:${Math.min(100, s.budget_spent.at(-1)! * 100)}%"></i></div>
          <p class="small" style="margin-top:8px">${s.alerts.length ? s.alerts.map((a) => `<span class="pill ${a.severity === "page" ? "bad" : "warn"}">${a.severity}</span> ${a.burn_rate}x over ${a.long}/${a.short}, ${dur(a, w.step_seconds)}`).join("<br>") : "No alerts."}</p>
        </div>`).join("")}
      </div>
    </div>
    <div class="card">
      <h2>Error budget spent over the week</h2>
      <div class="legend"><span><i style="background:#0b7a4b"></i>availability</span><span><i style="background:#d43a1c"></i>latency</span><span><i style="background:#fda29b;height:10px"></i>a page is firing</span></div>
      <div class="scroll wide" tabindex="0">${chart(w)}</div>
      <ul class="small">${w.events.map((e) => `<li><b>${when(e.at, w.step_seconds)}</b>: ${e.what}</li>`).join("")}</ul>
    </div>
    <div class="grid cols2">
      <div class="card">
        <h2>Load test in CI</h2>
        ${lt ? `<p class="small muted">The real API, started in CI with the champion model, then ${lt.requests.toLocaleString()} prediction requests 8 at a time.</p>
        <div class="scroll" tabindex="0"><table><tbody>
          <tr><td>Throughput</td><td class="num">${fmt(lt.rps, 0)} requests/s</td></tr>
          <tr><td>p50 / p95 / p99</td><td class="num">${fmt(lt.p50_ms, 1)} / ${fmt(lt.p95_ms, 1)} / ${fmt(lt.p99_ms, 1)} ms</td></tr>
          <tr><td>Within 100 ms</td><td class="num">${pct(lt.within_threshold, 2)} (objective 99%)</td></tr>
          <tr><td>Failures</td><td class="num">${lt.failures}</td></tr></tbody></table></div>` : `<p class="small muted">Runs in CI against the real API; numbers appear here after a build.</p>`}
      </div>
      <div class="card">
        <h2>Generated Prometheus rules</h2>
        <p class="small muted"><span class="chip">etaline slo rules</span> writes these from the same file. Pulumi creates the matching Cloud Monitoring SLOs and alert policies.</p>
        <details><summary>Show rules.yaml</summary><pre>${esc(w.rules)}</pre></details>
      </div>
    </div>
  </div>`;
}

function dur(a: Alert, step: number) {
  return `${when(a.start, step)}, for ${Math.max(5, ((a.end - a.start + 1) * step) / 60).toFixed(0)} min`;
}
function when(i: number, step: number) {
  const days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
  const s = i * step;
  const d = Math.floor(s / 86400);
  const h = Math.floor((s % 86400) / 3600);
  const m = Math.floor((s % 3600) / 60);
  return `${days[d]} ${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}`;
}
function chart(w: SloWeek) {
  const W = 1040, H = 220, P = 34;
  const n = w.slos.availability!.budget_spent.length;
  const max = Math.max(...Object.values(w.slos).map((s) => s.budget_spent.at(-1)!), 0.1) * 1.15;
  const x = (i: number) => P + (i / (n - 1)) * (W - 2 * P);
  const y = (v: number) => H - P - (v / max) * (H - 2 * P);
  const steps = w.total.length;
  const xs = (i: number) => P + (i / (steps - 1)) * (W - 2 * P);
  const pages = Object.values(w.slos).flatMap((s) => s.alerts.filter((a) => a.severity === "page"));
  const line = (vals: number[], color: string) =>
    `<polyline fill="none" stroke="${color}" stroke-width="2.2" points="${vals.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ")}"/>`;
  const days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Error budget spent over the week">
    ${pages.map((a) => `<rect x="${xs(a.start)}" y="${P / 2}" width="${Math.max(3, xs(a.end) - xs(a.start))}" height="${H - P * 1.5}" fill="#fda29b" opacity=".45"/>`).join("")}
    ${ticks(max).map((t) => `<line x1="${P}" x2="${W - P}" y1="${y(t)}" y2="${y(t)}" stroke="#e3e7ee"/><text x="2" y="${y(t) + 4}">${Math.round(t * 100)}%</text>`).join("")}
    ${days.map((d, i) => `<text x="${P + (i + 0.5) * ((W - 2 * P) / 7) - 10}" y="${H - 8}">${d}</text>`).join("")}
    ${line(w.slos.availability!.budget_spent, "#0b7a4b")}
    ${line(w.slos.latency!.budget_spent, "#d43a1c")}
  </svg>`;
}
function ticks(max: number) {
  const step = max > 0.6 ? 0.25 : max > 0.25 ? 0.1 : 0.05;
  return Array.from({ length: Math.floor(max / step) + 1 }, (_, i) => i * step);
}
function esc(s: string) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

// ---------------------------------------------------------------- Infra
function infra() {
  const groups = new Map<string, string[]>();
  for (const r of demo.infra) groups.set(r.type, [...(groups.get(r.type) ?? []), r.name]);
  app.innerHTML = `
  <div class="grid">
    <div class="card">
      <h1>The whole cloud setup, in one Pulumi program</h1>
      <p class="muted">One program, <span class="chip">infra/etaline_infra.py</span>, defines everything the system needs. It reads the same <span class="chip">sql/features.sql</span> to create the BigQuery view and the same <span class="chip">config/slo.yaml</span> to create the SLOs, so the warehouse, the trainer and the monitoring can't drift apart. Unit tests run it with Pulumi's mocks in CI; it isn't deployed to a live project.</p>
      <div class="flow">
        <div class="card"><b>BigQuery</b>orders, partitioned by day and clustered by zone; the training-features view</div>
        <div class="card"><b>Cloud Run job</b>weekly retrain (Cloud Scheduler): train, quantize, register, run the gate</div>
        <div class="card"><b>MLflow on GCS</b>runs, ONNX files and reports in a private, versioned bucket</div>
        <div class="card"><b>Cloud Run</b>the API with the champion model, scaled to zero when idle</div>
        <div class="card"><b>Cloud Monitoring</b>both SLOs and six multi-window burn-rate alert policies</div>
      </div>
    </div>
    <div class="card">
      <h2>${demo.infra.length} resources in the stack</h2>
      <div class="scroll" tabindex="0"><table class="stack"><thead><tr><th>Type</th><th>Resources</th></tr></thead><tbody>
      ${[...groups].map(([t, names]) => `<tr><td><span class="chip">${t}</span></td><td class="small">${names.join(", ")}</td></tr>`).join("")}
      </tbody></table></div>
      <p class="small muted" style="margin-top:10px">Least privilege: the API's service account has no project roles at all (its model is baked into the image). The trainer can read the dataset, run queries and write to the artifacts bucket, nothing else.</p>
    </div>
  </div>`;
}
