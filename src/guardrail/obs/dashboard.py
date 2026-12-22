"""Single-file dashboard.

No build step, no CDN, no framework: one HTML string with inline CSS and vanilla
JS, driven by the SSE feed. A portfolio project that needs `npm install` before a
reviewer can see it usually does not get seen.

Findings arrive pre-redacted from ``EventFeed`` -- this page never receives a raw
PII value, so it cannot display one.
"""

from __future__ import annotations

__all__ = ["DASHBOARD_HTML"]

DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>llm-guardrail</title>
<link rel="icon" href="data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 100 100%22><text y=%22.9em%22 font-size=%2290%22>🛡️</text></svg>">
<style>
  :root {
    color-scheme: light dark;
    --bg: #fbfbfa; --panel: #fff; --border: #e4e4e2; --text: #1a1a19;
    --muted: #6b6b68; --accent: #2f6f4f;
    --allow: #2f6f4f; --flag: #8a6d1f; --redact: #1f5f8a; --block: #a33a2c;
    --mono: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#131313; --panel:#1c1c1b; --border:#2f2f2d; --text:#e8e8e5;
            --muted:#9a9a96; --accent:#7fb99a;
            --allow:#7fb99a; --flag:#d4b45f; --redact:#6fa8d4; --block:#e0796a; }
  }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--text);
         font:14px/1.5 ui-sans-serif, system-ui, -apple-system, sans-serif; }
  header { padding:20px 24px 12px; display:flex; align-items:baseline; gap:12px;
           flex-wrap:wrap; border-bottom:1px solid var(--border); }
  h1 { font-size:17px; margin:0; font-weight:650; letter-spacing:-0.01em; }
  .sub { color:var(--muted); font-size:12.5px; }
  .dot { width:7px; height:7px; border-radius:50%; background:var(--muted);
         display:inline-block; margin-right:5px; }
  .dot.live { background:var(--accent); }
  main { padding:20px 24px 40px; max-width:1200px; }
  .tiles { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
           gap:12px; margin-bottom:22px; }
  .tile { background:var(--panel); border:1px solid var(--border);
          border-radius:9px; padding:13px 15px; }
  .tile .k { color:var(--muted); font-size:11.5px; text-transform:uppercase;
             letter-spacing:.05em; }
  .tile .v { font-size:25px; font-weight:600; margin-top:3px;
             font-variant-numeric:tabular-nums; }
  .tile .n { color:var(--muted); font-size:11.5px; margin-top:1px; }
  h2 { font-size:13px; text-transform:uppercase; letter-spacing:.05em;
       color:var(--muted); margin:24px 0 10px; font-weight:600; }
  .bar { display:flex; height:26px; border-radius:6px; overflow:hidden;
         border:1px solid var(--border); background:var(--panel); }
  .bar div { display:flex; align-items:center; justify-content:center;
             font-size:11px; color:#fff; min-width:0; }
  .legend { display:flex; gap:14px; flex-wrap:wrap; margin-top:8px;
            font-size:12px; color:var(--muted); }
  .legend i { width:9px; height:9px; border-radius:2px; display:inline-block;
              margin-right:5px; }
  .wrap { overflow-x:auto; border:1px solid var(--border); border-radius:9px;
          background:var(--panel); }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th { text-align:left; padding:9px 12px; color:var(--muted); font-weight:600;
       font-size:11.5px; text-transform:uppercase; letter-spacing:.04em;
       border-bottom:1px solid var(--border); white-space:nowrap; }
  td { padding:9px 12px; border-bottom:1px solid var(--border);
       vertical-align:top; }
  tr:last-child td { border-bottom:none; }
  .pill { display:inline-block; padding:1px 8px; border-radius:11px;
          font-size:11px; font-weight:650; color:#fff; }
  .allow{background:var(--allow)} .flag{background:var(--flag)}
  .redact{background:var(--redact)} .block{background:var(--block)}
  code { font-family:var(--mono); font-size:12px; }
  .mut { color:var(--muted); }
  .rule { font-family:var(--mono); font-size:11.5px; }
  .empty { padding:28px; text-align:center; color:var(--muted); }
  .warn { background:#a33a2c; color:#fff; padding:2px 7px; border-radius:4px;
          font-size:11px; }
</style>
</head>
<body>
<header>
  <h1>llm-guardrail</h1>
  <span class="sub"><span class="dot" id="dot"></span><span id="conn">connecting…</span></span>
  <span class="sub" id="pol"></span>
</header>
<main>
  <div class="tiles" id="tiles"></div>

  <h2>Decided by tier</h2>
  <div class="bar" id="bar"></div>
  <div class="legend" id="legend"></div>

  <h2>Recent decisions</h2>
  <div class="wrap">
    <table>
      <thead><tr>
        <th>Time</th><th>Dir</th><th>Action</th><th>Score</th>
        <th>Decided by</th><th>Tiers</th><th>ms</th><th>Findings</th>
      </tr></thead>
      <tbody id="rows"><tr><td colspan="8" class="empty">
        No decisions yet. Send a request to <code>/v1/scan</code> or the proxy.
      </td></tr></tbody>
    </table>
  </div>
</main>
<script>
const TIER_COLORS = { rules:'#2f6f4f', classifier:'#1f5f8a', judge:'#8a4fa3',
                      pii:'#8a6d1f', cascade:'#6b6b68' };
let rows = [];

const esc = s => String(s ?? '').replace(/[&<>"']/g,
  c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

function tiles(st) {
  const t = [
    ['Requests', st.total ?? 0, ''],
    ['Blocked', st.blocked ?? 0, pct(st.blocked, st.total)],
    ['Redacted', st.redacted ?? 0, pct(st.redacted, st.total)],
    ['Escalated to judge', fmtPct(st.escalation_rate),
     'share reaching the metered tier'],
    ['Short-circuited', fmtPct(st.short_circuit_rate),
     'decided by Tier 1 alone'],
    ['Degraded', st.degraded ?? 0,
     (st.degraded ? 'a tier is failing open' : 'all tiers healthy')],
  ];
  document.getElementById('tiles').innerHTML = t.map(([k, v, n]) =>
    `<div class="tile"><div class="k">${esc(k)}</div><div class="v">${esc(v)}</div>
     <div class="n">${esc(n)}</div></div>`).join('');
}
const pct = (a, b) => b ? `${((a / b) * 100).toFixed(1)}% of total` : '';
const fmtPct = v => `${((v ?? 0) * 100).toFixed(1)}%`;

function bar(by) {
  const total = Object.values(by || {}).reduce((a, b) => a + b, 0);
  const el = document.getElementById('bar'), lg = document.getElementById('legend');
  if (!total) { el.innerHTML = ''; lg.innerHTML = '<span>no data</span>'; return; }
  const parts = Object.entries(by).sort((a, b) => b[1] - a[1]);
  el.innerHTML = parts.map(([k, v]) => {
    const w = (v / total) * 100;
    return `<div style="width:${w}%;background:${TIER_COLORS[k] || '#888'}"
            title="${esc(k)}: ${v}">${w > 9 ? Math.round(w) + '%' : ''}</div>`;
  }).join('');
  lg.innerHTML = parts.map(([k, v]) =>
    `<span><i style="background:${TIER_COLORS[k] || '#888'}"></i>${esc(k)} ${v}</span>`).join('');
}

function render() {
  const tb = document.getElementById('rows');
  if (!rows.length) return;
  tb.innerHTML = rows.slice(0, 100).map(e => {
    const f = (e.findings || []).map(x =>
      `<div><span class="rule">${esc(x.rule_id)}</span>
       <span class="mut">${esc(x.severity)} · ${x.confidence}</span>
       ${x.excerpt ? `<br><code class="mut">${esc(x.excerpt)}</code>` : ''}</div>`
    ).join('') || '<span class="mut">—</span>';
    return `<tr>
      <td class="mut">${new Date(e.ts * 1000).toLocaleTimeString()}</td>
      <td class="mut">${esc(e.direction)}</td>
      <td><span class="pill ${esc(e.action)}">${esc(e.action)}</span>
          ${e.degraded ? ' <span class="warn">degraded</span>' : ''}</td>
      <td style="font-variant-numeric:tabular-nums">${e.score}</td>
      <td>${esc(e.decided_by)}</td>
      <td class="mut rule">${esc((e.tiers_run || []).join(' → '))}</td>
      <td class="mut" style="font-variant-numeric:tabular-nums">${e.latency_ms}</td>
      <td>${f}</td></tr>`;
  }).join('');
}

async function poll() {
  try {
    const r = await fetch('/api/events?limit=100');
    const d = await r.json();
    rows = d.events || []; tiles(d.stats || {}); bar((d.stats || {}).decided_by);
    render();
  } catch (e) { /* transient; the SSE stream is the primary channel */ }
}

function connect() {
  const es = new EventSource('/api/events/stream');
  es.onopen = () => {
    document.getElementById('conn').textContent = 'live';
    document.getElementById('dot').className = 'dot live';
  };
  es.onmessage = ev => {
    rows.unshift(JSON.parse(ev.data));
    if (rows.length > 200) rows.pop();
    render(); poll();
  };
  es.onerror = () => {
    document.getElementById('conn').textContent = 'reconnecting…';
    document.getElementById('dot').className = 'dot';
  };
}

fetch('/readyz').then(r => r.json()).then(d => {
  document.getElementById('pol').textContent =
    `policy ${d.policy} · gen ${d.policy_generation} · classifier ` +
    (d.classifier_loaded ? 'loaded' : (d.classifier_enabled ? 'not loaded' : 'disabled'));
}).catch(() => {});

poll(); connect(); setInterval(poll, 5000);
</script>
</body>
</html>
"""
