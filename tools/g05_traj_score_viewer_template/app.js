'use strict';

const D = window.G05_TRAJ_SCORE;
const PLOT_CONFIG = { displaylogo: false, responsive: true, modeBarButtonsToRemove: ['lasso2d', 'select2d'] };
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
const fmt = (v, d = 4, miss = '—') => (v === null || v === undefined || !Number.isFinite(Number(v)) ? miss : Number(v).toFixed(d));
const fmtPct = (v, d = 1) => (v === null || v === undefined ? '—' : `${(Number(v) * 100).toFixed(d)}%`);
const esc = (v) => String(v ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const PALETTE = ['#2563eb', '#059669', '#d97706', '#dc2626', '#7c3aed', '#0891b2', '#db2777', '#65a30d'];
const state = { tab: 'overview', initialized: {}, promptIdx: 0, model: 'base', cand: null, tableModel: 'base', tableSplit: 'all', tableSort: 'R32_desc' };

function modelColor(key) { return key === 'base' ? '#2563eb' : '#ea580c'; }
function modelLight(key) { return key === 'base' ? '#93c5fd' : '#fdba74'; }
function mean(a) { return a.reduce((s, x) => s + x, 0) / a.length; }
function std(a) { const m = mean(a); return Math.sqrt(a.reduce((s, x) => s + (x - m) ** 2, 0) / a.length); }
function rankDesc(arr) {
  const idx = arr.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]);
  const ranks = new Array(arr.length);
  idx.forEach(([, i], r) => { ranks[i] = r + 1; });
  return ranks;
}
function pearson(a, b) {
  const ma = mean(a), mb = mean(b);
  let num = 0, da = 0, db = 0;
  for (let i = 0; i < a.length; i += 1) { num += (a[i] - ma) * (b[i] - mb); da += (a[i] - ma) ** 2; db += (b[i] - mb) ** 2; }
  return da > 1e-12 && db > 1e-12 ? num / Math.sqrt(da * db) : null;
}
function groupMetrics(pid, modelKey) {
  const t = D.models[modelKey].trajectories[pid];
  const p0 = Number(D.prompt_p0[pid]);
  const r10 = t.R10.map(Number), r32 = t.R32.map(Number);
  const rank10 = rankDesc(r10), rank32 = rankDesc(r32);
  return t.raw_actions.map((raw, i) => {
    const pc = t.p_curve[i];
    const deltas = pc.map((v) => Number(v) - p0);
    let peak = -Infinity, peakK = 0;
    for (let k = 1; k < deltas.length; k += 1) { if (deltas[k] > peak) { peak = deltas[k]; peakK = k; } }
    const absSumXyz = raw.reduce((s, a) => s + Math.abs(a[0]) + Math.abs(a[1]) + Math.abs(a[2]), 0);
    let path = 0;
    for (let k = 1; k < raw.length; k += 1) path += Math.hypot(raw[k][0] - raw[k - 1][0], raw[k][1] - raw[k - 1][1], raw[k][2] - raw[k - 1][2]);
    return {
      i, idx: i + 1, p0, r10: r10[i], r32: r32[i], rank10: rank10[i], rank32: rank32[i], delta: r32[i] - r10[i],
      p32: Number(pc[32]), p_curve: pc, r_curve: deltas, peak, peakK,
      meanAbs: Number(t.action_stats.mean_abs_action[i]), pathLen: Number(t.action_stats.path_len_xyz[i]),
      absSumXyz: Number(absSumXyz), raw, codeIds: t.code_ids[i],
    };
  });
}
function allMetrics(modelKey) {
  const out = [];
  D.prompts.forEach((p, pi) => {
    const gm = groupMetrics(p.id, modelKey);
    gm.forEach((m) => out.push({ ...m, prompt: p, promptIdx: pi }));
  });
  return out;
}
function baseLayout(o = {}) {
  const l = {
    height: o.height || 320,
    margin: o.margin || { l: 58, r: o.y2 ? 64 : 22, t: o.legend === false ? 14 : 44, b: 48 },
    paper_bgcolor: '#fff', plot_bgcolor: '#fff',
    font: { family: 'ui-sans-serif, system-ui, -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif', size: 11, color: '#475467' },
    hovermode: o.hovermode || 'x unified',
    hoverlabel: { bgcolor: '#0f172a', bordercolor: '#0f172a', font: { color: '#f8fafc', size: 11 } },
    showlegend: o.legend !== false,
    legend: { orientation: 'h', x: 0, y: 1.13, xanchor: 'left', yanchor: 'bottom', font: { size: 10 }, bgcolor: 'rgba(0,0,0,0)' },
    xaxis: { title: { text: o.xTitle || '', font: { size: 10 } }, gridcolor: '#e8edf5', zeroline: false, linecolor: '#cbd5e1', tickfont: { size: 10 }, ...(o.xaxis || {}) },
    yaxis: { title: { text: o.yTitle || '', font: { size: 10 } }, gridcolor: '#e8edf5', zeroline: false, linecolor: '#cbd5e1', tickfont: { size: 10 }, ...(o.yaxis || {}) },
  };
  if (o.y2) l.yaxis2 = { title: { text: o.y2.title || '', font: { size: 10 } }, overlaying: 'y', side: 'right', showgrid: false, tickfont: { size: 10 }, linecolor: '#cbd5e1', ...(o.y2.extra || {}) };
  if (o.shapes) l.shapes = o.shapes;
  if (o.annotations) l.annotations = o.annotations;
  if (o.barmode) l.barmode = o.barmode;
  return l;
}
function plot(id, traces, layout) { const el = document.getElementById(id); if (el) Plotly.react(el, traces, layout, PLOT_CONFIG); }

if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();

function init() {
  if (!D) { document.body.innerHTML = '<div style="padding:40px;font-family:sans-serif">缺少 data.js：先运行 <code>python3 tools/build_g05_traj_score_viewer.py</code></div>'; return; }
  if (!window.Plotly) { document.body.innerHTML = '<div style="padding:40px;font-family:sans-serif">缺少 assets/plotly.min.js</div>'; return; }
  buildHero();
  buildWarn();
  buildChooser();
  bindControls();
  switchTab('overview');
}

function switchTab(tab) {
  state.tab = tab;
  $$('#tabbar .tab').forEach((b) => b.classList.toggle('active', b.dataset.tab === tab));
  $$('.panel').forEach((p) => p.classList.toggle('active', p.id === `panel-${tab}`));
  const bar = $('#tabbar');
  if (bar && window.scrollY > bar.getBoundingClientRect().top + window.scrollY - 80) window.scrollTo(0, bar.getBoundingClientRect().top + window.scrollY - 72);
  if (tab === 'overview') { if (!state.initialized.overview) { renderOverview(); state.initialized.overview = true; } else resizePanel('panel-overview'); }
  if (tab === 'explorer') { if (!state.initialized.explorer) { renderExplorer(); state.initialized.explorer = true; } else resizePanel('panel-explorer'); }
  if (tab === 'table') { if (!state.initialized.table) { renderTable(); state.initialized.table = true; } else resizePanel('panel-table'); }
  if (tab === 'method') { if (!state.initialized.method) { renderMethod(); state.initialized.method = true; } }
}
function resizePanel(id) { requestAnimationFrame(() => $$(`#${id} .js-plotly-plot`).forEach((el) => { try { Plotly.Plots.resize(el); } catch (_) {} })); }

function buildHero() {
  const bs = D.models.base.summary, rs = D.models.rl_final.summary;
  const r32delta = ((rs.R32.mean / bs.R32.mean - 1) * 100);
  const r10delta = ((rs.R10.mean / bs.R10.mean - 1) * 100);
  const cards = [
    ['轨迹总数', '320 条', '20 prompts × G=8 × 2 models · 每条 32×7D OSC 动作块', ''],
    ['R32 均值 · 完整 32 步动作', `${fmt(bs.R32.mean, 3)} → ${fmt(rs.R32.mean, 3)}`, `Base → RL final（${r32delta >= 0 ? '+' : ''}${r32delta.toFixed(1)}%，几乎持平）`, ''],
    ['R10 均值 · 训练前 10 步', `${fmt(bs.R10.mean, 3)} → ${fmt(rs.R10.mean, 3)}`, `Base → RL final（${r10delta >= 0 ? '+' : ''}${r10delta.toFixed(1)}%，RL 显著抬高）`, ''],
    ['R10 ↔ R32 排序相关', `ρ ${fmt(bs.spearman_R10_R32, 2)} / ${fmt(rs.spearman_R10_R32, 2)}`, `top-1 一致 Base ${bs.top1_agree_groups}/${bs.n_groups} · RL ${rs.top1_agree_groups}/${rs.n_groups}`, ''],
  ];
  $('#heroKpis').innerHTML = cards.map(([k, v, n, style]) => `<div class="kpi-card"><span class="k">${esc(k)}</span><span class="v small" style="${style}">${esc(v)}</span><span class="note">${esc(n)}</span></div>`).join('');
}

function buildWarn() {
  const bs = D.models.base.summary, rs = D.models.rl_final.summary;
  $('#warnBanner').innerHTML = `<b>怎么读分（重要）</b>：每条轨迹 = G0.5 预测的 <b>32 个 7D 动作</b>；本页主分数是完整动作块的 <b>R<sub>32</sub> = p(ẑ<sub>32</sub>) − p(z<sub>0</sub>)</b>（把 32 个动作全部送进 task9 世界模型滚动 <code>transition</code> 得到 latent 再读 process head）。同时给出 RL 训练实际使用的 <b>R<sub>10</sub></b>（只送前 10 个动作）以及 k=1..32 前缀曲线。<b>观察：</b>R32 均值 Base ${fmt(bs.R32.mean, 3)} vs RL final ${fmt(rs.R32.mean, 3)} 几乎一样，但 R10 均值从 ${fmt(bs.R10.mean, 3)} 升到 ${fmt(rs.R10.mean, 3)}；R10 与 R32 候选排序一致性有限（Base ρ=${fmt(bs.spearman_R10_R32, 2)}，Top-1 仅 ${bs.top1_agree_groups}/20）。</div>`;
}

function buildChooser() {
  $('#promptChooser').innerHTML = D.prompts.map((p, idx) => {
    const splitLabel = p.split === 'train' ? 'train' : 'eval';
    const dot = p.split === 'train' ? '#2563eb' : '#059669';
    return `<button type="button" class="pbtn" data-pidx="${idx}"><span class="split-dot" style="background:${dot}"></span><img src="${p.image}" alt="${esc(splitLabel)}_${p.index}" loading="lazy"><span class="pt"><b>${splitLabel}_${p.index} · init ${p.init_state_index}</b><span>step ${p.step} · ${esc(p.demo_key)}</span></span></button>`;
  }).join('');
}
function bindControls() {
  $('#tabbar').addEventListener('click', (ev) => { const b = ev.target.closest('[data-tab]'); if (b) switchTab(b.dataset.tab); });
  $('.brand').addEventListener('click', (ev) => { ev.preventDefault(); switchTab('overview'); });
  $('#promptChooser').addEventListener('click', (ev) => {
    const b = ev.target.closest('[data-pidx]'); if (!b) return;
    state.promptIdx = Number(b.dataset.pidx); state.cand = null; renderExplorer();
  });
  $('#modelToggle').addEventListener('click', (ev) => {
    const b = ev.target.closest('[data-model]'); if (!b) return;
    state.model = b.dataset.model; state.cand = null;
    $$('#modelToggle [data-model]').forEach((x) => x.classList.toggle('active', x.dataset.model === state.model));
    renderExplorer();
  });
  $('#candGrid').addEventListener('click', (ev) => { const b = ev.target.closest('[data-cand]'); if (b) { state.cand = Number(b.dataset.cand); renderExplorer(); } });
  $('#candTable').addEventListener('click', (ev) => { const tr = ev.target.closest('[data-cand]'); if (tr) { state.cand = Number(tr.dataset.cand); renderExplorer(); } });
  $('#tableModelToggle').addEventListener('click', (ev) => {
    const b = ev.target.closest('[data-model]'); if (!b) return;
    state.tableModel = b.dataset.model;
    $$('#tableModelToggle [data-model]').forEach((x) => x.classList.toggle('active', x.dataset.model === state.tableModel));
    renderAllTrajTable();
  });
  $('#tableSplit').addEventListener('change', (ev) => { state.tableSplit = ev.target.value; renderAllTrajTable(); });
  $('#tableSort').addEventListener('change', (ev) => { state.tableSort = ev.target.value; renderAllTrajTable(); });
  $('#allTrajTable').addEventListener('click', (ev) => {
    const th = ev.target.closest('th[data-sort]'); if (!th) return;
    const key = th.dataset.sort; const cur = state.tableSort;
    const next = cur.startsWith(key) ? (cur.endsWith('desc') ? `${key}_asc` : `${key}_desc`) : `${key}_desc`;
    if (['R32', 'R10', 'delta'].includes(key)) { state.tableSort = next; $('#tableSort').value = next; renderAllTrajTable(); }
  });
}

/* ---------------- Overview ---------------- */
function renderOverview() {
  const bs = D.models.base.summary, rs = D.models.rl_final.summary;
  const bm = allMetrics('base'), rm = allMetrics('rl_final');
  $('#overviewSummary').innerHTML = summaryCards([
    ['Prompts / 轨迹', '20 / 320', `16 train + 4 eval · G=8 · 2 models`],
    ['Base · R32 mean', fmt(bs.R32.mean, 4), `±${fmt(bs.R32.std, 3)} · 正分 ${fmtPct(bs.R32.positive_frac)}`],
    ['RL final · R32 mean', fmt(rs.R32.mean, 4), `±${fmt(rs.R32.std, 3)} · 正分 ${fmtPct(rs.R32.positive_frac)}`],
    ['Base · R10 mean', fmt(bs.R10.mean, 4), `±${fmt(bs.R10.std, 3)} · 正分 ${fmtPct(bs.R10.positive_frac)}`],
    ['RL final · R10 mean', fmt(rs.R10.mean, 4), `±${fmt(rs.R10.std, 3)} · 正分 ${fmtPct(rs.R10.positive_frac)}`],
    ['R10↔R32', `ρ ${fmt(bs.spearman_R10_R32, 2)} / ${fmt(rs.spearman_R10_R32, 2)}`, `Base / RL · top-1 ${bs.top1_agree_groups}/20 vs ${rs.top1_agree_groups}/20`],
  ]);

  // distribution box
  const cats = ['Base · R10（前10步）', 'RL final · R10（前10步）', 'Base · R32（完整32步）', 'RL final · R32（完整32步）'];
  const distVals = [
    bm.map((x) => x.r10), rm.map((x) => x.r10), bm.map((x) => x.r32), rm.map((x) => x.r32),
  ];
  const colors = ['#2563eb', '#ea580c', '#1d4ed8', '#c2410c'];
  const lights = ['rgba(37,99,235,.32)', 'rgba(234,88,12,.30)', 'rgba(29,78,216,.38)', 'rgba(194,65,12,.38)'];
  plot('chartDist', cats.map((c, j) => ({
    type: 'box', name: c, x: Array(distVals[j].length).fill(c), y: distVals[j], boxpoints: 'all', jitter: 0.38, pointpos: 0,
    marker: { color: colors[j], size: 4, opacity: 0.62 }, line: { color: colors[j], width: 1.8 }, fillcolor: lights[j],
    hovertemplate: `${esc(c)}<br>score %{y:.4f}<extra></extra>`,
  })), baseLayout({ height: 350, showlegend: false, yTitle: 'WM score R', hovermode: 'closest', xaxis: { tickangle: -12 }, yaxis: { range: [-0.22, 0.68] }, shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, yref: 'y', y0: 0, y1: 0, line: { color: '#94a3b8', width: 1, dash: 'dot' } }] }));

  // scatter R10 vs R32
  plot('chartScatter', [
    { type: 'scattergl', mode: 'markers', name: `Base G0.5（r=${fmt(bs.pearson_R10_R32, 3)}, ρ=${fmt(bs.spearman_R10_R32, 3)}）`, x: bm.map((x) => x.r10), y: bm.map((x) => x.r32), customdata: bm.map((x) => [x.prompt.id, x.idx]), marker: { color: '#2563eb', size: 7, opacity: 0.6, line: { width: 0.5, color: '#1e40af' } }, hovertemplate: '%{customdata[0]} · 候选#%{customdata[1]}<br>R10 %{x:.4f}<br>R32 %{y:.4f}<extra></extra>' },
    { type: 'scattergl', mode: 'markers', name: `RL final（r=${fmt(rs.pearson_R10_R32, 3)}, ρ=${fmt(rs.spearman_R10_R32, 3)}）`, x: rm.map((x) => x.r10), y: rm.map((x) => x.r32), customdata: rm.map((x) => [x.prompt.id, x.idx]), marker: { color: '#ea580c', size: 7, opacity: 0.6, line: { width: 0.5, color: '#9a3412' } }, hovertemplate: '%{customdata[0]} · 候选#%{customdata[1]}<br>R10 %{x:.4f}<br>R32 %{y:.4f}<extra></extra>' },
  ], baseLayout({ height: 350, hovermode: 'closest', xTitle: 'R10（训练奖励，前 10 个动作）', yTitle: 'R32（完整 32 个动作块）', yaxis: { range: [-0.2, 0.68] }, xaxis: { range: [-0.2, 0.55] }, shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, yref: 'y', y0: 0, y1: 0, line: { color: '#94a3b8', width: 1, dash: 'dot' } }, { type: 'line', xref: 'x', yref: 'paper', x0: 0, x1: 0, y0: 0, y1: 1, line: { color: '#94a3b8', width: 1, dash: 'dot' } }] }));

  const labels = D.prompts.map((p) => `${p.split === 'train' ? 'T' : 'E'}${p.index}·i${p.init_state_index}·s${p.step}`);
  function promptMean(modelKey, key) {
    return D.prompts.map((p) => mean(D.models[modelKey].trajectories[p.id][key].map(Number)));
  }
  const tracePrompt = (title) => [
    { type: 'bar', name: 'Base G0.5', x: labels, y: promptMean('base', title), marker: { color: '#2563eb' }, hovertemplate: '%{x}<br>Base %{y:.4f}<extra></extra>' },
    { type: 'bar', name: 'RL final', x: labels, y: promptMean('rl_final', title), marker: { color: '#ea580c' }, hovertemplate: '%{x}<br>RL %{y:.4f}<extra></extra>' },
  ];
  plot('chartPromptR32', tracePrompt('R32'), baseLayout({ height: 350, barmode: 'group', yTitle: 'mean R32 (8 candidates)', xTitle: 'prompt（T=train / E=eval · i=init state · s=demo step）', xaxis: { tickangle: -35, tickfont: { size: 9 } }, yaxis: { range: [0, 0.6] } }));
  plot('chartPromptR10', tracePrompt('R10'), baseLayout({ height: 350, barmode: 'group', yTitle: 'mean R10 (8 candidates)', xTitle: 'prompt（T=train / E=eval · i=init state · s=demo step）', xaxis: { tickangle: -35, tickfont: { size: 9 } }, yaxis: { range: [0, 0.38] } }));

  // insights
  const meanCurve = (arr, k) => mean(arr.map((x) => x.r_curve[k]));
  const b32 = mean(bm.map((x) => x.r32)), r32 = mean(rm.map((x) => x.r32));
  const b10 = mean(bm.map((x) => x.r10)), r10 = mean(rm.map((x) => x.r10));
  const bMeanAbs = mean(bm.map((x) => x.meanAbs)), rMeanAbs = mean(rm.map((x) => x.meanAbs));
  const bMeanZ = mean(bm.flatMap((x) => x.raw.map((a) => a[2]))), rMeanZ = mean(rm.flatMap((x) => x.raw.map((a) => a[2])));
  const bMaxZ = Math.max(...bm.flatMap((x) => x.raw.map((a) => Math.abs(a[2])))), rMaxZ = Math.max(...rm.flatMap((x) => x.raw.map((a) => Math.abs(a[2]))));
  const bPeakK = mean(bm.map((x) => x.peakK)), rPeakK = mean(rm.map((x) => x.peakK));
  const insights = [
    `<b>32 步 vs 10 步的均值差</b>：Base R32=${fmt(b32, 4)} vs R10=${fmt(b10, 4)}（+${fmt(b32 - b10, 4)}）；RL final R32=${fmt(r32, 4)} vs R10=${fmt(r10, 4)}（+${fmt(r32 - r10, 4)}）。RL 把 R10 从 ${fmt(b10, 4)} 提到 ${fmt(r10, 4)}（+${((r10 / b10 - 1) * 100).toFixed(1)}%），但完整 32 步 R32 只从 ${fmt(b32, 4)} 到 ${fmt(r32, 4)}（+${((r32 / b32 - 1) * 100).toFixed(1)}%）——再多滚动 22 步后两者几乎重合。`,
    `<b>前缀曲线平台</b>：平均 R<sub>k</sub>（Base）k=10: ${fmt(meanCurve(bm, 10), 4)} → k=16: ${fmt(meanCurve(bm, 16), 4)} → k=24: ${fmt(meanCurve(bm, 24), 4)} → k=32: ${fmt(meanCurve(bm, 32), 4)}；RL final：${fmt(meanCurve(rm, 10), 4)} → ${fmt(meanCurve(rm, 16), 4)} → ${fmt(meanCurve(rm, 24), 4)} → ${fmt(meanCurve(rm, 32), 4)}。平均峰值出现在 k≈${bPeakK.toFixed(1)}（Base）/ ${rPeakK.toFixed(1)}（RL），10 步只拿到最终 R32 的约 ${fmtPct(b10 / b32)}（Base）/ ${fmtPct(r10 / r32)}（RL）。`,
    `<b>R10 与 R32 排序并不等价</b>：Base Spearman ρ=${fmt(bs.spearman_R10_R32, 3)}、top-1 一致 ${bs.top1_agree_groups}/${bs.n_groups}；RL final ρ=${fmt(rs.spearman_R10_R32, 3)}、top-1 一致 ${rs.top1_agree_groups}/${rs.n_groups}。若改用 R32 做 GRPO 奖励，同一 prompt 的相对优势排序会在多数 prompt 改变（Base ${bs.n_groups - bs.top1_agree_groups}/${bs.n_groups} 个 prompt 的 top-1 不同），会训练出不同的更新方向。`,
    `<b>动作幅度差异</b>：平均 mean|a| Base ${fmt(bMeanAbs, 4)} vs RL final ${fmt(rMeanAbs, 4)}（×${(rMeanAbs / bMeanAbs).toFixed(2)}）；动作第 3 维（Δz，index 2）平均值 Base ${fmt(bMeanZ, 3)} vs RL ${fmt(rMeanZ, 3)}，最大 |Δz| Base ${fmt(bMaxZ, 2)} vs RL ${fmt(rMaxZ, 2)}。RL final 出现了大幅负 Δz 动作，同时 WM 仍给约 0.32 的 R32（潜空间饱和/奖励错位，与闭环 5% 失败一致）。`,
  ];
  $('#overviewInsights').innerHTML = insights.map((x) => `<div class="insight-item">${x}</div>`).join('');
}
function summaryCards(items) { return items.map(([k, v, n]) => `<div class="summary-card"><span class="k">${esc(k)}</span><span class="v" title="${esc(v)}">${esc(v)}</span><span class="n">${esc(n || '')}</span></div>`).join(''); }

/* ---------------- Explorer ---------------- */
function renderExplorer() {
  const p = D.prompts[state.promptIdx];
  const modelKey = state.model; const model = D.models[modelKey];
  $$('#promptChooser .pbtn').forEach((b) => b.classList.toggle('active', Number(b.dataset.pidx) === state.promptIdx));
  $$('#modelToggle [data-model]').forEach((b) => b.classList.toggle('active', b.dataset.model === modelKey));
  const gm = groupMetrics(p.id, modelKey);
  if (state.cand === null || state.cand === undefined || state.cand < 0 || state.cand > 7) {
    state.cand = gm.find((x) => x.rank32 === 1).i;
  }
  const sel = gm[state.cand];
  $('#promptImg').src = p.image;
  const p0 = Number(D.prompt_p0[p.id]);
  const state7s = p.state7.map((x) => fmt(x, 3)).join(', ');
  $('#promptMeta').innerHTML = [
    ['prompt', `${p.split}_${p.index}（prompt_id=${p.prompt_id}）`],
    ['split', `<span class="pill-tag ${p.split === 'train' ? 'pill-train' : 'pill-eval'}">${p.split}</span>`],
    ['init state / demo step', `init ${p.init_state_index} · step ${p.step}`],
    ['demo_key', p.demo_key],
    ['task', p.task],
    ['state7', `[${state7s}]`],
    ['p(ẑ₀) / p0', fmt(p0, 5)],
    ['当前模型', `${model.label} · G=8 候选`],
    ['采样', `T=1.0 · top_k=0 · top_p=1.0 · seed=20261229+idx*1000${modelKey === 'rl_final' ? '+17' : ''}`],
  ].map(([k, v]) => `<div class="k">${esc(k)}</div><div class="v">${v}</div>`).join('');

  const r32s = gm.map((x) => x.r32), r10s = gm.map((x) => x.r10);
  const top10 = gm.find((x) => x.rank10 === 1), top32 = gm.find((x) => x.rank32 === 1);
  const sameTop = top10.i === top32.i;
  $('#promptScoreStats').innerHTML = [
    ['R32 mean ± std', `${fmt(mean(r32s), 4)} ± ${fmt(std(r32s), 3)}`],
    ['R10 mean ± std', `${fmt(mean(r10s), 4)} ± ${fmt(std(r10s), 3)}`],
    ['R32 top-1', `候选 #${top32.idx}（${fmt(top32.r32, 4)}）`],
    ['R10 top-1', `候选 #${top10.idx}（${fmt(top10.r10, 4)}）`],
  ].map(([k, v]) => `<div><span class="k">${esc(k)}</span><span class="v">${esc(v)}</span></div>`).join('');
  $('#promptScoreNote').innerHTML = `该 prompt：R32 最高候选 <b>#${top32.idx}</b>（${fmt(top32.r32, 4)}），R10 最高候选 <b>#${top10.idx}</b>（${fmt(top10.r10, 4)}）→ <b style="color:${sameTop ? '#047857' : '#b91c1c'}">${sameTop ? 'top-1 一致' : 'top-1 不一致'}</b>；8 条候选的 R32 均值 ${fmt(mean(r32s), 4)}、R10 均值 ${fmt(mean(r10s), 4)}。`;

  const maxR = Math.max(...r32s), minR = Math.min(...r32s);
  $('#candGrid').innerHTML = gm.map((m) => {
    const width = Math.max(4, ((m.r32 - minR) / (maxR - minR + 1e-9)) * 100);
    return `<button type="button" class="cand-card ${modelKey === 'rl_final' ? 'rl' : ''} ${m.i === state.cand ? 'active' : ''}" data-cand="${m.i}">
      <div class="ch"><span class="cid">候选 #${m.idx}</span><span class="rk">R32 rank #${m.rank32} · R10 rank #${m.rank10}</span></div>
      <span class="big">${fmt(m.r32, 4)}</span>
      <div class="row"><span>R10 <b>${fmt(m.r10, 4)}</b></span><span>Δ R32−R10 <b class="delta" style="color:${m.delta >= 0 ? '#047857' : '#b91c1c'}">${m.delta >= 0 ? '+' : ''}${fmt(m.delta, 4)}</b></span></div>
      <div class="row"><span>p32 <b>${fmt(m.p32, 4)}</b></span><span>peak Δ <b>${fmt(m.peak, 4)} @k${m.peakK}</b></span></div>
      <div class="bar"><span style="width:${width.toFixed(1)}%"></span></div>
    </button>`;
  }).join('');

  // group scores
  const primary = modelColor(modelKey), light = modelLight(modelKey);
  const x8 = gm.map((m) => `#${m.idx}`);
  plot('chartGroupScores', [
    { type: 'bar', name: 'R32（完整 32 步动作块）', x: x8, y: gm.map((m) => m.r32), marker: { color: gm.map((m) => m.i === state.cand ? primary : light) }, text: gm.map((m) => fmt(m.r32, 3)), textposition: 'outside', textfont: { size: 8 }, hovertemplate: '候选 %{x}<br>R32 %{y:.5f}<extra></extra>' },
    { type: 'bar', name: 'R10（训练前 10 步）', x: x8, y: gm.map((m) => m.r10), marker: { color: gm.map((m) => m.i === state.cand ? '#475467' : '#cbd5e1') }, text: gm.map((m) => fmt(m.r10, 3)), textposition: 'outside', textfont: { size: 8 }, hovertemplate: '候选 %{x}<br>R10 %{y:.5f}<extra></extra>' },
  ], baseLayout({ height: 330, barmode: 'group', xTitle: '候选轨迹（同一 prompt · G=8）', yTitle: 'WM score', hovermode: 'closest', yaxis: { range: [Math.min(-0.05, ...r10s, ...r32s) - 0.04, Math.max(...r10s, ...r32s) + 0.09] }, shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, yref: 'y', y0: 0, y1: 0, line: { color: '#94a3b8', width: 1, dash: 'dot' } }] }));

  // prefix curves
  const ks = Array.from({ length: 33 }, (_, k) => k);
  plot('chartPrefixCurves', gm.map((m) => ({
    type: 'scatter', mode: 'lines', name: `#${m.idx}${m.i === state.cand ? '（选中）' : ''}`,
    x: ks, y: m.r_curve, line: { color: PALETTE[m.i], width: m.i === state.cand ? 3.3 : 1.2, dash: m.i === state.cand ? 'solid' : undefined }, opacity: m.i === state.cand ? 1 : 0.38,
    hovertemplate: `候选 #${m.idx}<br>k=%{x}<br>R_k %{y:.5f}<extra></extra>`,
  })), baseLayout({
    height: 330, hovermode: 'closest', xTitle: '动作前缀长度 k（只把前 k 个动作送进 WM）', yTitle: 'R_k = p(ẑ_k) − p0',
    xaxis: { range: [0, 32], dtick: 4 }, shapes: [
      { type: 'line', xref: 'x', yref: 'paper', x0: 10, x1: 10, y0: 0, y1: 1, line: { color: '#64748b', width: 1.2, dash: 'dash' } },
      { type: 'line', xref: 'x', yref: 'paper', x0: 32, x1: 32, y0: 0, y1: 1, line: { color: '#0f172a', width: 1.2, dash: 'dot' } },
    ],
    annotations: [
      { x: 10, y: 1.02, xref: 'x', yref: 'paper', text: 'k=10 · R10<br>（训练奖励）', showarrow: false, font: { size: 9, color: '#475467' }, align: 'right', xanchor: 'right' },
      { x: 32, y: 1.02, xref: 'x', yref: 'paper', text: 'k=32<br>R32 完整块', showarrow: false, font: { size: 9, color: '#0f172a' }, align: 'right', xanchor: 'right' },
    ],
    yaxis: { range: [Math.min(-0.05, ...gm.map((m) => Math.min(...m.r_curve))) - 0.04, Math.max(...gm.map((m) => Math.max(...m.r_curve))) + 0.08] },
  }));

  // action curves
  const steps = Array.from({ length: 32 }, (_, i) => i + 1);
  const labels = ['Δx (a0)', 'Δy (a1)', 'Δz (a2)'];
  plot('chartActionPos', labels.map((nm, j) => ({
    type: 'scatter', mode: 'lines', name: nm, x: steps, y: sel.raw.map((a) => a[j]), line: { color: ['#2563eb', '#059669', '#dc2626'][j], width: 2 },
    hovertemplate: `step %{x}<br>${esc(nm)} %{y:.4f}<extra></extra>`,
  })), baseLayout({ height: 285, hovermode: 'x unified', xTitle: '动作块 step（1..32）', yTitle: 'OSC 动作值', xaxis: { dtick: 4 }, shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, yref: 'y', y0: 0, y1: 0, line: { color: '#94a3b8', width: 1, dash: 'dot' } }] }));
  plot('chartActionRotGrip', [
    ...['a3 (Δrx)', 'a4 (Δry)', 'a5 (Δrz)'].map((nm, j) => ({ type: 'scatter', mode: 'lines', name: nm, x: steps, y: sel.raw.map((a) => a[j + 3]), line: { color: ['#7c3aed', '#0891b2', '#db2777'][j], width: 1.8 }, hovertemplate: `step %{x}<br>${esc(nm)} %{y:.4f}<extra></extra>` })),
    { type: 'scatter', mode: 'lines', name: 'a6 (gripper, 右轴)', x: steps, y: sel.raw.map((a) => a[6]), yaxis: 'y2', line: { color: '#0f172a', width: 1.6, dash: 'dash' }, hovertemplate: 'step %{x}<br>gripper %{y:.3f}<extra></extra>' },
  ], baseLayout({ height: 285, hovermode: 'x unified', xTitle: '动作块 step（1..32）', yTitle: '旋转动作值', xaxis: { dtick: 4 }, y2: { title: 'gripper（hold=-1）', extra: { range: [-1.25, -0.75] } } }));

  // selected detail
  $('#selCandTitle').textContent = String(sel.idx);
  $('#selCandInline').textContent = String(sel.idx);
  $('#selMetrics').innerHTML = [
    ['R32（完整 32 步）', fmt(sel.r32, 5)],
    ['R10（前 10 步）', fmt(sel.r10, 5)],
    ['Δ R32−R10', `${sel.delta >= 0 ? '+' : ''}${fmt(sel.delta, 5)}`],
    ['p0 / p32', `${fmt(sel.p0, 4)} / ${fmt(sel.p32, 4)}`],
    ['peak R_k / argmax k', `${fmt(sel.peak, 5)} @ k=${sel.peakK}`],
    ['mean |action|', fmt(sel.meanAbs, 5)],
    ['max |action|', fmt(Math.max(...sel.raw.flat().map(Math.abs)), 4)],
    ['path_len xyz', fmt(sel.pathLen, 3)],
    ['rank R32 / R10', `#${sel.rank32} / #${sel.rank10}`],
    ['code 数', `${sel.codeIds.length} 个`],
  ].map(([k, v]) => `<div><span class="k">${esc(k)}</span><span class="v">${esc(v)}</span></div>`).join('');

  const c0 = sel.codeIds.slice(0, 8), c1 = sel.codeIds.slice(8, 16);
  $('#selCodes').innerHTML = `<div class="code-pills"><span class="code-pill marker">&lt;right_control_0&gt;</span>${c0.map((x, i) => `<span class="code-pill" title="residual 0 code ${i}">${esc(x)}</span>`).join('')}<span class="code-pill marker">&lt;right_control_1&gt;</span>${c1.map((x, i) => `<span class="code-pill" title="residual 1 code ${i}">${esc(x)}</span>`).join('')}</div><div class="section-note">16 个 code 是 4096 码本 token 索引（对应 <code>&lt;actionXXXX&gt;</code>）；2 个 marker 固定确定性，不计入 GRPO loss；完整 AR 动作序列共 18 tokens。</div>`;

  $('#candTable').innerHTML = `<thead><tr><th>候选</th><th>rank32</th><th>R32</th><th>rank10</th><th>R10</th><th>Δ R32−R10</th><th>p32</th><th>peak R_k</th><th>argmax k</th><th>mean|a|</th><th>path_len xyz</th></tr></thead><tbody>${gm.map((m) => `<tr data-cand="${m.i}" style="cursor:pointer;${m.i === state.cand ? 'background:#eff6ff;' : ''}"><td><b>#${m.idx}</b>${m.i === state.cand ? ' ←' : ''}</td><td>${m.rank32}</td><td><b>${fmt(m.r32, 5)}</b></td><td>${m.rank10}</td><td>${fmt(m.r10, 5)}</td><td style="color:${m.delta >= 0 ? '#047857' : '#b91c1c'}">${m.delta >= 0 ? '+' : ''}${fmt(m.delta, 5)}</td><td>${fmt(m.p32, 5)}</td><td>${fmt(m.peak, 5)}</td><td>${m.peakK}</td><td>${fmt(m.meanAbs, 5)}</td><td>${fmt(m.pathLen, 3)}</td></tr>`).join('')}</tbody>`;
}

/* ---------------- Table tab ---------------- */
function renderTable() {
  const head = `<thead><tr><th>prompt</th><th>split</th><th>init</th><th>step</th><th>Base mean R32</th><th>Base mean R10</th><th>RL mean R32</th><th>RL mean R10</th><th>Base top1 一致?</th><th>RL top1 一致?</th></tr></thead>`;
  const rows = D.prompts.map((p) => {
    const b = groupMetrics(p.id, 'base'), r = groupMetrics(p.id, 'rl_final');
    const bm32 = mean(b.map((x) => x.r32)), bm10 = mean(b.map((x) => x.r10));
    const rm32 = mean(r.map((x) => x.r32)), rm10 = mean(r.map((x) => x.r10));
    const ok = (g) => g.find((x) => x.rank10 === 1).i === g.find((x) => x.rank32 === 1).i;
    return `<tr><td><b>${p.id}</b></td><td><span class="pill-tag ${p.split === 'train' ? 'pill-train' : 'pill-eval'}">${p.split}</span></td><td>${p.init_state_index}</td><td>${p.step}</td><td>${fmt(bm32, 4)} ± ${fmt(std(b.map((x) => x.r32)), 3)}</td><td>${fmt(bm10, 4)}</td><td>${fmt(rm32, 4)} ± ${fmt(std(r.map((x) => x.r32)), 3)}</td><td>${fmt(rm10, 4)}</td><td style="color:${ok(b) ? '#047857' : '#b91c1c'}">${ok(b) ? '✅ 一致' : '❌ 不同'}</td><td style="color:${ok(r) ? '#047857' : '#b91c1c'}">${ok(r) ? '✅ 一致' : '❌ 不同'}</td></tr>`;
  }).join('');
  $('#promptSummaryTable').innerHTML = head + `<tbody>${rows}</tbody>`;
  renderAllTrajTable();
}
function renderAllTrajTable() {
  const key = state.tableModel;
  let rows = allMetrics(key).filter((x) => state.tableSplit === 'all' || x.prompt.split === state.tableSplit);
  const s = state.tableSort;
  const cmp = (a, b) => {
    if (s === 'prompt') return a.promptIdx - b.promptIdx || a.i - b.i;
    const [k, dir] = s.split('_');
    const val = (x) => ({ R32: x.r32, R10: x.r10, delta: x.delta }[k] ?? 0);
    return (dir === 'asc' ? 1 : -1) * (val(a) - val(b)) || a.promptIdx - b.promptIdx || a.i - b.i;
  };
  rows = rows.sort(cmp);
  $('#tableCount').textContent = `显示 ${rows.length} / ${D.prompts.length * 8} 条（${D.models[key].short}）`;
  const head = `<thead><tr><th class="sortable" data-sort="prompt">prompt</th><th>split</th><th>init</th><th>step</th><th>cand</th><th class="sortable" data-sort="R32">rank32</th><th>rank10</th><th class="sortable" data-sort="R32">R32 ▾</th><th class="sortable" data-sort="R10">R10 ▾</th><th class="sortable" data-sort="delta">Δ R32−R10 ▾</th><th>p32</th><th>peak R_k</th><th>argmax k</th><th>mean|a|</th><th>max|a|</th><th>path_len</th></tr></thead>`;
  $('#allTrajTable').innerHTML = head + `<tbody>${rows.map((x) => `<tr><td><b>${x.prompt.id}</b></td><td><span class="pill-tag ${x.prompt.split === 'train' ? 'pill-train' : 'pill-eval'}">${x.prompt.split}</span></td><td>${x.prompt.init_state_index}</td><td>${x.prompt.step}</td><td>#${x.idx}</td><td>${x.rank32}</td><td>${x.rank10}</td><td><b>${fmt(x.r32, 5)}</b></td><td>${fmt(x.r10, 5)}</td><td style="color:${x.delta >= 0 ? '#047857' : '#b91c1c'}">${x.delta >= 0 ? '+' : ''}${fmt(x.delta, 5)}</td><td>${fmt(x.p32, 5)}</td><td>${fmt(x.peak, 5)}</td><td>${x.peakK}</td><td>${fmt(x.meanAbs, 5)}</td><td>${fmt(Math.max(...x.raw.flat().map(Math.abs)), 3)}</td><td>${fmt(x.pathLen, 2)}</td></tr>`).join('')}</tbody>`;
}

/* ---------------- Method ---------------- */
function renderMethod() {
  const bm = allMetrics('base'), rm = allMetrics('rl_final');
  const bs = D.models.base.summary, rs = D.models.rl_final.summary;
  const mCurve = (arr, k) => mean(arr.map((x) => x.r_curve[k]));
  const meanR32ByPrompt = (key) => D.prompts.map((p) => mean(D.models[key].trajectories[p.id].R32.map(Number)));
  const promptCorr = pearson(meanR32ByPrompt('base'), meanR32ByPrompt('rl_final'));
  const b10 = mean(bm.map((x) => x.r10)), r10 = mean(rm.map((x) => x.r10));
  const b32 = mean(bm.map((x) => x.r32)), r32 = mean(rm.map((x) => x.r32));
  const bMeanAbs = mean(bm.map((x) => x.meanAbs)), rMeanAbs = mean(rm.map((x) => x.meanAbs));
  const bMaxZ = Math.max(...bm.flatMap((x) => x.raw.map((a) => Math.abs(a[2])))), rMaxZ = Math.max(...rm.flatMap((x) => x.raw.map((a) => Math.abs(a[2]))));
  const items = [
    `<b>分数定义</b>：每条轨迹主分数是 R32 = p(ẑ32) − p(ẑ0)，其中 z_k 是把前 k 个动作（k=1..32）送入 <code>ACValuePredictorV31.transition</code> 后的 latent，p=process head；WM 权重冻结，输入当前帧（VJEPA）+ state7 + 动作。R10 是同一个 prefix 曲线 k=10 的点（RL 训练奖励）。`,
    `<b>均值对比</b>：Base R10=${fmt(b10, 4)} / R32=${fmt(b32, 4)}；RL final R10=${fmt(r10, 4)} / R32=${fmt(r32, 4)}。RL 在 10 步奖励上提升 ${((r10 / b10 - 1) * 100).toFixed(1)}%，但 32 步完整打分只差 ${((r32 / b32 - 1) * 100).toFixed(1)}%；平均前缀曲线：k=10→${fmt(r10, 3)}、k=16→${fmt(mCurve(rm, 16), 3)}、k=24→${fmt(mCurve(rm, 24), 3)}、k=32→${fmt(r32, 3)}（RL）。`,
    `<b>排序一致性</b>：Base Spearman R10-R32=${fmt(bs.spearman_R10_R32, 3)}（Pearson ${fmt(bs.pearson_R10_R32, 3)}），top-1 一致 ${bs.top1_agree_groups}/${bs.n_groups}；RL final ρ=${fmt(rs.spearman_R10_R32, 3)}（Pearson ${fmt(rs.pearson_R10_R32, 3)}），top-1 一致 ${rs.top1_agree_groups}/${rs.n_groups}；两模型 per-prompt 平均 R32 的相关系数 r=${fmt(promptCorr, 3)}。`,
    `<b>动作统计</b>：平均 mean|action| Base ${fmt(bMeanAbs, 4)} vs RL ${fmt(rMeanAbs, 4)}；最大 |Δz| Base ${fmt(bMaxZ, 3)} vs RL ${fmt(rMaxZ, 3)}。RL final 出现极端负 Δz 动作，但 32 步 WM 预测分仍接近 Base，说明仅靠 WM 潜空间 progress 分数无法区分“真实执行差”的轨迹（闭环成功率 Base 16/20 vs RL 1/20）。`,
  ];
  $('#methodStats').innerHTML = items.map((x) => `<div class="insight-item">${x}</div>`).join('');
  const meta = D.meta;
  $('#artifactPaths').innerHTML = [
    ['采样/打分脚本', 'tools/generate_g05_trajectory_scores.py'],
    ['viewer 构建器', 'tools/build_g05_traj_score_viewer.py'],
    ['数据 JSON', 'results/g05_traj_score/score_data.json'],
    ['viewer 目录', 'results/g05_traj_score_viewer/'],
    ['启动脚本', 'scripts/serve_g05_traj_score_viewer.sh'],
    ['WM 权重', '/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v33_scale/task9_vjepa_value_v33_scale_seed0_best.pt'],
    ['G0.5 base / adapter', `${meta.base_checkpoint} / ${meta.adapter}`],
  ].map(([k, v]) => `<div class="k">${esc(k)}</div><div class="v"><code>${esc(v)}</code></div>`).join('');
  $('#reportLinks').innerHTML = [
    ['G0.5 base RL 训练 + 闭环负结果报告', 'reports/base-training-report.md'],
    ['GPU 优化报告', 'reports/gpu-optimization-report.md'],
    ['本页数据 score_data.json', 'score_data.json'],
    ['G0.5 base RL 训练/闭环 viewer (8772)', 'http://127.0.0.1:8772/index.html'],
  ].map(([t, p]) => `<a class="resource-link" href="${p}" ${p.startsWith('http') ? 'target="_blank" rel="noopener"' : 'target="_blank" rel="noopener"'}><span class="t">${esc(t)}</span><span class="p">${esc(p)}</span></a>`).join('');
}
