'use strict';

const D = window.G05_BASE_RL;
const PLOT_CONFIG = { displaylogo: false, responsive: true, modeBarButtonsToRemove: ['lasso2d', 'select2d'] };
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
const fmt = (v, d = 4, miss = '—') => (v === null || v === undefined || !Number.isFinite(Number(v)) ? miss : Number(v).toFixed(d));
const fmtPct = (v, d = 1) => (v === null || v === undefined ? '—' : `${(Number(v) * 100).toFixed(d)}%`);
const esc = (v) => String(v ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const r3 = (v) => (v === null || v === undefined ? null : Math.round(Number(v) * 1000) / 1000);
const state = { tab: 'method', initialized: {}, step: 1000 };

function rolling(y, w = 100) {
  const out = new Array(y.length); let s = 0, n = 0; const q = [];
  for (let i = 0; i < y.length; i += 1) {
    const v = Number(y[i]); q.push(v); s += v; n += 1;
    if (q.length > w) { s -= q.shift(); n -= 1; }
    out[i] = s / n;
  }
  return out;
}
function seq(a, b, n) { return Array.from({ length: n }, (_, i) => a + i); }

function baseLayout(o = {}) {
  const l = {
    height: o.height || 320,
    margin: o.margin || { l: 56, r: o.y2 ? 62 : 22, t: o.legend === false ? 14 : 44, b: 44 },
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
  return l;
}
function plot(id, traces, layout) { const el = document.getElementById(id); if (el) Plotly.react(el, traces, layout, PLOT_CONFIG); }

if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();

function init() {
  if (!D) { document.body.innerHTML = '<div style="padding:40px;font-family:sans-serif">缺少 data.js：请运行 <code>.venv/bin/python tools/build_g05_base_rl_viewer.py</code></div>'; return; }
  if (!window.Plotly) { document.body.innerHTML = '<div style="padding:40px;font-family:sans-serif">缺少 assets/plotly.min.js</div>'; return; }
  buildHero();
  buildWarn();
  buildMethod();
  $('#tabbar').addEventListener('click', (ev) => { const b = ev.target.closest('[data-tab]'); if (b) switchTab(b.dataset.tab); });
  const brand = $('.brand'); if (brand) brand.addEventListener('click', (ev) => { ev.preventDefault(); switchTab('method'); });
  bindExplorer();
  switchTab('method');
}

function switchTab(tab) {
  state.tab = tab;
  $$('#tabbar .tab').forEach((b) => b.classList.toggle('active', b.dataset.tab === tab));
  $$('.panel').forEach((p) => p.classList.toggle('active', p.id === `panel-${tab}`));
  const bar = $('#tabbar'); if (bar && window.scrollY > bar.getBoundingClientRect().top + window.scrollY - 80) window.scrollTo(0, bar.getBoundingClientRect().top + window.scrollY - 72);
  if (tab === 'method') { state.initialized.method = true; }
  else if (tab === 'curves') { if (!state.initialized.curves) { renderCurves(); state.initialized.curves = true; } else resizeAll('panel-curves'); }
  else if (tab === 'gpu') { if (!state.initialized.gpu) { renderGpu(); state.initialized.gpu = true; } else resizeAll('panel-gpu'); }
  else if (tab === 'closed') { if (!state.initialized.closed) { renderClosed(); state.initialized.closed = true; } else resizeAll('panel-closed'); }
  else if (tab === 'reports') { if (!state.initialized.reports) { renderReports(); state.initialized.reports = true; } }
}
function resizeAll(panelId) {
  requestAnimationFrame(() => $$(`#${panelId} .js-plotly-plot`).forEach((el) => { try { Plotly.Plots.resize(el); } catch (_) {} }));
}

function buildHero() {
  const m = D.meta, cl = D.closed_loop;
  const base = cl.find((x) => x.id.startsWith('Base')); const zero = cl.find((x) => x.id.includes('Zero'));
  const rl = cl.find((x) => x.id.includes('final')); const best = cl.find((x) => x.id.includes('best'));
  const gain = ((D.perf.configs[1].step_sec - D.perf.configs[2].step_sec) / D.perf.configs[1].step_sec) * 100;
  const cards = [
    ['训练完成', '10,000 步', `2.36 h · 平均 ${m.avg_step_sec} s/step · 峰值 ${m.peak_gpu.toFixed(1)} GB`, ''],
    ['固定验证 WM 奖励', `${fmt(m.eval_before, 4)} → ${fmt(m.eval_after, 4)}`, `best ${fmt(m.best_eval_reward, 4)} @ step ${m.best_eval_step} · +${((m.eval_after / m.eval_before - 1) * 100).toFixed(1)}%`, ''],
    ['闭环比成功率', `${fmtPct(base.success_rate)} → ${fmtPct(rl.success_rate)}`, `base ${base.successes}/${base.episodes} · zero-init ${zero.successes}/${zero.episodes} · RL final ${rl.successes}/${rl.episodes} · RL best ${best.successes}/${best.episodes}`, 'color:#fecaca'],
    ['GPU 吞吐优化', `${(D.perf.configs[1].step_sec / D.perf.configs[2].step_sec).toFixed(2)}×`, `step ${D.perf.configs[1].step_sec}→${D.perf.configs[2].step_sec}s · sample 2.46× · util P90 70.8→80.6%`, ''],
  ];
  $('#heroKpis').innerHTML = cards.map(([k, v, n, style]) => `<div class="kpi-card"><span class="k">${esc(k)}</span><span class="v small" style="${style}">${esc(v)}</span><span class="note">${esc(n)}</span></div>`).join('');
}

function buildWarn() {
  const cl = D.closed_loop; const base = cl[0], zero = cl[1], rl = cl[2], best = cl[3];
  $('#warnBanner').innerHTML = `<b>⚠️ 关键结论（负结果，先看这里）</b>：训练链路和 GPU 优化都完成了（10,000/10,000 步，WM 验证奖励 <b>${fmt(D.meta.eval_before, 4)} → ${fmt(D.meta.eval_after, 4)}</b>，best <b>${fmt(D.meta.best_eval_reward, 4)} @ step ${D.meta.best_eval_step}</b>），但 held-out 闭环成功率从 base 的 <b>${base.successes}/${base.episodes} (${fmtPct(base.success_rate)})</b> 掉到 RL final <b>${rl.successes}/${rl.episodes} (${fmtPct(rl.success_rate)})</b>、RL best <b>${best.successes}/${best.episodes} (${fmtPct(best.success_rate)})</b>。Zero-init LoRA 对照 <b>${zero.successes}/${zero.episodes} (${fmtPct(zero.success_rate)})</b> 与 base 同量级，排除 adapter 加载/serving 故障 → <b>世界模型 progress reward 被 reward hacking / 与真实闭环成功错位</b>，不能把 WM 奖励提升当作策略变好。`;
}

function buildMethod() {
  // prompt galleries
  const train = D.prompts.filter((p) => p.split === 'train').sort((a, b) => a.index - b.index);
  const ev = D.prompts.filter((p) => p.split === 'eval').sort((a, b) => a.index - b.index);
  const cardHtml = (p) => `<div class="prompt-card" title="${esc(`init ${p.init_state_index} · step ${p.step} · ${p.demo_key}`)}"><img src="${p.image}" alt="train prompt ${p.index}" loading="lazy"><div class="cap"><b>init ${p.init_state_index}</b> · step ${p.step}</div></div>`;
  $('#promptGridTrain').innerHTML = train.map(cardHtml).join('');
  $('#promptGridEval').innerHTML = ev.map(cardHtml).join('');
  const m = D.meta, opt = m.optimization, lo = m.lora, g = m.grpo, s = m.sampling, rw = m.reward;
  const rows = [
    ['策略模型', `${m.policy_class}（${m.param_count.toLocaleString()} 参数，base 冻结）`],
    ['base 权重', m.checkpoint],
    ['任务配置', m.task_config],
    ['动作空间', `AR-only · action_dim=${27} / proprio_dim=${27} / obs_size=1 / predict_cot=false；约束 active keys=${JSON.stringify(s.constrain_action_keys || [])}（固定 18 tokens = 2 marker + 16 code）`],
    ['LoRA', `rank=${m.lora_rank} / alpha=${m.lora_alpha} / dropout=0 / ${lo.n_adapters} 个模块 / ${lo.lora_param_count.toLocaleString()} 参数；bf16 权重；adapter ${m.lora_state_keys} keys finite（verified=${m.adapter_verified}）`],
    ['训练提示 / 验证提示', `train init states ${JSON.stringify(rw.prompt_init_state_indices)} × steps ${Array.from(new Set(rw.prompt_steps)).sort((a,b)=>a-b).join('/')} = ${m.prompt_meta.n_prompts} 个；eval init states ${JSON.stringify(rw.eval_init_state_indices)} = ${m.prompt_meta.n_eval_prompts} 个`],
    ['采样 / 候选', `每家 prompt G=${g_group()}；temperature=${s.temperature}，top_k=${s.top_k}，top_p=${s.top_p}；32 步 AR chunk，世界模型只看前 action_len=${rw.action_len} 步 7D OSC`],
    ['奖励', `冻结 task9 v3.3 best@23k（p(ẑ₁₀)−p(z₀)）；actor=${rw.vjepa_checkpoint.split('/').pop()} + ${rw.world_model_checkpoint.split('/').pop()}；WM load_info=${JSON.stringify(m.wm_load_info)}`],
    ['优化器 / 学习率', `AdamW lr=${m.optimizer.lr}（${m.optimizer.lr_schedule}，min ratio=${m.optimizer.min_lr_ratio}），weight_decay=${m.optimizer.weight_decay}，betas=${JSON.stringify(m.optimizer.betas)}，grad clip=${m.grpo.max_grad_norm}`],
    ['GRPO', `clip_ratio=${g.clip_ratio}，loss_agg=${g.loss_agg}，kl_type=${g.kl_type}，adaptive_kl=${g.adaptive_kl}，target=${g.kl_target}，beta: init ${g.kl_beta} / clamp [${g.kl_beta_min}, ${g.kl_beta_max}] / gain ${g.kl_adapt_gain}；旧策略 old_logp=detach(current)`],
    ['性能优化开关', `cache_prompt_embeds=${opt.cache_prompt_embeds}，reuse_current_as_old=${opt.reuse_current_as_old}，disable_vlm_checkpointing=${opt.disable_vlm_checkpointing}，gc_freeze=${opt.gc_freeze}，bf16 权重常驻`],
    ['训练时长与勾选', `max_steps=${m.max_steps}，save_every=2000，eval_every=1000，seed=7；实际 ${m.steps} 步 / ${m.elapsed_sec.toFixed(0)} s / 峰值 ${m.peak_gpu.toFixed(2)} GB`],
  ];
  $('#methodConfig').innerHTML = rows.map(([k, v]) => `<div class="k">${esc(k)}</div><div class="v">${esc(v)}</div>`).join('');
}
function g_group() { return (D.meta.run && D.meta.run.group_size) || 8; }

/* ---------------- curves ---------------- */
function renderCurves() {
  const t = D.train, n = t.reward_mean.length;
  const x = seq(1, n, n);
  const ev = D.eval_points;
  $('#curveSummary').innerHTML = summaryCards([
    ['完成步数', `${n.toLocaleString()} / 10000`, `valid=1/1 全程`],
    ['平均步时', `${D.meta.avg_step_sec} s`, `peak ${D.meta.peak_gpu.toFixed(2)} GB`],
    ['验证 WM 奖励', `${fmt(D.meta.eval_before, 4)} → ${fmt(D.meta.eval_after, 4)}`, `+${((D.meta.eval_after / D.meta.eval_before - 1) * 100).toFixed(1)}%`],
    ['最佳验证', `${fmt(D.meta.best_eval_reward, 4)}`, `step ${D.meta.best_eval_step}`],
    ['最终 KL / β', `${fmt(t.kl_mean[n - 1], 4)} / ${fmt(t.kl_beta[n - 1], 3)}`, `target ${D.meta.grpo.kl_target}`],
    ['最终梯度', fmt(t.grad_norm[n - 1], 3), `lr ${Number(t.lr[n - 1]).toExponential(2)}`],
  ]);
  plot('chartReward', [
    { type: 'scatter', mode: 'lines', x, y: rolling(t.reward_mean, 100), name: '训练 WM reward（滚动 100）', line: { color: '#2563eb', width: 1.8 }, hovertemplate: 'step %{x}<br>train rolling %{y:.4f}<extra></extra>' },
    { type: 'scatter', mode: 'lines+markers', x: ev.map((p) => p.step), y: ev.map((p) => p.mean_reward), name: '固定验证提示 WM 奖励', line: { color: '#059669', width: 2 }, marker: { size: 5, color: '#059669' }, hovertemplate: 'step %{x}<br>val %{y:.5f}<extra></extra>' },
  ], baseLayout({ height: 350, xTitle: 'GRPO optimizer step', yTitle: 'WM reward', hovermode: 'x unified', yaxis: { range: [0.03, 0.21] } }));
  const betaLine = { type: 'scatter', mode: 'lines', x, y: rolling(t.kl_beta, 50), name: 'adaptive β（右轴）', yaxis: 'y2', line: { color: '#7c3aed', width: 1.5, dash: 'dash' }, hovertemplate: 'step %{x}<br>β %{y:.3f}<extra></extra>' };
  plot('chartKL', [
    { type: 'scatter', mode: 'lines', x, y: rolling(t.kl_mean, 100), name: 'KL(k3) 滚动 100', line: { color: '#dc2626', width: 1.7 }, hovertemplate: 'step %{x}<br>KL %{y:.4f}<extra></extra>' },
    { type: 'scatter', mode: 'lines', x, y: rolling(t.approx_kl_mean, 100), name: 'approx KL 滚动 100', line: { color: '#f59e0b', width: 1.2 }, hovertemplate: 'step %{x}<br>approx KL %{y:.4f}<extra></extra>' },
    betaLine,
  ], baseLayout({ height: 300, xTitle: 'GRPO step', yTitle: 'KL', y2: { title: 'β', extra: { range: [0, 5.2] } }, shapes: [{ type: 'line', xref: 'x', yref: 'y', x0: 1, x1: n, y0: 0.05, y1: 0.05, line: { color: '#64748b', width: 1, dash: 'dot' } }] }));
  plot('chartGradLr', [
    { type: 'scatter', mode: 'lines', x, y: rolling(t.grad_norm, 100), name: 'grad_norm 滚动 100', line: { color: '#0891b2', width: 1.7 }, hovertemplate: 'step %{x}<br>grad %{y:.3f}<extra></extra>' },
    { type: 'scatter', mode: 'lines', x, y: t.lr, name: 'lr（右轴）', yaxis: 'y2', line: { color: '#16a34a', width: 1.5, dash: 'dash' }, hovertemplate: 'step %{x}<br>lr %{y:.2e}<extra></extra>' },
  ], baseLayout({ height: 300, xTitle: 'GRPO step', yTitle: 'grad_norm（clip 前）', y2: { title: 'lr', extra: { tickformat: '.1e' } } }));
  renderExplorer(state.step);
  renderValTable();
}
function summaryCards(items) { return items.map(([k, v, n]) => `<div class="summary-card"><span class="k">${esc(k)}</span><span class="v" title="${esc(v)}">${esc(v)}</span><span class="n">${esc(n || '')}</span></div>`).join(''); }

function bindExplorer() {
  const slider = $('#stepSlider'), num = $('#stepNumber');
  const onChange = (v) => { const s = Math.min(10000, Math.max(1, Math.round(Number(v) || 1))); state.step = s; slider.value = String(s); num.value = String(s); if (state.initialized.curves) renderExplorer(s); };
  slider.addEventListener('input', () => onChange(slider.value));
  num.addEventListener('input', () => { const v = Number(num.value); if (Number.isFinite(v) && v >= 1 && v <= 10000) onChange(v); });
}
function renderExplorer(step) {
  const t = D.train, i = step - 1;
  $('#stepTitleNum').textContent = String(step);
  const pid = t.prompt_id[i]; const p = D.prompts.find((x) => x.split === 'train' && x.index === pid) || D.prompts[0];
  $('#explorerImg').src = p.image;
  $('#explorerCaption').innerHTML = `<b>训练提示 #${pid}</b> · init ${p.init_state_index} · demo step ${p.step}<br><span style="color:#64748b">${esc(p.demo_key)} · 当前帧 + state7 送入 G0.5 / 世界模型</span>`;
  $('#explorerMetrics').innerHTML = [
    ['reward mean', fmt(t.reward_mean[i], 4)],
    ['reward std', fmt(t.reward_std[i], 4)],
    ['p0 mean', fmt(t.p0_mean[i], 4)],
    ['p1 mean', fmt(t.p1_mean[i], 4)],
    ['KL(k3)', fmt(t.kl_mean[i], 4)],
    ['kl_beta', fmt(t.kl_beta[i], 3)],
    ['grad_norm', fmt(t.grad_norm[i], 2)],
    ['lr', Number(t.lr[i]).toExponential(2)],
    ['policy_loss', fmt(t.policy_loss_mean[i], 4)],
    ['step_sec', `${fmt(t.step_sec[i], 2)} s`],
  ].map(([k, v]) => `<div><span class="k">${esc(k)}</span><span class="v">${esc(v)}</span></div>`).join('');
  const rewards = t.rewards[i], adv = t.advantages[i];
  $('#stepReadout').innerHTML = `<b>step ${step}</b>：prompt #${pid}（init ${p.init_state_index}, demo step ${p.step}）采样 <b>G=${rewards.length}</b> 条候选；WM 奖励 = p1 − p0（同提示 p0 相同）。该步 <b>KL=${fmt(t.kl_mean[i], 4)}</b>、β=${fmt(t.kl_beta[i], 3)}、grad=${fmt(t.grad_norm[i], 2)}、loss=${fmt(t.loss_mean[i], 4)}；耗时分解 sample=${fmt(t.t_sample_sum[i], 3)}s / TF=${fmt(t.t_tf_current_sum[i] + t.t_tf_ref_sum[i], 3)}s / backward=${fmt(t.t_backward_sum[i], 3)}s。`;
  const x8 = seq(1, rewards.length, rewards.length).map(String);
  const colors = rewards.map((v) => v >= t.reward_mean[i] ? '#2563eb' : '#94a3b8');
  plot('chartCandReward', [
    { type: 'bar', x: x8, y: rewards, name: 'R_i', marker: { color: colors }, text: rewards.map((v) => fmt(v, 3)), textposition: 'outside', textfont: { size: 9 }, hovertemplate: '候选 %{x}<br>WM 奖励 R=%{y:.5f}<extra></extra>' },
  ], baseLayout({ height: 280, xTitle: '候选轨迹 i（G=8）', yTitle: 'WM reward R_i = p1 − p0', legend: false, margin: { l: 52, r: 18, t: 26, b: 40 }, shapes: [{ type: 'line', xref: 'x', yref: 'y', x0: 0.5, x1: rewards.length + 0.5, y0: t.reward_mean[i], y1: t.reward_mean[i], line: { color: '#0f172a', width: 1.2, dash: 'dash' } }] }));
  const advColors = adv.map((v) => v >= 0 ? '#2563eb' : '#dc2626');
  plot('chartCandAdv', [
    { type: 'bar', x: x8, y: adv, name: 'A_i', marker: { color: advColors }, text: adv.map((v) => fmt(v, 2)), textposition: 'outside', textfont: { size: 9 }, hovertemplate: '候选 %{x}<br>advantage A=%{y:.4f}<extra></extra>' },
  ], baseLayout({ height: 280, xTitle: '候选轨迹 i（G=8）', yTitle: '组内相对优势 A_i', legend: false, margin: { l: 52, r: 18, t: 26, b: 40 }, shapes: [{ type: 'line', xref: 'x', yref: 'y', x0: 0.5, x1: rewards.length + 0.5, y0: 0, y1: 0, line: { color: '#0f172a', width: 1.2 } }] }));
}
function renderValTable() {
  const pts = D.eval_points; const b = pts[0];
  $('#valTable').innerHTML = `<thead><tr><th>step</th><th>mean_reward</th><th>mean_group_std</th><th>相对 before</th><th>说明</th></tr></thead><tbody>${pts.map((p, i) => `<tr><td><b>${p.step}</b>${i === 0 ? ' (before)' : ''}</td><td>${fmt(p.mean_reward, 6)}</td><td>${fmt(p.mean_group_std, 6)}</td><td style="color:${p.mean_reward >= b.mean_reward ? '#047857' : '#b91c1c'}">${p.step === 0 ? '—' : (p.mean_reward >= b.mean_reward ? '+' : '') + (p.mean_reward - b.mean_reward).toFixed(6)}</td><td>${i === 0 ? '训练前基线' : (p.mean_reward === D.meta.best_eval_reward ? '最佳 WM 验证（保存 lora_best）' : (p.step === 10000 ? '训练结束最终 eval_after' : '周期评测'))}</td></tr>`).join('')}</tbody>`;
}

/* ---------------- GPU ---------------- */
function renderGpu() {
  const cf = D.perf.configs; const B = cf[1], C = cf[2];
  $('#gpuSummary').innerHTML = summaryCards([
    ['步时 step', `${B.step_sec} → ${C.step_sec} s`, `${(B.step_sec / C.step_sec).toFixed(2)}× 更快`],
    ['采样解码', `${B.sample_sec} → ${C.sample_sec} s`, `${(B.sample_sec / C.sample_sec).toFixed(2)}×`],
    ['GPU util mean', `${B.gpu_util_mean}% → ${C.gpu_util_mean}%`, `+${(C.gpu_util_mean - B.gpu_util_mean).toFixed(1)} pp`],
    ['GPU util P90', `${B.gpu_util_p90}% → ${C.gpu_util_p90}%`, `+${(C.gpu_util_p90 - B.gpu_util_p90).toFixed(1)} pp`],
    ['平均功率', `${B.power_w} → ${C.power_w} W`, `+${((C.power_w / B.power_w - 1) * 100).toFixed(1)}%`],
    ['峰值显存', `${B.peak_gb} → ${C.peak_gb} GB`, `相对 fp32 A ${cf[0].peak_gb} GB −${((1 - C.peak_gb / cf[0].peak_gb) * 100).toFixed(1)}%`],
  ]);
  const names = cf.map((c) => c.name);
  plot('chartPerfTimes', [
    { type: 'bar', x: names, y: cf.map((c) => c.step_sec), name: 'step (s)', marker: { color: '#2563eb' }, text: cf.map((c) => c.step_sec.toFixed(3)), textposition: 'outside', textfont: { size: 9 }, hovertemplate: '%{x}<br>step %{y:.3f}s<extra></extra>' },
    { type: 'bar', x: names, y: cf.map((c) => c.sample_sec), name: 'sample decode (s)', marker: { color: '#93c5fd' }, text: cf.map((c) => c.sample_sec.toFixed(3)), textposition: 'outside', textfont: { size: 9 }, hovertemplate: '%{x}<br>sample %{y:.3f}s<extra></extra>' },
  ], baseLayout({ height: 320, yTitle: 'seconds', xTitle: '配置', yaxis: { range: [0, 2.2] }, extra: {} }));
  plot('chartPerfGpu', [
    { type: 'bar', x: ['B. bf16 无约束', 'C. bf16 + 约束语法'], y: [B.gpu_util_mean, C.gpu_util_mean], name: 'GPU util mean (%)', marker: { color: '#60a5fa' }, text: [`${B.gpu_util_mean}%`, `${C.gpu_util_mean}%`], textposition: 'outside', textfont: { size: 9 } },
    { type: 'bar', x: ['B. bf16 无约束', 'C. bf16 + 约束语法'], y: [B.gpu_util_p90, C.gpu_util_p90], name: 'GPU util P90 (%)', marker: { color: '#2563eb' }, text: [`${B.gpu_util_p90}%`, `${C.gpu_util_p90}%`], textposition: 'outside', textfont: { size: 9 } },
    { type: 'scatter', mode: 'lines+markers', x: ['B. bf16 无约束', 'C. bf16 + 约束语法'], y: [B.power_w, C.power_w], name: '功率 (W, 右轴)', yaxis: 'y2', line: { color: '#ea580c', width: 2 }, marker: { size: 7, color: '#ea580c' }, hovertemplate: '%{x}<br>power %{y:.1f}W<extra></extra>' },
  ], baseLayout({ height: 320, yTitle: 'GPU-Util (%)', yaxis: { range: [0, 100] }, y2: { title: 'mean power (W)', extra: { range: [0, 320] } }, extra: { barmode: 'group' } }));
  plot('chartPerfMem', [
    { type: 'bar', x: names, y: cf.map((c) => c.peak_gb), name: 'peak allocated GB', marker: { color: ['#94a3b8', '#60a5fa', '#2563eb'] }, text: cf.map((c) => `${c.peak_gb.toFixed(2)} GB`), textposition: 'outside', textfont: { size: 9 }, hovertemplate: '%{x}<br>peak %{y:.2f} GB<extra></extra>' },
  ], baseLayout({ height: 320, yTitle: 'peak allocated (GB)', yaxis: { range: [0, 30] }, legend: false }));
  const keys = [['t_prefill_sum', 'prefill'], ['t_sample_sum', 'sample decode'], ['t_decode_sum', 'decode_ar'], ['t_wm_sum', 'WM reward'], ['t_tf_current_sum', 'TF current'], ['t_tf_ref_sum', 'TF ref'], ['t_backward_sum', 'backward'], ['t_opt', 'optimizer']];
  const baseMean = D.perf.perf_base.mean, optMean = D.perf.perf_opt.mean;
  plot('chartPerfStages', [
    { type: 'bar', orientation: 'h', y: keys.map((k) => k[1]), x: keys.map((k) => baseMean[k[0]] || 0), name: 'baseline（bf16 无约束）', marker: { color: '#94a3b8' }, text: keys.map((k) => fmt(baseMean[k[0]], 3)), textposition: 'outside', textfont: { size: 8 }, hovertemplate: '%{y}<br>base %{x:.4f}s<extra></extra>' },
    { type: 'bar', orientation: 'h', y: keys.map((k) => k[1]), x: keys.map((k) => optMean[k[0]] || 0), name: 'optimized（约束+gc）', marker: { color: '#2563eb' }, text: keys.map((k) => fmt(optMean[k[0]], 3)), textposition: 'outside', textfont: { size: 8 }, hovertemplate: '%{y}<br>opt %{x:.4f}s<extra></extra>' },
  ], baseLayout({ height: 330, xTitle: 'seconds / step（稳态均值）', yTitle: '', yaxis: { autorange: 'reversed' }, extra: { barmode: 'group' } }));
  $('#perfTable').innerHTML = `<thead><tr><th>配置</th><th>step (s)</th><th>sample (s)</th><th>GPU util mean</th><th>GPU util P90</th><th>power (W)</th><th>peak mem (GB)</th></tr></thead><tbody>${cf.map((c) => `<tr><td><b>${esc(c.name)}</b></td><td>${c.step_sec}</td><td>${c.sample_sec}</td><td>${c.gpu_util_mean === null ? '—' : c.gpu_util_mean + '%'}</td><td>${c.gpu_util_p90 === null ? '—' : c.gpu_util_p90 + '%'}</td><td>${c.power_w === null ? '—' : c.power_w}</td><td>${c.peak_gb}</td></tr>`).join('')}</tbody>`;
  const measures = [
    '<b>bf16 权重常驻</b>（task config `model_weights_to_bf16: true`）：消除 autocast 内每层重复 cast；显存 26.10→16.24 GB，step 1.88→1.525s。',
    '<b>LIBERO right_control 约束动作语法</b>：强制 `<right_control_0/1>` + 8 codes ×2，总序列 36–39→18 tokens；sample 1.141→0.463s（2.46×），step 1.525→0.82s（1.86×）。',
    '<b>GC freeze</b> + 已有 <b>cached prompt embedding / prefill / TF</b>、<b>old_logp=detach(current)</b>、关闭 VLM checkpointing：降低 CPU/显存开销并保持单次 on-policy 语义。',
    '<b>分阶段计时 + optional torch profiler trace</b>（`GRPO_PROFILE=1`）；稳态 nvidia-smi 0.2s 采样验证优化前后同窗口。',
    '<b>训练/服务同语法</b>：`G05Policy.generate_action` 也走 constraint greedy，闭环 server 加载同一 task config。',
  ];
  $('#optMeasures').innerHTML = measures.map((x) => `<li>${x}</li>`).join('');
  $('#optNegative').innerHTML = D.perf.notes.negative.map((x) => `<li>${esc(x)}</li>`).join('');
}

/* ---------------- closed loop ---------------- */
function renderClosed() {
  const cl = D.closed_loop; const base = cl[0], zero = cl[1], rl = cl[2], best = cl[3];
  $('#closedSummary').innerHTML = summaryCards([
    ['Base G0.5', `${base.successes}/${base.episodes}`, `${fmtPct(base.success_rate)} · 成功均值 ${fmt(base.mean_steps_success, 1)} 步`],
    ['Zero-init LoRA 对照', `${zero.successes}/${zero.episodes}`, `${fmtPct(zero.success_rate)} · 排除 serving 故障`],
    ['RL final（step 10k）', `${rl.successes}/${rl.episodes}`, `${fmtPct(rl.success_rate)} · 平均 ${fmt(rl.mean_steps_all, 1)} 步`],
    ['RL best（WM best@1k）', `${best.successes}/${best.episodes}`, `${fmtPct(best.success_rate)} · 全部跑满 310 步`],
    ['平均 trial 步数', `${fmt(base.mean_steps_all, 1)} → ${fmt(rl.mean_steps_all, 1)}`, `失败=310 步；+${((rl.mean_steps_all / base.mean_steps_all - 1) * 100).toFixed(1)}%`],
    ['WM 奖励 vs 闭环', `${fmt(D.meta.eval_before, 4)} → ${fmt(D.meta.eval_after, 4)}`, `WM +104.6% · 闭环成功率 −75 pp`],
  ]);
  $('#closedVerdict').innerHTML = `<b>结论：负结果（策略被弱世界模型奖励带偏）</b>。在相同 held-out init 20–39 上，未微调 base 本来能完成 <b>16/20 (80%)</b>；zero-init LoRA 对照（B=0，相同加载与推理路径）为 <b>17/20 (85%)</b>，与 base 同量级，排除 adapter 加载/serving 故障；但经过 WM 奖励 GRPO 训练后，final 只剩 <b>1/20 (5%)</b>，WM 最佳 checkpoint 甚至 <b>0/20</b>。与此同时，固定验证提示的 WM 奖励从 0.0687 升到 0.1405（best 0.1914@1k）——说明该 task9 世界模型的 progress 奖励被 reward hacking / 与真实任务成功错位。`;
  plot('chartClRate', [
    { type: 'bar', x: cl.map((c) => c.label), y: cl.map((c) => c.success_rate * 100), marker: { color: cl.map((c) => c.color) }, text: cl.map((c) => `${c.successes}/${c.episodes}<br>${fmtPct(c.success_rate)}`), textposition: 'outside', textfont: { size: 9 }, hovertemplate: '%{x}<br>success %{y:.1f}%<extra></extra>' },
  ], baseLayout({ height: 320, yTitle: 'success rate (%)', yaxis: { range: [0, 112] }, xaxis: { tickangle: -12 }, legend: false }));
  plot('chartClSteps', [
    { type: 'bar', x: cl.map((c) => c.label), y: cl.map((c) => c.mean_steps_success), name: '平均成功步数', marker: { color: cl.map((c) => c.color) }, text: cl.map((c) => c.mean_steps_success === null ? '—' : fmt(c.mean_steps_success, 1)), textposition: 'outside', textfont: { size: 9 }, hovertemplate: '%{x}<br>成功步数 %{y:.1f}<extra></extra>' },
    { type: 'bar', x: cl.map((c) => c.label), y: cl.map((c) => c.mean_steps_all), name: '平均全部 trial 步数（失败=310）', marker: { color: '#cbd5e1' }, text: cl.map((c) => c.mean_steps_all === null ? '—' : fmt(c.mean_steps_all, 1)), textposition: 'outside', textfont: { size: 9 }, hovertemplate: '%{x}<br>全部 trial 均值 %{y:.1f}<extra></extra>' },
  ], baseLayout({ height: 320, yTitle: '环境步数', yaxis: { range: [0, 380] }, xaxis: { tickangle: -12 }, extra: { barmode: 'group' } }));
  const xs = seq(20, 39, 20);
  const traces = cl.map((c) => {
    const byInit = new Map(c.trials.map((t) => [Number(t.init_state_index), t]));
    return {
      type: 'bar', name: c.label, x: xs,
      y: xs.map((i) => { const t = byInit.get(i); return t ? t.steps : null; }),
      customdata: xs.map((i) => { const t = byInit.get(i); return [t ? (t.success ? '成功' : '失败') : '—', t ? t.infer_calls : 0]; }),
      marker: { color: c.color },
      hovertemplate: 'init %{x}<br>%{fullData.name}<br>%{customdata[0]} · 步数 %{y} · infer %{customdata[1]}<extra></extra>',
    };
  });
  plot('chartClTrials', traces, baseLayout({ height: 390, xTitle: 'held-out init state', yTitle: '环境步数（失败=310）', yaxis: { range: [0, 345] }, xaxis: { dtick: 1 }, extra: { barmode: 'group' } }));
  // trial table
  const byModel = cl.map((c) => new Map(c.trials.map((t) => [Number(t.init_state_index), t])));
  const head = `<thead><tr><th>init state</th>${cl.map((c) => `<th>${esc(c.label)}</th>`).join('')}</tr></thead>`;
  const body = xs.map((init) => `<tr><td><b>${init}</b></td>${cl.map((c, j) => { const t = byModel[j].get(init); return `<td>${!t ? '—' : `${t.success ? '✅' : '❌'} <span style="color:${t.success ? '#047857' : '#b91c1c'}">${t.steps}</span> <span style="color:#94a3b8;font-size:10px">(${t.infer_calls} calls)</span>`}</td>`; }).join('')}</tr>`).join('');
  $('#trialTable').innerHTML = head + `<tbody>${body}</tbody>`;
  // prior AR20k comparison
  if (D.prior_ar20k && D.prior_ar20k.base && D.prior_ar20k.rl_final) {
    const b = D.prior_ar20k.base, r = D.prior_ar20k.rl_final;
    $('#priorTable').innerHTML = `<thead><tr><th>模型（AR20k 权重，非 base）</th><th>成功/总数</th><th>成功率</th><th>平均成功步数</th></tr></thead><tbody><tr><td>Base AR20k</td><td>${b.successes}/${b.episodes}</td><td>${fmtPct(b.success_rate)}</td><td>${fmt(b.mean_steps_success, 1)}</td></tr><tr><td>RL final（相同 WM 奖励 10k）</td><td>${r.successes}/${r.episodes}</td><td>${fmtPct(r.success_rate)}</td><td>${fmt(r.mean_steps_success, 1)}</td></tr><tr><td colspan="4" style="color:#475467">AR20k 起点已在该任务接近上限（官方 50/50 init states 亦 50/50=100%），RL 后 20/20 保持、成功步数 90.7→84.6（−6.7%，paired t p=0.0195）；base 则从 16/20 掉到 1/20，说明 base 的通用策略对弱 WM 奖励更脆弱。</td></tr></tbody>`;
  }
}

/* ---------------- reports ---------------- */
function renderReports() {
  const rep = D.reports || {};
  $('#reportsGrid').innerHTML = Object.entries(rep).map(([title, path]) => `<a class="resource-link" href="${path}" target="_blank" rel="noopener"><span class="t">${esc(title)}</span><span class="p">${esc(path)}</span></a>`).join('');
  const m = D.meta;
  const rows = [
    ['本次运行目录', m.run_dir],
    ['最终 adapter', m.adapter],
    ['最佳验证 adapter', m.best_adapter],
    ['闭环结果（base / zero / final / best）', '/root/workspace/GalaxeaVLA/results/task9_base_rl_closed_loop/{base_init20_20t,test_zero_20t,rl_final_init20_20t,rl_best_init20_20t}/closed_loop_summary.json'],
    ['训练配置', 'configs/grpo/libero_g05_base_ar_lora_grpo_task9_10k_4090.yaml'],
    ['base AR-only 任务配置', 'configs/task/libero_g05_base_ar_rl_bf16.yaml'],
    ['综合报告', 'docs/reports/g05-base-ar-lora-grpo-task9-10k_2026-12-29.md'],
    ['GPU 优化报告', 'docs/reports/g05-base-grpo-gpu-optimization_2026-12-29.md'],
    ['性能短跑目录', '/mnt/shared/smoke/GalaxeaVLA__g05_base_ar_grpo_perf_{base,opt}/'],
    ['生成器 / 模板', 'tools/build_g05_base_rl_viewer.py · tools/g05_base_rl_viewer_template/'],
  ];
  $('#artifactPaths').innerHTML = rows.map(([k, v]) => `<div class="k">${esc(k)}</div><div class="v"><code>${esc(v)}</code></div>`).join('');
}
