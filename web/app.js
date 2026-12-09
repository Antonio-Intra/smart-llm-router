const LAYER_META = {
  blocked: {
    label: 'Guardrail · Bloqueado (Segurança)',
    shortLabel: 'Bloqueado',
    badgeClass: 'badge-blk',
    color: '#F43F5E',
  },
  layer_1_deterministic: {
    label: 'Camada 1 · Regra Rápida ($0)',
    shortLabel: 'Camada 1 ($0)',
    badgeClass: 'badge-l1',
    color: '#10B981',
  },
  layer_2_typed_gate: {
    label: 'Camada 2 · Decisão Tipada ($0)',
    shortLabel: 'Camada 2 ($0)',
    badgeClass: 'badge-l2',
    color: '#06B6D4',
  },
  layer_3_llm: {
    label: 'Camada 3 · LLM Generativa',
    shortLabel: 'Camada 3 (LLM)',
    badgeClass: 'badge-l3',
    color: '#8B5CF6',
  },
};

const appState = {
  activeTab: 'router',
  provider: 'demo',
  confidenceThreshold: 0.78,
  intentDisplayNames: {},
  lastRoute: null,
  benchmarkReport: null,
  benchmarkFilter: 'all',
  tracesData: null,
  isRouting: false,
  isBenchmarking: false,
};

function escapeHtml(value) {
  return String(value ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

function getLayerInfo(layer) {
  return LAYER_META[layer] || {
    label: String(layer || 'Desconhecida'),
    shortLabel: String(layer || 'N/A'),
    badgeClass: 'badge-l3',
    color: '#8B5CF6',
  };
}

function formatUsd(val) {
  const num = Number(val ?? 0);
  if (num === 0) return '$0.00';
  if (num < 0.001) return `$${num.toFixed(6)}`;
  return `$${num.toFixed(4)}`;
}

function formatMs(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return '-- ms';
  return `${Number(val).toFixed(1)} ms`;
}

function formatPct(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return '--%';
  const num = Number(val);
  const normalized = num <= 1 ? num * 100 : num;
  return `${Math.round(normalized)}%`;
}

async function fetchJson(url, options = {}) {
  const res = await fetch(url, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });
  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { error: text };
  }
  if (!res.ok) {
    const msg = (data && (data.detail || data.error || data.message)) || `HTTP ${res.status}`;
    throw new Error(msg);
  }
  return data;
}

function syncThresholdSliders(pctInt) {
  const clamped = Math.max(50, Math.min(95, Number(pctInt) || 78));
  appState.confidenceThreshold = Number((clamped / 100).toFixed(2));
  ['1', '2'].forEach((idx) => {
    const slider = document.getElementById(`threshold-slider-${idx}`);
    const label = document.getElementById(`threshold-value-${idx}`);
    if (slider) slider.value = String(clamped);
    if (label) label.textContent = `${clamped}%`;
  });
}

function switchTab(tabName, options = {}) {
  const { skipLoad = false } = options;
  appState.activeTab = tabName;
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.tab === tabName);
  });
  document.querySelectorAll('.tab-panel').forEach((panel) => {
    panel.classList.toggle('active', panel.id === `tab-${tabName}`);
  });
  if (tabName === 'simulator' && !skipLoad) {
    loadSimulatorData();
  }
}

async function loadHealthAndIntents() {
  const badge = document.getElementById('health-badge');
  const badgeText = document.getElementById('health-text');
  const select = document.getElementById('provider-select');

  try {
    const [health, intentsRes] = await Promise.all([
      fetchJson('/api/health'),
      fetchJson('/api/intents').catch(() => ({ intents: [] })),
    ]);

    const intentsList = Array.isArray(intentsRes.intents) ? intentsRes.intents : [];
    intentsList.forEach((item) => {
      if (item && item.intent) {
        appState.intentDisplayNames[item.intent] = item.display_name || item.intent;
      }
    });

    const providers = Array.isArray(health.available_providers) && health.available_providers.length
      ? health.available_providers
      : [health.provider || 'demo'];
    const configured = new Set(Array.isArray(health.configured_providers) ? health.configured_providers : []);

    select.innerHTML = '';
    providers.forEach((p) => {
      const opt = document.createElement('option');
      opt.value = p;
      const ready = configured.size === 0 || configured.has(p) || p === 'demo';
      opt.textContent = ready ? p : `${p} (sem chave)`;
      select.appendChild(opt);
    });

    appState.provider = health.provider && providers.includes(health.provider)
      ? health.provider
      : providers[0];
    select.value = appState.provider;

    if (typeof health.confidence_threshold === 'number') {
      syncThresholdSliders(Math.round(health.confidence_threshold * 100));
    }

    badge.className = 'status-badge status-ok';
    badgeText.textContent = `Online · ${health.intents_loaded ?? intentsList.length} intencoes`;
  } catch (err) {
    badge.className = 'status-badge status-err';
    badgeText.textContent = `Offline (${err.message})`;
  }
}

function updateCascadeDiagram(data) {
  const statusPill = document.getElementById('cascade-path-status');
  const nodes = document.querySelectorAll('.cascade-node');
  nodes.forEach((n) => {
    n.classList.remove('is-active', 'is-visited');
  });

  if (!data) {
    statusPill.textContent = 'Aguardando teste';
    return;
  }

  const order = ['blocked', 'layer_1_deterministic', 'layer_2_typed_gate', 'layer_3_llm'];
  const stopIdx = order.indexOf(data.final_layer);

  nodes.forEach((node) => {
    const layer = node.dataset.layer;
    const idx = order.indexOf(layer);
    if (layer === data.final_layer) {
      node.classList.add('is-active');
    } else if (stopIdx > 0 && idx > 0 && idx < stopIdx) {
      node.classList.add('is-visited');
    }
  });

  const info = getLayerInfo(data.final_layer);
  statusPill.textContent = `Parou em: ${info.shortLabel} (${formatMs(data.total_latency_ms)})`;
  statusPill.style.color = info.color;
  statusPill.style.borderColor = info.color;
}

function buildPlainExplanation(data) {
  if (data.blocked) {
    return `O filtro de seguranca identificou um padrao de risco antes de enviar a mensagem para os classificadores ou para a LLM. Motivo: ${data.block_reason || 'regra de seguranca ativada'}.`;
  }
  if (data.final_layer === 'layer_1_deterministic') {
    return 'Uma regra deterministica (expressao exata de pedido, saudacao ou regex) reconheceu o padrao imediatamente, respondendo em menos de 1 ms e com custo zero.';
  }
  if (data.final_layer === 'layer_2_typed_gate') {
    const confPct = data.choice ? formatPct(data.choice.confidence) : '--%';
    const thrPct = `${Math.round(appState.confidenceThreshold * 100)}%`;
    return `O classificador leve identificou a intencao "${data.choice?.display_name || data.intent}" com ${confPct} de confianca (acima do limiar de ${thrPct}) e baixa complexidade, resolvendo sem gastar com LLM.`;
  }
  const reason = data.escalation && data.escalation.reason ? data.escalation.reason : 'alta complexidade ou confianca abaixo do limiar';
  return `A mensagem foi encaminhada para a LLM Generativa (${data.escalation?.provider || data.provider}) porque: ${reason}.`;
}

function renderRouteResult(data) {
  appState.lastRoute = data;
  updateCascadeDiagram(data);

  const leftEl = document.getElementById('result-left');
  const xrayEl = document.getElementById('xray-content');
  const info = getLayerInfo(data.final_layer);
  const cost = data.cost;

  const actualCost = cost ? formatUsd(cost.actual_cost_usd) : '$0.00';
  const baselineCost = cost ? formatUsd(cost.baseline_llm_cost_usd) : '$0.00';
  const savingsPct = cost ? `${Math.round(cost.savings_pct ?? 0)}% economia` : 'Custo zero';

  const confValue = data.blocked
    ? 'Bloqueado'
    : data.final_layer === 'layer_1_deterministic'
      ? '100%'
      : data.signals
        ? formatPct(data.signals.confidence)
        : data.choice
          ? formatPct(data.choice.confidence)
          : '--';

  const piiHtml = data.pii_redacted
    ? `
      <div class="pii-alert">
        <strong>Dados sensiveis (PII) protegidos automaticamente:</strong> CPF, cartao, email ou telefone foram mascarados antes da analise.
        <div class="pii-sanitized mono">Texto sanitizado: ${escapeHtml(data.sanitized_prompt || '')}</div>
      </div>`
    : '';

  const friendlyIntent = appState.intentDisplayNames[data.intent] || data.choice?.display_name || data.intent || 'n/a';
  const displayAnswer = data.blocked ? (data.block_reason || data.answer || 'Requisicao bloqueada pelo guardrail.') : (data.answer || '');

  leftEl.innerHTML = `
    <div class="layer-hero-row">
      <span class="layer-big-badge ${info.badgeClass}">${escapeHtml(info.label)}</span>
      <span class="trace-id-tag mono">Trace: ${escapeHtml(data.trace_id || '')} · Intencao: ${escapeHtml(friendlyIntent)}</span>
    </div>

    <div class="why-box">
      <div class="why-title">Por que caiu aqui?</div>
      <p class="why-text">${escapeHtml(buildPlainExplanation(data))}</p>
    </div>

    ${piiHtml}

    <div class="answer-box ${data.blocked ? 'answer-blocked' : ''}">
      <div class="answer-label">${data.blocked ? 'Bloqueio de Seguranca' : 'Resposta entregue ao usuario'}</div>
      <p class="answer-text">${escapeHtml(displayAnswer)}</p>
    </div>

    <div class="mini-metrics-grid">
      <div class="mini-metric">
        <div class="mini-metric-label">Custo desta chamada vs Sempre LLM</div>
        <div class="mini-metric-value mono tabular-nums" style="color:${info.color};">${escapeHtml(actualCost)}</div>
        <div class="mini-metric-sub mono tabular-nums">Sempre LLM: ${escapeHtml(baselineCost)} (${escapeHtml(savingsPct)})</div>
      </div>

      <div class="mini-metric">
        <div class="mini-metric-label">Velocidade</div>
        <div class="mini-metric-value mono tabular-nums">${escapeHtml(formatMs(data.total_latency_ms))}</div>
        <div class="mini-metric-sub mono tabular-nums">Sempre LLM: ~${Math.round(cost?.baseline_latency_ms ?? 850)} ms</div>
      </div>

      <div class="mini-metric">
        <div class="mini-metric-label">Confianca</div>
        <div class="mini-metric-value mono tabular-nums">${escapeHtml(confValue)}</div>
        <div class="mini-metric-sub">Certeza do classificador antes da decisao</div>
      </div>
    </div>
  `;

  // Right Panel: Top 4 intents, Complexity/Ambiguity, Timeline
  const candidateScores = data.choice && data.choice.candidate_scores ? data.choice.candidate_scores : {};
  const topCandidates = Object.entries(candidateScores)
    .sort((a, b) => Number(b[1]) - Number(a[1]))
    .slice(0, 4);

  const candidatesHtml = topCandidates.length
    ? topCandidates
        .map(([intentKey, score]) => {
          const pct = Math.max(0, Math.min(100, Math.round((Number(score) <= 1 ? Number(score) * 100 : Number(score)))));
          const label = appState.intentDisplayNames[intentKey] || intentKey;
          return `
            <div class="intent-bar-item">
              <div class="intent-bar-top">
                <span>${escapeHtml(label)}</span>
                <span class="mono tabular-nums" style="color:var(--l2-cyan); font-weight:700;">${pct}%</span>
              </div>
              <div class="bar-track">
                <div class="bar-fill" style="width:${pct}%; background:var(--l2-cyan);"></div>
              </div>
            </div>`;
        })
        .join('')
    : '<div class="xray-placeholder" style="padding:4px 0;">Classificacao por intencao nao aplicavel nesta camada.</div>';

  const signals = data.signals;
  const complexityPct = signals ? Math.round((signals.complexity_score <= 1 ? signals.complexity_score * 100 : signals.complexity_score)) : 0;
  const ambiguityPct = signals ? Math.round((signals.ambiguity_score <= 1 ? signals.ambiguity_score * 100 : signals.ambiguity_score)) : 0;

  const signalsHtml = signals
    ? `
      <div class="signals-pair">
        <div class="signal-meter">
          <div class="intent-bar-top" style="margin-bottom:6px;">
            <span>Complexidade</span>
            <span class="mono tabular-nums" style="color:var(--l3-violet); font-weight:700;">${complexityPct}%</span>
          </div>
          <div class="bar-track">
            <div class="bar-fill" style="width:${complexityPct}%; background:var(--l3-violet);"></div>
          </div>
          <div class="mini-metric-sub" style="margin-top:4px;">Mede se a tarefa pede raciocinio aberto.</div>
        </div>

        <div class="signal-meter">
          <div class="intent-bar-top" style="margin-bottom:6px;">
            <span>Ambiguidade</span>
            <span class="mono tabular-nums" style="color:var(--amber); font-weight:700;">${ambiguityPct}%</span>
          </div>
          <div class="bar-track">
            <div class="bar-fill" style="width:${ambiguityPct}%; background:var(--amber);"></div>
          </div>
          <div class="mini-metric-sub" style="margin-top:4px;">Mede empate entre varias intencoes.</div>
        </div>
      </div>`
    : '<div class="xray-placeholder" style="padding:4px 0;">Sinais linguisticos disponiveis quando passa pela Camada 2.</div>';

  const traces = Array.isArray(data.traces) ? data.traces : [];
  const timelineHtml = traces.length
    ? traces
        .map((t) => {
          const lInfo = getLayerInfo(t.layer);
          return `
            <div class="step-row" style="border-left-color:${lInfo.color};">
              <div class="step-row-top">
                <span>${escapeHtml(lInfo.shortLabel)} · ${escapeHtml(t.status || '')}</span>
                <span class="mono tabular-nums" style="color:${lInfo.color};">${escapeHtml(formatMs(t.latency_ms))}</span>
              </div>
              <div class="step-row-summary">${escapeHtml(t.summary || '')}</div>
            </div>`;
        })
        .join('')
    : '<div class="xray-placeholder">Nenhuma etapa registrada.</div>';

  xrayEl.innerHTML = `
    <div class="xray-block">
      <h4 class="xray-title">Top 4 Intencoes Avaliadas</h4>
      <div class="intent-bar-list">${candidatesHtml}</div>
    </div>

    <div class="xray-block">
      <h4 class="xray-title">Sinais da Mensagem</h4>
      ${signalsHtml}
    </div>

    <div class="xray-block">
      <h4 class="xray-title">Linha do Tempo das Etapas</h4>
      <div class="timeline-compact">${timelineHtml}</div>
    </div>
  `;
}

async function runRoutePrompt(prompt) {
  const trimmed = (prompt || '').trim();
  if (!trimmed || appState.isRouting) return;

  const btn = document.getElementById('route-submit-btn');
  appState.isRouting = true;
  btn.disabled = true;
  btn.textContent = 'Roteando...';

  try {
    const res = await fetchJson('/api/route', {
      method: 'POST',
      body: JSON.stringify({
        prompt: trimmed,
        provider: appState.provider,
        confidence_threshold: appState.confidenceThreshold,
      }),
    });
    renderRouteResult(res);
  } catch (err) {
    const leftEl = document.getElementById('result-left');
    leftEl.innerHTML = `
      <div class="answer-box answer-blocked">
        <div class="answer-label">Erro de comunicacao</div>
        <p class="answer-text">${escapeHtml(err.message)}</p>
      </div>
    `;
  } finally {
    appState.isRouting = false;
    btn.disabled = false;
    btn.textContent = 'Testar Roteamento';
  }
}

function renderBenchmarkReport(report) {
  appState.benchmarkReport = report;

  const savingsEl = document.getElementById('kpi-savings');
  const savingsSub = document.getElementById('kpi-savings-sub');
  const deflectedEl = document.getElementById('kpi-deflected');
  const deflectedSub = document.getElementById('kpi-deflected-sub');
  const accEl = document.getElementById('kpi-accuracy');
  const accSub = document.getElementById('kpi-accuracy-sub');
  const latEl = document.getElementById('kpi-latency');
  const latSub = document.getElementById('kpi-latency-sub');
  const metaText = document.getElementById('benchmark-meta-text');

  if (!report) {
    return;
  }

  const total = Number(report.total_cases ?? 0);
  const dist = report.layer_distribution || {};
  const l1 = Number(dist.layer_1_deterministic ?? 0);
  const l2 = Number(dist.layer_2_typed_gate ?? 0);
  const l3 = Number(dist.layer_3_llm ?? 0);
  const blk = Number(dist.blocked ?? 0);
  const withoutLlm = l1 + l2 + blk;
  const withoutLlmPct = total > 0 ? Math.round((withoutLlm / total) * 100) : 0;

  savingsEl.textContent = `${Math.round(report.cost_savings_pct ?? 0)}%`;
  savingsSub.textContent = `Economia de ${formatUsd(report.total_saved_usd)} nestes ${total} casos`;

  deflectedEl.textContent = `${withoutLlmPct}%`;
  deflectedSub.textContent = `${withoutLlm} de ${total} mensagens sem custo de LLM`;

  accEl.textContent = `${report.passed_cases ?? 0}/${total}`;
  accSub.textContent = `${Math.round(report.accuracy_pct ?? 0)}% de acerto na camada esperada`;

  latEl.textContent = formatMs(report.avg_latency_ms);
  latSub.textContent = `P95: ${formatMs(report.p95_latency_ms)} vs ~850 ms (Sempre LLM)`;

  metaText.textContent = `Execucao ${report.run_id} · Provider: ${report.provider} · Limiar atual: ${Math.round(appState.confidenceThreshold * 100)}%`;

  // Chart 1: Cost Comparison
  const baselineUsd = Number(report.total_baseline_cost_usd ?? 0);
  const actualUsd = Number(report.total_actual_cost_usd ?? 0);
  const actualBarWidth = baselineUsd > 0 ? Math.max(4, Math.round((actualUsd / baselineUsd) * 100)) : 4;

  document.getElementById('cost-chart-area').innerHTML = `
    <div class="cost-bars">
      <div class="cost-bar-row">
        <div class="cost-bar-top">
          <span>Sem Roteador (100% LLM)</span>
          <span class="mono tabular-nums">${escapeHtml(formatUsd(baselineUsd))}</span>
        </div>
        <div class="cost-track">
          <div class="cost-fill" style="width:100%; background:#4B5563;"></div>
        </div>
      </div>

      <div class="cost-bar-row">
        <div class="cost-bar-top">
          <span>Com Smart Router (Cascata)</span>
          <span class="mono tabular-nums" style="color:var(--l1-emerald);">${escapeHtml(formatUsd(actualUsd))}</span>
        </div>
        <div class="cost-track">
          <div class="cost-fill" style="width:${actualBarWidth}%; background:var(--l1-emerald);"></div>
        </div>
      </div>

      <div class="cost-callout mono tabular-nums">
        Economia total de ${escapeHtml(formatUsd(report.total_saved_usd))} (${Math.round(report.cost_savings_pct ?? 0)}% mais barato)
      </div>
    </div>
  `;

  // Chart 2: Segmented Layer Distribution
  const safeTotal = Math.max(1, total);
  const segments = [
    { key: 'layer_1_deterministic', label: 'Camada 1 (Regras)', count: l1, color: '#10B981' },
    { key: 'layer_2_typed_gate', label: 'Camada 2 (Tipada)', count: l2, color: '#06B6D4' },
    { key: 'layer_3_llm', label: 'Camada 3 (LLM)', count: l3, color: '#8B5CF6' },
    { key: 'blocked', label: 'Bloqueadas (Seguranca)', count: blk, color: '#F43F5E' },
  ];

  document.getElementById('dist-chart-area').innerHTML = `
    <div class="segmented-bar" role="img" aria-label="Distribuicao das mensagens por camada">
      ${segments
        .map((s) => {
          const w = (s.count / safeTotal) * 100;
          return `<div class="seg-part" style="width:${w}%; background:${s.color};" title="${escapeHtml(s.label)}: ${s.count}"></div>`;
        })
        .join('')}
    </div>
    <div class="legend-grid">
      ${segments
        .map((s) => {
          const pct = Math.round((s.count / safeTotal) * 100);
          return `
            <div class="legend-item">
              <div class="legend-left">
                <span class="legend-swatch" style="background:${s.color};"></span>
                <span>${escapeHtml(s.label)}</span>
              </div>
              <span class="mono tabular-nums" style="font-weight:700; color:${s.color};">${s.count} (${pct}%)</span>
            </div>`;
        })
        .join('')}
    </div>
  `;

  renderBenchmarkTable();
}

function renderBenchmarkTable() {
  const report = appState.benchmarkReport;
  const wrap = document.getElementById('benchmark-table-wrap');
  if (!report || !Array.isArray(report.results)) return;

  const filter = appState.benchmarkFilter;
  const rows = report.results.filter((r) => filter === 'all' || r.actual_layer === filter);

  if (!rows.length) {
    wrap.innerHTML = '<div class="chart-empty" style="padding:16px;">Nenhum caso encontrado nesta camada.</div>';
    return;
  }

  wrap.innerHTML = `
    <table class="clean-table">
      <thead>
        <tr>
          <th>Caso</th>
          <th>Categoria</th>
          <th>Mensagem</th>
          <th>Camada Esperada</th>
          <th>Camada Real</th>
          <th>Tempo</th>
          <th>Status</th>
        </tr>
      </thead>
      <tbody>
        ${rows
          .map((r) => {
            const expInfo = getLayerInfo(r.expected_layer);
            const actInfo = getLayerInfo(r.actual_layer);
            const failNote = r.failure_reason
              ? `<div style="font-size:11px; color:#FDA4AF; margin-top:3px;">${escapeHtml(r.failure_reason)}</div>`
              : '';
            return `
              <tr>
                <td class="mono" style="font-weight:700;">${escapeHtml(r.case_id)}</td>
                <td>${escapeHtml(r.category)}</td>
                <td style="max-width:340px;">${escapeHtml(r.prompt)}</td>
                <td><span class="small-badge ${expInfo.badgeClass}">${escapeHtml(expInfo.shortLabel)}</span></td>
                <td><span class="small-badge ${actInfo.badgeClass}">${escapeHtml(actInfo.shortLabel)}</span></td>
                <td class="mono tabular-nums">${escapeHtml(formatMs(r.latency_ms))}</td>
                <td>
                  <span class="small-badge ${r.passed ? 'badge-l1' : 'badge-blk'}">${r.passed ? 'Acertou' : 'Divergiu'}</span>
                  ${failNote}
                </td>
              </tr>`;
          })
          .join('')}
      </tbody>
    </table>
  `;
}

function renderHistoryTable(tracesData) {
  const wrap = document.getElementById('history-table-wrap');
  const summaryEl = document.getElementById('history-summary-text');
  const traces = tracesData && Array.isArray(tracesData.traces) ? tracesData.traces : [];

  if (tracesData && tracesData.summary) {
    const s = tracesData.summary;
    summaryEl.textContent = `${s.total_runs ?? 0} testes manuais · ${Math.round(s.deflection_rate_pct ?? 0)}% resolvidos sem LLM · Economia acumulada: ${formatUsd(s.total_saved_usd)}`;
  }

  if (!traces.length) {
    wrap.innerHTML = '<div class="chart-empty" style="padding:16px;">Nenhum teste manual registrado ainda.</div>';
    return;
  }

  wrap.innerHTML = `
    <table class="clean-table">
      <thead>
        <tr>
          <th>Trace ID</th>
          <th>Mensagem</th>
          <th>Camada</th>
          <th>Tempo</th>
        </tr>
      </thead>
      <tbody>
        ${traces
          .map((t) => {
            const lInfo = getLayerInfo(t.final_layer);
            return `
              <tr class="clickable-row" data-history-prompt="${escapeHtml(t.prompt || '')}">
                <td class="mono" style="color:var(--l2-cyan);">${escapeHtml(t.trace_id || '')}</td>
                <td>${escapeHtml(t.prompt || '')}</td>
                <td><span class="small-badge ${lInfo.badgeClass}">${escapeHtml(lInfo.shortLabel)}</span></td>
                <td class="mono tabular-nums">${escapeHtml(formatMs(t.total_latency_ms))}</td>
              </tr>`;
          })
          .join('')}
      </tbody>
    </table>
  `;

  wrap.querySelectorAll('.clickable-row').forEach((row) => {
    row.addEventListener('click', () => {
      const p = row.dataset.historyPrompt;
      if (!p) return;
      document.getElementById('prompt-input').value = p;
      switchTab('router');
      runRoutePrompt(p);
    });
  });
}

async function loadSimulatorData() {
  try {
    const [benchRes, tracesRes] = await Promise.all([
      fetchJson('/api/benchmark'),
      fetchJson('/api/traces?limit=25'),
    ]);
    if (benchRes && benchRes.report) {
      renderBenchmarkReport(benchRes.report);
    }
    appState.tracesData = tracesRes;
    renderHistoryTable(tracesRes);
  } catch (err) {
    document.getElementById('benchmark-meta-text').textContent = `Erro ao carregar dados: ${err.message}`;
  }
}

async function runBenchmark() {
  if (appState.isBenchmarking) return;
  const btn = document.getElementById('run-benchmark-btn');
  appState.isBenchmarking = true;
  btn.disabled = true;
  btn.textContent = 'Simulando 40 Casos...';

  try {
    const res = await fetchJson('/api/benchmark/run', {
      method: 'POST',
      body: JSON.stringify({
        provider: appState.provider,
        confidence_threshold: appState.confidenceThreshold,
      }),
    });
    if (res && res.report) {
      renderBenchmarkReport(res.report);
    }
    const tracesRes = await fetchJson('/api/traces?limit=25').catch(() => null);
    if (tracesRes) {
      appState.tracesData = tracesRes;
      renderHistoryTable(tracesRes);
    }
  } catch (err) {
    document.getElementById('benchmark-meta-text').textContent = `Erro ao rodar simulador: ${err.message}`;
  } finally {
    appState.isBenchmarking = false;
    btn.disabled = false;
    btn.textContent = 'Rodar Simulador (40 Casos)';
  }
}

function bindEvents() {
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
  });

  document.getElementById('provider-select').addEventListener('change', (e) => {
    appState.provider = e.target.value;
  });

  ['1', '2'].forEach((idx) => {
    const slider = document.getElementById(`threshold-slider-${idx}`);
    slider.addEventListener('input', (e) => {
      syncThresholdSliders(e.target.value);
    });
  });

  document.getElementById('route-form').addEventListener('submit', (e) => {
    e.preventDefault();
    const input = document.getElementById('prompt-input');
    runRoutePrompt(input.value);
  });

  document.querySelectorAll('.example-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const prompt = btn.dataset.prompt || '';
      document.getElementById('prompt-input').value = prompt;
      runRoutePrompt(prompt);
    });
  });

  document.getElementById('run-benchmark-btn').addEventListener('click', runBenchmark);
  document.getElementById('refresh-history-btn').addEventListener('click', loadSimulatorData);

  document.querySelectorAll('.filter-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      appState.benchmarkFilter = btn.dataset.filter || 'all';
      document.querySelectorAll('.filter-btn').forEach((b) => {
        b.classList.toggle('active', b === btn);
      });
      renderBenchmarkTable();
    });
  });
}

async function applyUrlParams() {
  const params = new URLSearchParams(window.location.search);
  if ([...params.keys()].length === 0) {
    return;
  }

  const tabParam = params.get('tab');
  const promptParam = params.get('prompt');
  const autorunParam = params.get('autorun');
  const shouldAutorun = autorunParam === '1' || autorunParam === 'true';

  if (tabParam === 'simulator') {
    if (shouldAutorun) {
      switchTab('simulator', { skipLoad: true });
      await runBenchmark();
    } else {
      switchTab('simulator');
    }
    return;
  }

  if (tabParam === 'router') {
    switchTab('router');
  }

  if (promptParam) {
    const input = document.getElementById('prompt-input');
    if (input) {
      input.value = promptParam;
    }
    if (shouldAutorun) {
      await runRoutePrompt(promptParam);
    }
  }
}

async function init() {
  bindEvents();
  await loadHealthAndIntents();
  await applyUrlParams();
}

init();
