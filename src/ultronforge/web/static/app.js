/* UltronForge Studio v5.3.0 — HYPERION-GGUF Application Controller */

const FORMAT_CATALOG = {
  gguf: [
    { id: 'UF-Q4_K_XL', badge: 'UF 4.75 bpw', cls: 'tag-emerald', desc: 'UltronForge Dynamic 4-bit XL (auto-scaled, Output Q8_0, Attn V/O Q6_K, FFN Q4_K)' },
    { id: 'UF-Q3_K_XL', badge: 'UF 3.75 bpw', cls: 'tag-emerald', desc: 'UltronForge Dynamic 3-bit XL (Output/Embed Q6_K, Attn V/O Q5_K, Router/mHC Q8_0)' },
    { id: 'UF-IQ4_XS', badge: 'UF 4.35 bpw', cls: 'tag-cyan', desc: 'UltronForge Dynamic IQ4_XS (fast non-linear 4-bit bulk, Attn V/O Q6_K, Router Q8_0)' },
    { id: 'UF-Q5_K_XL', badge: 'UF 5.75 bpw', cls: 'tag-emerald', desc: 'UltronForge Dynamic 5-bit XL (Output/Embed/Attn V-O Q8_0, Q/K & ShExp Q6_K, FFN Q5_K)' },
    { id: 'UF-Q6_K_XL', badge: 'UF 6.75 bpw', cls: 'tag-emerald', desc: 'UltronForge Dynamic 6-bit XL (Attention/Output/Embed/PLE Q8_0, FFN Q6_K)' },
    { id: 'UF-Q8_K_XL', badge: 'UF 8.55 bpw', cls: 'tag-cyan', desc: 'UltronForge Dynamic 8-bit XL (micro-critical F16, all other linear matrices Q8_0)' },
    { id: 'UF-Q2_K_XL', badge: 'UF 2.85 bpw', cls: 'tag-amber', desc: 'UltronForge Dynamic 2-bit XL (imatrix-safe K-quant bulk, Output Q6_K, Attn Q4_K)' },
    { id: 'UF-IQ2_XXS', badge: 'UF 2.25 bpw', cls: 'tag-amber', desc: 'UltronForge Dynamic 2-bit XXS (max compression with Router/mHC Q8_0, Attn >= IQ4_XS)' },
    { id: 'ULTRON_GGUF_DYNAMIC', badge: 'Custom GB', cls: 'tag-indigo', desc: 'Custom-budget KL-Knapsack GGUF (specify exact TARGET_SIZE_GB or TARGET_BPW)' },
    { id: 'Q4_K_M', badge: '4.85 bpw', cls: 'tag-emerald', desc: 'Standard 4-bit Medium K-Quant GGUF' },
    { id: 'IQ4_XS', badge: '4.25 bpw', cls: 'tag-cyan', desc: 'Standard 4-bit Extra-Small Importance Quant GGUF' },
    { id: 'IQ4_NL', badge: '4.50 bpw', cls: 'tag-cyan', desc: 'Standard 4-bit Non-Linear Quant GGUF (QK=32)' },
    { id: 'Q5_K_M', badge: '5.69 bpw', cls: 'tag-emerald', desc: 'Standard 5-bit Medium K-Quant GGUF' },
    { id: 'Q6_K', badge: '6.56 bpw', cls: 'tag-emerald', desc: 'Standard 6-bit K-Quant GGUF' },
    { id: 'Q2_K', badge: '3.00 bpw', cls: 'tag-amber', desc: 'Standard 2-bit K-Quant GGUF' },
  ],
  gpu: [
    { id: 'FP8_E4M3', badge: '8.2 bpw', cls: 'tag-emerald', desc: 'FP8 E4M3 safetensors (~2x smaller; vLLM / SGLang)' },
    { id: 'FP8_E5M2', badge: '8.2 bpw', cls: 'tag-cyan', desc: 'FP8 E5M2 wider exponent range' },
    { id: 'HQQ_4BIT', badge: '4.4 bpw', cls: 'tag-indigo', desc: 'Half-Quadratic 4-bit safetensors' },
    { id: 'HQQ_3BIT', badge: '3.4 bpw', cls: 'tag-indigo', desc: 'Half-Quadratic 3-bit safetensors' },
    { id: 'BNB_NF4', badge: '4.4 bpw', cls: 'tag-cyan', desc: 'BitsAndBytes 4-bit NormalFloat double-quant' },
    { id: 'FULL_BF16', badge: '16 bpw', cls: 'tag-amber', desc: 'BF16 safetensors reference' },
  ],
};

const state = {
  format: 'ULTRON_GGUF_DYNAMIC',
  fmtGroup: 'gguf',
  paramB: 8.0,
  previewTab: 'card',
  lastValidation: null,
  activeFile: 'recipes/01_balanced_compression.yaml',
  chatHistory: [],
  activeWs: null,
};

function showToast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.classList.add('show');
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => t.classList.remove('show'), 2800);
}

function switchView(name, el) {
  document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
  document.getElementById('view-' + name).classList.add('active');
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
  if (el) el.classList.add('active');
  const titles = {
    forge: 'Forge Pipeline',
    evalhf: '9-Suite HF Benchmark & Results Publisher',
    lab: 'Synthetic Unit Verification Lab',
    chat: 'Built-In Model Chat Playground',
    serve: 'OpenAI & Ollama Serve + Public Tunnel',
    ide: 'Code & Model Card Workbench',
    console: 'Live WebSocket CLI Console',
    artifacts: 'Notebooks & Exports',
  };
  document.getElementById('topTitle').textContent = titles[name] || 'UltronForge';
  if (name === 'ide') loadFileTree();
  if (name === 'artifacts') loadArtifacts();
  if (name === 'serve') updateServeSnippets();
  if (name === 'evalhf') updateEvalCliPreview();
}

function switchFmtGroup(group, btn) {
  state.fmtGroup = group;
  document.querySelectorAll('#view-forge .seg-tab').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  renderFormatGrid();
}

function renderFormatGrid() {
  const grid = document.getElementById('fmtGrid');
  const items = FORMAT_CATALOG[state.fmtGroup] || [];
  grid.innerHTML = items.map(f => `
    <div class="fmt-card ${state.format === f.id ? 'selected' : ''}" onclick="selectFormat('${f.id}')">
      <div class="ft"><span>${f.id}</span><span class="tag ${f.cls}">${f.badge}</span></div>
      <div class="fd">${f.desc}</div>
    </div>
  `).join('');
}

function selectFormat(fmt) {
  state.format = fmt;
  document.getElementById('selectedFmtBadge').textContent = fmt;
  document.getElementById('kvFormat').textContent = fmt;
  renderFormatGrid();
  syncState();
}

function validateHubRepo() {
  const val = document.getElementById('hubRepo').value.trim();
  const hint = document.getElementById('hubHint');
  if (!val) { hint.textContent = ''; hint.className = 'hint'; return true; }
  const ok = val.split('/').length === 2 && !val.includes(':') && /^[A-Za-z0-9][A-Za-z0-9._-]*\/[A-Za-z0-9][A-Za-z0-9._-]*$/.test(val);
  hint.textContent = ok ? 'Valid Hugging Face repo ID format.' : 'Use exact username/repo-name format (single "/", no ":").';
  hint.className = 'hint ' + (ok ? 'ok' : 'err');
  return ok;
}

function buildRecipePayload() {
  const rawInput = document.getElementById('modelInput').value.trim() || 'org/your-model';
  const cleaned = rawInput.replace(/\/+$/, '');
  const slug = cleaned.split('/').pop().split(':')[0].replace(/[^a-zA-Z0-9_-]+/g, '_') || 'ultron_model';
  const hubRepo = document.getElementById('hubRepo').value.trim();
  const validHub = validateHubRepo() && hubRepo;
  const targetGbVal = parseFloat(document.getElementById('targetSizeGb')?.value || '0') || 0;
  return {
    name: slug,
    description: `Quantized build (${state.format}) generated with UltronForge v5.1.`,
    source: {
      input: rawInput,
      trust_remote_code: document.getElementById('trustRemote').checked,
      param_billions: state.paramB,
    },
    compress: {
      quantization: {
        target_format: state.format,
        target_size_gb: targetGbVal > 0 ? targetGbVal : null,
        direct_gguf_streaming: Boolean(document.getElementById('directGguf')?.checked),
        enable_reap_moe_compaction: Boolean(document.getElementById('enableReap')?.checked),
        enable_on_policy_jsd: Boolean(document.getElementById('enableJsd')?.checked),
      },
    },
    storage: {
      mode: document.getElementById('storageMode').value,
      external_mount_path: document.getElementById('extMountPath').value.trim() || '/content/drive/MyDrive/UltronForge_Workspace',
    },
    publish: {
      push_to_hub: document.getElementById('pushHub').checked && Boolean(validHub),
      hub_repo_id: validHub ? hubRepo : null,
      private: document.getElementById('privateHub').checked,
    },
    runtime: { github_repo: document.getElementById('ghRepo').value.trim() || 'bamboysan/ultronforge' },
  };
}

let _syncTimer = null;
function syncState() {
  const inp = document.getElementById('modelInput').value.trim() || 'https://huggingface.co/org/model-name';
  const stg = document.getElementById('storageMode').value;
  const hub = document.getElementById('hubRepo').value.trim();
  const targetGb = parseFloat(document.getElementById('targetSizeGb')?.value || '0') || 0;
  let cmd = `python -m ultronforge.runner --input "${inp}" --format ${state.format} --storage ${stg}`;
  if (targetGb > 0) cmd += ` --target-size-gb ${targetGb}`;
  if (stg === 'external_mount_spillover') cmd += ` --external-dir "${document.getElementById('extMountPath').value.trim()}"`;
  if (document.getElementById('autoHessian')?.checked) cmd += ' --auto-hessian-calib';
  if (document.getElementById('pushHub').checked && hub) cmd += ` --push-to-hub "${hub}"`;
  if (document.getElementById('privateHub').checked) cmd += ' --private';
  if (document.getElementById('trustRemote').checked) cmd += ' --trust-remote-code';
  document.getElementById('cliPreview').textContent = cmd;

  clearTimeout(_syncTimer);
  _syncTimer = setTimeout(fetchEstimate, 220);
}

async function fetchEstimate() {
  try {
    const res = await fetch('/api/estimate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(buildRecipePayload()),
    });
    if (!res.ok) return;
    const data = await res.json();
    const est = data.estimate;
    const outGb = est.total_output_artifacts_gb || 0;
    const fullGb = est.full_artifact_gb || 1;
    const ratio = outGb > 0 ? (fullGb / outGb).toFixed(1) : '1.0';
    document.getElementById('estSizeBig').textContent = `~${outGb.toFixed(2)} GB`;
    document.getElementById('estRatioSub').textContent = `${ratio}x smaller vs ~${fullGb.toFixed(1)} GB BF16 source`;
    document.getElementById('kvParams').textContent = `${est.effective_output_params_b.toFixed(2)}B (${est.active_params_b.toFixed(2)}B active)`;
    document.getElementById('kvRam').textContent = `${est.streaming_peak_ram_gb.toFixed(2)} GB`;
    document.getElementById('kvStorage').textContent = est.recommended_storage_mode;
    document.getElementById('kvPeak').textContent = `${est.peak_workspace_gb.toFixed(1)} GB`;
    document.getElementById('estStatus').textContent = est.feasibility;
  } catch (e) {}
}

async function inspectModel() {
  const raw = document.getElementById('modelInput').value.trim();
  if (!raw) { showToast('Enter a Hugging Face URL, Repo ID, or Ollama command first.'); return; }
  const btn = document.getElementById('btnInspect');
  btn.disabled = true; btn.textContent = 'Inspecting...';
  try {
    const res = await fetch('/api/inspect', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model_input: raw, allow_network: true }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Inspection failed');
    const p = data.profile;
    state.paramB = p.estimated_params_b || 8.0;
    document.getElementById('archStrip').classList.add('visible');
    document.getElementById('archResolved').textContent = `${data.resolved.repo_or_path} (${data.resolved.source_kind})`;
    document.getElementById('archCompat').textContent = `GGUF: ${p.gguf_compatibility}`;
    document.getElementById('archMetrics').innerHTML = [
      ['Model Type', p.model_type],
      ['Topology', p.is_moe ? `MoE ${p.num_experts}E (top-${p.num_active_experts})` : 'Dense'],
      ['Attention', p.attention_type],
      ['Source Size', `~${p.source_disk_gb} GB (${p.num_shards} shards)`],
    ].map(([k, v]) => `<div class="metric-mini"><div class="k">${k}</div><div class="v" title="${v}">${v}</div></div>`).join('');
    if (p.requires_trust_remote_code) document.getElementById('trustRemote').checked = true;
    showToast(`Inspected ${p.model_type} (~${p.source_disk_gb} GB)`);
    syncState();
  } catch (err) {
    showToast(`Inspect error: ${err.message}`);
  } finally {
    btn.disabled = false; btn.textContent = 'Inspect';
  }
}

async function compileNotebook(mode) {
  if (!validateHubRepo()) { showToast('Fix Hugging Face repo ID format first.'); return; }
  try {
    const res = await fetch(`/api/colab/generate?mode=${mode}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(buildRecipePayload()),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Compile failed');
    showToast(`Compiled ${data.notebook_filename} — downloading...`);
    window.location.href = data.download_url;
  } catch (err) {
    showToast(`Error: ${err.message}`);
  }
}

async function saveRecipeFile() {
  const payload = buildRecipePayload();
  try {
    const estRes = await fetch('/api/estimate', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
    const estData = await estRes.json();
    const path = `recipes/${payload.name}.yaml`;
    const wr = await fetch('/api/files/write', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path, content: estData.yaml }),
    });
    if (!wr.ok) throw new Error('Write failed');
    showToast(`Saved ${path}`);
  } catch (err) {
    showToast(`Save error: ${err.message}`);
  }
}

function copyCliCommand() {
  navigator.clipboard.writeText(document.getElementById('cliPreview').textContent);
  showToast('CLI command copied to clipboard!');
}

/* ==================== 9-SUITE HF BENCHMARK VIEW ==================== */
function buildEvalHfCommand() {
  const repo = document.getElementById('evalRepoInput')?.value.trim() || 'https://huggingface.co/org/model-GGUF';
  const prof = document.getElementById('evalProfile')?.value || 'standard';
  const conc = document.getElementById('evalConc')?.value || '4';
  const backend = document.getElementById('evalBackend')?.value || 'native';
  const pub = document.getElementById('evalPublishHf')?.checked;
  const off = document.getElementById('evalOffline')?.checked;
  let cmd = `eval-hf "${repo}" --profile ${prof} --concurrency ${conc} --backend ${backend}`;
  if (pub) cmd += ' --publish-to-hf';
  if (off) cmd += ' --offline-fixtures';
  return cmd;
}

function updateEvalCliPreview() {
  const box = document.getElementById('evalCliPreview');
  if (box) box.textContent = 'ultronforge ' + buildEvalHfCommand();
}

function launchEvalHfJob() {
  const repo = document.getElementById('evalRepoInput')?.value.trim();
  if (!repo) { showToast('Enter a Hugging Face Repo URL or local path first.'); return; }
  const cmd = buildEvalHfCommand();
  const navConsole = document.querySelector('.nav-item[data-view="console"]');
  switchView('console', navConsole);
  runQuickCli(cmd);
}

/* ==================== HYPERION-GGUF VERIFICATION ARENA ==================== */
async function runGgufV2Arena() {
  const btn = document.getElementById('btnGgufArena');
  const box = document.getElementById('proofContainer');
  btn.disabled = true; btn.textContent = 'Running HYPERION-GGUF...';
  box.innerHTML = 'Running real PyTorch HYPERION-GGUF Arena (AGD + Orthogonal Rotation + BRECQ + OBC + DCD + On-Policy JSD vs Stock llama.cpp)...';
  try {
    const res = await fetch('/api/bench/gguf-v2', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ seed: 42 }),
    });
    const payload = await res.json();
    if (!res.ok) throw new Error(payload.detail || 'Arena error');
    const rep = payload.report;
    const rot = rep.rotation_report || {};
    let html = `<div style="text-align:left;margin-bottom:12px;font-size:12px;color:var(--text-secondary);">
      Completed in <strong>${rep.elapsed_seconds}s</strong> · Rotation Kurtosis: <strong>${rot.outlier_kurtosis_reduction}x smoother</strong> · Invariance KL: <span class="mono">${rep.rotation_invariance_kl.toFixed(7)}</span>
    </div>
    <div style="text-align:left;">
      <div style="font-weight:800;margin-bottom:8px;color:#0A0A0A;">Synthetic 3-Layer Micro-Benchmark: HYPERION-GGUF vs Greedy ggml (d=256)</div>
      <table><thead><tr><th>Method</th><th>Eff. BPW</th><th>Ratio</th><th>PPL</th><th>Logit KL ↓</th><th>Top-1 ↑</th><th>Gate 1</th></tr></thead><tbody>`;
    for (const r of rep.results || []) {
      const hi = (r.method.includes('ULTRON') || r.method.includes('HYPERION')) ? 'highlight-row' : '';
      html += `<tr class="${hi}"><td class="mono"><strong>${r.method}</strong></td><td class="mono">${r.effective_bpw.toFixed(2)}</td><td class="mono">${r.ratio_vs_bf16.toFixed(2)}x</td>
        <td class="mono">${r.ppl.toFixed(3)}</td><td class="mono">${r.kl_div.toFixed(5)}</td>
        <td><div style="display:flex;align-items:center;gap:8px;"><div class="bar-track" style="width:90px;"><div class="bar-fill" style="width:${r.top1_agree_pct}%"></div></div><span class="mono">${r.top1_agree_pct.toFixed(1)}%</span></div></td>
        <td class="mono">${r.anti_lobotomy_tier || '-'}</td></tr>`;
    }
    html += '</tbody></table></div>';
    box.innerHTML = html;
    showToast(`HYPERION-GGUF Arena completed in ${rep.elapsed_seconds}s`);
  } catch (err) {
    box.innerHTML = `Error running HYPERION-GGUF arena: ${err.message}`;
  } finally {
    btn.disabled = false; btn.textContent = 'Run HYPERION-GGUF Arena';
  }
}

/* ==================== BUILT-IN CHAT PLAYGROUND ==================== */
function renderChatHistory() {
  const box = document.getElementById('chatMessages');
  if (!state.chatHistory.length) {
    box.innerHTML = '<div style="margin:auto;text-align:center;color:var(--text-muted);font-size:12.5px;">Point Endpoint URL to any running <span class="mono">ultronforge serve</span>, <span class="mono">llama-server</span>, <span class="mono">Ollama</span>, or Cloudflare Tunnel URL and send a prompt.</div>';
    return;
  }
  box.innerHTML = state.chatHistory.map(m => `
    <div class="msg-bubble ${m.role === 'user' ? 'msg-user' : 'msg-assistant'}">
      <div>${escapeHtml(m.content)}</div>
      ${m.meta ? `<div class="msg-meta">${m.meta}</div>` : ''}
    </div>
  `).join('');
  box.scrollTop = box.scrollHeight;
}

function escapeHtml(str) {
  return String(str).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

function clearChatHistory() {
  state.chatHistory = [];
  renderChatHistory();
}

async function sendChatPrompt() {
  const inp = document.getElementById('chatInput');
  const text = inp.value.trim();
  if (!text) return;
  inp.value = '';
  state.chatHistory.push({ role: 'user', content: text });
  const assistantMsg = { role: 'assistant', content: '...', meta: 'Streaming live...' };
  state.chatHistory.push(assistantMsg);
  renderChatHistory();

  const btn = document.getElementById('btnSendChat');
  btn.disabled = true; btn.textContent = 'Streaming...';
  const t0 = performance.now();
  let tokCount = 0;
  try {
    const sysPrompt = document.getElementById('chatSysPrompt').value.trim();
    const msgs = [];
    if (sysPrompt) msgs.push({ role: 'system', content: sysPrompt });
    for (let i = 0; i < state.chatHistory.length - 1; i++) {
      msgs.push({ role: state.chatHistory[i].role, content: state.chatHistory[i].content });
    }

    const res = await fetch('/api/chat/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        base_url: document.getElementById('chatBaseUrl').value.trim() || 'http://127.0.0.1:8000/v1',
        api_key: document.getElementById('chatApiKey').value.trim(),
        model: document.getElementById('chatModel').value.trim() || 'ultronforge-model',
        temperature: parseFloat(document.getElementById('chatTemp').value) || 0.7,
        max_tokens: parseInt(document.getElementById('chatMaxTok').value, 10) || 512,
        messages: msgs,
      }),
    });
    if (!res.ok || !res.body) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `HTTP ${res.status}`);
    }

    assistantMsg.content = '';
    const reader = res.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buf = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const parts = buf.split('\n\n');
      buf = parts.pop() || '';
      for (const part of parts) {
        const line = part.trim();
        if (!line.startsWith('data:')) continue;
        const payloadStr = line.slice(5).trim();
        if (payloadStr === '[DONE]') continue;
        try {
          const obj = JSON.parse(payloadStr);
          if (obj.error) throw new Error(obj.error);
          const delta = obj.choices?.[0]?.delta?.content;
          if (delta) {
            assistantMsg.content += delta;
            tokCount += 1;
            const sec = Math.max((performance.now() - t0) / 1000, 0.001);
            assistantMsg.meta = `Live · ${(sec * 1000).toFixed(0)} ms · ~${(tokCount / sec).toFixed(1)} tok/s`;
            renderChatHistory();
          }
        } catch (parseErr) {
          if (parseErr.message && payloadStr.includes('"error"')) throw parseErr;
        }
      }
    }
    const elapsedMs = Math.round(performance.now() - t0);
    if (!assistantMsg.content) assistantMsg.content = '(empty response)';
    assistantMsg.meta = `${elapsedMs} ms · ~${(Math.max(tokCount, 1) / Math.max(elapsedMs / 1000, 0.001)).toFixed(1)} tok/s`;
    renderChatHistory();
  } catch (err) {
    assistantMsg.content = `[Connection Error] ${err.message}`;
    assistantMsg.meta = '';
    renderChatHistory();
  } finally {
    btn.disabled = false; btn.textContent = 'Send';
  }
}

/* ==================== SERVE & TUNNEL ==================== */
function updateServeSnippets() {
  const m = document.getElementById('srvModel').value.trim() || 'org/my-model-GGUF';
  const port = document.getElementById('srvPort').value || '8000';
  const key = document.getElementById('srvKey').value.trim();
  const par = document.getElementById('srvParallel')?.value || '4';
  const tun = document.getElementById('srvTunnel').checked;

  let cli = `ultronforge serve "${m}" --port ${port} --parallel ${par}`;
  if (tun) cli += ' --tunnel';
  if (key) cli += ` --api-key "${key}"`;
  document.getElementById('srvCliBox').textContent = cli;

  const baseUrl = tun ? 'https://<your-tunnel>.trycloudflare.com/v1' : `http://127.0.0.1:${port}/v1`;
  document.getElementById('srvPyBox').textContent =
`from openai import OpenAI

client = OpenAI(base_url="${baseUrl}", api_key="${key || 'not-needed'}")
resp = client.chat.completions.create(
    model="ultronforge-model",
    messages=[{"role": "user", "content": "Explain HYPERION-GGUF offline-fusable orthogonal rotation."}],
)
print(resp.choices[0].message.content)`;

  const authHdr = key ? ` \\\n  -H "Authorization: Bearer ${key}"` : '';
  document.getElementById('srvCurlBox').textContent =
`curl ${baseUrl}/chat/completions \\
  -H "Content-Type: application/json"${authHdr} \\
  -d '{"model":"ultronforge-model","messages":[{"role":"user","content":"Hello!"}]}'`;
}

/* ==================== CODE & MODEL CARD IDE ==================== */
async function loadFileTree() {
  const el = document.getElementById('fileTree');
  try {
    const res = await fetch('/api/files/tree');
    const data = await res.json();
    let html = '';
    function renderNodes(nodes, depth) {
      for (const n of nodes) {
        if (n.kind === 'dir') {
          html += `<div class="tree-dir" style="padding-left:${6 + depth * 10}px">${n.name}/</div>`;
          renderNodes(n.children || [], depth + 1);
        } else {
          html += `<div class="tree-item" style="padding-left:${10 + depth * 10}px" onclick="openFile('${n.path}')">${n.name}</div>`;
        }
      }
    }
    renderNodes(data.tree || [], 0);
    el.innerHTML = html;
  } catch (err) {
    el.textContent = 'Failed to load tree.';
  }
}

async function openFile(path) {
  try {
    const res = await fetch('/api/files/read?path=' + encodeURIComponent(path));
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Read error');
    state.activeFile = data.path;
    document.getElementById('activeFilePath').textContent = data.path + (data.writable ? '' : ' (read-only)');
    document.getElementById('yamlEditor').value = data.content;
    if (data.ext === '.yaml' || data.ext === '.yml') validateYamlEditor();
  } catch (err) {
    showToast(err.message);
  }
}

let _valTimer = null;
function debouncedValidate() {
  clearTimeout(_valTimer);
  _valTimer = setTimeout(validateYamlEditor, 350);
}

async function validateYamlEditor() {
  const text = document.getElementById('yamlEditor').value;
  if (!state.activeFile.endsWith('.yaml') && !state.activeFile.endsWith('.yml')) return;
  try {
    const res = await fetch('/api/yaml/validate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ yaml_text: text }),
    });
    state.lastValidation = await res.json();
    renderIdePreview();
  } catch (e) {}
}

function switchPreviewTab(tab, btn) {
  state.previewTab = tab;
  document.querySelectorAll('#view-ide .seg-tab').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  renderIdePreview();
}

function renderIdePreview() {
  const pre = document.getElementById('idePreview');
  const v = state.lastValidation;
  if (!v) { pre.textContent = 'Open any YAML recipe to preview live HF Model Card & compiled Cloud Python.'; return; }
  if (state.previewTab === 'card') pre.textContent = v.valid ? v.model_card : JSON.stringify(v.problems, null, 2);
  else if (state.previewTab === 'script') pre.textContent = v.valid ? v.cloud_script : JSON.stringify(v.problems, null, 2);
  else pre.textContent = v.valid ? 'Schema Valid — 0 errors.\n\n' + JSON.stringify(v.estimate, null, 2) : JSON.stringify(v.problems, null, 2);
}

async function saveCurrentFile() {
  try {
    const res = await fetch('/api/files/write', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path: state.activeFile, content: document.getElementById('yamlEditor').value }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Save failed');
    showToast(`Saved ${data.path}`);
  } catch (err) {
    showToast(err.message);
  }
}

/* ==================== LIVE WEBSOCKET CLI CONSOLE ==================== */
function runQuickCli(cmd) {
  document.getElementById('cliInput').value = cmd;
  execCli();
}

async function execCli() {
  const cmd = document.getElementById('cliInput').value.trim();
  if (!cmd) return;
  const out = document.getElementById('termOut');
  const pill = document.getElementById('wsStatusPill');
  if (state.activeWs) { try { state.activeWs.close(); } catch (e) {} }

  out.textContent = `$ ultronforge ${cmd}\n[Live WebSocket Stream Connecting...]\n`;
  if (pill) { pill.textContent = 'LIVE STREAM'; pill.classList.add('streaming'); }

  try {
    const startRes = await fetch('/api/jobs/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ command: cmd }),
    });
    const job = await startRes.json();
    if (!startRes.ok) throw new Error(job.detail || 'Command rejected');

    out.textContent = `$ ${job.command}  [${job.job_id}]\n\n`;
    const wsProto = window.location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = new WebSocket(`${wsProto}://${window.location.host}${job.ws_url}`);
    state.activeWs = ws;

    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === 'log') {
        out.textContent += msg.line + '\n';
        out.scrollTop = out.scrollHeight;
      } else if (msg.type === 'done') {
        out.textContent += `\n[Process finished · status=${msg.status} · exit=${msg.exit_code}]\n`;
        out.scrollTop = out.scrollHeight;
        if (pill) { pill.textContent = 'IDLE'; pill.classList.remove('streaming'); }
      }
    };
    ws.onerror = () => {
      if (pill) { pill.textContent = 'IDLE'; pill.classList.remove('streaming'); }
    };
  } catch (err) {
    out.textContent = `Error: ${err.message}`;
    if (pill) { pill.textContent = 'IDLE'; pill.classList.remove('streaming'); }
  }
}

/* ==================== ARTIFACTS ==================== */
async function loadArtifacts() {
  const box = document.getElementById('notebooksList');
  try {
    const res = await fetch('/api/notebooks');
    const data = await res.json();
    const nbs = data.notebooks || [];
    if (!nbs.length) { box.innerHTML = '<div class="card-sub">No compiled notebooks yet.</div>'; return; }
    box.innerHTML = nbs.map(n => `
      <div class="toggle-row">
        <div>
          <div class="toggle-label mono">${n.filename}</div>
          <div class="toggle-desc">${n.path} · ${n.size_kb} KB</div>
        </div>
        <a class="btn btn-primary btn-sm" href="${n.download_url}" style="text-decoration:none;">Download .ipynb</a>
      </div>
    `).join('');
  } catch (e) {}
}

/* ==================== BOOT ==================== */
async function boot() {
  renderFormatGrid();
  renderChatHistory();
  syncState();
  updateServeSnippets();
  updateEvalCliPreview();
  try {
    const res = await fetch('/api/system');
    const sys = await res.json();
    document.getElementById('verPill').textContent = 'v' + sys.version;
    const cap = sys.local_capabilities || {};
    document.getElementById('rtDevice').textContent = cap.device_name || 'Local Runtime';
    document.getElementById('rtMeta').textContent =
      `PyTorch: ${cap.has_torch ? 'Yes' : 'No'} · CUDA: ${cap.has_cuda ? 'Yes' : 'No'} · Engine: ${sys.engine || 'HYPERION-GGUF'}`;
  } catch (e) {}
  openFile('recipes/01_balanced_compression.yaml');
}
boot();
