'use strict';

const BASE_KEYS = [
  'listen',
  'device',
  'threads',
  'ort_opt_level',
  'ort_cache_optimized',
  'ort_parallel_load',
  'ort_memory_pattern',
  'webgpu_graph_capture',
  'webgpu_validation',
  'mocr_batch_size',
  'models_dir',
  'classifier_model',
  'cache_dir',
  'cache_max_mb',
  'job_idle_minutes',
  'inpaint',
  'inpaint_dilate',
  'skip_sfx_inpaint',
  'flat_bubble_cleanup',
  'allow_public',
  'settings_allow_remote',
  'settings_allowed_ips',
  'fetch_concurrency',
  'translate_concurrency',
  'allowed_lrr_servers',
  'check_updates',
  'render_cache',
  'render_ahead',
  'translate_backend',
  'translate_target',
  'openai_base_url',
  'openai_model',
  'openai_prompt_style',
  'openai_api_key',
  'translate_ttl',
  'translate_fail_threshold',
  'translate_cooldown_minutes',
  'translate_fallbacks',
  'allow_client_translator',
];
/**
 * Layout knobs: [key, min, max, integer?]. Same ranges as the server's `LayoutTuning::validate`.
 * `split_bubbles` is a plain toggle and has no range.
 */
const LAYOUT_RANGES = {
  split_waist_ratio: [0.4, 0.9, false, 'Waist ratio'],
  split_min_lobe: [0.1, 0.45, false, 'Minimum lobe size'],
  bubble_color_tolerance: [8, 60, true, 'Bubble colour tolerance'],
  bubble_seal_gap: [0, 3, true, 'Outline gap sealing'],
  bubble_border_inset: [0, 16, true, 'Bubble border inset'],
  bubble_leak_area_max: [4, 40, false, 'Leak area limit'],
  bubble_outside_min: [0, 1, false, 'Minimum fill outside the text'],
  room_max_aspect: [0.3, 1.5, false, 'Free-space width'],
  room_clean: [0.8, 1, false, 'Free-space cleanliness'],
  text_padding: [0, 0.2, false, 'Text padding'],
  text_vertical_min_aspect: [0.3, 1.5, false, 'Vertical text minimum aspect'],
  text_art_grow: [0, 0.5, false, 'Art text growth'],
  text_bubble_grow_limit: [1, 2, false, 'Bubble text growth limit'],
  text_art_max_factor: [1, 3, false, 'Art text size limit'],
};
/** Layout knobs that make already-read pages stale (the server re-reads them). */
const OCR_LAYOUT_KEYS = [
  'split_waist_ratio',
  'split_min_lobe',
  'bubble_color_tolerance',
  'bubble_seal_gap',
  'bubble_border_inset',
  'bubble_leak_area_max',
  'bubble_outside_min',
  'room_max_aspect',
  'room_clean',
];
const OCR_LAYOUT_NOTE =
  'Applies to pages read after saving; open books keep their current layout until reopened.';
const BEHAVIOR_KEYS = ['region_roles', 'region_styles', 'role_styles'];
const REGION_ROLES = ['dialogue', 'narration', 'sfx', 'sign', 'system_ui', 'credit'];
const REGION_STYLES = ['regular', 'shout', 'thought', 'narration', 'brush_sfx', 'whisper', 'handwritten'];
/** Layout keys are only bound when the page has their markup, so an older page never breaks. */
const KEYS = [
  ...BASE_KEYS,
  ...['split_bubbles', 'text_font_size_aware', 'text_fill_bubble', ...Object.keys(LAYOUT_RANGES)].filter(
    (key) => document.getElementById(key) && document.getElementById(`field-${key}`),
  ),
  ...BEHAVIOR_KEYS.filter((key) => document.getElementById(`field-${key}`)),
];
const BACKEND_LABELS = {
  google_web: 'Google (web)',
  bing_web: 'Bing (web)',
  deepl_web: 'DeepL (web)',
  openai: 'OpenAI-compatible LLM',
};
const STAGE_META = {
  'tab-status': {
    title: null,
    sub: 'OCR engine, cache storage, and server updates.',
  },
  'tab-translation': {
    title: 'Translation & Cleanup',
    sub: 'Primary translator, fallback tiers, and artwork inpainting.',
  },
  'tab-layout': {
    title: 'Layout & Typesetting',
    sub: 'Bubble splitting, padding, and per-region typography overrides.',
  },
  'tab-server': {
    title: 'Server & Network',
    sub: 'Compute backend, ONNX runtime, storage limits, and LAN access.',
  },
  'tab-logs': {
    title: 'Live Logs',
    sub: 'Recent server stdout and stderr output polled while open.',
  },
};
const FALLBACK_HUES = [155, 205, 300, 115, 245];
let activeTabId = 'tab-status';
const POLL_MS = 3000;
const UPDATE_POLL_MS = 250;
const CLEAR_CONFIRM_MS = 4000;

const $ = (id) => document.getElementById(id);

/** JSON of what each input was last filled with, to tell which ones the user changed. */
const baseline = {};
let lastView = null;
let paused = false;
let clearTimer = null;
let updateAction = 'check';
const RESTART_WAIT_MS = 120000;
let updatePollTimer = null;
let clearApiKey = false;
let fontChoices = [];

async function api(method, url, body) {
  const options = { method, headers: {} };
  if (method !== 'GET') {
    options.headers['Content-Type'] = 'application/json';
    options.body = JSON.stringify(body ?? {});
  }
  const response = await fetch(url, options);
  let data = null;
  try {
    data = await response.json();
  } catch {
    // no JSON body
  }
  if (!response.ok) {
    throw new Error((data && data.message) || `HTTP ${response.status}`);
  }
  return data;
}

function readInput(key) {
  const el = $(key);
  switch (key) {
    case 'allow_public':
    case 'settings_allow_remote':
    case 'ort_cache_optimized':
    case 'ort_parallel_load':
    case 'ort_memory_pattern':
    case 'webgpu_graph_capture':
    case 'inpaint':
    case 'skip_sfx_inpaint':
    case 'flat_bubble_cleanup':
    case 'check_updates':
    case 'render_cache':
    case 'split_bubbles':
    case 'text_font_size_aware':
    case 'text_fill_bubble':
    case 'allow_client_translator':
      return el.checked;
    case 'threads': {
      const raw = el.value.trim();
      return raw === '' ? 0 : Number(raw);
    }
    case 'inpaint_dilate':
    case 'cache_max_mb':
    case 'fetch_concurrency':
    case 'translate_concurrency':
    case 'job_idle_minutes':
    case 'render_ahead':
    case 'mocr_batch_size':
    case 'translate_ttl':
    case 'translate_fail_threshold':
    case 'translate_cooldown_minutes':
    case 'bubble_color_tolerance':
    case 'bubble_seal_gap':
    case 'bubble_border_inset':
      return el.value.trim() === '' ? null : Number(el.value);
    case 'openai_api_key':
      return clearApiKey ? null : el.value.trim();
    case 'translate_fallbacks':
      return serializeFallbacks();
    case 'region_roles':
      return readRegionRoles();
    case 'region_styles':
      return readStyleMap('table-region_styles', REGION_STYLES);
    case 'role_styles':
      return readStyleMap('table-role_styles', REGION_ROLES);
    case 'allowed_lrr_servers':
    case 'settings_allowed_ips':
      return el.value.split('\n').map((line) => line.trim()).filter(Boolean);
    default:
      if (key in LAYOUT_RANGES) {
        return el.value.trim() === '' ? null : parseFloat(el.value);
      }
      return el.value.trim();
  }
}

function writeInput(key, value) {
  const el = $(key);
  switch (key) {
    case 'allow_public':
    case 'settings_allow_remote':
    case 'ort_cache_optimized':
    case 'ort_parallel_load':
    case 'ort_memory_pattern':
    case 'webgpu_graph_capture':
    case 'inpaint':
    case 'skip_sfx_inpaint':
    case 'flat_bubble_cleanup':
    case 'check_updates':
    case 'render_cache':
    case 'split_bubbles':
    case 'text_font_size_aware':
    case 'text_fill_bubble':
    case 'allow_client_translator':
      el.checked = Boolean(value);
      break;
    case 'threads':
      el.value = value == null || value === 0 ? '' : String(value);
      break;
    case 'allowed_lrr_servers':
    case 'settings_allowed_ips':
      el.value = (value ?? []).join('\n');
      break;
    case 'device':
    case 'translate_backend':
    case 'translate_target':
      if (![...el.options].some((o) => o.value === value)) {
        el.add(new Option(value, value));
      }
      el.value = value;
      break;
    case 'openai_api_key':
      el.value = '';
      break;
    case 'translate_fallbacks':
      writeFallbacks(Array.isArray(value) ? value : []);
      break;
    case 'region_roles':
      writeRegionRoles(value || {});
      break;
    case 'region_styles':
      writeStyleMap('table-region_styles', REGION_STYLES, value || {});
      break;
    case 'role_styles':
      writeStyleMap('table-role_styles', REGION_ROLES, value || {});
      break;
    default:
      el.value = value ?? '';
  }
}

function isDirty(key) {
  return JSON.stringify(readInput(key)) !== baseline[key];
}

function differsFromRunning(key, field) {
  const current = readInput(key);
  if (key === 'threads') {
    return current !== (field.value ?? 0);
  }
  return JSON.stringify(current) !== JSON.stringify(field.value);
}

function formatMb(bytes) {
  return (bytes / (1024 * 1024)).toFixed(1);
}

function syncStageHeader() {
  const titleEl = $('stage-title');
  const subEl = $('stage-sub');
  if (!titleEl || !subEl) return;
  const meta = STAGE_META[activeTabId] || STAGE_META['tab-status'];
  const titleText = meta.title || (paused ? 'Paused' : 'Running');
  titleEl.textContent = titleText;
  titleEl.title = titleText;
  subEl.textContent = meta.sub;
  subEl.title = meta.sub;
}

function syncPipelinePanel() {
  const trEl = $('pipe-translator');
  const fbEl = $('pipe-fallbacks');
  if (trEl) {
    const backend = $('translate_backend')?.value || '';
    const model = $('openai_model')?.value?.trim() || '';
    const label = backend === 'openai'
      ? (model || 'OpenAI LLM')
      : (BACKEND_LABELS[backend] || backend || '-');
    trEl.textContent = label;
    trEl.title = label;
  }
  if (fbEl) {
    const n = fallbackItems.length;
    const text = n === 0 ? '0 fallbacks' : (n === 1 ? '1 fallback' : `${n} fallbacks`);
    fbEl.textContent = text;
    fbEl.title = text;
  }
}

function renderStatus(status) {
  paused = status.paused;
  $('st-version').textContent = status.version;
  $('st-device').textContent = status.device;
  $('st-device').title = status.device;
  const qText = `${status.queue} ${status.queue === 1 ? 'page' : 'pages'}`;
  $('st-queue').textContent = qText;
  $('st-queue').title = qText;
  $('st-read').textContent = String(status.pages_read);
  $('st-paused').textContent = status.paused ? 'Paused' : 'Running';
  const cacheText = `${formatMb(status.cache_bytes)} / ${status.cache_max_mb} MB`;
  $('st-cache').textContent = cacheText;
  $('st-cache').title = cacheText;

  const ocrState = $('ocr-card-state');
  if (ocrState) ocrState.textContent = status.paused ? 'Paused' : 'Active';
  const pipeQ = $('pipe-queue');
  if (pipeQ) {
    pipeQ.textContent = qText;
    pipeQ.title = qText;
  }
  const pipeR = $('pipe-read');
  if (pipeR) {
    const rText = `${status.pages_read} read`;
    pipeR.textContent = rText;
    pipeR.title = rText;
  }

  $('btn-pause-label').textContent = status.paused ? 'Resume OCR' : 'Pause OCR';
  $('ico-pause').toggleAttribute('hidden', Boolean(status.paused));
  $('ico-play').toggleAttribute('hidden', !status.paused);
  document.body.classList.toggle('paused', status.paused);

  const bar = $('cache-bar');
  const fill = $('cache-bar-fill');
  const pctPill = $('st-cache-pct');
  const capBytes = status.cache_max_mb * 1024 * 1024;
  const hasCap = capBytes > 0;
  bar.hidden = !hasCap;
  pctPill.hidden = false;

  if (hasCap) {
    const rawPct = (status.cache_bytes / capBytes) * 100;
    const pct = Math.max(0, Math.min(100, rawPct));
    const rounded = Math.round(pct);
    bar.setAttribute('aria-valuemax', String(capBytes));
    bar.setAttribute('aria-valuenow', String(status.cache_bytes));
    fill.style.width = `${pct.toFixed(1)}%`;
    pctPill.textContent = `${rounded}%`;

    const isDanger = pct >= 85;
    const isWarn = !isDanger && pct >= 70;
    bar.classList.toggle('danger', isDanger);
    bar.classList.toggle('warn', isWarn);
    pctPill.classList.toggle('danger', isDanger);
    pctPill.classList.toggle('warn', isWarn);
  } else {
    pctPill.textContent = '0%';
  }

  syncStageHeader();
  syncPipelinePanel();
}

function clearInvalid() {
  for (const key of KEYS) {
    $(`field-${key}`).classList.remove('invalid');
  }
}

/** Marks the field a server error message starts with (`key: ...` or `key must ...`). */
function markInvalid(message) {
  const bare = message.replace(/^`/, '');
  const key = KEYS.find((k) => bare.startsWith(`${k}:`) || bare.startsWith(`${k} `) || bare.startsWith(`${k}\``));
  if (key) {
    $(`field-${key}`).classList.add('invalid');
  }
}

function syncSavebarHint() {
  const hasDirty = !$('dirty-indicator').hidden;
  const hasMsg = Boolean($('msg').textContent);
  $('clean-status').hidden = hasDirty || hasMsg;
  const wrap = document.querySelector('.savebar-wrap');
  if (wrap) {
    wrap.hidden = isLogsTabActive() && !hasDirty && !hasMsg;
  }
  syncSavebarPadding();
}

function updateRestartBadges() {
  if (!lastView) {
    return;
  }
  for (const key of KEYS) {
    const badge = $(`badge-${key}`);
    if (!badge || !badge.classList.contains('restart')) {
      continue;
    }
    const field = lastView.fields[key];
    const needsRestart =
      field.restart_pending ||
      (field.apply === 'restart' && !field.flag && differsFromRunning(key, field));
    badge.textContent = needsRestart ? 'Restart needed' : '';
    badge.hidden = !needsRestart;
  }
}

function updateDirty() {
  let count = 0;
  for (const key of KEYS) {
    const dirty = isDirty(key);
    if (dirty) {
      count += 1;
    }
    $(`field-${key}`).classList.toggle('dirty', dirty);
  }
  const hasDirty = count > 0;
  $('btn-save').disabled = !hasDirty;
  $('btn-discard').hidden = !hasDirty;
  $('savebar').classList.toggle('has-dirty', hasDirty);

  const indicator = $('dirty-indicator');
  indicator.hidden = !hasDirty;
  if (hasDirty) {
    $('dirty-count').textContent = count === 1 ? '1 unsaved change' : `${count} unsaved changes`;
  }
  updateRestartBadges();
  updateTabDirtyBadges();
  syncSavebarHint();
}

function updateTabDirtyBadges() {
  for (const tab of document.querySelectorAll('.tab-btn[role="tab"]')) {
    const dot = tab.querySelector('.tab-dirty-dot');
    const panelId = tab.getAttribute('aria-controls');
    const panel = panelId ? $(panelId) : null;
    if (!dot || !panel) {
      continue;
    }
    dot.hidden = !panel.querySelector('.field.dirty, .field.invalid');
  }
}

function renderNote(key, field) {
  const note = $(`note-${key}`);
  if (!note) {
    return;
  }
  note.replaceChildren();
  if (field.flag) {
    const p = document.createElement('span');
    const code = document.createElement('code');
    code.textContent = field.flag;
    p.append('Set by ', code, ` on the command line (now ${JSON.stringify(field.value)}); saved value applies without it.`);
    note.append(p);
  }
}

function updateOpenAiVisibility() {
  const isOpenAi = $('translate_backend').value === 'openai';
  $('openai-fields').hidden = !isOpenAi;
  if (isOpenAi) {
    loadOpenAiModels(false);
  }
}

let loadedOpenAiModels = null;
let lastOpenAiModelsKey = null;
let primaryModelsTimer = null;
let primaryCustomModel = false;
let fallbackItems = [];
let fallbackSeq = 1;

function setModelStatus(el, text, kind) {
  if (!el) return;
  el.textContent = text || '';
  el.classList.remove('is-ok', 'is-err');
  if (kind === 'ok') el.classList.add('is-ok');
  if (kind === 'err') el.classList.add('is-err');
}

async function fetchModelsList({ baseUrl, apiKey, fallbackId }) {
  const body = { base_url: baseUrl };
  if (apiKey) body.api_key = apiKey;
  if (fallbackId) body.fallback_id = fallbackId;
  const resp = await fetch('/v1/settings/models', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!resp.ok) {
    return { models: null, error: `HTTP ${resp.status}` };
  }
  const data = await resp.json();
  return {
    models: Array.isArray(data.models) ? data.models : [],
    error: data.error || null,
  };
}

function populateModelSelect(select, models, currentValue) {
  const opts = [];
  if (!currentValue) {
    opts.push(new Option('Select a model…', ''));
  }
  for (const m of models) {
    const label = m.state === 'loaded' ? `${m.id} (loaded)` : m.id;
    opts.push(new Option(label, m.id));
  }
  opts.push(new Option('Custom…', '__custom__'));
  select.replaceChildren(...opts);
}

function syncOpenAiModelPicker() {
  const picker = $('openai-model-picker');
  const select = $('openai_model_select');
  const input = $('openai_model');
  if (!picker || !select || !input) {
    return;
  }
  const current = input.value.trim();
  if (!Array.isArray(loadedOpenAiModels) || loadedOpenAiModels.length === 0) {
    picker.hidden = true;
    input.hidden = false;
    return;
  }
  picker.hidden = false;
  populateModelSelect(select, loadedOpenAiModels, current);
  if (primaryCustomModel) {
    select.value = '__custom__';
    input.hidden = false;
  } else if (!current) {
    select.value = '';
    input.hidden = true;
  } else if (loadedOpenAiModels.some((m) => m.id === current)) {
    select.value = current;
    input.hidden = true;
  } else {
    select.value = '__custom__';
    input.hidden = false;
  }
}

async function loadOpenAiModels(force) {
  const baseEl = $('openai_base_url');
  const keyEl = $('openai_api_key');
  const statusEl = $('status-openai_model');
  const baseUrl = baseEl ? baseEl.value.trim() : '';
  const apiKey = keyEl ? keyEl.value.trim() : '';
  const cacheKey = `${baseUrl}\n${apiKey}`;
  if (!baseUrl) {
    loadedOpenAiModels = null;
    lastOpenAiModelsKey = null;
    setModelStatus(statusEl, '', null);
    syncOpenAiModelPicker();
    return;
  }
  if (!force && lastOpenAiModelsKey === cacheKey && loadedOpenAiModels !== null) {
    return;
  }
  const btn = $('btn-refresh-models');
  if (btn) btn.disabled = true;
  setModelStatus(statusEl, 'Checking…', null);
  try {
    const result = await fetchModelsList({ baseUrl, apiKey });
    lastOpenAiModelsKey = cacheKey;
    if (result.models && result.models.length > 0) {
      loadedOpenAiModels = result.models;
      const n = result.models.length;
      setModelStatus(statusEl, `Connected · ${n} ${n === 1 ? 'model' : 'models'}`, 'ok');
    } else if (result.error) {
      loadedOpenAiModels = null;
      setModelStatus(statusEl, result.error, 'err');
    } else {
      loadedOpenAiModels = [];
      setModelStatus(statusEl, 'Connected · 0 models', 'ok');
    }
  } catch {
    loadedOpenAiModels = null;
    setModelStatus(statusEl, 'Offline / unreachable', 'err');
  } finally {
    if (btn) btn.disabled = false;
    syncOpenAiModelPicker();
  }
}

function schedulePrimaryModelsFetch() {
  if ($('translate_backend').value !== 'openai') return;
  if (primaryModelsTimer !== null) clearTimeout(primaryModelsTimer);
  primaryModelsTimer = setTimeout(() => {
    primaryModelsTimer = null;
    loadOpenAiModels(false);
  }, 400);
}

function nextFallbackId() {
  const used = new Set(fallbackItems.map((it) => it.id));
  while (used.has(`fb-${fallbackSeq}`)) fallbackSeq += 1;
  return `fb-${fallbackSeq++}`;
}

function serializeFallbacks() {
  return fallbackItems.map((it) => {
    const entry = {
      id: it.id,
      priority: it.priority,
      backend: it.backend,
      openai_base_url: (it.openai_base_url || '').trim(),
      openai_model: (it.openai_model || '').trim(),
      openai_prompt_style: it.openai_prompt_style || 'auto',
      translate_ttl: it.translate_ttl ?? 0,
    };
    if (it.clear_api_key) {
      entry.openai_api_key = null;
    } else if ((it.openai_api_key_input || '').trim()) {
      entry.openai_api_key = it.openai_api_key_input.trim();
    }
    return entry;
  });
}

function writeFallbacks(list) {
  const prevById = new Map(fallbackItems.map((it) => [it.id, it]));
  fallbackItems = list.map((raw) => {
    const prev = prevById.get(raw.id);
    const sameUrl = prev && prev.openai_base_url === (raw.openai_base_url || '');
    return {
      id: raw.id || nextFallbackId(),
      priority: Number.isInteger(raw.priority) ? raw.priority : 1,
      backend: raw.backend || 'google_web',
      openai_base_url: raw.openai_base_url || '',
      openai_model: raw.openai_model || '',
      openai_prompt_style: raw.openai_prompt_style || 'auto',
      openai_api_key_set: Boolean(raw.openai_api_key_set),
      openai_api_key_input: '',
      clear_api_key: false,
      translate_ttl: Number.isInteger(raw.translate_ttl) ? raw.translate_ttl : 0,
      models: sameUrl ? prev.models : null,
      modelsStatus: sameUrl ? prev.modelsStatus : '',
      modelsStatusKind: sameUrl ? prev.modelsStatusKind : null,
      modelsTimer: null,
      modelsCacheKey: sameUrl ? prev.modelsCacheKey : null,
      customModel: false,
    };
  });
  renderFallbacksList();
  for (const item of fallbackItems) {
    if (item.backend === 'openai' && item.openai_base_url.trim()) {
      loadFallbackModels(item, false);
    }
  }
}

function markFallbackDirty() {
  $('field-translate_fallbacks')?.classList.remove('invalid');
  if ($('msg').textContent && !$('msg').classList.contains('error')) {
    setMessage('', false);
  }
  updateDirty();
}

function syncFallbackModelPicker(item, select, input, statusEl) {
  setModelStatus(statusEl, item.modelsStatus, item.modelsStatusKind);
  const current = (item.openai_model || '').trim();
  if (!Array.isArray(item.models) || item.models.length === 0) {
    select.parentElement.hidden = true;
    input.hidden = false;
    return;
  }
  select.parentElement.hidden = false;
  populateModelSelect(select, item.models, current);
  if (item.customModel) {
    select.value = '__custom__';
    input.hidden = false;
  } else if (!current) {
    select.value = '';
    input.hidden = true;
  } else if (item.models.some((m) => m.id === current)) {
    select.value = current;
    input.hidden = true;
  } else {
    select.value = '__custom__';
    input.hidden = false;
  }
}

async function loadFallbackModels(item, force, els) {
  const baseUrl = (item.openai_base_url || '').trim();
  const apiKey = (item.openai_api_key_input || '').trim();
  const cacheKey = `${baseUrl}\n${apiKey}`;
  const card = els?.card || document.querySelector(`.fallback-item[data-fallback-id="${item.id}"]`);
  const statusEl = els?.statusEl || card?.querySelector('.model-status');
  const select = els?.select || card?.querySelector('.fb-model-select');
  const input = els?.input || card?.querySelector('.fb-model-input');
  const btn = els?.btn || card?.querySelector('.fb-refresh-btn');

  if (!baseUrl) {
    item.models = null;
    item.modelsCacheKey = null;
    item.modelsStatus = '';
    item.modelsStatusKind = null;
    if (select && input) syncFallbackModelPicker(item, select, input, statusEl);
    return;
  }
  if (!force && item.modelsCacheKey === cacheKey && item.models !== null) {
    if (select && input) syncFallbackModelPicker(item, select, input, statusEl);
    return;
  }
  if (btn) btn.disabled = true;
  item.modelsStatus = 'Checking…';
  item.modelsStatusKind = null;
  setModelStatus(statusEl, item.modelsStatus, null);
  try {
    const result = await fetchModelsList({ baseUrl, apiKey, fallbackId: item.id });
    item.modelsCacheKey = cacheKey;
    if (result.models && result.models.length > 0) {
      item.models = result.models;
      const n = result.models.length;
      item.modelsStatus = `Connected · ${n} ${n === 1 ? 'model' : 'models'}`;
      item.modelsStatusKind = 'ok';
    } else if (result.error) {
      item.models = null;
      item.modelsStatus = result.error;
      item.modelsStatusKind = 'err';
    } else {
      item.models = [];
      item.modelsStatus = 'Connected · 0 models';
      item.modelsStatusKind = 'ok';
    }
  } catch {
    item.models = null;
    item.modelsStatus = 'Offline / unreachable';
    item.modelsStatusKind = 'err';
  } finally {
    if (btn) btn.disabled = false;
    if (select && input) syncFallbackModelPicker(item, select, input, statusEl);
  }
}

function makeSelectChevron() {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('class', 'ico-sm select-chevron');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('fill', 'none');
  svg.setAttribute('stroke', 'currentColor');
  svg.setAttribute('stroke-width', '2');
  svg.setAttribute('stroke-linecap', 'round');
  svg.setAttribute('stroke-linejoin', 'round');
  svg.setAttribute('aria-hidden', 'true');
  const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
  path.setAttribute('d', 'm6 9 6 6 6-6');
  svg.appendChild(path);
  return svg;
}

function updateFallbackKeyBadge(item, badge, btn) {
  badge.classList.remove('is-set', 'is-unset', 'is-clearing');
  if (item.clear_api_key) {
    badge.textContent = 'will clear';
    badge.classList.add('is-clearing');
  } else if (item.openai_api_key_set) {
    badge.textContent = 'set';
    badge.classList.add('is-set');
  } else {
    badge.textContent = 'not set';
    badge.classList.add('is-unset');
  }
  btn.hidden = !item.openai_api_key_set;
  btn.textContent = item.clear_api_key ? 'Undo' : 'Clear';
  btn.classList.toggle('danger', !item.clear_api_key);
  btn.classList.toggle('ghost', item.clear_api_key);
}

function renderFallbacksList() {
  const container = $('fallback-list');
  if (!container) return;
  container.replaceChildren();
  if (fallbackItems.length === 0) {
    const empty = document.createElement('p');
    empty.className = 'fallback-empty';
    empty.textContent = 'No fallbacks configured.';
    container.appendChild(empty);
    syncPipelinePanel();
    return;
  }

  const backends = lastView?.choices?.translate_backends || Object.keys(BACKEND_LABELS);
  const promptStyles = lastView?.choices?.openai_prompt_styles || Object.keys(PROMPT_STYLE_LABELS);

  for (let idx = 0; idx < fallbackItems.length; idx += 1) {
    const item = fallbackItems[idx];
    const card = document.createElement('div');
    card.className = 'fallback-item';
    card.dataset.fallbackId = item.id;
    card.style.setProperty('--fb-h', String(FALLBACK_HUES[idx % FALLBACK_HUES.length]));

    // Top bar: Priority, Backend, Remove
    const head = document.createElement('div');
    head.className = 'fallback-head';

    const priWrap = document.createElement('div');
    priWrap.className = 'field fallback-priority';
    const priLabel = document.createElement('label');
    priLabel.textContent = 'Priority';
    const priInput = document.createElement('input');
    priInput.type = 'number';
    priInput.min = '1';
    priInput.max = '999';
    priInput.step = '1';
    priInput.inputMode = 'numeric';
    priInput.value = String(item.priority);
    priInput.setAttribute('aria-label', `Fallback ${idx + 1} priority`);
    priInput.addEventListener('input', () => {
      const n = Number(priInput.value);
      item.priority = Number.isFinite(n) ? n : 0;
      markFallbackDirty();
    });
    priWrap.append(priLabel, priInput);

    const beWrap = document.createElement('div');
    beWrap.className = 'field fallback-backend';
    const beLabel = document.createElement('label');
    beLabel.textContent = 'Backend';
    const beSelectWrap = document.createElement('div');
    beSelectWrap.className = 'select-wrap';
    const beSelect = document.createElement('select');
    beSelect.setAttribute('aria-label', `Fallback ${idx + 1} backend`);
    for (const code of backends) {
      beSelect.add(new Option(BACKEND_LABELS[code] || code, code));
    }
    beSelect.value = item.backend;
    beSelectWrap.append(beSelect, makeSelectChevron());
    beWrap.append(beLabel, beSelectWrap);

    const removeBtn = document.createElement('button');
    removeBtn.type = 'button';
    removeBtn.className = 'btn btn-sm danger';
    removeBtn.textContent = 'Remove';
    removeBtn.setAttribute('aria-label', `Remove fallback ${idx + 1}`);
    removeBtn.addEventListener('click', () => {
      if (item.modelsTimer) clearTimeout(item.modelsTimer);
      fallbackItems = fallbackItems.filter((it) => it.id !== item.id);
      renderFallbacksList();
      markFallbackDirty();
    });

    head.append(priWrap, beWrap, removeBtn);
    card.appendChild(head);

    // OpenAI sub-grid
    const oaGrid = document.createElement('div');
    oaGrid.className = 'fallback-openai';
    oaGrid.hidden = item.backend !== 'openai';

    // Base URL
    const urlField = document.createElement('div');
    urlField.className = 'field';
    const urlHead = document.createElement('div');
    urlHead.className = 'field-head';
    const urlLabel = document.createElement('label');
    urlLabel.textContent = 'Base URL';
    urlHead.appendChild(urlLabel);
    const urlInput = document.createElement('input');
    urlInput.type = 'text';
    urlInput.autocomplete = 'off';
    urlInput.spellcheck = false;
    urlInput.placeholder = 'https://api.openai.com/v1';
    urlInput.value = item.openai_base_url;
    urlInput.setAttribute('aria-label', `Fallback ${idx + 1} base URL`);
    urlField.append(urlHead, urlInput);

    // Model picker + input + refresh
    const modelField = document.createElement('div');
    modelField.className = 'field';
    const modelHead = document.createElement('div');
    modelHead.className = 'field-head';
    const modelLabel = document.createElement('label');
    modelLabel.textContent = 'Model';
    const statusEl = document.createElement('span');
    statusEl.className = 'hint model-status';
    modelHead.append(modelLabel, statusEl);

    const modelRow = document.createElement('div');
    modelRow.className = 'input-action';
    const modelSelectWrap = document.createElement('div');
    modelSelectWrap.className = 'select-wrap';
    modelSelectWrap.style.flex = '1';
    modelSelectWrap.hidden = true;
    const modelSelect = document.createElement('select');
    modelSelect.className = 'fb-model-select';
    modelSelect.setAttribute('aria-label', `Fallback ${idx + 1} model list`);
    modelSelectWrap.append(modelSelect, makeSelectChevron());

    const modelInput = document.createElement('input');
    modelInput.type = 'text';
    modelInput.className = 'fb-model-input';
    modelInput.style.flex = '1';
    modelInput.autocomplete = 'off';
    modelInput.spellcheck = false;
    modelInput.placeholder = 'gpt-4o-mini';
    modelInput.value = item.openai_model;
    modelInput.setAttribute('aria-label', `Fallback ${idx + 1} model`);

    const refreshBtn = document.createElement('button');
    refreshBtn.type = 'button';
    refreshBtn.className = 'btn btn-sm fb-refresh-btn';
    refreshBtn.textContent = 'Refresh';
    refreshBtn.setAttribute('aria-label', `Refresh models for fallback ${idx + 1}`);

    modelRow.append(modelSelectWrap, modelInput, refreshBtn);
    modelField.append(modelHead, modelRow);

    // TTL
    const ttlField = document.createElement('div');
    ttlField.className = 'field';
    const ttlLabel = document.createElement('label');
    ttlLabel.textContent = 'Model TTL (s)';
    const ttlInput = document.createElement('input');
    ttlInput.type = 'number';
    ttlInput.min = '0';
    ttlInput.max = '86400';
    ttlInput.step = '1';
    ttlInput.inputMode = 'numeric';
    ttlInput.value = String(item.translate_ttl);
    ttlInput.setAttribute('aria-label', `Fallback ${idx + 1} model TTL`);
    ttlInput.addEventListener('input', () => {
      const n = Number(ttlInput.value);
      item.translate_ttl = Number.isFinite(n) ? n : 0;
      markFallbackDirty();
    });
    ttlField.append(ttlLabel, ttlInput);

    // Prompt style
    const psField = document.createElement('div');
    psField.className = 'field';
    const psLabel = document.createElement('label');
    psLabel.textContent = 'Prompt style';
    const psWrap = document.createElement('div');
    psWrap.className = 'select-wrap';
    const psSelect = document.createElement('select');
    psSelect.setAttribute('aria-label', `Fallback ${idx + 1} prompt style`);
    for (const code of promptStyles) {
      psSelect.add(new Option(PROMPT_STYLE_LABELS[code] || code, code));
    }
    psSelect.value = item.openai_prompt_style || 'auto';
    psSelect.addEventListener('change', () => {
      item.openai_prompt_style = psSelect.value;
      markFallbackDirty();
    });
    psWrap.append(psSelect, makeSelectChevron());
    psField.append(psLabel, psWrap);

    // API key
    const keyField = document.createElement('div');
    keyField.className = 'field field-full';
    const keyHead = document.createElement('div');
    keyHead.className = 'field-head';
    const keyLabel = document.createElement('label');
    keyLabel.textContent = 'API key';
    const keyBadge = document.createElement('span');
    keyBadge.className = 'badge status-badge is-unset';
    keyHead.append(keyLabel, keyBadge);
    const keyRow = document.createElement('div');
    keyRow.className = 'input-action';
    const keyInput = document.createElement('input');
    keyInput.type = 'password';
    keyInput.autocomplete = 'new-password';
    keyInput.spellcheck = false;
    keyInput.placeholder = 'Enter key to set or replace';
    keyInput.value = item.openai_api_key_input;
    keyInput.setAttribute('aria-label', `Fallback ${idx + 1} API key`);
    const clearKeyBtn = document.createElement('button');
    clearKeyBtn.type = 'button';
    clearKeyBtn.className = 'btn btn-sm danger';
    clearKeyBtn.setAttribute('aria-label', `Clear fallback ${idx + 1} API key`);
    keyRow.append(keyInput, clearKeyBtn);
    keyField.append(keyHead, keyRow);

    updateFallbackKeyBadge(item, keyBadge, clearKeyBtn);

    const els = { card, statusEl, select: modelSelect, input: modelInput, btn: refreshBtn };
    syncFallbackModelPicker(item, modelSelect, modelInput, statusEl);

    const scheduleFbFetch = () => {
      if (item.backend !== 'openai') return;
      if (item.modelsTimer) clearTimeout(item.modelsTimer);
      item.modelsTimer = setTimeout(() => {
        item.modelsTimer = null;
        loadFallbackModels(item, false, els);
      }, 400);
    };

    urlInput.addEventListener('input', () => {
      item.openai_base_url = urlInput.value;
      markFallbackDirty();
      scheduleFbFetch();
    });
    urlInput.addEventListener('change', () => loadFallbackModels(item, false, els));
    urlInput.addEventListener('blur', () => loadFallbackModels(item, false, els));

    keyInput.addEventListener('input', () => {
      item.openai_api_key_input = keyInput.value;
      item.clear_api_key = false;
      updateFallbackKeyBadge(item, keyBadge, clearKeyBtn);
      markFallbackDirty();
      scheduleFbFetch();
    });
    keyInput.addEventListener('change', () => loadFallbackModels(item, false, els));
    keyInput.addEventListener('blur', () => loadFallbackModels(item, false, els));

    clearKeyBtn.addEventListener('click', () => {
      item.clear_api_key = !item.clear_api_key;
      if (item.clear_api_key) {
        item.openai_api_key_input = '';
        keyInput.value = '';
      }
      updateFallbackKeyBadge(item, keyBadge, clearKeyBtn);
      markFallbackDirty();
    });

    modelSelect.addEventListener('change', () => {
      if (modelSelect.value === '__custom__') {
        item.customModel = true;
        modelInput.hidden = false;
        modelInput.focus();
      } else {
        item.customModel = false;
        item.openai_model = modelSelect.value;
        modelInput.value = modelSelect.value;
        modelInput.hidden = true;
        markFallbackDirty();
      }
    });
    modelInput.addEventListener('input', () => {
      item.openai_model = modelInput.value;
      markFallbackDirty();
    });
    refreshBtn.addEventListener('click', () => loadFallbackModels(item, true, els));

    beSelect.addEventListener('change', () => {
      item.backend = beSelect.value;
      oaGrid.hidden = item.backend !== 'openai';
      if (item.backend === 'openai' && item.openai_base_url.trim()) {
        loadFallbackModels(item, false, els);
      }
      markFallbackDirty();
    });

    oaGrid.append(urlField, modelField, ttlField, psField, keyField);
    card.appendChild(oaGrid);
    container.appendChild(card);
  }
  syncPipelinePanel();
}

function updateApiKeyUi() {
  const isSet = Boolean(lastView?.fields?.openai_api_key?.set);
  const badge = $('badge-openai_api_key');
  const btn = $('btn-clear-api-key');

  badge.classList.remove('is-set', 'is-unset', 'is-clearing');
  if (clearApiKey) {
    badge.textContent = 'will clear';
    badge.classList.add('is-clearing');
  } else if (isSet) {
    badge.textContent = 'set';
    badge.classList.add('is-set');
  } else {
    badge.textContent = 'not set';
    badge.classList.add('is-unset');
  }

  btn.hidden = !isSet;
  btn.textContent = clearApiKey ? 'Undo' : 'Clear';
  btn.classList.toggle('danger', !clearApiKey);
  btn.classList.toggle('ghost', clearApiKey);
}

const PROMPT_STYLE_LABELS = {
  auto: 'Auto-detect (from model)',
  plamo: 'PLaMo',
  index: 'Index (numbered lines)',
  gemma: 'Gemma / TranslateGemma',
  chat_json: 'Generic (Chat JSON)',
};

function renderChoices(choices) {
  if (!choices) {
    return;
  }
  const backendEl = $('translate_backend');
  if (Array.isArray(choices.translate_backends)) {
    backendEl.replaceChildren(
      ...choices.translate_backends.map((code) => new Option(BACKEND_LABELS[code] || code, code)),
    );
  }
  const promptEl = $('openai_prompt_style');
  if (promptEl && Array.isArray(choices.openai_prompt_styles)) {
    promptEl.replaceChildren(
      ...choices.openai_prompt_styles.map(
        (code) => new Option(PROMPT_STYLE_LABELS[code] || code, code),
      ),
    );
  }
  const targetEl = $('translate_target');
  if (Array.isArray(choices.translate_languages)) {
    targetEl.replaceChildren(
      ...choices.translate_languages.map((lang) => new Option(lang.label, lang.code)),
    );
  }
  if (Array.isArray(choices.fonts)) {
    fontChoices = choices.fonts;
  }
}

function rgbToHex(rgb) {
  if (!Array.isArray(rgb) || rgb.length !== 3) {
    return '#000000';
  }
  return (
    '#' +
    rgb
      .map((n) => Math.max(0, Math.min(255, Number(n) || 0)).toString(16).padStart(2, '0'))
      .join('')
  );
}

function hexToRgb(hex) {
  if (typeof hex !== 'string' || !/^#[0-9a-fA-F]{6}$/.test(hex)) {
    return null;
  }
  return [
    parseInt(hex.slice(1, 3), 16),
    parseInt(hex.slice(3, 5), 16),
    parseInt(hex.slice(5, 7), 16),
  ];
}

function writeRegionRoles(roles) {
  const tbody = $('table-region_roles')?.querySelector('tbody');
  if (!tbody) {
    return;
  }
  tbody.replaceChildren();
  for (const role of REGION_ROLES) {
    const policy = roles[role] || { translate: true, clean: true, typeset: true };
    const tr = document.createElement('tr');
    tr.dataset.key = role;

    const nameTd = document.createElement('td');
    nameTd.textContent = role;
    tr.append(nameTd);

    for (const flag of ['translate', 'clean', 'typeset']) {
      const td = document.createElement('td');
      const cb = document.createElement('input');
      cb.type = 'checkbox';
      cb.dataset.field = flag;
      cb.checked = Boolean(policy[flag]);
      cb.setAttribute('aria-label', `${role} ${flag}`);
      cb.addEventListener('change', updateDirty);
      td.append(cb);
      tr.append(td);
    }
    tbody.append(tr);
  }
}

function readRegionRoles() {
  const tbody = $('table-region_roles')?.querySelector('tbody');
  const out = {};
  if (!tbody) {
    return out;
  }
  for (const tr of tbody.querySelectorAll('tr')) {
    const role = tr.dataset.key;
    if (!role) {
      continue;
    }
    const row = {};
    for (const flag of ['translate', 'clean', 'typeset']) {
      const cb = tr.querySelector(`input[data-field="${flag}"]`);
      row[flag] = cb ? cb.checked : true;
    }
    out[role] = row;
  }
  return out;
}

function makeColorCell(key, field, rgb) {
  const wrap = document.createElement('span');
  wrap.className = 'behavior-color-cell';
  const picker = document.createElement('input');
  picker.type = 'color';
  picker.dataset.field = field;
  picker.setAttribute('aria-label', `${key} ${field}`);
  const has = Array.isArray(rgb) && rgb.length === 3;
  picker.dataset.set = has ? '1' : '0';
  picker.classList.toggle('is-unset', !has);
  picker.value = has ? rgbToHex(rgb) : '#000000';

  const clearBtn = document.createElement('button');
  clearBtn.type = 'button';
  clearBtn.className = 'btn btn-sm ghost behavior-color-clear';
  clearBtn.textContent = '×';
  clearBtn.title = 'Clear colour override';
  clearBtn.setAttribute('aria-label', `Clear ${key} ${field}`);
  clearBtn.hidden = !has;

  picker.addEventListener('input', () => {
    picker.dataset.set = '1';
    picker.classList.remove('is-unset');
    clearBtn.hidden = false;
    updateDirty();
  });
  clearBtn.addEventListener('click', () => {
    picker.dataset.set = '0';
    picker.classList.add('is-unset');
    picker.value = '#000000';
    clearBtn.hidden = true;
    updateDirty();
  });

  wrap.append(picker, clearBtn);
  return wrap;
}

function writeStyleMap(tableId, keys, map) {
  const tbody = $(tableId)?.querySelector('tbody');
  if (!tbody) {
    return;
  }
  tbody.replaceChildren();
  for (const key of keys) {
    const ov = map[key] || {};
    const tr = document.createElement('tr');
    tr.dataset.key = key;

    const nameTd = document.createElement('td');
    nameTd.textContent = key;
    tr.append(nameTd);

    const fontTd = document.createElement('td');
    const fontSel = document.createElement('select');
    fontSel.dataset.field = 'font';
    fontSel.setAttribute('aria-label', `${key} font`);
    fontSel.add(new Option('(default)', ''));
    for (const f of fontChoices) {
      fontSel.add(new Option(f.name, f.name));
    }
    if (ov.font && ![...fontSel.options].some((o) => o.value === ov.font)) {
      fontSel.add(new Option(ov.font, ov.font));
    }
    fontSel.value = ov.font ?? '';
    fontSel.addEventListener('change', updateDirty);
    fontTd.append(fontSel);
    tr.append(fontTd);

    const scaleTd = document.createElement('td');
    const scaleIn = document.createElement('input');
    scaleIn.type = 'number';
    scaleIn.min = '0.5';
    scaleIn.max = '2.0';
    scaleIn.step = '0.05';
    scaleIn.placeholder = '1.0';
    scaleIn.dataset.field = 'font_scale';
    scaleIn.setAttribute('aria-label', `${key} font scale`);
    scaleIn.value = ov.font_scale != null ? String(ov.font_scale) : '';
    scaleIn.addEventListener('input', updateDirty);
    scaleTd.append(scaleIn);
    tr.append(scaleTd);

    const caseTd = document.createElement('td');
    const caseSel = document.createElement('select');
    caseSel.dataset.field = 'uppercase';
    caseSel.setAttribute('aria-label', `${key} uppercase`);
    caseSel.add(new Option('(default)', ''));
    caseSel.add(new Option('Uppercase', 'true'));
    caseSel.add(new Option('Preserve', 'false'));
    caseSel.value = ov.uppercase === true ? 'true' : ov.uppercase === false ? 'false' : '';
    caseSel.addEventListener('change', updateDirty);
    caseTd.append(caseSel);
    tr.append(caseTd);

    const strokeTd = document.createElement('td');
    const strokeIn = document.createElement('input');
    strokeIn.type = 'number';
    strokeIn.min = '0.0';
    strokeIn.max = '0.3';
    strokeIn.step = '0.01';
    strokeIn.placeholder = '0.07';
    strokeIn.dataset.field = 'stroke_width';
    strokeIn.setAttribute('aria-label', `${key} stroke width`);
    strokeIn.value = ov.stroke_width != null ? String(ov.stroke_width) : '';
    strokeIn.addEventListener('input', updateDirty);
    strokeTd.append(strokeIn);
    tr.append(strokeTd);

    const textTd = document.createElement('td');
    textTd.append(makeColorCell(key, 'text_color', ov.text_color));
    tr.append(textTd);

    const outlineTd = document.createElement('td');
    outlineTd.append(makeColorCell(key, 'stroke_color', ov.stroke_color));
    tr.append(outlineTd);

    tbody.append(tr);
  }
}

function readStyleMap(tableId, keys) {
  const tbody = $(tableId)?.querySelector('tbody');
  const out = {};
  if (!tbody) {
    return out;
  }
  for (const key of keys) {
    const tr = tbody.querySelector(`tr[data-key="${key}"]`);
    if (!tr) {
      continue;
    }
    const font = tr.querySelector('select[data-field="font"]')?.value || null;
    const scaleRaw = tr.querySelector('input[data-field="font_scale"]')?.value.trim() ?? '';
    const font_scale = scaleRaw === '' ? null : parseFloat(scaleRaw);
    const caseRaw = tr.querySelector('select[data-field="uppercase"]')?.value ?? '';
    const uppercase = caseRaw === 'true' ? true : caseRaw === 'false' ? false : null;
    const strokeRaw = tr.querySelector('input[data-field="stroke_width"]')?.value.trim() ?? '';
    const stroke_width = strokeRaw === '' ? null : parseFloat(strokeRaw);
    const textPicker = tr.querySelector('input[data-field="text_color"]');
    const text_color = textPicker?.dataset.set === '1' ? hexToRgb(textPicker.value) : null;
    const strokePicker = tr.querySelector('input[data-field="stroke_color"]');
    const stroke_color = strokePicker?.dataset.set === '1' ? hexToRgb(strokePicker.value) : null;

    out[key] = {
      font,
      font_scale,
      uppercase,
      text_color,
      stroke_color,
      stroke_width,
    };
  }
  return out;
}

function renderFields(view, force) {
  for (const key of KEYS) {
    const field = view.fields[key];
    renderNote(key, field);
    if (force || !isDirty(key)) {
      if (key === 'openai_api_key') {
        $('openai_api_key').value = '';
        clearApiKey = false;
        baseline[key] = JSON.stringify('');
      } else {
        if (key === 'openai_model') primaryCustomModel = false;
        writeInput(key, field.saved ?? field.default);
        baseline[key] = JSON.stringify(readInput(key));
      }
    }
  }
  updateOpenAiVisibility();
  updateApiKeyUi();
  updateDirty();
  syncPipelinePanel();
}

function formatTailPath(path) {
  if (!path || path.length <= 21) {
    return path;
  }
  const parts = path.split('/').filter(Boolean);
  if (parts.length >= 2) {
    const two = `…/${parts.slice(-2).join('/')}`;
    if (two.length <= 21) {
      return two;
    }
  }
  if (parts.length >= 1) {
    const one = `…/${parts[parts.length - 1]}`;
    if (one.length <= 21) {
      return one;
    }
  }
  return `…${path.slice(-20)}`;
}

function renderView(view, force) {
  lastView = view;
  renderStatus(view.status);
  renderChoices(view.choices);

  const cfgEl = $('config-file');
  const cfgFull = view.config_file || 'No config file (start with --config to save)';
  cfgEl.textContent = view.config_file ? formatTailPath(view.config_file) : cfgFull;
  cfgEl.title = cfgFull;

  $('log-path').hidden = !view.log_file;
  const logFull = view.log_file ?? '';
  $('log-file').textContent = logFull ? formatTailPath(logFull) : '';
  $('log-file').title = logFull;

  const banner = $('banner');
  banner.hidden = !view.file_error;
  $('banner-text').textContent = view.file_error ?? '';

  const pendingCount = KEYS.filter((k) => view.fields[k].restart_pending).length;
  const restartBanner = $('restart-banner');
  restartBanner.hidden = pendingCount === 0;
  if (pendingCount > 0) {
    $('restart-banner-text').textContent =
      pendingCount === 1
        ? '1 saved setting requires a server restart to take effect.'
        : `${pendingCount} saved settings require a server restart to take effect.`;
  }

  renderFields(view, force);
}

function setMessage(text, isError) {
  const msg = $('msg');
  msg.textContent = text;
  msg.classList.toggle('error', Boolean(isError));
  syncSavebarHint();
}

function discardChanges() {
  if (!lastView) {
    return;
  }
  clearInvalid();
  renderFields(lastView, true);
  setMessage('', false);
}

async function load() {
  try {
    renderView(await api('GET', '/v1/settings'), true);
  } catch (e) {
    setMessage(`Cannot load settings: ${e.message}`, true);
  }
  await loadUpdate();
}

function formatMbText(bytes) {
  return (bytes / 1048576).toFixed(1);
}

function setUpdatePolling(active) {
  if (active && updatePollTimer === null) {
    updatePollTimer = setInterval(loadUpdate, UPDATE_POLL_MS);
  } else if (!active && updatePollTimer !== null) {
    clearInterval(updatePollTimer);
    updatePollTimer = null;
  }
}

function renderUpdate(u) {
  const bigEl = $('update-big');
  const btn = $('btn-update');
  const statusEl = $('update-status');
  const prog = $('update-progress');
  const bar = $('update-bar');
  const fill = $('update-bar-fill');
  const progText = $('update-progress-text');

  statusEl.classList.remove('error');
  btn.classList.remove('primary');
  prog.hidden = true;
  let polling = false;
  let bigText = `v${u.current_version}`;
  let edgePct = '0%';

  switch (u.status) {
    case 'unsupported':
      statusEl.textContent = u.reason || 'Updates are only available for installed builds.';
      btn.textContent = 'Check now';
      btn.disabled = true;
      $('check_updates').disabled = true;
      updateAction = 'check';
      break;
    case 'checking':
      statusEl.textContent = 'Checking for updates…';
      btn.textContent = 'Checking…';
      btn.disabled = true;
      updateAction = 'check';
      polling = true;
      break;
    case 'up_to_date':
      statusEl.textContent = 'Up to date.';
      btn.textContent = 'Check now';
      btn.disabled = false;
      updateAction = 'check';
      edgePct = '100%';
      break;
    case 'available':
      bigText = `v${u.version}`;
      statusEl.textContent = `Version ${u.version} is available.`;
      btn.textContent = `Update to ${u.version}`;
      btn.disabled = !u.signing_configured;
      btn.classList.add('primary');
      if (!u.signing_configured) {
        statusEl.textContent = `Version ${u.version} is available (signing key not configured in this build).`;
      }
      updateAction = 'install';
      edgePct = '50%';
      break;
    case 'downloading': {
      bigText = `v${u.version}`;
      statusEl.textContent = `Downloading ${u.version}…`;
      btn.textContent = 'Downloading…';
      btn.disabled = true;
      prog.hidden = false;
      $('update-progress-label').textContent = `Downloading ${u.version}`;
      if (u.total > 0) {
        const pct = Math.min(100, Math.round((u.received / u.total) * 100));
        progText.textContent = `${pct}% · ${formatMbText(u.received)} / ${formatMbText(u.total)} MB`;
        bar.setAttribute('aria-valuemax', String(u.total));
        bar.setAttribute('aria-valuenow', String(u.received));
        edgePct = `${pct}%`;
      } else {
        progText.textContent = `${formatMbText(u.received)} MB`;
        bar.setAttribute('aria-valuenow', '0');
        edgePct = '100%';
      }
      updateAction = 'install';
      polling = true;
      break;
    }
    case 'extracting':
      bigText = `v${u.version}`;
      statusEl.textContent = `Installing ${u.version}…`;
      btn.textContent = 'Installing…';
      btn.disabled = true;
      updateAction = 'install';
      edgePct = '90%';
      polling = true;
      break;
    case 'ready_to_restart':
      bigText = `v${u.version}`;
      statusEl.textContent = `Updated to ${u.version}. Restart to apply.`;
      btn.textContent = 'Restart now';
      btn.disabled = false;
      btn.classList.add('primary');
      edgePct = '100%';
      updateAction = 'restart';
      break;
    case 'failed':
      statusEl.textContent = `Update failed: ${u.message}`;
      statusEl.classList.add('error');
      btn.textContent = 'Retry';
      btn.disabled = false;
      updateAction = 'check';
      break;
    default:
      statusEl.textContent = 'Ready to check.';
      btn.textContent = 'Check now';
      btn.disabled = false;
      updateAction = 'check';
  }
  statusEl.title = statusEl.textContent;
  const subText =
    bigText === `v${u.current_version}`
      ? u.install_kind || 'GitHub releases'
      : `Current v${u.current_version}${u.install_kind ? ` · ${u.install_kind}` : ''}`;
  $('update-subtitle').textContent = subText;
  $('update-subtitle').title = subText;
  if (bigEl) {
    bigEl.textContent = bigText;
    bigEl.title = bigText;
  }
  if (bar) {
    bar.classList.toggle(
      'is-active',
      u.status === 'available' ||
        u.status === 'downloading' ||
        u.status === 'extracting' ||
        u.status === 'ready_to_restart',
    );
    bar.classList.toggle('is-error', u.status === 'failed');
  }
  if (fill) {
    fill.style.width = edgePct;
  }
  setUpdatePolling(polling);
}

async function loadUpdate() {
  try {
    renderUpdate(await api('GET', '/v1/settings/update'));
  } catch {
    // ignore transient poll errors
  }
}

/** After a restart, reload the page once the server answers again (new PID/version, or back after being down). */
async function reloadWhenBack(oldVersion, oldPid) {
  const deadline = Date.now() + RESTART_WAIT_MS;
  let wentDown = false;
  while (Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, 500));
    try {
      const res = await fetch('/v1/settings', { cache: 'no-store' });
      if (!res.ok) {
        wentDown = true;
        continue;
      }
      const data = await res.json();
      const st = data && data.status;
      if (
        wentDown ||
        (oldVersion && st && st.version !== oldVersion) ||
        (oldPid && st && st.pid !== oldPid)
      ) {
        location.reload();
        return;
      }
    } catch {
      wentDown = true;
    }
  }
  setMessage('The server is taking long to restart. Refresh this page once it is back.', true);
}

async function restartServer() {
  const btn = $('btn-restart');
  const label = $('btn-restart-label');
  btn.disabled = true;
  label.textContent = 'Restarting…';
  try {
    await api('POST', '/v1/settings/restart');
    setMessage('Restarting server…', false);
    reloadWhenBack(lastView?.status?.version, lastView?.status?.pid);
  } catch (e) {
    btn.disabled = false;
    label.textContent = 'Restart server';
    setMessage(e.message, true);
  }
}

async function runUpdateAction() {
  const btn = $('btn-update');
  btn.disabled = true;
  try {
    const view = await api('POST', '/v1/settings/update', { action: updateAction });
    const action = updateAction;
    renderUpdate(view);
    if (action === 'restart') {
      setMessage('Restarting server…', false);
      reloadWhenBack(view.current_version, lastView?.status?.pid);
    }
  } catch (e) {
    setMessage(e.message, true);
    await loadUpdate();
  }
}

async function poll() {
  try {
    renderStatus((await api('GET', '/v1/settings')).status);
  } catch {
    // keep the last status; the next poll retries
  }
}

function validateChanges(changes) {
  if ('models_dir' in changes && !changes.models_dir) {
    return ['models_dir', 'Models folder must be a non-empty path.'];
  }
  if ('cache_dir' in changes && !changes.cache_dir) {
    return ['cache_dir', 'Cache directory must be a non-empty path.'];
  }
  if ('threads' in changes && (!Number.isInteger(changes.threads) || changes.threads < 0 || changes.threads > 256)) {
    return ['threads', 'CPU threads must be a whole number from 0 (auto) to 256.'];
  }
  if ('fetch_concurrency' in changes && (!Number.isInteger(changes.fetch_concurrency) || changes.fetch_concurrency < 1 || changes.fetch_concurrency > 32)) {
    return ['fetch_concurrency', 'Fetch concurrency must be a whole number from 1 to 32.'];
  }
  if ('translate_concurrency' in changes && (!Number.isInteger(changes.translate_concurrency) || changes.translate_concurrency < 1 || changes.translate_concurrency > 32)) {
    return ['translate_concurrency', 'Translation concurrency must be a whole number from 1 to 32.'];
  }
  if ('mocr_batch_size' in changes && (!Number.isInteger(changes.mocr_batch_size) || changes.mocr_batch_size < 1 || changes.mocr_batch_size > 16)) {
    return ['mocr_batch_size', 'OCR encoder batch size must be a whole number from 1 to 16.'];
  }
  if ('job_idle_minutes' in changes && (!Number.isInteger(changes.job_idle_minutes) || changes.job_idle_minutes < 1 || changes.job_idle_minutes > 1440)) {
    return ['job_idle_minutes', 'Job idle timeout must be a whole number from 1 to 1440 minutes.'];
  }
  if ('inpaint_dilate' in changes && (!Number.isInteger(changes.inpaint_dilate) || changes.inpaint_dilate < 0 || changes.inpaint_dilate > 16)) {
    return ['inpaint_dilate', 'Erase dilation must be a whole number from 0 to 16.'];
  }
  if ('cache_max_mb' in changes && (!Number.isInteger(changes.cache_max_mb) || changes.cache_max_mb < 1 || changes.cache_max_mb > 1048576)) {
    return ['cache_max_mb', 'Cache cap must be a whole number from 1 to 1048576 MB.'];
  }
  if ('render_ahead' in changes && (!Number.isInteger(changes.render_ahead) || changes.render_ahead < 0 || changes.render_ahead > 10)) {
    return ['render_ahead', 'Render pages ahead must be a whole number from 0 to 10.'];
  }
  if ('translate_ttl' in changes && (!Number.isInteger(changes.translate_ttl) || changes.translate_ttl < 0 || changes.translate_ttl > 86400)) {
    return ['translate_ttl', 'Model TTL must be a whole number from 0 to 86400.'];
  }
  if ('translate_fail_threshold' in changes && (!Number.isInteger(changes.translate_fail_threshold) || changes.translate_fail_threshold < 1 || changes.translate_fail_threshold > 20)) {
    return ['translate_fail_threshold', 'Failure threshold must be a whole number from 1 to 20.'];
  }
  if ('translate_cooldown_minutes' in changes && (!Number.isInteger(changes.translate_cooldown_minutes) || changes.translate_cooldown_minutes < 0 || changes.translate_cooldown_minutes > 1440)) {
    return ['translate_cooldown_minutes', 'Down cooldown must be a whole number from 0 to 1440 minutes.'];
  }
  if ('translate_fallbacks' in changes) {
    const list = changes.translate_fallbacks || [];
    if (list.length > 16) {
      return ['translate_fallbacks', 'At most 16 translation fallbacks are allowed.'];
    }
    for (let i = 0; i < list.length; i += 1) {
      const fb = list[i];
      if (!Number.isInteger(fb.priority) || fb.priority < 1 || fb.priority > 999) {
        return ['translate_fallbacks', `Fallback #${i + 1} priority must be a whole number from 1 to 999.`];
      }
      if (!Number.isInteger(fb.translate_ttl) || fb.translate_ttl < 0 || fb.translate_ttl > 86400) {
        return ['translate_fallbacks', `Fallback #${i + 1} Model TTL must be a whole number from 0 to 86400.`];
      }
      if (fb.backend === 'openai') {
        if (!fb.openai_base_url) {
          return ['translate_fallbacks', `Fallback #${i + 1} requires an OpenAI base URL.`];
        }
        try {
          const u = new URL(fb.openai_base_url);
          if (u.protocol !== 'http:' && u.protocol !== 'https:') {
            throw new Error('bad scheme');
          }
        } catch {
          return ['translate_fallbacks', `Fallback #${i + 1} OpenAI base URL must be a valid http(s) URL.`];
        }
      }
    }
  }
  for (const [key, [min, max, integer, label]] of Object.entries(LAYOUT_RANGES)) {
    if (!(key in changes)) {
      continue;
    }
    const v = changes[key];
    if (!Number.isFinite(v) || (integer && !Number.isInteger(v)) || v < min || v > max) {
      const shape = integer ? 'a whole number' : 'a number';
      const fmt = (n) => (integer ? String(n) : n.toFixed(2));
      return [key, `${label} must be ${shape} from ${fmt(min)} to ${fmt(max)}.`];
    }
  }
  for (const key of ['region_styles', 'role_styles']) {
    if (!(key in changes)) {
      continue;
    }
    for (const [name, ov] of Object.entries(changes[key] || {})) {
      if (ov.font_scale != null && (!Number.isFinite(ov.font_scale) || ov.font_scale < 0.5 || ov.font_scale > 2.0)) {
        return [key, `${name} font_scale must be between 0.5 and 2.0.`];
      }
      if (ov.stroke_width != null && (!Number.isFinite(ov.stroke_width) || ov.stroke_width < 0.0 || ov.stroke_width > 0.3)) {
        return [key, `${name} stroke_width must be between 0.0 and 0.3.`];
      }
    }
  }
  return null;
}

async function save(event) {
  event.preventDefault();
  clearInvalid();
  const changes = {};
  for (const key of KEYS) {
    if (isDirty(key)) {
      changes[key] = readInput(key);
    }
  }
  if (Object.keys(changes).length === 0) {
    setMessage('Nothing to save.', false);
    return;
  }
  const invalid = validateChanges(changes);
  if (invalid) {
    $(`field-${invalid[0]}`).classList.add('invalid');
    setMessage(invalid[1], true);
    return;
  }
  try {
    renderView(await api('PUT', '/v1/settings', changes), true);
    const readsPages = OCR_LAYOUT_KEYS.some((key) => key in changes);
    setMessage(readsPages ? `Settings saved. ${OCR_LAYOUT_NOTE}` : 'Settings saved.', false);
  } catch (e) {
    setMessage(e.message, true);
    markInvalid(e.message);
  }
}

function hideClearConfirm() {
  if (clearTimer !== null) {
    clearTimeout(clearTimer);
    clearTimer = null;
  }
  $('clear-confirm').hidden = true;
  $('btn-clear').hidden = false;
}

function showClearConfirm() {
  $('btn-clear').hidden = true;
  $('clear-confirm').hidden = false;
  clearTimer = setTimeout(hideClearConfirm, CLEAR_CONFIRM_MS);
}

async function confirmClearCache() {
  hideClearConfirm();
  try {
    const data = await api('POST', '/v1/settings/clear-cache', {});
    setMessage(`Cache cleared: ${formatMb(data.freed_bytes)} MB freed.`, false);
    await poll();
  } catch (e) {
    setMessage(e.message, true);
  }
}

async function togglePause() {
  try {
    await api('POST', '/v1/settings/pause', { paused: !paused });
    await poll();
  } catch (e) {
    setMessage(e.message, true);
  }
}

for (const key of KEYS) {
  const onEdit = () => {
    if (key === 'openai_api_key') {
      clearApiKey = false;
      updateApiKeyUi();
      schedulePrimaryModelsFetch();
    }
    if (key === 'openai_base_url') {
      schedulePrimaryModelsFetch();
    }
    if (key === 'translate_backend') {
      updateOpenAiVisibility();
      syncPipelinePanel();
    }
    if (key === 'openai_model') {
      syncOpenAiModelPicker();
      syncPipelinePanel();
    }
    $(`field-${key}`).classList.remove('invalid');
    if ($('msg').textContent && !$('msg').classList.contains('error')) {
      setMessage('', false);
    }
    updateDirty();
  };
  const target = $(key) || $(`table-${key}`);
  if (target) {
    target.addEventListener('input', onEdit);
    target.addEventListener('change', onEdit);
  }
}

$('btn-clear-api-key').addEventListener('click', () => {
  clearApiKey = !clearApiKey;
  if (clearApiKey) {
    $('openai_api_key').value = '';
  }
  $('field-openai_api_key').classList.remove('invalid');
  updateApiKeyUi();
  updateDirty();
});

$('form').addEventListener('submit', save);
$('btn-discard').addEventListener('click', discardChanges);
$('btn-clear').addEventListener('click', showClearConfirm);
$('btn-clear-confirm').addEventListener('click', confirmClearCache);
$('btn-clear-cancel').addEventListener('click', hideClearConfirm);
$('btn-pause').addEventListener('click', togglePause);
$('btn-restart').addEventListener('click', restartServer);
$('btn-update').addEventListener('click', runUpdateAction);

$('openai_model_select')?.addEventListener('change', () => {
  const val = $('openai_model_select').value;
  const input = $('openai_model');
  if (val === '__custom__') {
    primaryCustomModel = true;
    input.hidden = false;
    input.focus();
  } else {
    primaryCustomModel = false;
    input.value = val;
    input.hidden = true;
    $('field-openai_model').classList.remove('invalid');
    updateDirty();
    syncPipelinePanel();
  }
});

$('btn-refresh-models')?.addEventListener('click', () => {
  loadOpenAiModels(true);
});

for (const id of ['openai_base_url', 'openai_api_key']) {
  $(id)?.addEventListener('change', () => {
    if ($('translate_backend').value === 'openai') loadOpenAiModels(false);
  });
  $(id)?.addEventListener('blur', () => {
    if ($('translate_backend').value === 'openai') loadOpenAiModels(false);
  });
}

$('btn-add-fallback')?.addEventListener('click', () => {
  if (fallbackItems.length >= 16) {
    setMessage('At most 16 translation fallbacks are allowed.', true);
    return;
  }
  const maxPri = fallbackItems.reduce((m, it) => Math.max(m, it.priority || 0), 0);
  fallbackItems.push({
    id: nextFallbackId(),
    priority: maxPri + 1,
    backend: 'google_web',
    openai_base_url: '',
    openai_model: '',
    openai_prompt_style: 'auto',
    openai_api_key_set: false,
    openai_api_key_input: '',
    clear_api_key: false,
    translate_ttl: 0,
    models: null,
    modelsStatus: '',
    modelsStatusKind: null,
    modelsTimer: null,
    modelsCacheKey: null,
    customModel: false,
  });
  renderFallbacksList();
  markFallbackDirty();
});

function syncSavebarPadding() {
  const wrap = document.querySelector('.savebar-wrap');
  const form = $('form');
  if (wrap && form) {
    form.style.paddingBottom = wrap.hidden ? '0px' : `${wrap.offsetHeight + 12}px`;
  }
}

if (typeof ResizeObserver === 'function') {
  const wrap = document.querySelector('.savebar-wrap');
  if (wrap) {
    new ResizeObserver(syncSavebarPadding).observe(wrap);
  }
}
syncSavebarPadding();

function setMobileMenuOpen(open) {
  const side = $('sidebar');
  const btn = $('btn-menu');
  if (!side || !btn) return;
  side.classList.toggle('open', Boolean(open));
  btn.setAttribute('aria-expanded', open ? 'true' : 'false');
}

function initMobileMenu() {
  const btn = $('btn-menu');
  if (!btn) return;
  btn.addEventListener('click', () => {
    const side = $('sidebar');
    setMobileMenuOpen(!side?.classList.contains('open'));
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') setMobileMenuOpen(false);
  });
}

function activateTab(tabId, { focusTab = false, updateHash = true } = {}) {
  const tabs = Array.from(document.querySelectorAll('.tab-btn[role="tab"]'));
  const target = tabs.find((t) => t.id === tabId) || tabs[0];
  if (!target) {
    return;
  }
  activeTabId = target.id;
  for (const tab of tabs) {
    const selected = tab === target;
    tab.setAttribute('aria-selected', selected ? 'true' : 'false');
    tab.tabIndex = selected ? 0 : -1;
    const panelId = tab.getAttribute('aria-controls');
    const panel = panelId ? $(panelId) : null;
    if (panel) {
      panel.hidden = !selected;
    }
  }
  setMobileMenuOpen(false);
  syncStageHeader();
  syncSavebarHint();
  if (focusTab) {
    target.focus();
  }
  try {
    localStorage.setItem('fukidashi.settings.tab', target.id);
  } catch {
    // ignore storage restrictions
  }
  if (updateHash && history.replaceState) {
    history.replaceState(null, '', `#${target.id}`);
  }
  syncLogPolling();
}

let logsSeq = 0;
let logsPaused = false;
let logsTimer = null;

function isLogsTabActive() {
  const tab = $('tab-logs');
  return Boolean(tab && tab.getAttribute('aria-selected') === 'true');
}

async function fetchLogs() {
  if (logsPaused || !isLogsTabActive()) {
    return;
  }
  try {
    const res = await fetch(`/v1/settings/logs?after=${logsSeq}`, { cache: 'no-store' });
    if (!res.ok) {
      return;
    }
    const data = await res.json();
    if (typeof data.next_seq === 'number') {
      logsSeq = data.next_seq;
    }
    if (Array.isArray(data.lines) && data.lines.length > 0) {
      const box = $('logs-output');
      if (!box) {
        return;
      }
      const chunk = data.lines.map((entry) => entry.line).join('\n') + '\n';
      box.textContent += chunk;
      if (box.textContent.length > 200000) {
        box.textContent = box.textContent.slice(-150000);
      }
      const auto = $('logs-autoscroll');
      if (!auto || auto.checked) {
        box.scrollTop = box.scrollHeight;
      }
    }
  } catch {
    // ignore transient poll errors while restarting
  }
}

function syncLogPolling() {
  if (isLogsTabActive()) {
    if (!logsTimer) {
      fetchLogs();
      logsTimer = setInterval(fetchLogs, 1000);
    }
  } else if (logsTimer) {
    clearInterval(logsTimer);
    logsTimer = null;
  }
}

function initLogsControls() {
  const pauseBtn = $('btn-logs-pause');
  const clearBtn = $('btn-logs-clear');
  if (pauseBtn) {
    pauseBtn.addEventListener('click', () => {
      logsPaused = !logsPaused;
      pauseBtn.textContent = logsPaused ? 'Resume' : 'Pause';
      if (!logsPaused) {
        fetchLogs();
      }
    });
  }
  if (clearBtn) {
    clearBtn.addEventListener('click', () => {
      const box = $('logs-output');
      if (box) {
        box.textContent = '';
      }
    });
  }
}

initLogsControls();

function initTabs() {
  const tabs = Array.from(document.querySelectorAll('.tab-btn[role="tab"]'));
  if (!tabs.length) {
    return;
  }
  for (const tab of tabs) {
    tab.addEventListener('click', () => activateTab(tab.id));
    tab.addEventListener('keydown', (e) => {
      const idx = tabs.indexOf(tab);
      let nextIdx = -1;
      if (e.key === 'ArrowRight') {
        nextIdx = (idx + 1) % tabs.length;
      } else if (e.key === 'ArrowLeft') {
        nextIdx = (idx - 1 + tabs.length) % tabs.length;
      } else if (e.key === 'Home') {
        nextIdx = 0;
      } else if (e.key === 'End') {
        nextIdx = tabs.length - 1;
      }
      if (nextIdx >= 0) {
        e.preventDefault();
        activateTab(tabs[nextIdx].id, { focusTab: true });
      }
    });
  }
  const hashTab = location.hash.slice(1);
  let savedTab = '';
  try {
    savedTab = localStorage.getItem('fukidashi.settings.tab') || '';
  } catch {
    // ignore
  }
  const initial = tabs.find((t) => t.id === hashTab) || tabs.find((t) => t.id === savedTab) || tabs[0];
  activateTab(initial.id, { updateHash: Boolean(hashTab) });
}

initMobileMenu();
initTabs();

load();
setInterval(poll, POLL_MS);
