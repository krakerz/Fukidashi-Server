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
    case 'bubble_color_tolerance':
    case 'bubble_seal_gap':
    case 'bubble_border_inset':
      return el.value.trim() === '' ? null : Number(el.value);
    case 'openai_api_key':
      return clearApiKey ? null : el.value.trim();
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

function renderStatus(status) {
  paused = status.paused;
  $('st-version').textContent = status.version;
  $('st-device').textContent = status.device;
  $('st-queue').textContent = `${status.queue} ${status.queue === 1 ? 'page' : 'pages'}`;
  $('st-read').textContent = String(status.pages_read);
  $('st-paused').textContent = status.paused ? 'Paused' : 'Running';
  $('st-cache').textContent = `${formatMb(status.cache_bytes)} / ${status.cache_max_mb} MB`;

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
  pctPill.hidden = !hasCap;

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
  }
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
let lastOpenAiModelsBase = null;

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
  const opts = loadedOpenAiModels.map((m) => {
    const label = m.state === 'loaded' ? `${m.id} (loaded)` : m.id;
    return new Option(label, m.id);
  });
  opts.push(new Option('Custom…', '__custom__'));
  select.replaceChildren(...opts);
  const known = loadedOpenAiModels.some((m) => m.id === current);
  if (known) {
    select.value = current;
    input.hidden = true;
  } else {
    select.value = '__custom__';
    input.hidden = false;
  }
}

async function loadOpenAiModels(force) {
  const baseEl = $('openai_base_url');
  const baseUrl = baseEl ? baseEl.value.trim() : '';
  if (!baseUrl) {
    loadedOpenAiModels = null;
    syncOpenAiModelPicker();
    return;
  }
  if (!force && lastOpenAiModelsBase === baseUrl && loadedOpenAiModels !== null) {
    syncOpenAiModelPicker();
    return;
  }
  const btn = $('btn-refresh-models');
  if (btn) btn.disabled = true;
  try {
    const q = encodeURIComponent(baseUrl);
    const resp = await fetch(`/v1/settings/models?base_url=${q}`);
    if (resp.ok) {
      const data = await resp.json();
      lastOpenAiModelsBase = baseUrl;
      loadedOpenAiModels = Array.isArray(data.models) ? data.models : [];
    } else {
      loadedOpenAiModels = null;
    }
  } catch {
    loadedOpenAiModels = null;
  } finally {
    if (btn) btn.disabled = false;
    syncOpenAiModelPicker();
  }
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
        writeInput(key, field.saved ?? field.default);
        baseline[key] = JSON.stringify(readInput(key));
      }
    }
  }
  updateOpenAiVisibility();
  updateApiKeyUi();
  updateDirty();
}

function renderView(view, force) {
  lastView = view;
  renderStatus(view.status);
  renderChoices(view.choices);

  const cfgEl = $('config-file');
  const cfgText = view.config_file || 'No config file (start with --config to save)';
  cfgEl.textContent = cfgText;
  cfgEl.title = cfgText;

  $('log-path').hidden = !view.log_file;
  $('log-file').textContent = view.log_file ?? '';
  $('log-file').title = view.log_file ?? '';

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
  $('update-subtitle').textContent = `v${u.current_version} · ${u.install_kind}`;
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
      break;
    case 'available':
      statusEl.textContent = `Version ${u.version} is available.`;
      btn.textContent = `Update to ${u.version}`;
      btn.disabled = !u.signing_configured;
      btn.classList.add('primary');
      if (!u.signing_configured) {
        statusEl.textContent = `Version ${u.version} is available (signing key not configured in this build).`;
      }
      updateAction = 'install';
      break;
    case 'downloading': {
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
        fill.style.width = `${pct}%`;
      } else {
        progText.textContent = `${formatMbText(u.received)} MB`;
        bar.setAttribute('aria-valuenow', '0');
        fill.style.width = '100%';
      }
      updateAction = 'install';
      polling = true;
      break;
    }
    case 'extracting':
      statusEl.textContent = `Installing ${u.version}…`;
      btn.textContent = 'Installing…';
      btn.disabled = true;
      updateAction = 'install';
      polling = true;
      break;
    case 'ready_to_restart':
      statusEl.textContent = `Updated to ${u.version}. Restart to apply.`;
      btn.textContent = 'Restart now';
      btn.disabled = false;
      btn.classList.add('primary');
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
    }
    if (key === 'translate_backend') {
      updateOpenAiVisibility();
    }
    if (key === 'openai_model') {
      syncOpenAiModelPicker();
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
    input.hidden = false;
    input.focus();
  } else {
    input.value = val;
    input.hidden = true;
    $('field-openai_model').classList.remove('invalid');
    updateDirty();
  }
});

$('btn-refresh-models')?.addEventListener('click', () => {
  loadOpenAiModels(true);
});

function syncSavebarPadding() {
  const wrap = document.querySelector('.savebar-wrap');
  const form = $('form');
  if (wrap && form) {
    form.style.paddingBottom = `${wrap.offsetHeight + 12}px`;
  }
}

if (typeof ResizeObserver === 'function') {
  const wrap = document.querySelector('.savebar-wrap');
  if (wrap) {
    new ResizeObserver(syncSavebarPadding).observe(wrap);
  }
}
syncSavebarPadding();

function activateTab(tabId, { focusTab = false, updateHash = true } = {}) {
  const tabs = Array.from(document.querySelectorAll('.tab-btn[role="tab"]'));
  const target = tabs.find((t) => t.id === tabId) || tabs[0];
  if (!target) {
    return;
  }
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

initTabs();

load();
setInterval(poll, POLL_MS);
