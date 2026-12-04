'use strict';

const KEYS = ['listen', 'device', 'models_dir', 'inpaint', 'inpaint_dilate', 'cache_max_mb', 'allow_public', 'allowed_lrr_servers'];
const POLL_MS = 3000;
const CLEAR_CONFIRM_MS = 4000;

const $ = (id) => document.getElementById(id);

/** JSON of what each input was last filled with, to tell which ones the user changed. */
const baseline = {};
let lastView = null;
let paused = false;
let clearTimer = null;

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
    case 'inpaint':
      return el.checked;
    case 'inpaint_dilate':
    case 'cache_max_mb':
      return el.value.trim() === '' ? null : Number(el.value);
    case 'allowed_lrr_servers':
      return el.value.split('\n').map((line) => line.trim()).filter(Boolean);
    default:
      return el.value.trim();
  }
}

function writeInput(key, value) {
  const el = $(key);
  switch (key) {
    case 'allow_public':
    case 'inpaint':
      el.checked = Boolean(value);
      break;
    case 'allowed_lrr_servers':
      el.value = (value ?? []).join('\n');
      break;
    case 'device':
      if (![...el.options].some((o) => o.value === value)) {
        el.add(new Option(value, value));
      }
      el.value = value;
      break;
    default:
      el.value = value ?? '';
  }
}

function isDirty(key) {
  return JSON.stringify(readInput(key)) !== baseline[key];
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
  const key = KEYS.find((k) => message.startsWith(`${k}:`) || message.startsWith(`${k} `));
  if (key) {
    $(`field-${key}`).classList.add('invalid');
  }
}

function syncSavebarHint() {
  const hasDirty = !$('dirty-indicator').hidden;
  const hasMsg = Boolean($('msg').textContent);
  $('clean-status').hidden = hasDirty || hasMsg;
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
  syncSavebarHint();
}

function renderNote(key, field) {
  const note = $(`note-${key}`);
  note.replaceChildren();
  const parts = [];
  if (field.flag) {
    const p = document.createElement('span');
    const code = document.createElement('code');
    code.textContent = field.flag;
    p.append('Set by ', code, ` on the command line (now ${JSON.stringify(field.value)}); the saved value applies when started without it.`);
    parts.push(p);
  }
  if (field.restart_pending) {
    const p = document.createElement('span');
    p.textContent = 'Saved; restart the server to apply.';
    parts.push(p);
  }
  parts.forEach((p, i) => {
    if (i > 0) {
      note.append(' ');
    }
    note.append(p);
  });
}

function renderFields(view, force) {
  for (const key of KEYS) {
    const field = view.fields[key];
    const badge = $(`badge-${key}`);
    badge.textContent = field.apply === 'live' ? 'applies now' : 'needs restart';
    renderNote(key, field);
    if (force || !isDirty(key)) {
      writeInput(key, field.saved ?? field.default);
      baseline[key] = JSON.stringify(readInput(key));
    }
  }
  updateDirty();
}

function renderView(view, force) {
  lastView = view;
  renderStatus(view.status);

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
}

async function poll() {
  try {
    renderStatus((await api('GET', '/v1/settings')).status);
  } catch {
    // keep the last status; the next poll retries
  }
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
  if ('inpaint_dilate' in changes && (!Number.isInteger(changes.inpaint_dilate) || changes.inpaint_dilate < 0 || changes.inpaint_dilate > 16)) {
    $(`field-inpaint_dilate`).classList.add('invalid');
    setMessage('Erase dilation must be a whole number from 0 to 16.', true);
    return;
  }
  if ('cache_max_mb' in changes && !Number.isInteger(changes.cache_max_mb)) {
    $(`field-cache_max_mb`).classList.add('invalid');
    setMessage('Cache cap must be a whole number of MB.', true);
    return;
  }
  try {
    renderView(await api('PUT', '/v1/settings', changes), true);
    setMessage('Settings saved.', false);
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
    $(`field-${key}`).classList.remove('invalid');
    if ($('msg').textContent && !$('msg').classList.contains('error')) {
      setMessage('', false);
    }
    updateDirty();
  };
  $(key).addEventListener('input', onEdit);
  $(key).addEventListener('change', onEdit);
}

$('form').addEventListener('submit', save);
$('btn-discard').addEventListener('click', discardChanges);
$('btn-clear').addEventListener('click', showClearConfirm);
$('btn-clear-confirm').addEventListener('click', confirmClearCache);
$('btn-clear-cancel').addEventListener('click', hideClearConfirm);
$('btn-pause').addEventListener('click', togglePause);

load();
setInterval(poll, POLL_MS);
