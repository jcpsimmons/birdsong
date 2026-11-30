import {
  TOPIC_PRESETS,
  DEFAULT_TOPIC,
  estimateFit,
  normalizeHandle,
} from '../../packages/core/src/index.js';

const BIRD_SVG = `
<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <path d="M16 7h.01" />
  <path d="M3.4 18H12a8 8 0 0 0 8-8V7a4 4 0 0 0-7.28-2.3L2 20" />
  <path d="m20 7 2 .5-2 .5" />
  <path d="M10 18v3" />
  <path d="M14 17.75V21" />
  <path d="M7 18a6 6 0 0 0 3.84-10.61" />
</svg>`;

let activePopover = null;
let activeToolbarBtn = null;
let scanScheduled = false;
let latestProgressText = '';
let latestModelStatus = 'idle';

function sendBgMessage(type, payload = {}) {
  return new Promise((resolve, reject) => {
    try {
      chrome.runtime.sendMessage({ type, payload }, (res) => {
        const err = chrome.runtime.lastError;
        if (err) {
          reject(new Error(err.message));
          return;
        }
        resolve(res || { ok: false, error: 'Empty response from extension background' });
      });
    } catch (err) {
      reject(err);
    }
  });
}

function getTopicList() {
  const raw = Array.isArray(TOPIC_PRESETS)
    ? TOPIC_PRESETS
    : Object.entries(TOPIC_PRESETS || {}).map(([id, v]) =>
        typeof v === 'string'
          ? { id, label: `${id[0].toUpperCase()}${id.slice(1)} — ${v}`, prompt: v }
          : { id, ...v }
      );
  const items = raw.map((item, idx) => {
    if (typeof item === 'string') {
      return { id: item, label: item, prompt: item };
    }
    const prompt = item.prompt || item.topic || item.text || '';
    const label = item.label || item.name || prompt || item.id;
    return { id: item.id || `topic-${idx}`, label, prompt };
  });
  return items;
}

function parseFitInfo(message) {
  const raw = message || '';
  try {
    const fit = estimateFit(raw);
    if (fit && typeof fit === 'object') {
      const bytes =
        fit.packedBytes ?? fit.bestBytes ?? fit.compressedBytes ?? fit.originalBytes ?? 0;
      const maxSingle = fit.maxPayloadBytes ?? 42;
      const tweets = fit.chunksNeeded ?? (fit.fitsSingle ? 1 : Math.ceil(bytes / Math.max(1, maxSingle - 1)));
      const compressed = Boolean(fit.compressed);
      return { bytes, maxSingle, tweets: Math.max(1, tweets), compressed };
    }
  } catch {
    // Fallback if estimateFit throws on empty/unusual input
  }
  const bytes = new TextEncoder().encode(raw).length;
  const tweets = bytes <= 42 ? 1 : Math.ceil(bytes / 41);
  return { bytes, maxSingle: 42, tweets: Math.max(1, tweets), compressed: false };
}

function formatProgressBadge(msg) {
  if (!msg) return '';
  if (msg.status === 'ready') return 'Ready';
  if (msg.status === 'error') return 'Error';
  if (msg.status === 'loading') {
    const pct =
      typeof msg.progressInfo?.progress === 'number'
        ? `${Math.round(msg.progressInfo.progress)}%`
        : typeof msg.progress?.progress === 'number'
          ? `${Math.round(msg.progress.progress)}%`
          : '...';
    return `Loading ${pct}`;
  }
  return 'Idle';
}

function updatePopoverStatusBadge() {
  if (!activePopover) return;
  const badge = activePopover.querySelector('.birdsong-brand-badge');
  if (!badge) return;
  badge.classList.remove('is-ready', 'is-error');
  if (latestModelStatus === 'ready') {
    badge.textContent = 'Ready';
    badge.classList.add('is-ready');
  } else if (latestModelStatus === 'error') {
    badge.textContent = 'Error';
    badge.classList.add('is-error');
  } else if (latestModelStatus === 'loading') {
    badge.textContent = latestProgressText || 'Loading...';
  } else {
    badge.textContent = 'Idle';
  }
}

chrome.runtime.onMessage.addListener((msg) => {
  if (msg?.type === 'MODEL_PROGRESS') {
    latestModelStatus = msg.status || 'idle';
    latestProgressText = formatProgressBadge(msg);
    updatePopoverStatusBadge();

    document.querySelectorAll('.birdsong-decode-card[data-birdsong-pending="1"]').forEach((card) => {
      const body = card.querySelector('.birdsong-decode-body');
      if (body && latestModelStatus === 'loading') {
        body.textContent = `Loading local SmolLM2 model (${latestProgressText})...`;
      }
    });
  }
});

function closePopover() {
  if (activePopover) {
    activePopover.remove();
    activePopover = null;
  }
  if (activeToolbarBtn) {
    activeToolbarBtn.setAttribute('aria-expanded', 'false');
    activeToolbarBtn = null;
  }
}

function findDraftEditor(anchorBtn) {
  const scope =
    anchorBtn.closest('[data-testid="composer"]') ||
    anchorBtn.closest('[role="dialog"]') ||
    anchorBtn.closest('main') ||
    document;

  return (
    scope.querySelector('[data-testid="tweetTextarea_0"] [contenteditable="true"]') ||
    scope.querySelector('[data-testid="tweetTextarea_0"]') ||
    scope.querySelector('[role="textbox"][contenteditable="true"]')
  );
}

function insertIntoDraftEditor(anchorBtn, text) {
  const editor = findDraftEditor(anchorBtn);
  if (!editor) return false;

  editor.focus();

  // Select any existing text only if we want clean paste? Better to insert at selection or select-all when non-empty?
  // Using synthetic ClipboardEvent('paste') as primary DraftJS insertion path:
  try {
    const dt = new DataTransfer();
    dt.setData('text/plain', text);
    const pasteEvt = new ClipboardEvent('paste', {
      bubbles: true,
      cancelable: true,
      clipboardData: dt,
    });
    editor.dispatchEvent(pasteEvt);
  } catch {
    // Fallback below
  }

  const currentText = (editor.innerText || editor.textContent || '').trim();
  if (currentText.includes(text.trim())) {
    return true;
  }

  try {
    const sel = window.getSelection();
    if (sel && sel.rangeCount === 0) {
      const range = document.createRange();
      range.selectNodeContents(editor);
      range.collapse(false);
      sel.removeAllRanges();
      sel.addRange(range);
    }
    return document.execCommand('insertText', false, text);
  } catch {
    return false;
  }
}

async function copyText(text, btn) {
  try {
    await navigator.clipboard.writeText(text);
    if (btn) {
      const orig = btn.textContent;
      btn.textContent = 'Copied!';
      setTimeout(() => {
        btn.textContent = orig;
      }, 1400);
    }
    return true;
  } catch {
    return false;
  }
}

function positionPopover(popover, anchorBtn) {
  const rect = anchorBtn.getBoundingClientRect();
  const popW = Math.min(380, window.innerWidth - 24);
  let left = rect.left;
  if (left + popW > window.innerWidth - 12) {
    left = window.innerWidth - popW - 12;
  }
  if (left < 12) left = 12;

  popover.style.left = `${left}px`;
  // Prefer placing below toolbar, or above if near bottom
  const spaceBelow = window.innerHeight - rect.bottom - 12;
  if (spaceBelow >= 340 || spaceBelow >= rect.top) {
    popover.style.top = `${Math.min(window.innerHeight - 60, rect.bottom + 8)}px`;
    popover.style.bottom = 'auto';
  } else {
    popover.style.bottom = `${Math.max(12, window.innerHeight - rect.top + 8)}px`;
    popover.style.top = 'auto';
  }
}

async function openComposePopover(anchorBtn) {
  if (activeToolbarBtn === anchorBtn && activePopover) {
    closePopover();
    return;
  }
  closePopover();

  activeToolbarBtn = anchorBtn;
  anchorBtn.setAttribute('aria-expanded', 'true');

  const popover = document.createElement('div');
  popover.className = 'birdsong-popover';
  popover.setAttribute('role', 'dialog');
  popover.setAttribute('aria-label', 'Birdsong Secret Post Composer');

  popover.innerHTML = `
    <div class="birdsong-popover-header">
      <div class="birdsong-brand">
        <span>Birdsong</span>
        <span class="birdsong-brand-badge">Idle</span>
      </div>
      <button type="button" class="birdsong-close-btn" aria-label="Close">&times;</button>
    </div>

    <div class="birdsong-field">
      <div class="birdsong-label-row">
        <label class="birdsong-label" for="bs-secret-msg">Hidden Message</label>
        <span class="birdsong-fit-meta" id="bs-fit-meta">0 / 63 B · 1 tweet</span>
      </div>
      <textarea id="bs-secret-msg" class="birdsong-textarea" placeholder="Write the secret message to hide inside your post..."></textarea>
      <div class="birdsong-fit-bar"><div class="birdsong-fit-fill" id="bs-fit-fill"></div></div>
    </div>

    <div class="birdsong-grid-2 birdsong-field">
      <div>
        <div class="birdsong-label-row">
          <label class="birdsong-label" for="bs-key-select">Key / Recipient</label>
        </div>
        <select id="bs-key-select" class="birdsong-select"></select>
      </div>
      <div>
        <div class="birdsong-label-row">
          <label class="birdsong-label" for="bs-topic-select">Cover Vibe</label>
        </div>
        <select id="bs-topic-select" class="birdsong-select"></select>
      </div>
    </div>

    <div class="birdsong-grid-2 birdsong-field" id="bs-manual-fields">
      <div>
        <div class="birdsong-label-row">
          <label class="birdsong-label" for="bs-passphrase">Passphrase</label>
        </div>
        <input id="bs-passphrase" class="birdsong-input" type="password" placeholder="Shared secret key" autocomplete="off" />
      </div>
      <div>
        <div class="birdsong-label-row">
          <label class="birdsong-label" for="bs-handle">@Handle (Optional)</label>
        </div>
        <input id="bs-handle" class="birdsong-input" type="text" placeholder="@author or blank" autocomplete="off" />
      </div>
    </div>

    <div class="birdsong-btn-row">
      <button type="button" class="birdsong-btn birdsong-btn-primary" id="bs-encode-btn">Encode into Tweet</button>
    </div>

    <div class="birdsong-status-msg" id="bs-status-msg"></div>
    <div class="birdsong-preview-list" id="bs-preview-list"></div>
  `;

  document.body.appendChild(popover);
  activePopover = popover;
  positionPopover(popover, anchorBtn);

  const closeBtn = popover.querySelector('.birdsong-close-btn');
  const msgInput = popover.querySelector('#bs-secret-msg');
  const fitMeta = popover.querySelector('#bs-fit-meta');
  const fitFill = popover.querySelector('#bs-fit-fill');
  const keySelect = popover.querySelector('#bs-key-select');
  const topicSelect = popover.querySelector('#bs-topic-select');
  const passInput = popover.querySelector('#bs-passphrase');
  const handleInput = popover.querySelector('#bs-handle');
  const encodeBtn = popover.querySelector('#bs-encode-btn');
  const statusMsg = popover.querySelector('#bs-status-msg');
  const previewList = popover.querySelector('#bs-preview-list');

  closeBtn.addEventListener('click', closePopover);

  // Populate topics
  const topics = getTopicList();
  for (const t of topics) {
    const opt = document.createElement('option');
    opt.value = t.id;
    opt.textContent = t.label;
    topicSelect.appendChild(opt);
  }
  topicSelect.value = DEFAULT_TOPIC;

  function refreshFit() {
    const fit = parseFitInfo(msgInput.value);
    const pct = fit.tweets === 1 ? Math.min(100, Math.round((fit.bytes / fit.maxSingle) * 100)) : 100;
    fitFill.style.width = `${pct}%`;
    fitFill.classList.toggle('is-warn', fit.tweets > 1);
    fitMeta.classList.toggle('is-thread', fit.tweets > 1);
    const compTag = fit.compressed ? ' (smaz)' : '';
    fitMeta.textContent =
      fit.tweets === 1
        ? `${fit.bytes} / ${fit.maxSingle} B${compTag} · 1 tweet`
        : `${fit.bytes} B${compTag} · ${fit.tweets}-tweet thread`;
    encodeBtn.textContent = fit.tweets > 1 ? `Encode ${fit.tweets}-Tweet Thread` : 'Encode into Tweet';
  }

  msgInput.addEventListener('input', refreshFit);
  refreshFit();

  let keyringEntries = [];

  function syncKeyFields() {
    const val = keySelect.value;
    if (val === '__manual__') {
      passInput.disabled = false;
      return;
    }
    const found = keyringEntries.find((k) => k.id === val);
    if (found) {
      passInput.value = found.key;
      handleInput.value = found.handle || '';
    }
  }

  keySelect.addEventListener('change', syncKeyFields);

  // Load state & status from background
  try {
    const [stateRes, statusRes] = await Promise.all([
      sendBgMessage('GET_STATE'),
      sendBgMessage('GET_STATUS').catch(() => null),
    ]);
    if (stateRes?.ok) {
      keyringEntries = stateRes.keyring || [];
      for (const entry of keyringEntries) {
        const opt = document.createElement('option');
        opt.value = entry.id;
        opt.textContent = entry.handle ? `${entry.label} (${entry.handle})` : entry.label;
        keySelect.appendChild(opt);
      }
      const manualOpt = document.createElement('option');
      manualOpt.value = '__manual__';
      manualOpt.textContent = 'Manual passphrase...';
      keySelect.appendChild(manualOpt);

      if (keyringEntries.length > 0) {
        keySelect.value = keyringEntries[0].id;
        syncKeyFields();
      } else {
        keySelect.value = '__manual__';
      }

      if (stateRes.settings?.defaultTopic) {
        topicSelect.value = stateRes.settings.defaultTopic;
      }
    }
    if (statusRes?.ok) {
      latestModelStatus = statusRes.status || 'idle';
      latestProgressText = formatProgressBadge(statusRes);
      updatePopoverStatusBadge();
    }
  } catch (err) {
    statusMsg.textContent = `Could not load settings: ${err.message}`;
    statusMsg.classList.add('is-error');
  }

  function renderEncodedTweets(tweets) {
    previewList.innerHTML = '';
    tweets.forEach((coverText, idx) => {
      const card = document.createElement('div');
      card.className = 'birdsong-preview-card';

      const head = document.createElement('div');
      head.className = 'birdsong-preview-head';
      const label = document.createElement('span');
      label.textContent =
        tweets.length > 1
          ? `Tweet ${idx + 1}/${tweets.length} · ${coverText.length}/280 chars`
          : `Cover Post · ${coverText.length}/280 chars`;
      head.appendChild(label);

      const body = document.createElement('div');
      body.className = 'birdsong-preview-text';
      body.textContent = coverText;

      const actions = document.createElement('div');
      actions.className = 'birdsong-btn-row';

      const insertBtn = document.createElement('button');
      insertBtn.type = 'button';
      insertBtn.className = 'birdsong-btn birdsong-btn-primary';
      insertBtn.textContent = 'Insert into Post';
      insertBtn.addEventListener('click', () => {
        const ok = insertIntoDraftEditor(anchorBtn, coverText);
        if (ok) {
          insertBtn.textContent = 'Inserted!';
          setTimeout(() => {
            insertBtn.textContent = 'Insert into Post';
          }, 1500);
        } else {
          statusMsg.textContent = 'Could not focus X post box — use Copy and paste manually.';
          statusMsg.classList.add('is-error');
        }
      });

      const copyBtn = document.createElement('button');
      copyBtn.type = 'button';
      copyBtn.className = 'birdsong-btn';
      copyBtn.textContent = 'Copy';
      copyBtn.addEventListener('click', () => copyText(coverText, copyBtn));

      actions.appendChild(insertBtn);
      actions.appendChild(copyBtn);

      card.appendChild(head);
      card.appendChild(body);
      card.appendChild(actions);
      previewList.appendChild(card);
    });
  }

  encodeBtn.addEventListener('click', async () => {
    const message = msgInput.value;
    const key = passInput.value;
    const handle = normalizeHandle(handleInput.value);
    const topic = topicSelect.value || DEFAULT_TOPIC;

    if (!message) {
      statusMsg.textContent = 'Enter a secret message to encode.';
      statusMsg.classList.add('is-error');
      return;
    }
    if (!key) {
      statusMsg.textContent = 'Enter or select a shared passphrase.';
      statusMsg.classList.add('is-error');
      return;
    }

    encodeBtn.disabled = true;
    statusMsg.classList.remove('is-error');
    statusMsg.textContent =
      latestModelStatus === 'ready'
        ? 'Generating steganographic cover text...'
        : 'Loading local SmolLM2 model and encoding...';
    previewList.innerHTML = '';

    try {
      const fit = parseFitInfo(message);
      const msgType = fit.tweets > 1 ? 'ENCODE_THREAD' : 'ENCODE';
      const res = await sendBgMessage(msgType, {
        message,
        key,
        handle,
        topic,
      });

      if (!res?.ok) {
        throw new Error(res?.error || 'Encoding failed');
      }

      const rawResult = res.result;
      let tweets = [];
      if (typeof rawResult === 'string') {
        tweets = [rawResult];
      } else if (Array.isArray(rawResult)) {
        tweets = rawResult.map((t) => (typeof t === 'string' ? t : t.coverText || t.text || ''));
      } else if (Array.isArray(rawResult?.tweets)) {
        tweets = rawResult.tweets.map((t) =>
          typeof t === 'string' ? t : t.coverText || t.text || ''
        );
      } else if (rawResult?.coverText || rawResult?.text) {
        tweets = [rawResult.coverText || rawResult.text];
      }

      tweets = tweets.filter(Boolean);
      if (tweets.length === 0) {
        throw new Error('Encoder returned empty cover text');
      }

      statusMsg.textContent =
        tweets.length > 1
          ? `Encoded into ${tweets.length} thread posts.`
          : 'Encoded! Ready to insert into X.';
      renderEncodedTweets(tweets);
    } catch (err) {
      statusMsg.textContent = err.message;
      statusMsg.classList.add('is-error');
    } finally {
      encodeBtn.disabled = false;
    }
  });
}

function bindComposeToolbars() {
  const toolbars = document.querySelectorAll('[data-testid="toolBar"]');
  for (const toolbar of toolbars) {
    if (toolbar.dataset.birdsongBound === '1') continue;
    toolbar.dataset.birdsongBound = '1';

    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'birdsong-toolbar-btn';
    btn.title = 'Birdsong: Hide encrypted message in post';
    btn.setAttribute('aria-label', 'Birdsong secret composer');
    btn.setAttribute('aria-expanded', 'false');
    btn.innerHTML = BIRD_SVG;
    btn.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      openComposePopover(btn);
    });

    const iconTray = toolbar.querySelector('[role="tablist"]') || toolbar.firstElementChild || toolbar;
    iconTray.appendChild(btn);
  }
}

function extractTweetHandle(article) {
  const userNameEl = article.querySelector('[data-testid="User-Name"]');
  if (!userNameEl) return '';

  const spans = userNameEl.querySelectorAll('span, a');
  for (const el of spans) {
    const txt = (el.textContent || '').trim();
    if (/^@[A-Za-z0-9_]{1,15}$/.test(txt)) {
      return normalizeHandle(txt);
    }
  }

  const profileLink = userNameEl.querySelector('a[href^="/"]');
  if (profileLink) {
    const href = profileLink.getAttribute('href') || '';
    const seg = href.split('/').filter(Boolean)[0] || '';
    if (/^[A-Za-z0-9_]{1,15}$/.test(seg)) {
      return normalizeHandle(seg);
    }
  }
  return '';
}

function extractTweetText(article) {
  const textEl = article.querySelector('[data-testid="tweetText"]');
  if (!textEl) return '';
  return (textEl.innerText || textEl.textContent || '').trim();
}

function upsertTweetDecodeCard(article, { mode, title, body, copyable = false }) {
  const existing = article.querySelector('.birdsong-decode-card');
  if (existing) existing.remove();

  const card = document.createElement('div');
  card.className = 'birdsong-decode-card';
  if (mode === 'muted') card.classList.add('is-muted');
  if (mode === 'error') card.classList.add('is-error');
  if (mode === 'loading') card.dataset.birdsongPending = '1';

  const header = document.createElement('div');
  header.className = 'birdsong-decode-header';

  const meta = document.createElement('div');
  meta.className = 'birdsong-decode-meta';
  meta.textContent = title;

  const actions = document.createElement('div');
  actions.className = 'birdsong-decode-actions';

  if (copyable && body) {
    const copyBtn = document.createElement('button');
    copyBtn.type = 'button';
    copyBtn.className = 'birdsong-mini-btn';
    copyBtn.textContent = 'Copy';
    copyBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      copyText(body, copyBtn);
    });
    actions.appendChild(copyBtn);
  }

  const dismissBtn = document.createElement('button');
  dismissBtn.type = 'button';
  dismissBtn.className = 'birdsong-mini-btn';
  dismissBtn.textContent = 'Dismiss';
  dismissBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    card.remove();
  });
  actions.appendChild(dismissBtn);

  header.appendChild(meta);
  header.appendChild(actions);

  const bodyEl = document.createElement('div');
  bodyEl.className = 'birdsong-decode-body';
  bodyEl.textContent = body;

  card.appendChild(header);
  card.appendChild(bodyEl);

  const tweetTextEl = article.querySelector('[data-testid="tweetText"]');
  if (tweetTextEl && tweetTextEl.parentElement) {
    tweetTextEl.insertAdjacentElement('afterend', card);
  } else {
    const group = article.querySelector('[role="group"]');
    if (group && group.parentElement) {
      group.parentElement.insertBefore(card, group);
    } else {
      article.appendChild(card);
    }
  }
}

async function handleTweetDecode(article, btn) {
  const coverText = extractTweetText(article);
  if (!coverText) {
    upsertTweetDecodeCard(article, {
      mode: 'muted',
      title: 'Birdsong',
      body: 'No post text found to decode.',
    });
    return;
  }

  const handle = extractTweetHandle(article);
  btn.classList.add('is-loading');

  upsertTweetDecodeCard(article, {
    mode: 'loading',
    title: 'Birdsong · Checking keyring',
    body:
      latestModelStatus === 'ready'
        ? 'Checking post against saved keys...'
        : 'Initializing local SmolLM2 model...',
  });

  try {
    const res = await sendBgMessage('TRY_DECODE_KEYRING', {
      coverText,
      handle,
    });

    if (!res?.ok) {
      throw new Error(res?.error || 'Decode request failed');
    }

    const decoded = res.result;
    if (decoded?.ok && typeof decoded.message === 'string') {
      btn.classList.add('is-matched');
      const matched = decoded.matchedEntry || decoded.entry;
      const keyLabel =
        matched?.label || decoded.label || decoded.keyLabel || 'Matched key';
      const handleTag = matched?.handle || decoded.handle || (handle ? `@${handle}` : '');
      const metaParts = ['Birdsong Decoded', keyLabel];
      if (handleTag) metaParts.push(handleTag);
      if (decoded.topic) metaParts.push(decoded.topic);
      upsertTweetDecodeCard(article, {
        mode: 'matched',
        title: metaParts.join(' · '),
        body: decoded.message,
        copyable: true,
      });
    } else if (decoded?.reason === 'EMPTY_KEYRING') {
      upsertTweetDecodeCard(article, {
        mode: 'muted',
        title: 'Birdsong',
        body: 'Keyring is empty. Open the Birdsong toolbar popup to add a shared key.',
      });
    } else {
      upsertTweetDecodeCard(article, {
        mode: 'muted',
        title: 'Birdsong',
        body: 'No matching Birdsong message found for your saved keys.',
      });
    }
  } catch (err) {
    upsertTweetDecodeCard(article, {
      mode: 'error',
      title: 'Birdsong Error',
      body: err.message,
    });
  } finally {
    btn.classList.remove('is-loading');
  }
}

function bindTimelineTweets() {
  const tweets = document.querySelectorAll('article[data-testid="tweet"]');
  for (const article of tweets) {
    if (article.dataset.birdsongBound === '1') continue;
    article.dataset.birdsongBound = '1';

    const actionBar = article.querySelector('[role="group"]');
    if (!actionBar) continue;

    const wrap = document.createElement('div');
    wrap.className = 'birdsong-action-wrap';

    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'birdsong-tweet-btn';
    btn.title = 'Birdsong: Check for hidden message';
    btn.setAttribute('aria-label', 'Decode Birdsong message');
    btn.innerHTML = BIRD_SVG;
    btn.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      handleTweetDecode(article, btn);
    });

    wrap.appendChild(btn);
    actionBar.appendChild(wrap);
  }
}

function scanPage() {
  scanScheduled = false;
  bindComposeToolbars();
  bindTimelineTweets();
}

function scheduleScan() {
  if (scanScheduled) return;
  scanScheduled = true;
  requestAnimationFrame(scanPage);
}

// Close popover on outside click or Escape
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && activePopover) {
    closePopover();
  }
});

document.addEventListener('click', (e) => {
  if (!activePopover) return;
  if (activePopover.contains(e.target)) return;
  if (activeToolbarBtn && activeToolbarBtn.contains(e.target)) return;
  closePopover();
});

const observer = new MutationObserver(() => {
  scheduleScan();
});

observer.observe(document.documentElement, {
  childList: true,
  subtree: true,
});

scanPage();
