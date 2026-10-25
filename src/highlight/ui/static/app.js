const $ = (id) => document.getElementById(id);

const state = {
  projects: [],
  selected: null,
  job: null,
  es: null,
  cover: null,
  shortPicks: new Set(),
  crop: { rank: null, norm: null, dragging: false, dx: 0, dy: 0 },
  webcam: { dragging: false, x0: 0, y0: 0, x1: 0, y1: 0, norm: null },
  pendingUpload: null,
  previewTimer: 0,
};

async function api(path, opts) {
  opts = opts || {};
  const headers = { ...(opts.headers || {}) };
  const body = opts.body;
  if (typeof body === "string" && !headers["Content-Type"]) {
    headers["Content-Type"] = "application/json";
  }
  const res = await fetch(path, { ...opts, headers });
  const text = await res.text();
  let data = {};
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { detail: text };
  }
  if (!res.ok) {
    const msg = data.detail || data.error || res.statusText;
    throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
  }
  return data;
}

function logLine(line) {
  const el = $("log");
  el.textContent += (el.textContent ? "\n" : "") + line;
  el.scrollTop = el.scrollHeight;
}

function setLogStatus(text) {
  const labels = {
    queued: "в очереди",
    running: "выполняется",
    ok: "готово",
    error: "ошибка",
    cancelled: "остановлено",
    interrupted: "прервано",
  };
  const el = $("logStatus");
  el.textContent = labels[text] || text;
  // Цвет бейджа в CSS зависит от data-status; произвольные тексты — нейтральные.
  el.dataset.status = labels[text] ? text : "busy";
}

function updateJobActions() {
  const status = state.job && state.job.status;
  const active = status === "queued" || status === "running";
  $("btnJobCancel").hidden = !active;
  $("btnJobForceCancel").hidden = status !== "running";
  const jobResume = state.job && state.job.can_resume &&
    ["error", "cancelled", "interrupted"].includes(status);
  const shortFailed = state.job && ["short_draft", "short", "shortlist"].includes(state.job.kind)
    && ["error", "cancelled", "interrupted"].includes(status);
  const projectResume = state.selected && state.selected.can_resume && !active
    && !jobResume && !shortFailed;
  $("btnJobResume").hidden = !(jobResume || projectResume);
}

function watchJob(job, opts) {
  const append = Boolean(opts && opts.append);
  if (state.es) {
    state.es.close();
    state.es = null;
  }
  state.job = job;
  if (append) {
    logLine("");
    logLine(`—— ${job.label || job.kind} ——`);
  } else {
    $("log").textContent = "";
  }
  $("logTitle").textContent = job.label || "Лог";
  setLogStatus(job.status || "queued");
  updateJobActions();
  const es = new EventSource(`/api/jobs/${job.id}/log`);
  state.es = es;
  es.onmessage = (ev) => {
    let payload = {};
    try {
      payload = JSON.parse(ev.data);
    } catch {
      return;
    }
    if (payload.line) {
      logLine(payload.line);
      if (/готово:/i.test(payload.line)) schedulePreviewRefresh();
    }
    if (payload.status) {
      state.job.status = payload.status;
      state.job.error = payload.error || "";
      setLogStatus(payload.status);
      updateJobActions();
    }
    if (payload.done) {
      es.close();
      state.es = null;
      state.job.status = payload.status;
      state.job.result = payload.result || {};
      updateJobActions();
      const follow = async () => {
        if (payload.status === "ok") {
          await maybeQueueDraft(job, payload.result);
        }
        await attachNextJob(job);
      };
      if (payload.status === "ok") {
        refreshAll().then(() => {
          const id = parseVideoId($("runUrl").value);
          if (id && state.projects.some((p) => p.id === id)) selectProject(id);
          return follow();
        }).catch((err) => alert(err.message));
      } else {
        follow().catch((err) => alert(err.message));
      }
    }
  };
  es.onerror = () => {
    setLogStatus("соединение с логом прервалось");
  };
}

async function attachNextJob(finished) {
  try {
    const data = await api("/api/jobs");
    const next = data.current
      || (data.jobs || []).find((j) => ["queued", "running"].includes(j.status)
        && (!finished || j.id !== finished.id));
    if (!next || (finished && next.id === finished.id)) return;
    if (state.job && state.job.id === next.id && state.es) return;
    watchJob(next, { append: true });
  } catch (_) {
    /* keep the finished log if the next job cannot be attached */
  }
}

function showStoredJob(job) {
  state.job = job;
  $("log").textContent = (job.log_tail || []).join("\n");
  $("logTitle").textContent = job.label || "Лог";
  setLogStatus(job.status || "");
  updateJobActions();
}

async function restoreJob() {
  const data = await api("/api/jobs");
  const jobs = data.jobs || [];
  const active = data.current || jobs.find((j) => ["queued", "running"].includes(j.status));
  if (active) {
    watchJob(active);
    return;
  }
  const resumable = jobs
    .filter((j) => j.can_resume)
    .sort((a, b) => Number(b.finished || b.created || 0) - Number(a.finished || a.created || 0))[0];
  if (resumable) showStoredJob(resumable);
  else updateJobActions();
}

function runBody(forceCache = false) {
  return {
    url: $("runUrl").value,
    quality: Number($("runQuality").value),
    keep_plan: $("runKeepPlan").checked,
    from_cache: forceCache || $("runFromCache").checked,
    no_short: $("runNoShort").checked,
    video_encoder: videoEncoder(),
    asr_engine: asrEngine(),
  };
}

async function cancelCurrentJob() {
  if (!state.job || !["queued", "running"].includes(state.job.status)) return;
  const job = await api(`/api/jobs/${state.job.id}/cancel`, { method: "POST" });
  state.job = job;
  setLogStatus(job.status);
  updateJobActions();
}

async function forceCancelCurrentJob() {
  if (!state.job || state.job.status !== "running") return;
  if (!confirm(
    "Принудительная остановка завершит весь процесс сборки и на несколько секунд перезапустит UI. Продолжить?"
  )) return;
  const jobId = state.job.id;
  if (state.es) {
    state.es.close();
    state.es = null;
  }
  setLogStatus("принудительная остановка…");
  try {
    await api(`/api/jobs/${jobId}/force-cancel`, { method: "POST" });
  } catch (_) {
    // The server can exit immediately after persisting the cancellation.
  }
  setLogStatus("UI перезапускается…");
  for (let attempt = 0; attempt < 40; attempt += 1) {
    await new Promise((resolve) => setTimeout(resolve, 500));
    try {
      await api("/api/health");
      await restoreJob();
      return;
    } catch (_) {
      /* wait for the detached replacement server */
    }
  }
  setLogStatus("сервер не поднялся — обновите страницу");
}

async function shutdownUi() {
  const active = state.job && ["queued", "running"].includes(state.job.status);
  const msg = active
    ? "Идёт задача. Закрыть Highlight? Сборка оборвётся на полуслове."
    : "Закрыть Highlight? Сервер на 127.0.0.1 остановится.";
  if (!confirm(msg)) return;
  if (state.es) {
    state.es.close();
    state.es = null;
  }
  try {
    await api("/api/shutdown", { method: "POST" });
  } catch (_) {
    /* процесс мог уже выйти */
  }
  const pane = $("uiClosed");
  if (pane) pane.hidden = false;
}

function jobStreamId(job) {
  const params = (job && job.params) || {};
  return params.stream_id || parseVideoId(params.url || "") || "";
}

async function resumeCurrentJob() {
  const statusOk = state.job && ["error", "cancelled", "interrupted"].includes(state.job.status);
  const shortKind = state.job && ["short_draft", "short", "shortlist"].includes(state.job.kind);
  if (shortKind) {
    if (state.job && state.job.can_resume && statusOk) {
      releasePreviewVideos();
      const job = await api(`/api/jobs/${state.job.id}/resume`, { method: "POST" });
      watchJob(job);
    }
    return;
  }
  const savedId = jobStreamId(state.job);
  const savedMatchesSelection = !state.selected || !savedId || savedId === state.selected.id;
  if (state.job && state.job.can_resume && statusOk && savedMatchesSelection) {
    releasePreviewVideos();
    const job = await api(`/api/jobs/${state.job.id}/resume`, { method: "POST" });
    watchJob(job);
    return;
  }
  if (state.selected && state.selected.can_resume) {
    $("runFromCache").checked = true;
    await startJob("/api/jobs/run", runBody(true));
  }
}

function videoEncoder() {
  return $("videoEncoder").value === "cpu" ? "cpu" : "gpu";
}

function asrEngine() {
  return $("asrEngine").value === "gigaam" ? "gigaam" : "whisper";
}

function bindEncoder() {
  const key = "highlight.videoEncoder";
  const saved = localStorage.getItem(key);
  if (saved === "cpu" || saved === "gpu") $("videoEncoder").value = saved;
  $("videoEncoder").addEventListener("change", () => {
    localStorage.setItem(key, videoEncoder());
  });
  const asrKey = "highlight.asrEngine";
  const asrSaved = localStorage.getItem(asrKey);
  if (asrSaved === "whisper" || asrSaved === "gigaam") $("asrEngine").value = asrSaved;
  $("asrEngine").addEventListener("change", () => {
    localStorage.setItem(asrKey, asrEngine());
  });
}

async function attachSubmittedJob(job) {
  const previous = state.job;
  const keepWatching = Boolean(
    previous && ["queued", "running"].includes(previous.status)
  );
  if (keepWatching && previous.id !== job.id) {
    logLine(`[очередь] ${job.label || job.kind} — ждёт, пока закончится «${previous.label}»`);
    return job;
  }
  if (!keepWatching && job.status === "queued") {
    try {
      const data = await api("/api/jobs");
      const current = data.current;
      if (current && current.id !== job.id) {
        logLine(`[очередь] ${job.label || job.kind} — сейчас «${current.label}»`);
        watchJob(current, { append: true });
        return job;
      }
    } catch (_) {
      /* fall through and watch the submitted job */
    }
  }
  watchJob(job);
  return job;
}

async function startJob(path, body) {
  if (/short/i.test(path)) releasePreviewVideos();
  const job = await api(path, { method: "POST", body: JSON.stringify(body) });
  return attachSubmittedJob(job);
}

async function startShortlist(streamId, url) {
  return startJob("/api/jobs/shortlist", {
    stream_id: streamId || "",
    url: url || "",
    fresh: true,
  });
}

async function startDraft(streamId, skipDone) {
  if (!streamId) return null;
  return startJob("/api/jobs/short-draft", {
    stream_id: streamId,
    video_encoder: videoEncoder(),
    asr_engine: asrEngine(),
    skip_done: skipDone !== false,
  });
}

async function maybeQueueDraft(job, result) {
  if (!job || job.kind === "short_draft") return;
  const params = job.params || {};
  const afterShortlist = job.kind === "shortlist";
  const afterPreview = job.kind === "run"
    && Number(params.quality) === 240
    && !params.no_short;
  if (!afterShortlist && !afterPreview) return;
  if (afterShortlist && result && Number(result.candidates) === 0) return;
  const streamId = (result && result.stream_id)
    || params.stream_id
    || parseVideoId(params.url || $("runUrl").value)
    || (state.selected && state.selected.id)
    || "";
  if (!streamId) return;
  // «Заново по всему стриму» (fresh) — черновики тоже пересобираем с нуля.
  const force = afterShortlist && params.fresh === true;
  await startDraft(streamId, !force);
}

function renderProjects() {
  const ul = $("projectList");
  ul.innerHTML = "";
  $("emptyProjects").hidden = state.projects.length > 0;
  for (const p of state.projects) {
    const li = document.createElement("li");
    if (state.selected && state.selected.id === p.id) li.classList.add("active");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "plist-open";
    const tags = [];
    if (p.has_highlight) tags.push('<span class="tag on">mp4</span>');
    if ((p.draft_shorts || []).length) {
      tags.push(`<span class="tag on">draft×${p.draft_shorts.length}</span>`);
    }
    if (p.has_short || p.shorts_count > 0) {
      tags.push(`<span class="tag on">short${p.shorts_count > 1 ? "×" + p.shorts_count : ""}</span>`);
    }
    if (p.has_short_captions) tags.push('<span class="tag on">captions</span>');
    if (p.youtube_id) tags.push('<span class="tag on">yt</span>');
    btn.innerHTML = `<span class="t">${esc(p.title || p.id)}</span>
      <span class="muted">${esc(p.id)}</span>
      <span class="s">${tags.join("")}</span>`;
    btn.addEventListener("click", () => selectProject(p.id));
    const del = document.createElement("button");
    del.type = "button";
    del.className = "plist-del";
    del.title = "Удалить папку проекта с диска";
    del.setAttribute("aria-label", `Удалить ${p.title || p.id}`);
    del.textContent = "×";
    del.addEventListener("click", (ev) => {
      ev.stopPropagation();
      confirmDeleteProject(p);
    });
    li.appendChild(btn);
    li.appendChild(del);
    ul.appendChild(li);
  }
}

function esc(s) {
  return String(s || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function newHighlight() {
  state.selected = null;
  state.cover = null;
  state.shortPicks.clear();
  state.webcam.dragging = false;
  state.webcam.norm = null;
  $("runUrl").value = "";
  $("shortHighlightId").value = "";
  $("ytHint").textContent = "";
  $("ytTags").value = "";
  $("ytTagsHint").textContent = "Через запятую. Пустое поле + сохранить для видео — взять общие теги.";
  const img = $("webcamImg");
  img.hidden = true;
  img.removeAttribute("src");
  $("webcamRect").hidden = true;
  $("btnWebcamSave").disabled = true;
  $("coversGrid").innerHTML = "";
  applyProject(null);
  renderPreview(null);
  renderProjects();
  $("assembleCard").scrollIntoView({ behavior: "smooth", block: "start" });
  $("runUrl").focus();
}

function applyProject(p) {
  const changed = !state.selected || !p || state.selected.id !== p.id;
  if (changed) state.shortPicks.clear();
  state.selected = p;
  const on = Boolean(p);
  for (const id of ["shortCard", "coversCard", "ytCard"]) {
    $(id).classList.toggle("active", on);
    $(id).classList.toggle("dim", !on);
  }
  if (!p) {
    $("ytTags").value = "";
    $("ytTagsHint").textContent = "Через запятую. Пустое поле + сохранить для видео — взять общие теги.";
    renderShortCandidates(null);
    renderPreview(null);
    updateJobActions();
    return;
  }
  $("runUrl").value = p.url || "";
  $("shortHighlightId").value = p.youtube_id || "";
  $("ytHint").textContent = p.youtube_id
    ? `Залитый хайлайт: ${p.youtube_id}`
    : "Хайлайт на канал ещё не заливался из этой папки.";
  renderCovers(p);
  renderShortCandidates(p);
  renderPreview(p);
  updateJobActions();
}

function shortClock(seconds) {
  const value = Math.max(0, Math.floor(Number(seconds) || 0));
  const h = Math.floor(value / 3600);
  const m = Math.floor((value % 3600) / 60);
  const s = value % 60;
  return h ? `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`
    : `${m}:${String(s).padStart(2, "0")}`;
}

function renderShortCandidates(p) {
  const root = $("shortCandidates");
  const rows = (p && p.short_candidates) || [];
  root.innerHTML = "";
  $("shortCandidatesEmpty").hidden = rows.length > 0;
  for (const item of rows) {
    const row = document.createElement("div");
    row.className = "short-candidate";
    const checked = state.shortPicks.has(Number(item.rank));
    const hasCrop = Array.isArray(item.game_crop_norm) && item.game_crop_norm.length === 4;
    const draftMark = item.has_draft ? '<span class="tag on">черновик</span>' : "";
    row.innerHTML = `<input class="short-pick" type="checkbox" ${checked ? "checked" : ""}>
      <span class="copy">
        <span class="cand-head"><strong class="cand-rank">#${Number(item.rank)}</strong> <strong class="cand-title">${esc(item.title)}</strong>${draftMark}</span>
        <span class="cta cand-cta">${esc(item.cta || "")}</span>
        <span class="muted">${esc(item.reason || "")}</span>
      </span>
      <span class="tools">
        <a href="${esc(item.stream_url)}" target="_blank" rel="noopener">${shortClock(item.start)} · ${Math.round(item.duration)}с</a>
        <button type="button" class="crop-button">${hasCrop ? "Низ ✓" : "Выбрать низ"}</button>
      </span>`;
    const input = row.querySelector(".short-pick");
    input.addEventListener("change", () => {
      if (input.checked) state.shortPicks.add(Number(item.rank));
      else state.shortPicks.delete(Number(item.rank));
      $("btnShort").disabled = state.shortPicks.size === 0;
    });
    row.querySelector(".crop-button").addEventListener("click", () => {
      openGameCrop(Number(item.rank)).catch((err) => alert(err.message));
    });
    attachCandidateTextEdit(row, item, ".cand-title", "title");
    attachCandidateTextEdit(row, item, ".cand-cta", "cta");
    root.appendChild(row);
  }
  $("btnShort").disabled = state.shortPicks.size === 0;
  const btnDraft = $("btnShortDraft");
  if (btnDraft) btnDraft.disabled = rows.length === 0;
}

function attachCandidateTextEdit(row, item, selector, field) {
  const el = row.querySelector(selector);
  if (!el || !state.selected) return;
  el.classList.add("editable");
  el.title = field === "cta"
    ? "Текст чёрной плашки поверх видео — нажмите, чтобы править"
    : "Название шортса — нажмите, чтобы править";
  el.addEventListener("click", () => {
    if (el.dataset.editing) return;
    el.dataset.editing = "1";
    const input = document.createElement("input");
    input.type = "text";
    input.className = "inline-edit";
    input.value = item[field] || "";
    el.textContent = "";
    el.appendChild(input);
    input.focus();
    input.select();
    let done = false;
    const finish = async (commit) => {
      if (done) return;
      done = true;
      delete el.dataset.editing;
      const text = input.value.trim();
      if (commit && text && text !== (item[field] || "")) {
        try {
          const result = await api(
            `/api/projects/${encodeURIComponent(state.selected.id)}/short-candidates/${Number(item.rank)}/text`,
            { method: "POST", body: JSON.stringify({ [field]: text }) }
          );
          item.title = result.title;
          item.cta = result.cta;
          renderShortCandidates(state.selected);
          return;
        } catch (err) {
          alert(err.message);
        }
      }
      el.textContent = item[field] || "";
    };
    input.addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        event.preventDefault();
        finish(true);
      } else if (event.key === "Escape") {
        event.preventDefault();
        finish(false);
      }
    });
    input.addEventListener("blur", () => finish(true));
  });
}

function schedulePreviewRefresh() {
  if (state.previewTimer) return;
  state.previewTimer = setTimeout(() => {
    state.previewTimer = 0;
    refreshPreview().catch(() => {});
  }, 800);
}

async function refreshPreview() {
  const id = (state.selected && state.selected.id) || parseVideoId($("runUrl").value);
  if (!id) return;
  const p = await api(`/api/projects/${encodeURIComponent(id)}`);
  const idx = state.projects.findIndex((x) => x.id === p.id);
  if (idx >= 0) state.projects[idx] = p;
  else state.projects.unshift(p);
  if (state.selected && state.selected.id !== p.id) return;
  state.selected = p;
  renderPreview(p);
  renderShortCandidates(p);
  renderProjects();
}

function releasePreviewVideos() {
  const root = $("previewGrid");
  if (!root) return;
  root.querySelectorAll("video").forEach((video) => {
    try {
      video.pause();
    } catch (_) {
      /* ignore */
    }
    video.removeAttribute("src");
    video.load();
  });
}

function renderPreview(p) {
  const root = $("previewGrid");
  const empty = $("previewEmpty");
  if (!root || !empty) return;
  const items = (p && p.preview) || [];
  empty.hidden = items.length > 0;
  if (!items.length) {
    root.innerHTML = "";
    return;
  }
  const seen = new Set();
  for (const item of items) {
    const key = String(item.key || `${item.kind}-${item.rank}`);
    seen.add(key);
    let card = root.querySelector(`[data-key="${cssEscape(key)}"]`);
    const portrait = item.portrait !== false && item.kind !== "highlight";
    if (card) {
      card.dataset.kind = item.kind || "";
      const video = card.querySelector("video");
      if (video && video.dataset.src !== item.src) {
        try {
          video.pause();
        } catch (_) {
          /* ignore */
        }
        video.className = portrait ? "portrait" : "landscape";
        video.src = item.src;
        video.dataset.src = item.src;
        video.load();
      }
      const label = card.querySelector("span");
      if (label) label.textContent = item.label || item.title || "";
      continue;
    }
    card = document.createElement("article");
    card.className = "preview-card";
    card.dataset.key = key;
    card.dataset.kind = item.kind || "";
    card.innerHTML = `<video class="${portrait ? "portrait" : "landscape"}" controls preload="metadata" muted playsinline></video>
      <span>${esc(item.label || item.title || "")}</span>`;
    const video = card.querySelector("video");
    video.src = item.src;
    video.dataset.src = item.src;
    video.addEventListener("play", () => {
      root.querySelectorAll("video").forEach((other) => {
        if (other !== video) {
          other.muted = true;
          other.pause();
        }
      });
      video.muted = false;
    });
    root.appendChild(card);
  }
  for (const card of [...root.children]) {
    if (!seen.has(card.dataset.key)) card.remove();
  }
}

function cssEscape(value) {
  if (window.CSS && CSS.escape) return CSS.escape(value);
  return String(value).replace(/"/g, '\\"');
}

function drawGameCrop() {
  if (!state.crop.norm) return;
  const stage = $("cropStage");
  const rect = $("cropRect");
  const [left, top, right, bottom] = state.crop.norm;
  rect.style.left = `${left * stage.clientWidth}px`;
  rect.style.top = `${top * stage.clientHeight}px`;
  rect.style.width = `${(right - left) * stage.clientWidth}px`;
  rect.style.height = `${(bottom - top) * stage.clientHeight}px`;
}

async function openGameCrop(rank) {
  if (!state.selected) return;
  const data = await api(
    `/api/projects/${encodeURIComponent(state.selected.id)}/short-candidates/${rank}/frame`
  );
  state.crop.rank = rank;
  state.crop.norm = data.norm.slice();
  $("cropTitle").textContent = `Нижняя область шортса #${rank}`;
  const image = $("cropImg");
  image.onload = () => {
    drawGameCrop();
    $("cropDlg").showModal();
  };
  image.src = `${data.src}?v=${Date.now()}`;
}

function bindGameCrop() {
  const rect = $("cropRect");
  rect.addEventListener("pointerdown", (event) => {
    if (!state.crop.norm) return;
    const box = rect.getBoundingClientRect();
    state.crop.dragging = true;
    state.crop.dx = event.clientX - box.left;
    state.crop.dy = event.clientY - box.top;
    rect.setPointerCapture(event.pointerId);
  });
  rect.addEventListener("pointermove", (event) => {
    if (!state.crop.dragging || !state.crop.norm) return;
    const stage = $("cropStage").getBoundingClientRect();
    const width = state.crop.norm[2] - state.crop.norm[0];
    const height = state.crop.norm[3] - state.crop.norm[1];
    const left = Math.max(
      0,
      Math.min(1 - width, (event.clientX - stage.left - state.crop.dx) / stage.width)
    );
    const top = Math.max(
      0,
      Math.min(1 - height, (event.clientY - stage.top - state.crop.dy) / stage.height)
    );
    state.crop.norm = [left, top, left + width, top + height];
    drawGameCrop();
  });
  const stop = () => { state.crop.dragging = false; };
  rect.addEventListener("pointerup", stop);
  rect.addEventListener("pointercancel", stop);
  window.addEventListener("resize", drawGameCrop);
  $("btnCropSave").addEventListener("click", async () => {
    if (!state.selected || !state.crop.norm || !state.crop.rank) return;
    try {
      const rank = state.crop.rank;
      const result = await api(
        `/api/projects/${encodeURIComponent(state.selected.id)}/short-candidates/${rank}/crop`,
        { method: "POST", body: JSON.stringify({ norm: state.crop.norm }) }
      );
      const item = (state.selected.short_candidates || []).find(
        (candidate) => Number(candidate.rank) === Number(rank)
      );
      if (item) item.game_crop_norm = result.norm;
      $("cropDlg").close();
      renderShortCandidates(state.selected);
    } catch (err) {
      alert(err.message);
    }
  });
}

function renderCovers(p) {
  const grid = $("coversGrid");
  grid.innerHTML = "";
  const names = (p && p.covers_ab) || [];
  if (!p || !names.length) return;
  for (const name of names) {
    const lab = document.createElement("label");
    if (state.cover === name) lab.classList.add("picked");
    lab.innerHTML = `<img src="/api/files/${encodeURIComponent(p.id)}/highlight/covers_ab/${encodeURIComponent(name)}" alt="">
      <span><input type="radio" name="coverPick" value="${esc(name)}"> ${esc(name)}</span>`;
    lab.querySelector("input").checked = state.cover === name;
    lab.querySelector("input").addEventListener("change", () => {
      state.cover = name;
      renderCovers(state.selected);
    });
    grid.appendChild(lab);
  }
}

async function loadTags(streamId) {
  const qs = streamId ? `?stream_id=${encodeURIComponent(streamId)}` : "";
  try {
    const data = await api(`/api/tags${qs}`);
    $("ytTags").value = data.text || "";
    $("ytTagsHint").textContent = data.hint || "";
  } catch (err) {
    $("ytTagsHint").textContent = err.message;
  }
}

async function saveTags(scope) {
  if (scope === "project" && !state.selected) return;
  const data = await api("/api/tags", {
    method: "PUT",
    body: JSON.stringify({
      stream_id: state.selected ? state.selected.id : null,
      scope,
      text: $("ytTags").value,
    }),
  });
  $("ytTags").value = data.text || "";
  $("ytTagsHint").textContent = data.hint || "сохранено";
}

function tagsText() {
  return $("ytTags").value;
}

async function selectProject(id) {
  const p = await api(`/api/projects/${encodeURIComponent(id)}`);
  state.cover = null;
  applyProject(p);
  renderProjects();
  await loadTags(p.id);
}

async function loadProjects() {
  const data = await api("/api/projects");
  state.projects = data.projects || [];
  if (state.selected) {
    const fresh = state.projects.find((x) => x.id === state.selected.id);
    if (fresh) applyProject(fresh);
  }
  renderProjects();
}

async function loadYtMe() {
  const data = await api("/api/youtube/me");
  const chip = $("ytChip");
  if (data.ok && data.channel) {
    const t = data.channel.title || data.channel.id;
    chip.textContent = `канал: ${t}`;
    chip.title = data.channel.id || "";
  } else {
    chip.textContent = "YouTube: не вошли";
    chip.title = data.error || "";
  }
}

async function loadUploads() {
  const data = await api("/api/youtube/uploads");
  const sel = $("ytUploads");
  sel.innerHTML = "";
  const blank = document.createElement("option");
  blank.value = "";
  if (data.ok) {
    blank.textContent = "— выбрать ролик —";
  } else {
    blank.textContent = "нет доступа — войдите или VPN";
    if (data.error) blank.title = data.error;
  }
  sel.appendChild(blank);
  for (const item of data.items || []) {
    const opt = document.createElement("option");
    opt.value = item.id;
    opt.textContent = `${item.title || item.id}`;
    sel.appendChild(opt);
  }
}

function parseVideoId(raw) {
  const s = (raw || "").trim();
  if (!s) return "";
  const m = s.match(/[A-Za-z0-9_-]{11}/);
  return m ? m[0] : s;
}

function imgNorm(img, clientX, clientY) {
  const rect = img.getBoundingClientRect();
  const scale = Math.min(rect.width / img.naturalWidth, rect.height / img.naturalHeight);
  const dw = img.naturalWidth * scale;
  const dh = img.naturalHeight * scale;
  const left = rect.left + (rect.width - dw) / 2;
  const top = rect.top + (rect.height - dh) / 2;
  const x = (clientX - left) / dw;
  const y = (clientY - top) / dh;
  return [Math.min(1, Math.max(0, x)), Math.min(1, Math.max(0, y))];
}

function setRectFromNorm(norm) {
  const img = $("webcamImg");
  const box = $("webcamRect");
  if (!norm || !img.naturalWidth) {
    box.hidden = true;
    return;
  }
  const [l, t, r, b] = norm;
  const w = img.clientWidth;
  const h = img.clientHeight;
  box.hidden = false;
  box.style.left = `${Math.min(l, r) * w}px`;
  box.style.top = `${Math.min(t, b) * h}px`;
  box.style.width = `${Math.abs(r - l) * w}px`;
  box.style.height = `${Math.abs(b - t) * h}px`;
}

async function loadWebcam() {
  if (!state.selected) return;
  const data = await api(`/api/projects/${encodeURIComponent(state.selected.id)}/webcam`);
  const img = $("webcamImg");
  img.hidden = false;
  img.src = `${data.src}?t=${Date.now()}`;
  img.onload = () => {
    state.webcam.norm = data.norm;
    setRectFromNorm(data.norm);
    $("btnWebcamSave").disabled = !data.norm;
  };
}

function bindWebcam() {
  const stage = $("webcamStage");
  const img = $("webcamImg");
  stage.addEventListener("mousedown", (ev) => {
    if (img.hidden || !img.naturalWidth) return;
    const [x, y] = imgNorm(img, ev.clientX, ev.clientY);
    state.webcam.dragging = true;
    state.webcam.x0 = x;
    state.webcam.y0 = y;
    state.webcam.x1 = x;
    state.webcam.y1 = y;
    setRectFromNorm([x, y, x, y]);
    ev.preventDefault();
  });
  window.addEventListener("mousemove", (ev) => {
    if (!state.webcam.dragging) return;
    const [x, y] = imgNorm(img, ev.clientX, ev.clientY);
    state.webcam.x1 = x;
    state.webcam.y1 = y;
    setRectFromNorm([state.webcam.x0, state.webcam.y0, x, y]);
  });
  window.addEventListener("mouseup", () => {
    if (!state.webcam.dragging) return;
    state.webcam.dragging = false;
    const n = [
      Math.min(state.webcam.x0, state.webcam.x1),
      Math.min(state.webcam.y0, state.webcam.y1),
      Math.max(state.webcam.x0, state.webcam.x1),
      Math.max(state.webcam.y0, state.webcam.y1),
    ];
    state.webcam.norm = n;
    $("btnWebcamSave").disabled = false;
    setRectFromNorm(n);
  });
}

function confirmDeleteProject(p) {
  const extra = $("confirmSchedule");
  extra.hidden = true;
  extra.innerHTML = "";
  $("confirmOk").disabled = false;
  $("confirmOk").textContent = "Удалить с диска";
  $("confirmTitle").textContent = "Удалить проект с диска?";
  $("confirmText").textContent =
    `Папка output/${p.id}/ удалится целиком: исходник, распознавание, хайлайт, шортсы и черновики. На YouTube ничего не удалится.`;
  $("confirmWarn").textContent =
    "Место на диске освободится. Это нельзя отменить.";
  state.pendingUpload = {
    kind: "delete-project",
    stream_id: p.id,
    title: p.title || p.id,
  };
  $("confirmDlg").showModal();
}

async function confirmPrune() {
  const extra = $("confirmSchedule");
  extra.hidden = true;
  extra.innerHTML = "";
  const keep = Math.max(1, Math.min(200, Number($("ytKeepHighlights").value) || 10));
  $("ytKeepHighlights").value = String(keep);
  $("confirmOk").disabled = false;
  $("confirmOk").textContent = "Удалить";
  $("confirmTitle").textContent = "Удалить старые хайлайты?";
  $("confirmWarn").textContent =
    "Ролики удаляются с канала, не только из плейлиста. Шортсы не трогаем — только плейлист «Хайлайты».";
  let plan;
  try {
    plan = await api(`/api/youtube/highlights?keep=${keep}`);
  } catch (err) {
    alert(err.message);
    return;
  }
  if (!plan.ok) {
    $("confirmText").textContent = plan.error || "Не удалось прочитать плейлист.";
    $("confirmOk").disabled = true;
    $("confirmDlg").showModal();
    return;
  }
  const drop = plan.delete_videos || [];
  $("confirmText").textContent =
    `Плейлист «${plan.playlist_title || "Хайлайты"}»: ${plan.total || 0} роликов, оставить ${plan.keep}. ` +
    (drop.length ? `Удалить ${drop.length}.` : "Удалять нечего.");
  if (drop.length) {
    extra.innerHTML =
      `<table><thead><tr><th>ролик</th><th>дата</th></tr></thead><tbody>` +
      drop
        .map(
          (row) =>
            `<tr><td>${esc(row.title || row.id)}</td><td>${esc((row.published || "").slice(0, 10))}</td></tr>`
        )
        .join("") +
      `</tbody></table>` +
      `<p class="hint">${esc(plan.quota_note || "")}</p>`;
    extra.hidden = false;
  }
  $("confirmOk").disabled = drop.length === 0;
  state.pendingUpload = { kind: "prune", keep };
  $("confirmDlg").showModal();
}

async function confirmUpload(target) {
  if (!state.selected) return;
  const extra = $("confirmSchedule");
  extra.hidden = true;
  extra.innerHTML = "";
  $("confirmOk").disabled = false;
  $("confirmOk").textContent = "Загрузить";
  $("confirmWarn").textContent =
    "Само ничего не заливается. Это отправит mp4 на канал выбранной приватностью.";
  if (target === "highlight") {
    let plan;
    try {
      plan = await api(`/api/projects/${encodeURIComponent(state.selected.id)}/publish-plan`);
    } catch (err) {
      alert(err.message);
      return;
    }
    const reuse = plan.reused ? " (тот же день, повтор этого стрима)" : "";
    $("confirmTitle").textContent = "Запланировать хайлайт и шортсы?";
    $("confirmText").textContent =
      `${plan.title} → public в слот МСК. Хайлайт: ${plan.highlight.label}${reuse}.`;
    extra.innerHTML = renderScheduleTable(plan);
    extra.hidden = false;
    $("confirmWarn").textContent =
      "Заливка private + publishAt. В слот ролики станут public. " + (plan.quota_note || "");
    $("confirmOk").textContent = "Запланировать";
    if (!plan.has_highlight) {
      $("confirmOk").disabled = true;
      $("confirmText").textContent = "Нет highlight.mp4 — сначала соберите хайлайт.";
    }
    state.pendingUpload = {
      target: "highlight",
      bundle: true,
      base_date: plan.base_date,
    };
    $("confirmDlg").showModal();
    return;
  }
  const privacy = $("ytPrivacy").value;
  const labels = {
    short: "шортс (short.mp4)",
    short_captions: "шортс с текстом (short_captions.mp4)",
  };
  const label = labels[target] || target;
  $("confirmTitle").textContent = `Загрузить ${label}?`;
  $("confirmText").textContent =
    `${state.selected.title} → канал, privacy=${privacy}. Без сетки расписания, сразу.`;
  state.pendingUpload = { target, bundle: false };
  $("confirmDlg").showModal();
}

function renderScheduleTable(plan) {
  const rows = [
    `<tr><td>хайлайт</td><td>${esc(plan.highlight.label)}</td><td>highlight.mp4</td></tr>`,
  ];
  for (const s of plan.shorts || []) {
    const capOk = s.has_short_captions;
    const plainOk = s.has_short;
    const def = s.default_file || (capOk ? "short_captions" : "short");
    const hooks = s.include_hooks ? "хуки" : "story";
    rows.push(`<tr>
      <td>шортс ${s.rank} (${hooks})<br><span class="muted">${esc(s.title || "")}</span></td>
      <td>${esc(s.label || "")}</td>
      <td>
        <select data-rank="${s.rank}">
          <option value="short_captions"${def === "short_captions" ? " selected" : ""}${capOk ? "" : " disabled"}>short_captions.mp4</option>
          <option value="short"${def === "short" ? " selected" : ""}${plainOk ? "" : " disabled"}>short.mp4</option>
        </select>
      </td>
    </tr>`);
  }
  return `<table><thead><tr><th>ролик</th><th>когда</th><th>файл</th></tr></thead><tbody>${rows.join("")}</tbody></table>`;
}

async function refreshAll() {
  try {
    await loadProjects();
  } catch (err) {
    logLine(String(err.message || err));
  }
  try {
    await loadYtMe();
  } catch (_) {
    /* token may be missing */
  }
}

function bind() {
  $("btnRefresh").addEventListener("click", refreshAll);
  $("btnNew").addEventListener("click", newHighlight);
  $("btnHome").addEventListener("click", newHighlight);
  $("btnQuit").addEventListener("click", () => {
    shutdownUi().catch((err) => alert(err.message));
  });
  $("btnRun").addEventListener("click", async () => {
    try {
      await startJob("/api/jobs/run", runBody());
    } catch (err) {
      alert(err.message);
    }
  });
  $("btnShortlistUrl").addEventListener("click", async () => {
    try {
      await startShortlist("", $("runUrl").value);
    } catch (err) {
      alert(err.message);
    }
  });
  $("btnShortlistProject").addEventListener("click", async () => {
    if (!state.selected) return;
    try {
      await startShortlist(state.selected.id, state.selected.url);
    } catch (err) {
      alert(err.message);
    }
  });
  $("btnShortDraft").addEventListener("click", async () => {
    const streamId = (state.selected && state.selected.id)
      || parseVideoId($("runUrl").value);
    if (!streamId) return;
    try {
      await startDraft(streamId);
    } catch (err) {
      alert(err.message);
    }
  });
  $("btnJobCancel").addEventListener("click", () => {
    cancelCurrentJob().catch((err) => alert(err.message));
  });
  $("btnJobForceCancel").addEventListener("click", () => {
    forceCancelCurrentJob().catch((err) => alert(err.message));
  });
  $("btnJobResume").addEventListener("click", () => {
    resumeCurrentJob().catch((err) => alert(err.message));
  });
  $("btnShort").addEventListener("click", async () => {
    if (!state.selected) return;
    try {
      await startJob("/api/jobs/short", {
        stream_id: state.selected.id,
        quality: 1080,
        fresh: false,
        skip_download: false,
        highlight_id: $("shortHighlightId").value || null,
        selected_ranks: Array.from(state.shortPicks).sort((a, b) => a - b),
        video_encoder: videoEncoder(),
        asr_engine: asrEngine(),
      });
    } catch (err) {
      alert(err.message);
    }
  });
  $("btnCovers").addEventListener("click", async () => {
    if (!state.selected) return;
    try {
      await startJob("/api/jobs/covers", { stream_id: state.selected.id });
    } catch (err) {
      alert(err.message);
    }
  });
  $("btnWebcamLoad").addEventListener("click", async () => {
    try {
      await loadWebcam();
    } catch (err) {
      alert(err.message);
    }
  });
  $("btnWebcamSave").addEventListener("click", async () => {
    if (!state.selected || !state.webcam.norm) return;
    try {
      await api(`/api/projects/${encodeURIComponent(state.selected.id)}/webcam`, {
        method: "POST",
        body: JSON.stringify({ norm: state.webcam.norm }),
      });
      logLine("вебка сохранена в webcam_box.json");
    } catch (err) {
      alert(err.message);
    }
  });
  $("btnWebcamClear").addEventListener("click", async () => {
    if (!state.selected) return;
    await api(`/api/projects/${encodeURIComponent(state.selected.id)}/webcam`, { method: "DELETE" });
    state.webcam.norm = null;
    $("webcamRect").hidden = true;
    $("btnWebcamSave").disabled = true;
  });
  $("btnYtLogin").addEventListener("click", async () => {
    try {
      await startJob("/api/jobs/yt-login", {});
    } catch (err) {
      alert(err.message);
    }
  });
  $("btnYtRefresh").addEventListener("click", loadUploads);
  $("btnTagsSave").addEventListener("click", async () => {
    if (!state.selected) return;
    try {
      await saveTags("project");
    } catch (err) {
      alert(err.message);
    }
  });
  $("btnTagsSaveGlobal").addEventListener("click", async () => {
    try {
      await saveTags("global");
    } catch (err) {
      alert(err.message);
    }
  });
  $("ytUploads").addEventListener("change", () => {
    if ($("ytUploads").value) $("ytVideoId").value = $("ytUploads").value;
  });
  $("btnUploadHl").addEventListener("click", () => confirmUpload("highlight"));
  $("btnUploadShort").addEventListener("click", () => confirmUpload("short"));
  $("btnUploadShortCap").addEventListener("click", () => confirmUpload("short_captions"));
  $("btnYtPrune").addEventListener("click", () => {
    confirmPrune().catch((err) => alert(err.message));
  });
  $("confirmDlg").addEventListener("close", async () => {
    const pending = state.pendingUpload;
    state.pendingUpload = null;
    if ($("confirmDlg").returnValue !== "ok" || !pending) return;
    if (pending.kind === "prune") {
      try {
        await startJob("/api/jobs/yt-prune", { confirmed: true, keep: pending.keep });
      } catch (err) {
        alert(err.message);
      }
      return;
    }
    if (pending.kind === "delete-project") {
      try {
        releasePreviewVideos();
        const webcam = $("webcamImg");
        if (webcam) {
          webcam.removeAttribute("src");
          webcam.hidden = true;
        }
        await api(`/api/projects/${encodeURIComponent(pending.stream_id)}?confirmed=true`, {
          method: "DELETE",
        });
        if (state.selected && state.selected.id === pending.stream_id) {
          newHighlight();
        }
        await loadProjects();
      } catch (err) {
        alert(err.message);
      }
      return;
    }
    if (!state.selected) return;
    const target = pending.target || pending;
    try {
      const body = {
        stream_id: state.selected.id,
        target,
        privacy: $("ytPrivacy").value,
        confirmed: true,
        package: $("ytPackage").value === "1",
        cover_name: state.cover,
        tags: tagsText(),
      };
      if (pending.bundle) {
        body.bundle = true;
        body.base_date = pending.base_date;
        body.short_picks = [...document.querySelectorAll("#confirmSchedule select[data-rank]")].map((el) => ({
          rank: Number(el.getAttribute("data-rank")),
          file: el.value,
        }));
      }
      await startJob("/api/jobs/upload", body);
    } catch (err) {
      alert(err.message);
    }
  });
  $("btnPackage").addEventListener("click", async () => {
    if (!state.selected) return;
    const videoId = parseVideoId($("ytVideoId").value) || $("ytUploads").value;
    try {
      await startJob("/api/jobs/package", {
        stream_id: state.selected.id,
        video_id: videoId,
        target: $("packTarget").value,
        cover_name: state.cover,
        dry_run: $("packDry").checked,
        fresh: $("packFresh").checked,
        no_cover: $("packNoCover").checked,
        tags: tagsText(),
      });
    } catch (err) {
      alert(err.message);
    }
  });
  bindWebcam();
  bindGameCrop();
}

bindEncoder();
bind();
refreshAll().then(() => Promise.all([loadUploads(), restoreJob()])).catch(() => {});
