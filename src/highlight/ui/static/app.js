const $ = (id) => document.getElementById(id);

const state = {
  projects: [],
  selected: null,
  job: null,
  es: null,
  cover: null,
  webcam: { dragging: false, x0: 0, y0: 0, x1: 0, y1: 0, norm: null },
  pendingUpload: null,
};

async function api(path, opts) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(opts && opts.headers) },
    ...opts,
  });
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
  $("logStatus").textContent = text;
}

function watchJob(job) {
  if (state.es) {
    state.es.close();
    state.es = null;
  }
  state.job = job;
  $("log").textContent = "";
  $("logTitle").textContent = job.label || "Лог";
  setLogStatus(job.status || "queued");
  const es = new EventSource(`/api/jobs/${job.id}/log`);
  state.es = es;
  es.onmessage = (ev) => {
    let payload = {};
    try {
      payload = JSON.parse(ev.data);
    } catch {
      return;
    }
    if (payload.line) logLine(payload.line);
    if (payload.status) setLogStatus(payload.status);
    if (payload.done) {
      es.close();
      state.es = null;
      if (payload.status === "ok") {
        refreshAll().then(() => {
          const id = parseVideoId($("runUrl").value);
          if (id && state.projects.some((p) => p.id === id)) selectProject(id);
        });
      }
    }
  };
  es.onerror = () => {
    setLogStatus("соединение с логом прервалось");
  };
}

function videoEncoder() {
  return $("videoEncoder").value === "cpu" ? "cpu" : "gpu";
}

function bindEncoder() {
  const key = "highlight.videoEncoder";
  const saved = localStorage.getItem(key);
  if (saved === "cpu" || saved === "gpu") $("videoEncoder").value = saved;
  $("videoEncoder").addEventListener("change", () => {
    localStorage.setItem(key, videoEncoder());
  });
}

async function startJob(path, body) {
  const job = await api(path, { method: "POST", body: JSON.stringify(body) });
  watchJob(job);
  return job;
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
    const tags = [];
    if (p.has_highlight) tags.push('<span class="tag on">mp4</span>');
    if (p.has_short) tags.push('<span class="tag on">short</span>');
    if (p.has_short_captions) tags.push('<span class="tag on">captions</span>');
    if (p.youtube_id) tags.push('<span class="tag on">yt</span>');
    btn.innerHTML = `<span class="t">${esc(p.title || p.id)}</span>
      <span class="muted">${esc(p.id)}</span>
      <span class="s">${tags.join("")}</span>`;
    btn.addEventListener("click", () => selectProject(p.id));
    li.appendChild(btn);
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
  renderProjects();
  $("assembleCard").scrollIntoView({ behavior: "smooth", block: "start" });
  $("runUrl").focus();
}

function applyProject(p) {
  state.selected = p;
  const on = Boolean(p);
  for (const id of ["shortCard", "coversCard", "ytCard"]) {
    $(id).classList.toggle("active", on);
    $(id).classList.toggle("dim", !on);
  }
  if (!p) {
    $("ytTags").value = "";
    $("ytTagsHint").textContent = "Через запятую. Пустое поле + сохранить для видео — взять общие теги.";
    return;
  }
  $("runUrl").value = p.url || "";
  $("shortHighlightId").value = p.youtube_id || "";
  $("ytHint").textContent = p.youtube_id
    ? `Залитый хайлайт: ${p.youtube_id}`
    : "Хайлайт на канал ещё не заливался из этой папки.";
  renderCovers(p);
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

function confirmUpload(target) {
  if (!state.selected) return;
  const privacy = $("ytPrivacy").value;
  const labels = {
    highlight: "хайлайт (highlight.mp4)",
    short: "шортс (short.mp4)",
    short_captions: "шортс с текстом (short_captions.mp4)",
  };
  const label = labels[target] || target;
  $("confirmTitle").textContent = `Загрузить ${label}?`;
  $("confirmText").textContent =
    `${state.selected.title} → канал, privacy=${privacy}. Это отправит файл через YouTube API.`;
  state.pendingUpload = target;
  $("confirmDlg").showModal();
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
  $("btnRun").addEventListener("click", async () => {
    try {
      await startJob("/api/jobs/run", {
        url: $("runUrl").value,
        quality: Number($("runQuality").value),
        duration: Number($("runDuration").value),
        keep_plan: $("runKeepPlan").checked,
        from_cache: $("runFromCache").checked,
        no_short: $("runNoShort").checked,
        video_encoder: videoEncoder(),
      });
    } catch (err) {
      alert(err.message);
    }
  });
  $("btnShort").addEventListener("click", async () => {
    if (!state.selected) return;
    try {
      await startJob("/api/jobs/short", {
        stream_id: state.selected.id,
        quality: Number($("shortQuality").value),
        fresh: $("shortFresh").checked,
        skip_download: $("shortSkipDl").checked,
        highlight_id: $("shortHighlightId").value || null,
        video_encoder: videoEncoder(),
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
  $("confirmDlg").addEventListener("close", async () => {
    const target = state.pendingUpload;
    state.pendingUpload = null;
    if ($("confirmDlg").returnValue !== "ok" || !target || !state.selected) return;
    try {
      await startJob("/api/jobs/upload", {
        stream_id: state.selected.id,
        target,
        privacy: $("ytPrivacy").value,
        confirmed: true,
        package: $("ytPackage").value === "1",
        cover_name: state.cover,
        tags: tagsText(),
      });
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
}

bindEncoder();
bind();
refreshAll().then(loadUploads).catch(() => {});
