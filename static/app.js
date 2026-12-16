const STEM_COLORS = {
  Vocals: "#0284c7",
  Instrumental: "#6366f1",
  Drums: "#ea580c",
  Bass: "#059669",
  Guitar: "#db2777",
  Piano: "#ca8a04",
  Other: "#64748b",
};

const state = {
  selectedFile: null,
  activeJobId: null,
  pollTimer: null,
  jobs: [],
  models: [],
  selectedPreset: "2stem",
  selectedModel: "",
  hardware: null,
  mixer: {
    job: null,
    audioCtx: null,
    stems: [],
    sources: [],
    isPlaying: false,
    startTime: 0,
    pauseOffset: 0,
    duration: 0,
    rafId: null,
  },
};

const el = {
  systemPills: document.getElementById("system-pills"),
  themeToggle: document.getElementById("theme-toggle"),
  themeIcon: document.getElementById("theme-icon"),
  themeLabel: document.getElementById("theme-label"),
  form: document.getElementById("separate-form"),
  dropzone: document.getElementById("dropzone"),
  dropzoneText: document.getElementById("dropzone-text"),
  audioInput: document.getElementById("audio-input"),
  presetTabs: document.getElementById("preset-tabs"),
  modelList: document.getElementById("model-list"),
  modelCountHint: document.getElementById("model-count-hint"),
  modelVramWarning: document.getElementById("model-vram-warning"),
  outputFormat: document.getElementById("output-format"),
  deviceSelect: document.getElementById("device-select"),
  submitBtn: document.getElementById("submit-btn"),
  activeStatus: document.getElementById("active-status"),
  jobsList: document.getElementById("jobs-list"),
  refreshJobsBtn: document.getElementById("refresh-jobs-btn"),
  mixerEmpty: document.getElementById("mixer-empty"),
  mixerContent: document.getElementById("mixer-content"),
  mixerTitle: document.getElementById("mixer-title"),
  mixerMeta: document.getElementById("mixer-meta"),
  downloadAllBtn: document.getElementById("download-all-btn"),
  deleteJobBtn: document.getElementById("delete-job-btn"),
  playPauseBtn: document.getElementById("play-pause-btn"),
  stopBtn: document.getElementById("stop-btn"),
  seekSlider: document.getElementById("seek-slider"),
  currentTime: document.getElementById("current-time"),
  totalTime: document.getElementById("total-time"),
  decoderStatus: document.getElementById("decoder-status"),
  stemsContainer: document.getElementById("stems-container"),
};

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = String(text ?? "");
  return div.innerHTML;
}

function formatBytes(bytes) {
  if (!bytes && bytes !== 0) return "";
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatTime(sec) {
  if (!Number.isFinite(sec) || sec < 0) return "0:00";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}

function initTheme() {
  const saved =
    localStorage.getItem("stemcraft_theme") ||
    localStorage.getItem("music_decode_theme") ||
    "light";
  applyTheme(saved);
  el.themeToggle.addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    applyTheme(next);
    localStorage.setItem("stemcraft_theme", next);
    redrawAllWaveforms();
  });
}

function applyTheme(theme) {
  if (theme === "dark") {
    document.documentElement.setAttribute("data-theme", "dark");
    el.themeIcon.textContent = "☀";
    el.themeLabel.textContent = "Light";
  } else {
    document.documentElement.removeAttribute("data-theme");
    el.themeIcon.textContent = "☾";
    el.themeLabel.textContent = "Dark";
  }
}

async function fetchHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    state.hardware = data;
    const pills = [];

    if (data.gpu?.cuda_available) {
      const vram = data.gpu.vram_mb ? ` (${data.gpu.vram_mb} MB VRAM)` : "";
      const pillClass = data.gpu.low_vram_mode ? "pill-warn" : "pill-ok";
      pills.push(`<span class="pill ${pillClass}">GPU: ${escapeHtml(data.gpu.name)}${escapeHtml(vram)}</span>`);
    } else {
      pills.push(`<span class="pill pill-muted">CPU Mode (${escapeHtml(data.cpu_cores || "?")} threads)</span>`);
    }

    if (data.ffmpeg?.available) {
      pills.push(`<span class="pill pill-ok">FFmpeg Ready</span>`);
    } else {
      pills.push(`<span class="pill pill-warn">FFmpeg Missing</span>`);
    }

    el.systemPills.innerHTML = pills.join("");
    updateModelVramWarning();
  } catch {
    el.systemPills.innerHTML = `<span class="pill pill-warn">Backend Offline</span>`;
  }
}

async function fetchCatalog() {
  try {
    const res = await fetch("/api/presets");
    const data = await res.json();
    state.models = data.models || [];
    renderModelSelector();
  } catch (err) {
    console.error("Failed to load model catalog", err);
    el.modelCountHint.textContent = "Could not load models";
  }
}

function renderModelSelector() {
  const modelsForPreset = state.models.filter((m) => m.preset_key === state.selectedPreset);
  if (!modelsForPreset.length) {
    el.modelList.innerHTML = `<div class="empty-state">No models configured for this mode.</div>`;
    el.modelCountHint.textContent = "0 models";
    return;
  }

  const stillValid = modelsForPreset.some((m) => m.filename === state.selectedModel);
  if (!stillValid) {
    const rec = modelsForPreset.find((m) => m.recommended) || modelsForPreset[0];
    state.selectedModel = rec.filename;
  }

  el.modelCountHint.textContent = `${modelsForPreset.length} model${modelsForPreset.length > 1 ? "s" : ""} available`;

  el.modelList.innerHTML = modelsForPreset
    .map((m) => {
      const selected = m.filename === state.selectedModel;
      const cacheBadge = m.cached
        ? `<span class="m-badge m-badge-cached">Cached Offline</span>`
        : `<span class="m-badge">~${m.size_mb} MB</span>`;
      const recBadge = m.recommended ? `<span class="m-badge m-badge-rec">Recommended</span>` : "";
      const vramClass = m.vram_badge === "High VRAM" ? "m-badge-warn" : "";
      return `
        <label class="model-card ${selected ? "selected" : ""}" data-model-filename="${escapeHtml(m.filename)}">
          <input type="radio" name="model_name" value="${escapeHtml(m.filename)}" ${selected ? "checked" : ""} />
          <div class="model-card-top">
            <span class="model-name">${escapeHtml(m.label)}</span>
            <div class="model-badges">
              ${recBadge}
              <span class="m-badge">${escapeHtml(m.architecture)}</span>
              <span class="m-badge">${escapeHtml(m.speed_badge)}</span>
              <span class="m-badge ${vramClass}">${escapeHtml(m.vram_badge)}</span>
              ${cacheBadge}
            </div>
          </div>
          <div class="model-desc">${escapeHtml(m.description)}</div>
        </label>
      `;
    })
    .join("");

  el.modelList.querySelectorAll(".model-card").forEach((card) => {
    card.addEventListener("click", () => {
      state.selectedModel = card.dataset.modelFilename;
      renderModelSelector();
      updateModelVramWarning();
    });
  });

  updateModelVramWarning();
}

function updateModelVramWarning() {
  const chosen = state.models.find((m) => m.filename === state.selectedModel);
  const lowVram = Boolean(state.hardware?.gpu?.low_vram_mode);
  if (chosen && chosen.vram_badge === "High VRAM" && lowVram) {
    el.modelVramWarning.textContent =
      `Note: ${chosen.label} is a heavy ~${chosen.size_mb} MB transformer model. ` +
      `On your ${state.hardware.gpu.vram_mb} MB GPU, Auto mode will automatically fall back to CPU if VRAM runs out.`;
    el.modelVramWarning.classList.remove("hidden");
  } else {
    el.modelVramWarning.classList.add("hidden");
  }
}

function setSelectedFile(file) {
  state.selectedFile = file;
  if (file) {
    el.dropzoneText.innerHTML = `<strong>${escapeHtml(file.name)}</strong> (${formatBytes(file.size)})`;
    el.submitBtn.disabled = false;
  } else {
    el.dropzoneText.innerHTML = `<strong>Drop an audio file here</strong> or click to browse`;
    el.submitBtn.disabled = true;
  }
}

function showStatusBanner(message, type = "info") {
  el.activeStatus.textContent = message;
  el.activeStatus.className = `status-banner ${type}`;
}

function setupUploadEvents() {
  el.audioInput.addEventListener("change", (e) => {
    setSelectedFile(e.target.files?.[0] || null);
  });

  ["dragenter", "dragover"].forEach((evt) => {
    el.dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      el.dropzone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    el.dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      el.dropzone.classList.remove("dragover");
    });
  });

  el.dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0] || null;
    if (file) setSelectedFile(file);
  });

  el.presetTabs.querySelectorAll(".preset-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      el.presetTabs.querySelectorAll(".preset-tab").forEach((n) => n.classList.remove("selected"));
      tab.classList.add("selected");
      const radio = tab.querySelector("input");
      if (radio) {
        radio.checked = true;
        state.selectedPreset = radio.value;
        state.selectedModel = "";
        renderModelSelector();
      }
    });
  });

  el.form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.selectedFile) return;

    const formData = new FormData();
    formData.append("file", state.selectedFile);
    formData.append("preset", state.selectedPreset);
    formData.append("model_name", state.selectedModel);
    formData.append("output_format", el.outputFormat.value);
    formData.append("device", el.deviceSelect.value);

    el.submitBtn.disabled = true;
    showStatusBanner("Uploading audio and queuing local separation job…", "info");

    try {
      const res = await fetch("/api/separate", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Failed to queue separation job");
      }
      state.activeJobId = data.job_id;
      await fetchJobs();
      startPolling(data.job_id);
    } catch (err) {
      showStatusBanner(`Error: ${err.message}`, "error");
      el.submitBtn.disabled = !state.selectedFile;
    }
  });
}

function startPolling(jobId) {
  if (state.pollTimer) clearInterval(state.pollTimer);

  const check = async () => {
    try {
      const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
      if (!res.ok) return;
      const job = await res.json();
      updateJobStatusUI(job);
      await fetchJobs();

      if (job.status === "completed") {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        el.submitBtn.disabled = !state.selectedFile;
        showStatusBanner(
          `Finished separating "${job.original_filename}" in ${job.elapsed_seconds ?? "?"}s (${job.device_used || "local"}).`,
          "success"
        );
        fetchCatalog();
        loadJobIntoMixer(job);
      } else if (job.status === "failed") {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        el.submitBtn.disabled = !state.selectedFile;
        showStatusBanner(`Separation failed: ${job.error || "Unknown error"}`, "error");
      } else if (job.status === "cancelled") {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        el.submitBtn.disabled = !state.selectedFile;
        showStatusBanner(`Cancelled "${job.original_filename}".`, "info");
      }
    } catch (err) {
      console.error(err);
    }
  };

  check();
  state.pollTimer = setInterval(check, 1500);
}

async function cancelJob(jobId, btn = null) {
  if (btn) btn.disabled = true;
  try {
    const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Cancel failed");
    updateJobStatusUI(data);
    await fetchJobs();
    if (data.status === "cancelled") {
      if (state.pollTimer) {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
      }
      el.submitBtn.disabled = !state.selectedFile;
      showStatusBanner(`Cancelled "${data.original_filename}".`, "info");
    }
  } catch (err) {
    showStatusBanner(`Cancel failed: ${err.message}`, "error");
    if (btn) btn.disabled = false;
  }
}

function formatElapsed(job) {
  if (!job.started_at) return "";
  const ms = Date.now() - Date.parse(job.started_at);
  if (!Number.isFinite(ms) || ms < 0) return "";
  return formatTime(ms / 1000);
}

function formatCoverageText(job) {
  const dur = Number(job.duration_seconds);
  const cov = Number(job.covered_seconds || 0);
  if (Number.isFinite(dur) && dur > 0) {
    const clampedCov = Math.min(dur, Math.max(0, cov));
    return `${formatTime(clampedCov)} / ${formatTime(dur)} (${Math.round(clampedCov)}s / ${Math.round(dur)}s covered)`;
  }
  if (cov > 0) return `${Math.round(cov)}s covered`;
  return "";
}

function updateJobStatusUI(job) {
  if (job.status === "queued") {
    el.activeStatus.className = "status-banner info";
    el.activeStatus.innerHTML = `
      <div class="status-row">
        <span>Queued "${escapeHtml(job.original_filename)}"…</span>
        <button type="button" class="btn-danger-ghost btn-sm" id="banner-cancel-btn">Cancel</button>
      </div>
    `;
    const btn = document.getElementById("banner-cancel-btn");
    if (btn) btn.addEventListener("click", () => cancelJob(job.job_id, btn));
    return;
  }
  if (job.status === "running") {
    const pct = Math.max(0, Math.min(100, Number(job.progress_percent || 0)));
    const coverage = formatCoverageText(job);
    const elapsed = formatElapsed(job);
    const title = job.stage || `Separating "${job.original_filename}"`;
    const isCancelling = title.toLowerCase().startsWith("cancelling");
    el.activeStatus.className = "status-banner info";
    el.activeStatus.innerHTML = `
      <div class="progress-header">
        <span class="progress-title">${escapeHtml(title)}</span>
        <span class="progress-pct">${pct}%</span>
      </div>
      <div class="progress-track">
        <div class="progress-fill" style="width: ${pct}%"></div>
      </div>
      <div class="progress-metrics">
        <span>${escapeHtml(coverage || job.original_filename)}${elapsed ? ` · Elapsed ${escapeHtml(elapsed)}` : ""}</span>
        <button type="button" class="btn-danger-ghost btn-sm" id="banner-cancel-btn" ${isCancelling ? "disabled" : ""}>
          ${isCancelling ? "Cancelling…" : "Cancel"}
        </button>
      </div>
    `;
    const btn = document.getElementById("banner-cancel-btn");
    if (btn && !isCancelling) btn.addEventListener("click", () => cancelJob(job.job_id, btn));
  }
}

async function fetchJobs() {
  try {
    const res = await fetch("/api/jobs");
    const data = await res.json();
    state.jobs = data.jobs || [];
    renderJobsList();
  } catch (err) {
    console.error("Failed to fetch jobs", err);
  }
}

function renderJobsList() {
  if (!state.jobs.length) {
    el.jobsList.innerHTML = `<div class="empty-state">No separations yet. Upload a track above to begin.</div>`;
    return;
  }

  el.jobsList.innerHTML = state.jobs
    .map((job) => {
      const isActive = state.mixer.job?.job_id === job.job_id;
      const badgeClass =
        job.status === "completed"
          ? "badge-completed"
          : job.status === "failed"
          ? "badge-failed"
          : job.status === "cancelled"
          ? "badge-cancelled"
          : "badge-running";
      const subParts = [job.preset_label || job.preset];
      if (job.model_name) {
        const modelInfo = state.models.find((m) => m.filename === job.model_name);
        subParts.push(modelInfo ? modelInfo.label : job.model_name);
      }
      if (job.output_format) subParts.push(job.output_format.toUpperCase());
      if (job.status === "running") {
        const pct = Math.max(0, Math.min(100, Number(job.progress_percent || 0)));
        const covText = formatCoverageText(job);
        subParts.push(covText ? `${pct}% · ${covText}` : `${pct}% · ${job.stage || "Running"}`);
      } else if (job.status === "completed" && job.duration_seconds) {
        const durText = `${Math.round(job.duration_seconds)}s (${formatTime(job.duration_seconds)})`;
        subParts.push(job.elapsed_seconds ? `${durText} covered in ${job.elapsed_seconds}s` : durText);
      } else if (job.elapsed_seconds) {
        subParts.push(`${job.elapsed_seconds}s`);
      }

      const canCancel = job.status === "queued" || job.status === "running";
      const canRetry = job.status === "failed" || job.status === "cancelled";
      const actionBadge = canCancel
        ? `<button type="button" class="btn-danger-ghost btn-sm cancel-btn" data-cancel-id="${escapeHtml(job.job_id)}">Cancel</button>`
        : canRetry
        ? `<button type="button" class="btn-secondary btn-sm retry-btn" data-retry-id="${escapeHtml(job.job_id)}">Retry</button>`
        : "";
      return `
        <div class="job-item ${isActive ? "active" : ""}" data-job-id="${escapeHtml(job.job_id)}">
          <div>
            <div class="job-item-title">${escapeHtml(job.original_filename)}</div>
            <div class="job-item-sub">${escapeHtml(subParts.join(" · "))}</div>
          </div>
          <div style="display:flex;align-items:center;gap:6px;flex-shrink:0;">
            ${actionBadge}
            <span class="job-badge ${badgeClass}">${escapeHtml(job.status)}</span>
          </div>
        </div>
      `;
    })
    .join("");

  el.jobsList.querySelectorAll(".cancel-btn").forEach((btn) => {
    btn.addEventListener("click", async (e) => {
      e.stopPropagation();
      await cancelJob(btn.dataset.cancelId, btn);
    });
  });

  el.jobsList.querySelectorAll(".retry-btn").forEach((btn) => {
    btn.addEventListener("click", async (e) => {
      e.stopPropagation();
      const jobId = btn.dataset.retryId;
      btn.disabled = true;
      try {
        const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/retry`, { method: "POST" });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Retry failed");
        await fetchJobs();
        startPolling(jobId);
      } catch (err) {
        showStatusBanner(`Retry failed: ${err.message}`, "error");
        btn.disabled = false;
      }
    });
  });

  el.jobsList.querySelectorAll(".job-item").forEach((node) => {
    node.addEventListener("click", () => {
      const job = state.jobs.find((j) => j.job_id === node.dataset.jobId);
      if (!job) return;
      if (job.status === "completed") {
        loadJobIntoMixer(job);
      } else if (job.status === "queued" || job.status === "running") {
        startPolling(job.job_id);
      } else if (job.status === "cancelled") {
        showStatusBanner(`Job "${job.original_filename}" was cancelled.`, "info");
      } else {
        showStatusBanner(`Job failed: ${job.error || "Unknown error"}`, "error");
      }
    });
  });
}

function stopPlayback(resetOffset = true) {
  const m = state.mixer;
  if (m.rafId) {
    cancelAnimationFrame(m.rafId);
    m.rafId = null;
  }
  for (const src of m.sources) {
    try {
      src.onended = null;
      src.stop();
      src.disconnect();
    } catch {
      // Ignore stopped sources
    }
  }
  m.sources = [];
  m.isPlaying = false;
  if (resetOffset) {
    m.pauseOffset = 0;
    el.seekSlider.value = "0";
    el.currentTime.textContent = "0:00";
  }
  el.playPauseBtn.textContent = "▶ Play";
  redrawAllWaveforms();
}

function applyStemGains() {
  const m = state.mixer;
  const anySolo = m.stems.some((s) => s.soloed);
  for (const stem of m.stems) {
    if (!stem.gainNode) continue;
    const audible = anySolo ? stem.soloed && !stem.muted : !stem.muted;
    stem.gainNode.gain.value = audible ? stem.volume : 0;
  }
}

function computePeaks(buffer, bars = 80) {
  const data = buffer.getChannelData(0);
  const step = Math.max(1, Math.floor(data.length / bars));
  const peaks = new Array(bars).fill(0);
  for (let b = 0; b < bars; b++) {
    let max = 0;
    const start = b * step;
    const end = Math.min(data.length, start + step);
    const stride = Math.max(1, Math.floor((end - start) / 40));
    for (let i = start; i < end; i += stride) {
      const v = Math.abs(data[i]);
      if (v > max) max = v;
    }
    peaks[b] = max;
  }
  return peaks;
}

function drawWaveform(canvas, stem, progressFrac) {
  if (!canvas || !stem.peaks) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
  const baseColor = isDark ? "rgba(148, 163, 184, 0.3)" : "rgba(100, 116, 139, 0.25)";
  const activeColor = STEM_COLORS[stem.label] || "#0284c7";
  const bars = stem.peaks.length;
  const barW = w / bars;

  for (let i = 0; i < bars; i++) {
    const amp = Math.max(0.08, Math.min(1, stem.peaks[i] * 1.15));
    const barH = amp * (h - 6);
    const x = i * barW;
    const y = (h - barH) / 2;
    ctx.fillStyle = i / bars <= progressFrac ? activeColor : baseColor;
    ctx.fillRect(x + 0.5, y, Math.max(1, barW - 1.5), barH);
  }
}

function redrawAllWaveforms() {
  const m = state.mixer;
  if (!m.stems.length) return;
  const currentPos = m.isPlaying
    ? Math.min(m.audioCtx.currentTime - m.startTime, m.duration)
    : m.pauseOffset;
  const frac = m.duration > 0 ? currentPos / m.duration : 0;
  el.stemsContainer.querySelectorAll(".stem-wave").forEach((canvas) => {
    const idx = Number(canvas.dataset.stemIdx);
    drawWaveform(canvas, m.stems[idx], frac);
  });
}

async function loadJobIntoMixer(job) {
  stopPlayback(true);
  const m = state.mixer;
  m.job = job;
  m.stems = [];
  m.duration = 0;
  renderJobsList();

  el.mixerEmpty.classList.add("hidden");
  el.mixerContent.classList.remove("hidden");
  el.mixerTitle.textContent = job.original_filename;
  const modelInfo = state.models.find((item) => item.filename === job.model_name);
  const metaParts = [
    job.preset_label || job.preset,
    modelInfo ? modelInfo.label : job.model_name,
    job.device_used ? `Device: ${job.device_used}` : "",
    job.elapsed_seconds ? `${job.elapsed_seconds}s` : "",
  ].filter(Boolean);
  el.mixerMeta.textContent = metaParts.join(" · ");
  el.downloadAllBtn.href = `/api/jobs/${encodeURIComponent(job.job_id)}/download-all`;

  el.playPauseBtn.disabled = true;
  el.stopBtn.disabled = true;
  el.seekSlider.disabled = true;
  el.decoderStatus.textContent = `Loading & syncing ${job.stems.length} audio stems in browser…`;
  el.decoderStatus.classList.remove("hidden");
  el.stemsContainer.innerHTML = "";

  if (!m.audioCtx) {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    m.audioCtx = new Ctx();
  }

  try {
    const loadedStems = await Promise.all(
      job.stems.map(async (stem) => {
        const res = await fetch(stem.url);
        if (!res.ok) throw new Error(`Could not fetch ${stem.filename}`);
        const buf = await res.arrayBuffer();
        const decoded = await m.audioCtx.decodeAudioData(buf);
        const gainNode = m.audioCtx.createGain();
        gainNode.connect(m.audioCtx.destination);
        return {
          ...stem,
          buffer: decoded,
          peaks: computePeaks(decoded, 76),
          gainNode,
          volume: 1.0,
          muted: false,
          soloed: false,
        };
      })
    );

    if (state.mixer.job?.job_id !== job.job_id) return;

    m.stems = loadedStems;
    m.duration = Math.max(...loadedStems.map((s) => s.buffer.duration), 0);
    el.seekSlider.max = String(m.duration || 100);
    el.seekSlider.value = "0";
    el.currentTime.textContent = "0:00";
    el.totalTime.textContent = formatTime(m.duration);

    el.decoderStatus.classList.add("hidden");
    el.playPauseBtn.disabled = false;
    el.stopBtn.disabled = false;
    el.seekSlider.disabled = false;
    renderStemRows();
    applyStemGains();
  } catch (err) {
    el.decoderStatus.textContent = `Could not decode audio in browser: ${err.message}`;
  }
}

function renderStemRows() {
  const m = state.mixer;
  el.stemsContainer.innerHTML = m.stems
    .map((stem, idx) => {
      const color = STEM_COLORS[stem.label] || "#0284c7";
      return `
        <div class="stem-row" data-stem-idx="${idx}">
          <div class="stem-label-wrap">
            <span class="stem-dot" style="background: ${color}"></span>
            <div>
              <div class="stem-name">${escapeHtml(stem.label)}</div>
              <div class="stem-size">${escapeHtml(formatBytes(stem.size_bytes))}</div>
            </div>
          </div>

          <div class="stem-buttons">
            <button type="button" class="toggle-btn ${stem.muted ? "mute-active" : ""}" data-action="mute" title="Mute">M</button>
            <button type="button" class="toggle-btn ${stem.soloed ? "solo-active" : ""}" data-action="solo" title="Solo">S</button>
          </div>

          <canvas class="stem-wave" data-stem-idx="${idx}" width="320" height="36" title="Click waveform to seek"></canvas>

          <div class="volume-wrap">
            <input
              type="range"
              class="volume-slider"
              min="0"
              max="1.5"
              step="0.01"
              value="${stem.volume}"
            />
            <span class="volume-pct">${Math.round(stem.volume * 100)}%</span>
          </div>

          <a class="btn-secondary btn-sm" href="${escapeHtml(stem.url)}?download=1" download="${escapeHtml(stem.filename)}">
            Download
          </a>
        </div>
      `;
    })
    .join("");

  el.stemsContainer.querySelectorAll(".stem-row").forEach((row) => {
    const idx = Number(row.dataset.stemIdx);
    const stem = m.stems[idx];

    row.querySelector('[data-action="mute"]').addEventListener("click", () => {
      stem.muted = !stem.muted;
      renderStemRows();
      applyStemGains();
    });

    row.querySelector('[data-action="solo"]').addEventListener("click", () => {
      stem.soloed = !stem.soloed;
      renderStemRows();
      applyStemGains();
    });

    const canvas = row.querySelector(".stem-wave");
    canvas.addEventListener("click", async (e) => {
      if (!m.duration) return;
      const rect = canvas.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      const target = frac * m.duration;
      el.seekSlider.value = String(target);
      el.currentTime.textContent = formatTime(target);
      if (m.isPlaying) {
        await startPlaybackFrom(target);
      } else {
        m.pauseOffset = target;
        redrawAllWaveforms();
      }
    });

    const slider = row.querySelector(".volume-slider");
    const pct = row.querySelector(".volume-pct");
    slider.addEventListener("input", (e) => {
      stem.volume = Number(e.target.value);
      pct.textContent = `${Math.round(stem.volume * 100)}%`;
      applyStemGains();
    });
  });

  redrawAllWaveforms();
}

async function startPlaybackFrom(offsetSec) {
  const m = state.mixer;
  if (!m.stems.length || !m.audioCtx) return;
  if (m.audioCtx.state === "suspended") {
    await m.audioCtx.resume();
  }

  stopPlayback(false);
  const clampedOffset = Math.max(0, Math.min(offsetSec, m.duration));
  m.pauseOffset = clampedOffset;
  m.startTime = m.audioCtx.currentTime - clampedOffset;

  m.sources = m.stems.map((stem, idx) => {
    const src = m.audioCtx.createBufferSource();
    src.buffer = stem.buffer;
    src.connect(stem.gainNode);
    if (idx === 0) {
      src.onended = () => {
        if (m.isPlaying && m.audioCtx.currentTime - m.startTime >= m.duration - 0.05) {
          stopPlayback(true);
        }
      };
    }
    src.start(0, clampedOffset);
    return src;
  });

  m.isPlaying = true;
  el.playPauseBtn.textContent = "❚❚ Pause";

  const tick = () => {
    if (!m.isPlaying) return;
    const elapsed = Math.min(m.audioCtx.currentTime - m.startTime, m.duration);
    el.seekSlider.value = String(elapsed);
    el.currentTime.textContent = formatTime(elapsed);
    redrawAllWaveforms();
    m.rafId = requestAnimationFrame(tick);
  };
  m.rafId = requestAnimationFrame(tick);
}

function setupMixerEvents() {
  el.playPauseBtn.addEventListener("click", async () => {
    const m = state.mixer;
    if (!m.stems.length) return;
    if (m.isPlaying) {
      const elapsed = m.audioCtx.currentTime - m.startTime;
      m.pauseOffset = Math.min(elapsed, m.duration);
      stopPlayback(false);
    } else {
      await startPlaybackFrom(m.pauseOffset);
    }
  });

  el.stopBtn.addEventListener("click", () => {
    stopPlayback(true);
  });

  el.seekSlider.addEventListener("input", async (e) => {
    const target = Number(e.target.value);
    el.currentTime.textContent = formatTime(target);
    if (state.mixer.isPlaying) {
      await startPlaybackFrom(target);
    } else {
      state.mixer.pauseOffset = target;
      redrawAllWaveforms();
    }
  });

  el.deleteJobBtn.addEventListener("click", async () => {
    const job = state.mixer.job;
    if (!job) return;
    stopPlayback(true);
    try {
      await fetch(`/api/jobs/${encodeURIComponent(job.job_id)}`, { method: "DELETE" });
      state.mixer.job = null;
      el.mixerContent.classList.add("hidden");
      el.mixerEmpty.classList.remove("hidden");
      await fetchJobs();
    } catch (err) {
      showStatusBanner(`Failed to delete job: ${err.message}`, "error");
    }
  });

  el.refreshJobsBtn.addEventListener("click", fetchJobs);
}

async function init() {
  initTheme();
  setupUploadEvents();
  setupMixerEvents();
  await Promise.all([fetchHealth(), fetchCatalog(), fetchJobs()]);
  const active = state.jobs.find((j) => j.status === "running" || j.status === "queued");
  if (active) {
    startPolling(active.job_id);
  }
}

init();
