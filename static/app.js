(() => {
  "use strict";

  const RATIOS = {
    "1:1": "1024x1024",
    "4:3": "1152x896",
    "3:4": "896x1152",
    "16:9": "1344x768",
    "9:16": "768x1344",
    "3:2": "1248x832",
    "2:3": "832x1248",
  };

  const LS_KEY = "hyper_studio_prefs_v1";
  const $ = (id) => document.getElementById(id);

  const defaultPrefs = {
    theme: "fluid-glass",
    themeExplicit: false,
    mode: "create",
    prompt: "",
    negativePrompt: "",
    engine: "standard",
    engineChosen: false,
    ckptName: "",
    unetName: "",
    clipName: "",
    vaeName: "",
    ratio: "1:1",
    steps: 20,
    cfg: 7.0,
    denoise: 1.0,
    samplerName: "euler",
    scheduler: "normal",
    randomSeed: true,
    seed: -1,
    strictLock: true,
    feather: 14,
    brushSize: 44,
    editRes: 1024,
  };

  let prefs = { ...defaultPrefs };
  try {
    const raw = JSON.parse(localStorage.getItem(LS_KEY) || "{}");
    if (raw && typeof raw === "object") {
      prefs = { ...defaultPrefs, ...raw };
      if (!raw.themeExplicit) {
        prefs.theme = "fluid-glass";
      }
    }
  } catch {
    // ignore corrupt preferences
  }

  function savePrefs() {
    try {
      localStorage.setItem(LS_KEY, JSON.stringify(prefs));
    } catch {
      // ignore storage quota failures
    }
  }

  let modelsCache = {
    connected: false,
    checkpoints: [],
    unets: [],
    clips: [],
    vaes: [],
    samplers: ["euler", "euler_ancestral", "dpmpp_2m", "dpmpp_2m_sde", "dpmpp_sde", "uni_pc", "ddim"],
    schedulers: ["normal", "karras", "exponential", "sgm_uniform", "simple", "beta"],
    qwen21_available: false,
    recommended_engine: "standard",
  };

  let historyItems = [];
  let activeItem = null;
  let prevStatus = "idle";

  // Theme (Fluid Glass / Dark / Light)
  const VALID_THEMES = new Set(["fluid-glass", "dark", "light"]);
  function applyTheme(theme, explicit = false) {
    const next = VALID_THEMES.has(theme) ? theme : "fluid-glass";
    prefs.theme = next;
    if (explicit) prefs.themeExplicit = true;
    document.documentElement.setAttribute("data-theme", next);
    document.querySelectorAll(".theme-opt").forEach((btn) => {
      const active = btn.dataset.themeVal === next;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    });
    savePrefs();
  }
  applyTheme(prefs.theme, false);
  document.querySelectorAll(".theme-opt").forEach((btn) => {
    btn.addEventListener("click", () => applyTheme(btn.dataset.themeVal, true));
  });

  const shellEl = document.querySelector(".shell");
  let mobileView = "prompt";

  function setMobileView(view) {
    const valid = new Set(["prompt", "mask", "stage"]);
    mobileView = valid.has(view) ? view : "prompt";
    if (shellEl) shellEl.dataset.mobileView = mobileView;
    document.querySelectorAll(".mobile-tab").forEach((btn) => {
      const active = btn.dataset.mobileView === mobileView;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    if (mobileView === "mask") {
      setMode("edit");
    } else if (mobileView === "prompt" && prefs.mode === "edit") {
      setMode("create");
    } else if (mobileView === "stage") {
      $("createStage").classList.remove("hidden");
      $("editStage").classList.add("hidden");
    }
  }

  document.querySelectorAll(".mobile-tab").forEach((btn) => {
    btn.addEventListener("click", () => setMobileView(btn.dataset.mobileView));
  });

  // Mode switch
  function setMode(mode) {
    prefs.mode = mode === "edit" ? "edit" : "create";
    const isEdit = prefs.mode === "edit";
    $("modeCreateBtn").classList.toggle("active", !isEdit);
    $("modeCreateBtn").setAttribute("aria-selected", String(!isEdit));
    $("modeEditBtn").classList.toggle("active", isEdit);
    $("modeEditBtn").setAttribute("aria-selected", String(isEdit));
    $("createStage").classList.toggle("hidden", isEdit);
    $("editStage").classList.toggle("hidden", !isEdit);
    $("ratioSection").classList.toggle("hidden", isEdit);
    $("maskOptionsSection").classList.toggle("hidden", !isEdit);
    $("editResRow").classList.toggle("hidden", prefs.engine !== "qwen21_turbo");
    $("promptLabel").textContent = isEdit ? "Edit instruction" : "Prompt";
    $("promptInput").placeholder = isEdit
      ? "Describe the change for the masked region (or whole image)..."
      : "Describe the image you want to create...";
    $("generateBtn").textContent = isEdit ? "Apply Edit" : "Generate Image";
    savePrefs();
  }

  // Aspect ratios
  function renderRatios() {
    const grid = $("ratioGrid");
    grid.innerHTML = "";
    for (const key of Object.keys(RATIOS)) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "ratio-btn mono" + (prefs.ratio === key ? " active" : "");
      btn.textContent = key;
      btn.onclick = () => {
        prefs.ratio = key;
        $("ratioDimLabel").textContent = RATIOS[key];
        savePrefs();
        renderRatios();
      };
      grid.appendChild(btn);
    }
    $("ratioDimLabel").textContent = RATIOS[prefs.ratio] || RATIOS["1:1"];
  }
  renderRatios();

  // Select helpers
  function fillSelect(el, items, selectedValue, emptyLabel) {
    el.innerHTML = "";
    if (!items || !items.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = emptyLabel || "None available";
      el.appendChild(opt);
      return "";
    }
    for (const item of items) {
      const opt = document.createElement("option");
      opt.value = item;
      opt.textContent = item;
      el.appendChild(opt);
    }
    const chosen = items.includes(selectedValue) ? selectedValue : items[0];
    el.value = chosen;
    return chosen;
  }

  function applyEngineUI(applyDefaults = false) {
    const isQwen = prefs.engine === "qwen21_turbo";
    $("engineSelect").value = prefs.engine;
    $("standardModelFields").classList.toggle("hidden", isQwen);
    $("qwenModelFields").classList.toggle("hidden", !isQwen);
    $("samplerRow").classList.toggle("hidden", isQwen);
    $("editResRow").classList.toggle("hidden", !isQwen);

    if (applyDefaults) {
      if (isQwen) {
        prefs.steps = 8;
        prefs.cfg = 1.0;
        prefs.denoise = 1.0;
      } else {
        prefs.steps = 20;
        prefs.cfg = 7.0;
        prefs.denoise = prefs.mode === "edit" ? 0.75 : 1.0;
      }
      syncSamplingControls();
    }
    updateSamplingHint();
    savePrefs();
  }

  function syncSamplingControls() {
    $("stepsSlider").value = String(prefs.steps);
    $("stepsVal").textContent = String(prefs.steps);
    $("cfgSlider").value = String(prefs.cfg);
    $("cfgVal").textContent = Number(prefs.cfg).toFixed(1);
    $("denoiseSlider").value = String(prefs.denoise);
    $("denoiseVal").textContent = Number(prefs.denoise).toFixed(2);
    updateSamplingHint();
  }

  function updateSamplingHint() {
    const denoisePart =
      Number(prefs.denoise) < 1 ? ` · denoise ${Number(prefs.denoise).toFixed(2)}` : "";
    $("samplingHint").textContent = `${prefs.steps} steps · CFG ${Number(prefs.cfg).toFixed(1)}${denoisePart}`;
  }

  // Restore inputs
  $("promptInput").value = prefs.prompt;
  $("promptInput").addEventListener("input", () => {
    prefs.prompt = $("promptInput").value;
    savePrefs();
  });

  $("negPromptInput").value = prefs.negativePrompt;
  $("negPromptInput").addEventListener("input", () => {
    prefs.negativePrompt = $("negPromptInput").value;
    savePrefs();
  });

  $("engineSelect").onchange = () => {
    prefs.engine = $("engineSelect").value;
    prefs.engineChosen = true;
    applyEngineUI(true);
  };

  $("ckptSelect").onchange = () => {
    prefs.ckptName = $("ckptSelect").value;
    savePrefs();
  };
  $("unetSelect").onchange = () => {
    prefs.unetName = $("unetSelect").value;
    savePrefs();
  };
  $("clipSelect").onchange = () => {
    prefs.clipName = $("clipSelect").value;
    savePrefs();
  };
  $("vaeSelect").onchange = () => {
    prefs.vaeName = $("vaeSelect").value;
    savePrefs();
  };
  $("samplerSelect").onchange = () => {
    prefs.samplerName = $("samplerSelect").value;
    savePrefs();
  };
  $("schedulerSelect").onchange = () => {
    prefs.scheduler = $("schedulerSelect").value;
    savePrefs();
  };

  $("stepsSlider").oninput = () => {
    prefs.steps = Number($("stepsSlider").value);
    $("stepsVal").textContent = String(prefs.steps);
    updateSamplingHint();
    savePrefs();
  };
  $("cfgSlider").oninput = () => {
    prefs.cfg = Number($("cfgSlider").value);
    $("cfgVal").textContent = prefs.cfg.toFixed(1);
    updateSamplingHint();
    savePrefs();
  };
  $("denoiseSlider").oninput = () => {
    prefs.denoise = Number($("denoiseSlider").value);
    $("denoiseVal").textContent = prefs.denoise.toFixed(2);
    updateSamplingHint();
    savePrefs();
  };

  $("randomSeed").checked = Boolean(prefs.randomSeed);
  $("randomSeed").onchange = () => {
    prefs.randomSeed = $("randomSeed").checked;
    savePrefs();
  };
  $("seedInput").value = String(prefs.seed ?? -1);
  $("seedInput").onchange = () => {
    prefs.seed = parseInt($("seedInput").value || "-1", 10);
    savePrefs();
  };
  $("copySeedBtn").onclick = () => {
    if (activeItem && activeItem.seed !== null && activeItem.seed !== undefined) {
      prefs.seed = activeItem.seed;
      prefs.randomSeed = false;
      $("seedInput").value = String(prefs.seed);
      $("randomSeed").checked = false;
      savePrefs();
    }
  };

  $("strictLock").checked = Boolean(prefs.strictLock);
  $("strictLock").onchange = () => {
    prefs.strictLock = $("strictLock").checked;
    savePrefs();
  };
  $("featherSlider").value = String(prefs.feather);
  $("featherVal").textContent = `${prefs.feather}px`;
  $("featherSlider").oninput = () => {
    prefs.feather = Number($("featherSlider").value);
    $("featherVal").textContent = `${prefs.feather}px`;
    savePrefs();
  };
  $("editResSlider").value = String(prefs.editRes);
  $("editResVal").textContent = String(prefs.editRes);
  $("editResSlider").oninput = () => {
    prefs.editRes = Number($("editResSlider").value);
    $("editResVal").textContent = String(prefs.editRes);
    savePrefs();
  };
  $("brushSize").value = String(prefs.brushSize);
  $("brushSizeVal").textContent = `${prefs.brushSize}px`;
  $("brushSize").oninput = () => {
    prefs.brushSize = Number($("brushSize").value);
    $("brushSizeVal").textContent = `${prefs.brushSize}px`;
    updateCursorSize();
    savePrefs();
  };

  syncSamplingControls();
  applyEngineUI(false);
  setMode(prefs.mode);
  if (window.innerWidth <= 819) {
    setMobileView(prefs.mode === "edit" ? "mask" : "prompt");
  }
  $("modeCreateBtn").onclick = () => setMode("create");
  $("modeEditBtn").onclick = () => setMode("edit");

  // Error helper
  function showError(msg) {
    const el = $("errBanner");
    if (!msg) {
      el.textContent = "";
      el.classList.remove("show");
      return;
    }
    el.textContent = msg;
    el.classList.add("show");
  }

  // Model discovery
  async function loadModels() {
    try {
      const r = await fetch("/api/models");
      const d = await r.json();
      modelsCache = d;

      prefs.ckptName = fillSelect(
        $("ckptSelect"),
        d.checkpoints,
        prefs.ckptName,
        d.connected ? "No checkpoints found" : "Connect ComfyUI to load checkpoints"
      );
      prefs.unetName = fillSelect(
        $("unetSelect"),
        d.unets,
        prefs.unetName,
        d.connected ? "No UNET models found" : "Connect ComfyUI to load UNETs"
      );
      prefs.clipName = fillSelect(
        $("clipSelect"),
        d.clips,
        prefs.clipName,
        d.connected ? "No CLIP models found" : "Connect ComfyUI to load CLIPs"
      );
      prefs.vaeName = fillSelect(
        $("vaeSelect"),
        d.vaes,
        prefs.vaeName,
        d.connected ? "No VAE models found" : "Connect ComfyUI to load VAEs"
      );
      prefs.samplerName = fillSelect($("samplerSelect"), d.samplers, prefs.samplerName, "euler");
      prefs.scheduler = fillSelect($("schedulerSelect"), d.schedulers, prefs.scheduler, "normal");

      if (!prefs.engineChosen && d.connected && d.recommended_engine && d.recommended_engine !== prefs.engine) {
        prefs.engine = d.recommended_engine;
        applyEngineUI(true);
      }

      updateDiagSummary();
      savePrefs();
    } catch {
      updateDiagSummary();
    }
  }
  $("refreshModelsBtn").onclick = loadModels;

  // Health & Connection Modal
  let lastHealth = { ok: false, comfy_url: "http://127.0.0.1:8188" };

  function updateDiagSummary() {
    $("diagStatus").textContent = lastHealth.ok ? "Connected" : "Offline";
    $("diagDevice").textContent = lastHealth.ok
      ? `${String(lastHealth.gpu || "GPU").replace(/^cuda:\d+\s*/i, "").split(":")[0].trim()} (${lastHealth.vram_gb} GB)`
      : "--";
    const totalModels =
      (modelsCache.checkpoints?.length || 0) + (modelsCache.unets?.length || 0);
    $("diagModels").textContent = modelsCache.connected ? `${totalModels} found` : "--";
  }

  async function checkHealth() {
    try {
      const r = await fetch("/api/health");
      const d = await r.json();
      lastHealth = d;
      if (d.ok) {
        const shortGpu = String(d.gpu || "GPU")
          .replace(/^cuda:\d+\s*/i, "")
          .split(":")[0]
          .trim();
        $("connDot").className = "status-dot ok";
        $("connText").textContent = d.vram_gb ? `${shortGpu} · ${d.vram_gb}G` : shortGpu;
      } else {
        $("connDot").className = "status-dot err";
        $("connText").textContent = "ComfyUI offline";
      }
      updateDiagSummary();
    } catch {
      lastHealth = { ok: false };
      $("connDot").className = "status-dot err";
      $("connText").textContent = "Server offline";
      updateDiagSummary();
    }
  }

  async function openSettingsModal() {
    $("modalErr").classList.remove("show");
    try {
      const r = await fetch("/api/config");
      const d = await r.json();
      $("comfyUrlInput").value = d.comfy_url || "http://127.0.0.1:8188";
    } catch {
      $("comfyUrlInput").value = lastHealth.comfy_url || "http://127.0.0.1:8188";
    }
    updateDiagSummary();
    $("settingsModal").classList.remove("hidden");
    $("comfyUrlInput").focus();
  }

  function closeSettingsModal() {
    $("settingsModal").classList.add("hidden");
  }

  $("connPill").onclick = openSettingsModal;
  $("settingsBtn").onclick = openSettingsModal;
  $("closeSettingsBtn").onclick = closeSettingsModal;
  $("saveCloseBtn").onclick = closeSettingsModal;
  $("settingsModal").addEventListener("click", (e) => {
    if (e.target === $("settingsModal")) closeSettingsModal();
  });

  $("testConnBtn").onclick = async () => {
    const url = $("comfyUrlInput").value.trim();
    $("modalErr").classList.remove("show");
    $("testConnBtn").disabled = true;
    $("testConnBtn").textContent = "Testing...";
    try {
      const r = await fetch("/api/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ comfy_url: url }),
      });
      const d = await r.json();
      if (!r.ok) {
        $("modalErr").textContent = d.detail || "Invalid server URL.";
        $("modalErr").classList.add("show");
        return;
      }
      $("comfyUrlInput").value = d.comfy_url;
      lastHealth = d.health || { ok: false, comfy_url: d.comfy_url };
      await checkHealth();
      await loadModels();
      if (!lastHealth.ok) {
        $("modalErr").textContent = `Saved URL, but ComfyUI did not respond: ${lastHealth.error || "unreachable"}`;
        $("modalErr").classList.add("show");
      }
    } catch (err) {
      $("modalErr").textContent = String(err);
      $("modalErr").classList.add("show");
    } finally {
      $("testConnBtn").disabled = false;
      $("testConnBtn").textContent = "Test & Save";
    }
  };

  // Gallery & Stage
  function showImage(item) {
    if (!item) {
      activeItem = null;
      $("emptyStage").classList.remove("hidden");
      $("stageImg").classList.add("hidden");
      $("stageBar").classList.add("hidden");
      return;
    }
    activeItem = item;
    $("emptyStage").classList.add("hidden");
    $("stageImg").src = `${item.url}?v=${encodeURIComponent(item.filename)}`;
    $("stageImg").classList.remove("hidden");
    $("stageBar").classList.remove("hidden");
    $("downloadBtn").href = item.url;
    $("downloadBtn").download = item.filename;

    const parts = [];
    if (item.mode) parts.push(item.mode);
    if (item.seed !== null && item.seed !== undefined) parts.push(`seed ${item.seed}`);
    if (item.steps !== null && item.steps !== undefined) parts.push(`${item.steps} steps`);
    if (item.cfg !== null && item.cfg !== undefined) parts.push(`CFG ${Number(item.cfg).toFixed(1)}`);
    if (item.elapsed_s) parts.push(`${item.elapsed_s}s`);
    $("imgInfo").textContent = parts.join(" · ") || item.filename;

    document.querySelectorAll(".thumb").forEach((el) => {
      el.classList.toggle("selected", el.dataset.fn === item.filename);
    });
  }

  async function deleteOutput(filename) {
    try {
      const r = await fetch(`/api/outputs/${encodeURIComponent(filename)}`, {
        method: "DELETE",
      });
      if (!r.ok) return;
      const wasActive = activeItem && activeItem.filename === filename;
      await loadOutputs(false, wasActive);
    } catch {
      // ignore transient error
    }
  }

  async function loadOutputs(selectLatest = false, clearIfMissing = false) {
    try {
      const r = await fetch("/api/outputs");
      const d = await r.json();
      historyItems = d.items || [];
      $("galleryCount").textContent = String(historyItems.length);
      const badge = $("mobileGalleryBadge");
      if (badge) {
        badge.textContent = String(historyItems.length);
        badge.classList.toggle("hidden", historyItems.length === 0);
      }
      const strip = $("galleryStrip");
      strip.innerHTML = "";

      if (!historyItems.length) {
        strip.innerHTML = '<span class="filmstrip-empty">Saved renders appear here.</span>';
        if (clearIfMissing || !activeItem) showImage(null);
        return;
      }

      for (const item of historyItems) {
        const wrap = document.createElement("div");
        wrap.className = "thumb-item";

        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "thumb" + (activeItem && activeItem.filename === item.filename ? " selected" : "");
        btn.dataset.fn = item.filename;
        btn.title = item.prompt || item.filename;

        const im = document.createElement("img");
        im.src = item.url;
        im.alt = item.filename;
        im.loading = "lazy";
        btn.appendChild(im);
        btn.onclick = () => showImage(item);

        const del = document.createElement("button");
        del.type = "button";
        del.className = "thumb-del";
        del.title = "Delete image";
        del.setAttribute("aria-label", `Delete ${item.filename}`);
        del.textContent = "×";
        del.onclick = (e) => {
          e.stopPropagation();
          deleteOutput(item.filename);
        };

        wrap.appendChild(btn);
        wrap.appendChild(del);
        strip.appendChild(wrap);
      }

      const stillExists = activeItem && historyItems.some((i) => i.filename === activeItem.filename);
      if (selectLatest || !stillExists) {
        showImage(historyItems[0]);
      }
    } catch {
      // ignore transient error
    }
  }

  // Lightbox
  $("stageImg").onclick = () => {
    if (!activeItem) return;
    $("lightboxImg").src = `${activeItem.url}?v=${encodeURIComponent(activeItem.filename)}`;
    $("lightbox").classList.remove("hidden");
  };
  function closeLightbox() {
    $("lightbox").classList.add("hidden");
  }
  $("lightboxCloseBtn").onclick = closeLightbox;
  $("lightbox").addEventListener("click", (e) => {
    if (e.target === $("lightbox")) closeLightbox();
  });

  // Mask Canvas Editor
  let loadedImgDataUrl = null;
  let drawing = false;
  let tool = "brush";
  let lastPt = null;
  let undoStack = [];
  const bgCanvas = $("bgCanvas");
  const maskCanvas = $("maskCanvas");
  const bgCtx = bgCanvas.getContext("2d");
  const mCtx = maskCanvas.getContext("2d");
  const brushCursor = $("brushCursor");

  function setTool(nextTool) {
    tool = nextTool;
    $("brushBtn").classList.toggle("active", tool === "brush");
    $("eraserBtn").classList.toggle("active", tool === "eraser");
  }
  $("brushBtn").onclick = () => setTool("brush");
  $("eraserBtn").onclick = () => setTool("eraser");

  $("dropHint").onclick = () => $("fileInput").click();
  $("fileInput").onchange = (e) => {
    if (e.target.files[0]) loadFileToCanvas(e.target.files[0]);
  };

  $("editStage").addEventListener("dragover", (e) => {
    e.preventDefault();
    $("editStage").classList.add("drag");
  });
  $("editStage").addEventListener("dragleave", () => {
    $("editStage").classList.remove("drag");
  });
  $("editStage").addEventListener("drop", (e) => {
    e.preventDefault();
    $("editStage").classList.remove("drag");
    const file = e.dataTransfer?.files?.[0];
    if (file && file.type.startsWith("image/")) {
      setMode("edit");
      if (window.innerWidth <= 819) setMobileView("mask");
      loadFileToCanvas(file);
    }
  });

  document.addEventListener("paste", (e) => {
    const item = Array.from(e.clipboardData?.items || []).find((i) =>
      i.type.startsWith("image/")
    );
    if (item) {
      setMode("edit");
      if (window.innerWidth <= 819) setMobileView("mask");
      loadFileToCanvas(item.getAsFile());
    }
  });

  function loadFileToCanvas(file) {
    const reader = new FileReader();
    reader.onload = () => loadDataUrlToCanvas(String(reader.result));
    reader.readAsDataURL(file);
  }

  function loadDataUrlToCanvas(url) {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      bgCanvas.width = img.naturalWidth || img.width;
      bgCanvas.height = img.naturalHeight || img.height;
      maskCanvas.width = bgCanvas.width;
      maskCanvas.height = bgCanvas.height;
      bgCtx.clearRect(0, 0, bgCanvas.width, bgCanvas.height);
      bgCtx.drawImage(img, 0, 0);
      mCtx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
      undoStack = [];
      loadedImgDataUrl = bgCanvas.toDataURL("image/png");
      $("dropHint").classList.add("hidden");
      $("canvasStack").classList.remove("hidden");
      $("canvasToolbar").classList.remove("hidden");
    };
    img.src = url;
  }

  function canvasPos(ev) {
    const rect = maskCanvas.getBoundingClientRect();
    return {
      x: (ev.clientX - rect.left) * (maskCanvas.width / Math.max(1, rect.width)),
      y: (ev.clientY - rect.top) * (maskCanvas.height / Math.max(1, rect.height)),
    };
  }

  function scaledBrushSize() {
    const rect = maskCanvas.getBoundingClientRect();
    return Math.max(4, prefs.brushSize * (maskCanvas.width / Math.max(1, rect.width)));
  }

  function updateCursorSize() {
    brushCursor.style.width = `${prefs.brushSize}px`;
    brushCursor.style.height = `${prefs.brushSize}px`;
  }
  updateCursorSize();

  maskCanvas.addEventListener("pointerenter", (ev) => {
    if (loadedImgDataUrl && ev.pointerType !== "touch") brushCursor.classList.remove("hidden");
  });
  maskCanvas.addEventListener("pointerleave", () => {
    brushCursor.classList.add("hidden");
  });
  maskCanvas.addEventListener("pointermove", (ev) => {
    if (ev.pointerType !== "touch") {
      const rect = maskCanvas.getBoundingClientRect();
      brushCursor.style.left = `${ev.clientX - rect.left}px`;
      brushCursor.style.top = `${ev.clientY - rect.top}px`;
    } else {
      brushCursor.classList.add("hidden");
    }
    if (!drawing) return;
    const pt = canvasPos(ev);
    strokeTo(pt);
    lastPt = pt;
  });

  maskCanvas.addEventListener("pointerdown", (ev) => {
    if (!loadedImgDataUrl) return;
    undoStack.push(mCtx.getImageData(0, 0, maskCanvas.width, maskCanvas.height));
    if (undoStack.length > 25) undoStack.shift();
    drawing = true;
    maskCanvas.setPointerCapture(ev.pointerId);
    lastPt = canvasPos(ev);
    strokeTo(lastPt);
  });

  const endStroke = () => {
    drawing = false;
    lastPt = null;
  };
  maskCanvas.addEventListener("pointerup", endStroke);
  maskCanvas.addEventListener("pointercancel", endStroke);

  function strokeTo(pt) {
    mCtx.save();
    mCtx.lineCap = "round";
    mCtx.lineJoin = "round";
    mCtx.lineWidth = scaledBrushSize();
    if (tool === "eraser") {
      mCtx.globalCompositeOperation = "destination-out";
      mCtx.strokeStyle = "rgba(0,0,0,1)";
    } else {
      mCtx.globalCompositeOperation = "source-over";
      mCtx.strokeStyle = "rgba(230, 110, 46, 0.56)";
    }
    mCtx.beginPath();
    mCtx.moveTo(lastPt.x, lastPt.y);
    mCtx.lineTo(pt.x, pt.y);
    mCtx.stroke();
    mCtx.restore();
  }

  function undoMask() {
    if (!undoStack.length) return;
    mCtx.putImageData(undoStack.pop(), 0, 0);
  }
  $("undoBtn").onclick = undoMask;
  $("clearMaskBtn").onclick = () => {
    if (!loadedImgDataUrl) return;
    undoStack.push(mCtx.getImageData(0, 0, maskCanvas.width, maskCanvas.height));
    mCtx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
  };
  $("clearImgBtn").onclick = () => {
    loadedImgDataUrl = null;
    undoStack = [];
    brushCursor.classList.add("hidden");
    $("canvasStack").classList.add("hidden");
    $("canvasToolbar").classList.add("hidden");
    $("dropHint").classList.remove("hidden");
    $("fileInput").value = "";
  };
  $("sendEditBtn").onclick = () => {
    if (!activeItem) return;
    setMode("edit");
    if (window.innerWidth <= 819) setMobileView("mask");
    loadDataUrlToCanvas(activeItem.url);
  };

  function hasMaskPixels() {
    if (!loadedImgDataUrl) return false;
    const data = mCtx.getImageData(0, 0, maskCanvas.width, maskCanvas.height).data;
    for (let i = 3; i < data.length; i += 4) {
      if (data[i] > 10) return true;
    }
    return false;
  }

  // Keyboard shortcuts
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeLightbox();
      closeSettingsModal();
      return;
    }
    const tag = (e.target?.tagName || "").toLowerCase();
    const inField = tag === "input" || tag === "textarea" || tag === "select";
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      generate();
      return;
    }
    if (inField || prefs.mode !== "edit") return;

    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
      e.preventDefault();
      undoMask();
    } else if (e.key.toLowerCase() === "b") {
      setTool("brush");
    } else if (e.key.toLowerCase() === "e") {
      setTool("eraser");
    } else if (e.key === "[") {
      prefs.brushSize = Math.max(8, prefs.brushSize - 8);
      $("brushSize").value = String(prefs.brushSize);
      $("brushSizeVal").textContent = `${prefs.brushSize}px`;
      updateCursorSize();
      savePrefs();
    } else if (e.key === "]") {
      prefs.brushSize = Math.min(160, prefs.brushSize + 8);
      $("brushSize").value = String(prefs.brushSize);
      $("brushSizeVal").textContent = `${prefs.brushSize}px`;
      updateCursorSize();
      savePrefs();
    }
  });

  // Live Job State & WebSocket
  function applyState(st) {
    const running = st.status === "running";
    const pct = Math.max(0, Math.min(100, Number(st.pct || 0)));

    $("generateBtn").disabled = running;
    if (shellEl) {
      shellEl.dataset.jobActive = running || st.status === "error" ? "true" : "false";
    }
    $("cancelBtn").classList.toggle("hidden", !running);
    $("barFill").style.width = `${pct}%`;
    $("barFill").classList.toggle("active", running);
    $("progressBar").setAttribute("aria-valuenow", String(pct));
    $("progStage").textContent = st.stage || "Ready";

    const meta = [`${pct}%`];
    if (st.elapsed_s) meta.push(`${st.elapsed_s}s`);
    if (running && st.eta_s !== null && st.eta_s !== undefined) {
      meta.push(`ETA ${Math.max(0, Math.round(st.eta_s))}s`);
    }
    $("progMeta").textContent = meta.join(" · ");
    document.title = running ? `[${pct}%] Hyper Studio` : "Hyper Studio";

    if (st.status === "error" && st.error) {
      showError(st.error);
    } else if (running || st.status === "done") {
      showError("");
    }

    if (st.status === "done" && prevStatus !== "done" && st.last_image) {
      loadOutputs(true);
      if (window.innerWidth <= 819) setMobileView("stage");
    }
    prevStatus = st.status;
  }

  async function generate() {
    const prompt = $("promptInput").value.trim();
    if (!prompt) {
      showError("Enter a prompt before generating.");
      $("promptInput").focus();
      return;
    }
    if (!lastHealth.ok) {
      showError("ComfyUI is offline. Click the status pill to check your server URL.");
      return;
    }

    showError("");
    const payload = {
      engine: prefs.engine,
      prompt,
      negative_prompt: $("negPromptInput").value.trim(),
      aspect_ratio: prefs.ratio,
      ckpt_name: prefs.ckptName,
      unet_name: prefs.unetName,
      clip_name: prefs.clipName,
      vae_name: prefs.vaeName,
      steps: prefs.steps,
      cfg: prefs.cfg,
      denoise: prefs.denoise,
      sampler_name: prefs.samplerName,
      scheduler: prefs.scheduler,
      random_seed: prefs.randomSeed,
      seed: prefs.seed,
      strict_mask_lock: prefs.strictLock,
      mask_feather: prefs.feather,
      edit_resolution: prefs.editRes,
    };

    if (prefs.mode === "edit") {
      if (!loadedImgDataUrl) {
        showError("Load an image into the Edit & Mask stage first, or switch back to Create.");
        return;
      }
      payload.image = loadedImgDataUrl;
      if (hasMaskPixels()) {
        payload.mask = maskCanvas.toDataURL("image/png");
      }
    }

    try {
      const r = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!r.ok) {
        const err = await r.json().catch(() => ({ detail: r.statusText }));
        showError(err.detail || "Failed to start generation.");
        return;
      }
      const d = await r.json();
      applyState(d.state);
    } catch (err) {
      showError(`Request failed: ${err}`);
    }
  }

  $("generateBtn").onclick = generate;
  $("cancelBtn").onclick = () => fetch("/api/cancel", { method: "POST" });
  $("openOutputsBtn").onclick = () => fetch("/api/open-outputs", { method: "POST" });

  function connectWS() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${location.host}/ws`);
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "state" && msg.state) applyState(msg.state);
      } catch {
        // ignore malformed message
      }
    };
    ws.onclose = () => setTimeout(connectWS, 1500);
  }

  // Boot
  loadOutputs(false);
  checkHealth().then(() => loadModels());
  setInterval(checkHealth, 25000);
  fetch("/api/state")
    .then((r) => r.json())
    .then((st) => {
      prevStatus = st.status;
      applyState(st);
    })
    .catch(() => {});
  connectWS();
})();
