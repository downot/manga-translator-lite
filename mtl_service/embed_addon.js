/* Embedded mode addon for editor.html (?embed=1) — MTL-04.
 * Injected into <head> by mtl_service when serving /editor?embed=1 so that:
 *   1. Initial ?lang=<LANG> overrides pages.json target_lang before storage.init() runs
 *   2. Built-in focus-loss privacy blur is disabled by default inside the host iframe
 *   3. Multi-task / batch-only controls are hidden
 *   4. Redo Page, Reclean, Restart Book, and race-free Save & Render actions are mounted
 *   5. Escape key and dirty state coordinate cleanly with Viora via postMessage
 *   6. All API calls use strictly relative URLs (./api/...) for reverse-proxy safety
 */
(function () {
  "use strict";

  var params = new URLSearchParams(window.location.search || "");
  if (params.get("embed") !== "1") {
    return;
  }

  var token = params.get("t") || "";
  var requestedLang = params.get("lang") || "";

  // 1. Suppress built-in focus-loss blur inside host iframe before editor scripts read localStorage
  try {
    localStorage.setItem("editor-privacy", "off");
  } catch (_e) {}

  // 2. Ensure ?lang=<LANG> wins on initial /api/data load for multi-language workspaces
  if (requestedLang && typeof window.fetch === "function") {
    var origFetch = window.fetch.bind(window);
    var firstDataIntercepted = false;
    window.fetch = async function (input, init) {
      var resp = await origFetch(input, init);
      try {
        var urlStr = typeof input === "string" ? input : (input && input.url) || "";
        if (!firstDataIntercepted && resp.ok && /(^|\/)api\/data(\?|$)/.test(urlStr)) {
          firstDataIntercepted = true;
          var cloned = resp.clone();
          var data = await cloned.json();
          if (data && typeof data === "object") {
            data.target_lang = requestedLang;
            return new Response(JSON.stringify(data), {
              status: resp.status,
              statusText: resp.statusText,
              headers: resp.headers
            });
          }
        }
      } catch (_err) {}
      return resp;
    };
  }

  function postToHost(payload) {
    if (window.parent && window.parent !== window) {
      window.parent.postMessage(payload, "*");
    }
  }

  function getActiveLang() {
    var sel = document.getElementById("target-lang-select");
    if (sel && sel.value) {
      return sel.value;
    }
    return requestedLang || "CHS";
  }

  function isEditorDirty() {
    var saveBtn = document.getElementById("btn-save");
    if (saveBtn && saveBtn.classList.contains("unsaved")) {
      return true;
    }
    if (typeof window.__mtlIsGeometryDirty === "function" && window.__mtlIsGeometryDirty()) {
      return true;
    }
    return false;
  }

  function currentPageIndex() {
    var pageList = document.getElementById("page-list");
    if (pageList && pageList.children) {
      for (var i = 0; i < pageList.children.length; i++) {
        if (pageList.children[i].classList.contains("active")) {
          return i;
        }
      }
    }
    return 0;
  }

  function hasActiveInternalOverlay() {
    var modals = document.querySelectorAll(
      ".modal.open, .modal.show, .popover.open, dialog[open], #mtl-embed-modal"
    );
    for (var i = 0; i < modals.length; i++) {
      if (modals[i].offsetParent !== null) return true;
    }
    var ae = document.activeElement;
    if (ae && (ae.tagName === "INPUT" || ae.tagName === "TEXTAREA" || ae.isContentEditable)) {
      return true;
    }
    var regionBtn = document.getElementById("btn-region-edit");
    if (regionBtn && regionBtn.classList.contains("active")) {
      return true;
    }
    return false;
  }

  function waitUntilSaved(timeoutMs) {
    var geomPromise =
      typeof window.__mtlFlushGeometry === "function"
        ? Promise.resolve().then(function () {
            return window.__mtlFlushGeometry();
          })
        : Promise.resolve();
    return geomPromise.then(function () {
      return new Promise(function (resolve, reject) {
        var saveBtn = document.getElementById("btn-save");
        if (!saveBtn || !saveBtn.classList.contains("unsaved")) {
          resolve();
          return;
        }
        if (!saveBtn.disabled) {
          saveBtn.click();
        }
        var start = Date.now();
        var timer = setInterval(function () {
          if (!saveBtn.classList.contains("unsaved")) {
            clearInterval(timer);
            resolve();
          } else if (Date.now() - start > (timeoutMs || 6000)) {
            clearInterval(timer);
            reject(new Error("Timed out waiting for translations to save"));
          }
        }, 50);
      });
    });
  }

  function injectStyles() {
    var style = document.createElement("style");
    style.textContent = [
      "#sidebar-tasks-section, #tab-pipeline, #btn-open, #btn-merge, #merge-controls, #btn-privacy, #auth-badge, header .logo { display: none !important; }",
      "body.privacy-blurred .canvas-container, body.privacy-blurred .editor-panel, body.privacy-blurred main { filter: none !important; }",
      "header { height: 40px !important; min-height: 40px !important; padding: 0 10px !important; gap: 6px !important; }",
      "header .header-left { gap: 8px !important; flex: 0 0 auto; }",
      "header .controls { gap: 5px !important; flex-wrap: nowrap !important; overflow-x: auto; scrollbar-width: none; }",
      "header .controls::-webkit-scrollbar { display: none; }",
      "header button, header select, .pagination button { white-space: nowrap !important; flex-shrink: 0 !important; padding: 4px 8px !important; font-size: 12px !important; line-height: 1.1 !important; height: 27px !important; min-height: 27px !important; }",
      "#canvas-container { padding: 6px 10px !important; }",
      ".pagination { height: 36px !important; min-height: 36px !important; padding: 0 8px !important; gap: 6px !important; justify-content: flex-start !important; }",
      ".pagination .page-info { font-size: 12px !important; white-space: nowrap; }",
      ".pagination input#input-page { height: 24px !important; padding: 2px 4px !important; font-size: 12px !important; }",
      "#mtl-embed-bar { position: fixed; bottom: 4px; right: 10px; z-index: 9999; display: flex; gap: 5px; align-items: center; background: rgba(24,24,27,0.94); color: #f4f4f5; padding: 3px 8px; border-radius: 7px; border: 1px solid rgba(255,255,255,0.14); box-shadow: 0 4px 14px rgba(0,0,0,0.35); font-family: -apple-system, BlinkMacSystemFont, sans-serif; font-size: 11px; }",
      "#mtl-embed-bar button { border: 1px solid rgba(255,255,255,0.18); background: rgba(255,255,255,0.08); color: #f4f4f5; padding: 3px 8px; border-radius: 5px; cursor: pointer; font-size: 11px; white-space: nowrap; line-height: 1.2; }",
      "#mtl-embed-bar button:hover { background: rgba(255,255,255,0.18); }",
      "#mtl-embed-bar button.primary { background: #2563eb; border-color: #3b82f6; color: #fff; font-weight: 600; }",
      "#mtl-embed-bar button.primary:hover { background: #1d4ed8; }",
      "#mtl-embed-status { color: #a1a1aa; max-width: 180px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }",
      "#mtl-embed-modal { position: fixed; inset: 0; z-index: 10000; background: rgba(0,0,0,0.55); display: flex; align-items: center; justify-content: center; }",
      "#mtl-embed-modal .card { background: #18181b; color: #f4f4f5; border: 1px solid #3f3f46; border-radius: 10px; padding: 16px; width: 340px; font-family: -apple-system, BlinkMacSystemFont, sans-serif; font-size: 13px; }",
      "#mtl-embed-modal label { display: block; margin-top: 8px; font-size: 12px; color: #d4d4d8; }",
      "#mtl-embed-modal select, #mtl-embed-modal input[type='number'] { width: 100%; margin-top: 3px; padding: 5px 7px; background: #27272a; color: #fff; border: 1px solid #52525b; border-radius: 5px; box-sizing: border-box; }",
      "#mtl-embed-modal .actions { margin-top: 14px; display: flex; justify-content: flex-end; gap: 8px; }"
    ].join("\n");
    document.head.appendChild(style);
  }

  function setStatus(text) {
    var el = document.getElementById("mtl-embed-status");
    if (el) el.textContent = text || "";
  }

  async function postEditorApi(path, bodyObj) {
    var url = "./api/editor/" + path + "?t=" + encodeURIComponent(token);
    var res = await window.fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(bodyObj || {})
    });
    var data = await res.json();
    if (!res.ok) {
      throw new Error(data.message || data.error || ("HTTP " + res.status));
    }
    return data;
  }

  function pollJob(jobId, onDone) {
    postToHost({ type: "mtl:job-started", job_id: jobId });
    var timer = setInterval(async function () {
      try {
        var url = "./api/editor/job?t=" + encodeURIComponent(token) + "&id=" + encodeURIComponent(jobId);
        var res = await window.fetch(url);
        if (!res.ok) return;
        var job = await res.json();
        setStatus(job.message || job.status);
        if (job.status === "completed" || job.status === "failed" || job.status === "cancelled") {
          clearInterval(timer);
          postToHost({ type: "mtl:job-finished", job_id: jobId, status: job.status, error: job.error || null });
          if (onDone) onDone(job);
        }
      } catch (_e) {
        clearInterval(timer);
        setStatus("Job poll error");
      }
    }, 800);
  }

  function closeModal() {
    var m = document.getElementById("mtl-embed-modal");
    if (m) m.remove();
  }

  function openRedoPageModal() {
    closeModal();
    var pIdx = currentPageIndex();
    var lang = getActiveLang();
    var coverSelectHtml =
      pIdx === 0
        ? '<label>Cover Mode<select id="mtl-rp-cover">' +
          '<option value="overlay">Overlay (keep cover art, solid box)</option>' +
          '<option value="normal">Normal inpaint (erase text)</option>' +
          '<option value="skip">Skip cover (untouched)</option>' +
          "</select></label>"
        : "";
    var modal = document.createElement("div");
    modal.id = "mtl-embed-modal";
    modal.innerHTML =
      '<div class="card">' +
      '<h3 style="margin:0 0 8px 0;font-size:15px;">Redo Page #' + (pIdx + 1) + ' (' + lang + ')</h3>' +
      coverSelectHtml +
      '<label>Detector<select id="mtl-rp-det"><option value="ctd">ctd</option><option value="default">default</option><option value="dbconvnext">dbconvnext</option></select></label>' +
      '<label>Secondary Detector<select id="mtl-rp-sec"><option value="none">none</option><option value="rtdetr">rtdetr</option></select></label>' +
      '<label>OCR Engine<select id="mtl-rp-ocr"><option value="48px">48px</option><option value="32px">32px</option><option value="48px_ctc">48px_ctc</option><option value="mocr">mocr</option></select></label>' +
      '<label>Context Pages<input id="mtl-rp-ctx" type="number" min="0" max="10" value="3" /></label>' +
      '<label style="display:flex;align-items:center;gap:6px;margin-top:10px;"><input id="mtl-rp-tr" type="checkbox" checked /> Re-translate with preceding context</label>' +
      '<div class="actions">' +
      '<button id="mtl-rp-cancel">Cancel</button>' +
      '<button id="mtl-rp-go" style="background:#2563eb;color:#fff;border:none;padding:5px 12px;border-radius:5px;cursor:pointer;">Run Redo</button>' +
      '</div></div>';
    document.body.appendChild(modal);
    document.getElementById("mtl-rp-cancel").onclick = closeModal;
    document.getElementById("mtl-rp-go").onclick = async function () {
      var rpParams = {
        detector: document.getElementById("mtl-rp-det").value,
        secondary_detector: document.getElementById("mtl-rp-sec").value,
        ocr: document.getElementById("mtl-rp-ocr").value
      };
      var coverEl = document.getElementById("mtl-rp-cover");
      if (coverEl && coverEl.value) {
        rpParams.cover_mode = coverEl.value;
      }
      var payload = {
        page_index: pIdx,
        target_lang: lang,
        context_pages: parseInt(document.getElementById("mtl-rp-ctx").value || "3", 10),
        retranslate: Boolean(document.getElementById("mtl-rp-tr").checked),
        params: rpParams
      };
      closeModal();
      try {
        await waitUntilSaved(5000);
        setStatus("Redoing page #" + (pIdx + 1) + "...");
        var res = await postEditorApi("redo-page", payload);
        pollJob(res.job_id, function (job) {
          if (job.status === "completed") {
            window.location.reload();
          }
        });
      } catch (err) {
        setStatus("Redo failed: " + err.message);
      }
    };
  }

  function openRestartModal() {
    closeModal();
    var lang = getActiveLang();
    var modal = document.createElement("div");
    modal.id = "mtl-embed-modal";
    modal.innerHTML =
      '<div class="card">' +
      '<h3 style="margin:0 0 8px 0;font-size:15px;">Restart Book (' + lang + ')</h3>' +
      '<label>Detector<select id="mtl-rs-det"><option value="ctd">ctd</option><option value="default">default</option><option value="dbconvnext">dbconvnext</option></select></label>' +
      '<label>Secondary Detector<select id="mtl-rs-sec"><option value="none">none</option><option value="rtdetr">rtdetr</option></select></label>' +
      '<label>OCR Engine<select id="mtl-rs-ocr"><option value="48px">48px</option><option value="32px">32px</option><option value="48px_ctc">48px_ctc</option><option value="mocr">mocr</option></select></label>' +
      '<label style="display:flex;align-items:center;gap:6px;margin-top:10px;"><input id="mtl-rs-story" type="checkbox" checked /> Keep story.txt</label>' +
      '<label style="display:flex;align-items:center;gap:6px;margin-top:6px;"><input id="mtl-rs-edited" type="checkbox" /> Keep hand-edited blocks</label>' +
      '<div class="actions">' +
      '<button id="mtl-rs-cancel">Cancel</button>' +
      '<button id="mtl-rs-go" style="background:#dc2626;color:#fff;border:none;padding:5px 12px;border-radius:5px;cursor:pointer;">Restart</button>' +
      '</div></div>';
    document.body.appendChild(modal);
    document.getElementById("mtl-rs-cancel").onclick = closeModal;
    document.getElementById("mtl-rs-go").onclick = async function () {
      var payload = {
        target_lang: lang,
        keep_story: Boolean(document.getElementById("mtl-rs-story").checked),
        keep_edited: Boolean(document.getElementById("mtl-rs-edited").checked),
        params: {
          detector: document.getElementById("mtl-rs-det").value,
          secondary_detector: document.getElementById("mtl-rs-sec").value,
          ocr: document.getElementById("mtl-rs-ocr").value
        }
      };
      closeModal();
      setStatus("Restarting book...");
      try {
        var res = await postEditorApi("restart-task", payload);
        pollJob(res.job_id, function (job) {
          if (job.status === "completed") {
            window.location.reload();
          }
        });
      } catch (err) {
        setStatus("Restart failed: " + err.message);
      }
    };
  }

  function mountBar() {
    var bar = document.createElement("div");
    bar.id = "mtl-embed-bar";

    var btnRedo = document.createElement("button");
    btnRedo.textContent = "Redo Page";
    btnRedo.onclick = openRedoPageModal;

    var btnReclean = document.createElement("button");
    btnReclean.textContent = "Reclean";
    btnReclean.onclick = async function () {
      var pIdx = currentPageIndex();
      setStatus("Recleaning page #" + (pIdx + 1) + "...");
      try {
        var res = await postEditorApi("reclean-page", { page_index: pIdx, redetect: true });
        pollJob(res.job_id, function (job) {
          if (job.status === "completed") window.location.reload();
        });
      } catch (err) {
        setStatus("Reclean failed: " + err.message);
      }
    };

    var btnRestart = document.createElement("button");
    btnRestart.textContent = "Restart Book";
    btnRestart.onclick = openRestartModal;

    var btnRender = document.createElement("button");
    btnRender.className = "primary";
    btnRender.textContent = "Save & Render to Viora";
    btnRender.onclick = async function () {
      var lang = getActiveLang();
      try {
        setStatus("Saving changes...");
        await waitUntilSaved(6000);
        setStatus("Queuing render...");
        var res = await postEditorApi("render", { target_lang: lang, pack_cbz: true });
        postToHost({ type: "mtl:render-requested", job_id: res.job_id, target_lang: lang });
        pollJob(res.job_id, function (job) {
          setStatus(job.status === "completed" ? "Rendered" : ("Render " + job.status));
        });
      } catch (err) {
        setStatus("Render failed: " + err.message);
      }
    };

    var statusSpan = document.createElement("span");
    statusSpan.id = "mtl-embed-status";

    bar.appendChild(btnRedo);
    bar.appendChild(btnReclean);
    bar.appendChild(btnRestart);
    bar.appendChild(btnRender);
    bar.appendChild(statusSpan);
    document.body.appendChild(bar);

    // Observe #btn-save class changes to emit live mtl:dirty-change notifications
    var saveBtn = document.getElementById("btn-save");
    if (saveBtn && typeof MutationObserver !== "undefined") {
      var lastDirty = isEditorDirty();
      var obs = new MutationObserver(function () {
        var cur = isEditorDirty();
        if (cur !== lastDirty) {
          lastDirty = cur;
          postToHost({ type: "mtl:dirty-change", dirty: cur });
        }
      });
      obs.observe(saveBtn, { attributes: true, attributeFilter: ["class"] });
    }
  }

  // Escape only closes internal embed modals (never dismisses the host editor modal)
  window.addEventListener("keydown", function (ev) {
    if (ev.key !== "Escape") return;
    if (document.getElementById("mtl-embed-modal")) {
      ev.stopPropagation();
      closeModal();
    }
  });

  window.addEventListener("message", function (ev) {
    var msg = ev.data;
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "mtl:host-theme" && msg.theme) {
      document.documentElement.setAttribute("data-theme", msg.theme === "light" ? "light" : "dark");
    } else if (msg.type === "mtl:check-close") {
      postToHost({ type: "mtl:close-status", dirty: isEditorDirty() });
    } else if (msg.type === "mtl:save-and-close") {
      waitUntilSaved(6000)
        .then(function () {
          postToHost({ type: "mtl:saved-and-close" });
        })
        .catch(function (err) {
          postToHost({ type: "mtl:save-failed", error: err && err.message ? err.message : "Save failed" });
        });
    }
  });

  function ensureRequestedLangOption() {
    if (!requestedLang) return;
    var sel = document.getElementById("target-lang-select");
    if (!sel) return;
    for (var i = 0; i < sel.options.length; i++) {
      if (sel.options[i].value === requestedLang) return;
    }
    var opt = document.createElement("option");
    opt.value = requestedLang;
    opt.textContent = requestedLang;
    sel.appendChild(opt);
  }

  injectStyles();
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", function () {
      ensureRequestedLangOption();
      mountBar();
      postToHost({ type: "mtl:ready", lang: getActiveLang() });
    });
  } else {
    ensureRequestedLangOption();
    mountBar();
    postToHost({ type: "mtl:ready", lang: getActiveLang() });
  }
})();
