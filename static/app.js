(() => {
  const state = {
    history: [],
    sending: false,
    scraping: false,
    connectingGroq: false,
    groqConfigured: false,
  };

  const els = {
    sidebar: document.getElementById("sidebar"),
    sidebarBackdrop: document.getElementById("sidebarBackdrop"),
    menuBtn: document.getElementById("menuBtn"),
    brandName: document.getElementById("brandName"),
    statPages: document.getElementById("statPages"),
    statChunks: document.getElementById("statChunks"),
    groqStatusBadge: document.getElementById("groqStatusBadge"),
    groqConfigForm: document.getElementById("groqConfigForm"),
    groqMaskedRow: document.getElementById("groqMaskedRow"),
    groqMaskedKey: document.getElementById("groqMaskedKey"),
    groqDisconnectBtn: document.getElementById("groqDisconnectBtn"),
    groqApiKey: document.getElementById("groqApiKey"),
    groqModelSelect: document.getElementById("groqModelSelect"),
    groqConnectBtn: document.getElementById("groqConnectBtn"),
    groqToast: document.getElementById("groqToast"),
    modelPill: document.getElementById("modelPill"),
    scrapeForm: document.getElementById("scrapeForm"),
    scrapeUrl: document.getElementById("scrapeUrl"),
    scrapePrefix: document.getElementById("scrapePrefix"),
    scrapeMaxPages: document.getElementById("scrapeMaxPages"),
    scrapeReplace: document.getElementById("scrapeReplace"),
    scrapeBtn: document.getElementById("scrapeBtn"),
    scrapeToast: document.getElementById("scrapeToast"),
    sourcesList: document.getElementById("sourcesList"),
    clearDbBtn: document.getElementById("clearDbBtn"),
    chatStream: document.getElementById("chatStream"),
    welcomeState: document.getElementById("welcomeState"),
    chatForm: document.getElementById("chatForm"),
    chatInput: document.getElementById("chatInput"),
    sendBtn: document.getElementById("sendBtn"),
    newChatBtn: document.getElementById("newChatBtn"),
  };

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatRichText(raw) {
    const safe = escapeHtml(raw);
    const lines = safe.split(/\r?\n/);
    let html = "";
    let inList = false;

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) {
        if (inList) {
          html += "</ul>";
          inList = false;
        }
        continue;
      }

      const inline = line
        .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
        .replace(/`([^`]+)`/g, "<code>$1</code>");

      if (/^[-*]\s+/.test(line)) {
        if (!inList) {
          html += "<ul>";
          inList = true;
        }
        html += `<li>${inline.replace(/^[-*]\s+/, "")}</li>`;
      } else {
        if (inList) {
          html += "</ul>";
          inList = false;
        }
        html += `<p>${inline}</p>`;
      }
    }
    if (inList) html += "</ul>";
    return html || `<p>${safe}</p>`;
  }

  function scrollToBottom() {
    els.chatStream.scrollTop = els.chatStream.scrollHeight;
  }

  function showToast(message, isError = false, targetEl = els.scrapeToast) {
    targetEl.textContent = message;
    targetEl.className = `toast ${isError ? "toast-err" : "toast-ok"}`;
    targetEl.hidden = false;
  }

  function populateModelOptions(models, activeModel) {
    if (!Array.isArray(models) || !models.length) return;
    const existingValues = Array.from(els.groqModelSelect.options).map((o) => o.value);
    const matches =
      existingValues.length === models.length &&
      existingValues.every((v, idx) => v === models[idx]);
    if (!matches) {
      els.groqModelSelect.innerHTML = models
        .map((m) => `<option value="${escapeHtml(m)}">${escapeHtml(m)}</option>`)
        .join("");
    }
    if (activeModel) {
      els.groqModelSelect.value = activeModel;
    }
  }

  function setSidebarOpen(open) {
    els.sidebar.classList.toggle("open", open);
    els.sidebarBackdrop.hidden = !open;
  }

  async function refreshStatusAndSources() {
    try {
      const [healthRes, sourcesRes] = await Promise.all([
        fetch("/api/health"),
        fetch("/api/sources"),
      ]);
      if (healthRes.ok) {
        const health = await healthRes.json();
        els.brandName.textContent = health.app_name || "Cric AI";
        els.modelPill.textContent = health.groq_model || "llama-3.3-70b-versatile";
        els.statPages.textContent = health.total_pages;
        els.statChunks.textContent = health.total_chunks;

        populateModelOptions(health.available_models, health.groq_model);
        state.groqConfigured = Boolean(health.groq_configured);

        if (health.groq_configured) {
          els.groqStatusBadge.textContent = "Connected";
          els.groqStatusBadge.className = "status-pill status-ok";
          els.groqMaskedRow.hidden = false;
          els.groqMaskedKey.textContent = `Key: ${health.masked_groq_key || "connected"}`;
          els.groqApiKey.placeholder = "Paste new key to replace";
          els.groqConnectBtn.querySelector(".btn-label").textContent = "Update / Re-Verify";
        } else {
          els.groqStatusBadge.textContent = "Key Needed";
          els.groqStatusBadge.className = "status-pill status-warn";
          els.groqMaskedRow.hidden = true;
          els.groqMaskedKey.textContent = "";
          els.groqApiKey.placeholder = "Paste gsk_... key here";
          els.groqConnectBtn.querySelector(".btn-label").textContent = "Test & Connect Groq";
        }
      }

      if (sourcesRes.ok) {
        const data = await sourcesRes.json();
        renderSources(data.sources || []);
      }
    } catch (err) {
      console.error("Failed to fetch status:", err);
    }
  }

  function renderSources(sources) {
    if (!sources.length) {
      els.sourcesList.innerHTML = `<div class="empty-sources">No cricket pages indexed yet.</div>`;
      return;
    }

    els.sourcesList.innerHTML = sources
      .map((src) => {
        const isBrowser = String(src.scrape_method || "").includes("playwright");
        const badge = isBrowser ? "Browser" : "HTTP";
        return `
          <a class="source-item" href="${escapeHtml(src.url)}" target="_blank" rel="noopener noreferrer">
            <div class="source-item-title">${escapeHtml(src.title || src.url)}</div>
            <div class="source-item-meta">
              <span>${Number(src.word_count || 0)} words</span>
              <span class="method-badge">${badge}</span>
            </div>
          </a>
        `;
      })
      .join("");
  }

  function appendUserMessage(text) {
    if (els.welcomeState) els.welcomeState.hidden = true;
    const row = document.createElement("div");
    row.className = "msg-row user";
    row.innerHTML = `<div class="msg-bubble">${escapeHtml(text)}</div>`;
    els.chatStream.appendChild(row);
    scrollToBottom();
  }

  function appendTypingIndicator() {
    if (els.welcomeState) els.welcomeState.hidden = true;
    const row = document.createElement("div");
    row.className = "msg-row assistant";
    row.innerHTML = `
      <div class="avatar assistant">CA</div>
      <div class="msg-content">
        <div class="msg-bubble">
          <div class="typing-dots"><span></span><span></span><span></span></div>
        </div>
      </div>
    `;
    els.chatStream.appendChild(row);
    scrollToBottom();
    return row;
  }

  function appendAssistantMessage(data) {
    const row = document.createElement("div");
    row.className = "msg-row assistant";

    const isGroq = data.mode === "groq_rag";
    const modeLabel = isGroq ? "Groq RAG" : "Retrieval Preview";
    const modeClass = isGroq ? "mode-groq" : "mode-preview";

    const noteHtml = data.note
      ? `<div class="msg-note">${escapeHtml(data.note)}</div>`
      : "";

    const citations = Array.isArray(data.sources) ? data.sources : [];
    const citationsHtml = citations.length
      ? `
        <div class="citations-grid">
          ${citations
            .map(
              (c) => `
              <a class="citation-card" href="${escapeHtml(c.url)}" target="_blank" rel="noopener noreferrer">
                <div class="citation-header">
                  <span class="citation-title">[${c.index}] ${escapeHtml(c.title)}</span>
                  <span class="citation-score">${Math.round((c.score || 0) * 100)}%</span>
                </div>
                <div class="citation-snippet">${escapeHtml(c.snippet)}</div>
              </a>
            `
            )
            .join("")}
        </div>
      `
      : "";

    row.innerHTML = `
      <div class="avatar assistant">CA</div>
      <div class="msg-content">
        <div class="msg-bubble">
          <div class="msg-meta">
            <span class="mode-badge ${modeClass}">${modeLabel}</span>
            <span>${escapeHtml(data.retrieved_count || 0)} sources retrieved</span>
          </div>
          <div class="msg-body">${formatRichText(data.answer || "")}</div>
          ${noteHtml}
        </div>
        ${citationsHtml}
      </div>
    `;
    els.chatStream.appendChild(row);
    scrollToBottom();
  }

  async function sendMessage(text) {
    const trimmed = text.trim();
    if (!trimmed || state.sending) return;

    state.sending = true;
    els.sendBtn.disabled = true;
    els.chatInput.value = "";
    els.chatInput.style.height = "auto";

    appendUserMessage(trimmed);
    const typingEl = appendTypingIndicator();

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: trimmed,
          history: state.history.slice(-6),
        }),
      });
      const data = await res.json();
      typingEl.remove();

      if (!res.ok) {
        appendAssistantMessage({
          answer: `Error: ${data.detail || "Something went wrong."}`,
          mode: "retrieval_only",
          retrieved_count: 0,
          sources: [],
        });
        return;
      }

      appendAssistantMessage(data);
      state.history.push({ role: "user", content: trimmed });
      state.history.push({ role: "assistant", content: data.answer });
    } catch (err) {
      typingEl.remove();
      appendAssistantMessage({
        answer: "Unable to reach the backend server. Please confirm FastAPI is running on port 8001.",
        mode: "retrieval_only",
        retrieved_count: 0,
        sources: [],
      });
    } finally {
      state.sending = false;
      els.sendBtn.disabled = false;
      els.chatInput.focus();
    }
  }

  async function handleScrape(e) {
    e.preventDefault();
    if (state.scraping) return;

    const url = els.scrapeUrl.value.trim();
    if (!url) return;

    state.scraping = true;
    els.scrapeBtn.disabled = true;
    els.scrapeBtn.querySelector(".btn-label").textContent = "Scraping…";
    els.scrapeBtn.querySelector(".spinner").hidden = false;
    els.scrapeToast.hidden = true;

    try {
      const res = await fetch("/api/scrape", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          url,
          path_prefix: els.scrapePrefix.value.trim() || null,
          max_pages: Math.max(1, Math.min(25, Number(els.scrapeMaxPages.value || 1))),
          same_domain_only: true,
          replace_existing: els.scrapeReplace.checked,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        showToast(data.detail || "Scrape failed.", true);
        return;
      }
      showToast(
        `Indexed ${data.pages_scraped} pages (${data.chunks_indexed} chunks). Total: ${data.total_pages_in_db} pages / ${data.total_chunks_in_db} chunks.`
      );
      await refreshStatusAndSources();
    } catch (err) {
      showToast("Network error while scraping.", true);
    } finally {
      state.scraping = false;
      els.scrapeBtn.disabled = false;
      els.scrapeBtn.querySelector(".btn-label").textContent = "Scrape & Index";
      els.scrapeBtn.querySelector(".spinner").hidden = true;
    }
  }

  async function handleGroqConnect(e) {
    e.preventDefault();
    if (state.connectingGroq) return;

    const apiKey = els.groqApiKey.value.trim();
    const model = els.groqModelSelect.value;

    if (!apiKey && !state.groqConfigured && !model) {
      showToast("Paste your Groq API key (gsk_...) first.", true, els.groqToast);
      return;
    }

    state.connectingGroq = true;
    els.groqConnectBtn.disabled = true;
    els.groqConnectBtn.querySelector(".btn-label").textContent = apiKey ? "Verifying…" : "Saving…";
    els.groqConnectBtn.querySelector(".spinner").hidden = false;
    els.groqToast.hidden = true;

    try {
      const payload = { model, verify: true };
      if (apiKey) payload.api_key = apiKey;

      const res = await fetch("/api/config/groq", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        showToast(data.detail || "Could not connect Groq API.", true, els.groqToast);
        return;
      }
      els.groqApiKey.value = "";
      showToast(data.message || "Groq API connected!", false, els.groqToast);
      await refreshStatusAndSources();
    } catch (err) {
      showToast("Network error while connecting Groq API.", true, els.groqToast);
    } finally {
      state.connectingGroq = false;
      els.groqConnectBtn.disabled = false;
      els.groqConnectBtn.querySelector(".spinner").hidden = true;
      els.groqConnectBtn.querySelector(".btn-label").textContent = state.groqConfigured
        ? "Update / Re-Verify"
        : "Test & Connect Groq";
    }
  }

  async function handleGroqDisconnect() {
    if (!window.confirm("Remove the saved Groq API key and switch back to Retrieval Preview mode?")) {
      return;
    }
    try {
      const res = await fetch("/api/config/groq", { method: "DELETE" });
      const data = await res.json();
      if (res.ok) {
        showToast(data.message || "Groq API disconnected.", false, els.groqToast);
        await refreshStatusAndSources();
      }
    } catch (err) {
      showToast("Failed to disconnect Groq API.", true, els.groqToast);
    }
  }

  async function handleClearDb() {
    if (!window.confirm("Clear all scraped cricket pages and ChromaDB vectors?")) return;
    try {
      const res = await fetch("/api/knowledge-base", { method: "DELETE" });
      if (res.ok) {
        showToast("Knowledge base cleared.");
        await refreshStatusAndSources();
      }
    } catch (err) {
      showToast("Failed to clear database.", true);
    }
  }

  function resetChat() {
    state.history = [];
    els.chatStream.querySelectorAll(".msg-row").forEach((el) => el.remove());
    if (els.welcomeState) els.welcomeState.hidden = false;
    els.chatInput.focus();
  }

  // Events
  els.chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    sendMessage(els.chatInput.value);
  });

  els.chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage(els.chatInput.value);
    }
  });

  els.chatInput.addEventListener("input", () => {
    els.chatInput.style.height = "auto";
    els.chatInput.style.height = `${Math.min(els.chatInput.scrollHeight, 160)}px`;
  });

  els.groqConfigForm.addEventListener("submit", handleGroqConnect);
  els.groqDisconnectBtn.addEventListener("click", handleGroqDisconnect);
  els.scrapeForm.addEventListener("submit", handleScrape);
  els.clearDbBtn.addEventListener("click", handleClearDb);
  els.newChatBtn.addEventListener("click", resetChat);

  document.querySelectorAll(".preset-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const url = chip.getAttribute("data-url") || "";
      const prefix = chip.getAttribute("data-prefix") || "";
      els.scrapeUrl.value = url;
      els.scrapePrefix.value = prefix;
      els.scrapeMaxPages.value = "1";
      els.scrapeUrl.focus();
    });
  });

  document.querySelectorAll(".starter-card").forEach((btn) => {
    btn.addEventListener("click", () => {
      const query = btn.getAttribute("data-query");
      if (query) sendMessage(query);
    });
  });

  if (els.menuBtn) {
    els.menuBtn.addEventListener("click", () => setSidebarOpen(true));
  }
  if (els.sidebarBackdrop) {
    els.sidebarBackdrop.addEventListener("click", () => setSidebarOpen(false));
  }

  refreshStatusAndSources();
})();
