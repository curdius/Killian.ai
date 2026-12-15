  // Generate on demand and play the returned WAV in the browser.
  const recoverySpeaker = document.getElementById("recovery-speaker");
  if (recoverySpeaker) {
    const panel = document.getElementById("recovery-audio");
    const status = document.getElementById("recovery-audio-status");
    const player = document.getElementById("recovery-player");
    const spinner = document.getElementById("recovery-spinner");
    const content = document.getElementById("recovery-audio-content");
    const transcript = document.getElementById("recovery-transcript");
    let audioUrl = null;
    recoverySpeaker.addEventListener("click", async () => {
      panel.hidden = false;
      if (audioUrl) {
        if (!player.paused) { player.pause(); return; }
        player.currentTime = 0;
        try { await player.play(); } catch (_) { status.textContent = "Press Play to listen."; }
        return;
      }
      recoverySpeaker.disabled = true;
      recoverySpeaker.setAttribute("aria-busy", "true");
      spinner.hidden = false;
      status.textContent = "Generating recovery briefing and speech locally…";
      try {
        const response = await fetch(recoverySpeaker.dataset.url, {
          method: "POST", headers: {"Content-Type": "application/json"}, body: "{}", cache: "no-store"
        });
        if (!response.ok) {
          const error = await response.json().catch(() => ({}));
          throw new Error(error.error || "Could not generate the briefing.");
        }
        const text = decodeURIComponent(response.headers.get("X-Recovery-Text") || "");
        audioUrl = URL.createObjectURL(await response.blob());
        player.src = audioUrl;
        transcript.textContent = text;
        content.hidden = false;
        spinner.hidden = true;
        status.textContent = response.headers.get("X-Recovery-Source") === "verified-template"
          ? "Verified wording · Kokoro speech" : "Local LLM · Kokoro speech";
        try { await player.play(); } catch (_) { status.textContent += " · Press Play to listen."; }
      } catch (error) {
        status.textContent = error.message;
      } finally {
        spinner.hidden = true;
        recoverySpeaker.disabled = false;
        recoverySpeaker.removeAttribute("aria-busy");
      }
    });
    window.addEventListener("pagehide", (event) => {
      if (audioUrl && !event.persisted) URL.revokeObjectURL(audioUrl);
    });
  }

  const killianButton = document.getElementById("killian-button");
  if (killianButton) {
    const panel = document.getElementById("killian-panel");
    const status = document.getElementById("killian-status");
    const spinner = document.getElementById("killian-spinner");
    const meta = document.getElementById("killian-meta");
    const warnings = document.getElementById("killian-warnings");
    const text = document.getElementById("killian-text");
    const refresh = document.getElementById("killian-refresh");
    const speaker = document.getElementById("killian-speaker");
    const audioSpinner = document.getElementById("killian-audio-spinner");
    const audioStatus = document.getElementById("killian-audio-status");
    const player = document.getElementById("killian-player");
    let audioUrl = null;
    let audioPending = false;
    const sourcesBox = document.getElementById("killian-sources");
    const consoleBox = document.getElementById("killian-console");
    const consoleBody = document.getElementById("killian-console-body");
    const consoleToggle = document.getElementById("killian-console-toggle");
    const consoleState = document.getElementById("killian-console-state");
    const consoleArrow = document.getElementById("killian-console-arrow");
    // Read local Ollama model metadata only when the settings panel is opened.
    // Store preferences in this browser; every request is validated by Flask.
    const settingsPanel = document.getElementById("killian-settings");
    const settingsToggle = document.getElementById("killian-settings-toggle");
    const modelSelect = document.getElementById("killian-model");
    const reasoningSelect = document.getElementById("killian-reasoning");
    const contextSelect = document.getElementById("killian-context");
    const keepSelect = document.getElementById("killian-keep");
    const outputSelect = document.getElementById("killian-output");
    const agentMode = document.getElementById("killian-agent-mode");
    const agentRounds = document.getElementById("killian-agent-rounds");
    const agentCalls = document.getElementById("killian-agent-calls");
    const agentMinutes = document.getElementById("killian-agent-minutes");
    const settingsStatus = document.getElementById("killian-settings-status");
    const askToggle = document.getElementById("killian-ask-toggle");
    const askPanel = document.getElementById("killian-ask");
    const askSubmit = document.getElementById("killian-ask-submit");
    const questionInput = document.getElementById("killian-question");
    const promptInput = document.getElementById("killian-system-prompt");
    const defaultPrompt = promptInput.value;
    const contextInput = document.getElementById("killian-ask-context");
    const researchInput = document.getElementById("killian-ask-research");
    const coachingInput = document.getElementById("killian-ask-coaching");
    const availabilityInput = document.getElementById("killian-ask-availability");
    // Availability is opt-in and cannot be enabled without personal context.
    if (availabilityInput) {
      const syncAvailability = () => {
        availabilityInput.disabled = !contextInput.checked;
        if (!contextInput.checked) availabilityInput.checked = false;
      };
      contextInput.addEventListener("change", syncAvailability);
      syncAvailability();
    }
    // Keep the latest completed interaction in this browser tab, not in the
    // model's context. Account-specific session storage survives page navigation.
    const dock = document.getElementById("killian-dock");
    const dockBody = document.getElementById("killian-dock-body");
    const dockScroll = document.getElementById("killian-dock-scroll");
    const collapse = document.getElementById("killian-collapse");
    const home = document.getElementById("killian-home");
    const back = document.getElementById("killian-back");
    const lastAnswer = document.getElementById("killian-last-answer");
    const lastKey = `killian-last-interaction-v12-${dock.dataset.account}`;
    let lastMode = "assessment", hasAnswer = false, view = "home";
    function setCollapsed(value) {
      dockBody.hidden = value;
      dock.classList.toggle("is-collapsed", value);
      collapse.textContent = value ? "+" : "−";
      collapse.setAttribute("aria-expanded", String(!value));
      collapse.setAttribute("aria-label", `${value ? "Expand" : "Collapse"} Killian`);
    }
    function showView(next) {
      view = next;
      setCollapsed(false);
      home.hidden = next !== "home";
      askPanel.hidden = next !== "ask";
      panel.hidden = next !== "answer";
      dock.dataset.view = next;
      askToggle.setAttribute("aria-expanded", String(next === "ask"));
      lastAnswer.hidden = !hasAnswer || next === "answer";
      back.hidden = next === "home";
      // Recovery assessment is contextual to Today, Ask is always available.
      killianButton.hidden = dock.dataset.tab !== "today" || next !== "home";
      dockScroll.scrollTop = 0;
    }
    collapse.addEventListener("click", () => setCollapsed(!dockBody.hidden));
    back.addEventListener("click", () => showView("home"));
    lastAnswer.addEventListener("click", () => showView("answer"));
    askToggle.addEventListener("click", () => {
      showView("ask"); questionInput.focus();
    });
    // Preserve the console's existing controls and keep the floating panel above it.
    function positionDock() {
      const height = consoleBox.hidden ? 0 : consoleBox.getBoundingClientRect().height;
      dock.style.setProperty("--console-height", `${height}px`);
    }
    if (typeof ResizeObserver !== "undefined") new ResizeObserver(positionDock).observe(consoleBox);
    window.addEventListener("resize", positionDock);
    positionDock();
    document.getElementById("killian-prompt-reset").addEventListener("click", () => { promptInput.value = defaultPrompt; });
    let modelList = [];
    let preferences = {reasoning:"auto", num_ctx:16384, keep_alive:"2m", num_predict:0, agent_mode:"react", agent_rounds:3, agent_calls:6, agent_minutes:10};
    try { preferences = {...preferences, ...JSON.parse(localStorage.getItem("killian-settings-v21") || "{}")}; } catch (_) {}
    function updateCapability() {
      for (const control of [agentRounds,agentCalls,agentMinutes]) control.disabled = agentMode.value !== "react";
      const info = modelList.find(m => m.name === modelSelect.value);
      const on = reasoningSelect.querySelector('option[value="on"]');
      on.disabled = !info || !info.thinking;
      if (on.disabled && reasoningSelect.value === "on") reasoningSelect.value = "auto";
      if (info) settingsStatus.textContent = info.thinking ? "This model supports thinking mode." : "This model does not advertise thinking mode; Auto uses direct generation.";
    }
    async function loadModels() {
      settingsStatus.textContent = "Reading installed local models…";
      try {
        const response = await fetch(settingsPanel.dataset.modelsUrl, {cache:"no-store"});
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Ollama unavailable.");
        modelList = data.models;
        modelSelect.replaceChildren();
        for (const m of modelList) {
          const option = document.createElement("option");
          option.value = m.name; option.textContent = m.name; modelSelect.append(option);
        }
        const desired = preferences.model || data.default_model;
        if (modelList.some(m => m.name === desired)) modelSelect.value = desired;
        reasoningSelect.value = preferences.reasoning || "auto";
        contextSelect.value = String(preferences.num_ctx || 16384);
        keepSelect.value = String(preferences.keep_alive || "2m");
        outputSelect.value = String(preferences.num_predict ?? 0);
        if (!outputSelect.value) outputSelect.value = "0";
        agentMode.value = preferences.agent_mode || "react";
        agentRounds.value = String(preferences.agent_rounds || 3);
        agentCalls.value = String(preferences.agent_calls || 6);
        agentMinutes.value = String(preferences.agent_minutes || 10);
        updateCapability();
        if (!modelList.length) settingsStatus.textContent = "No installed local tool-calling model found.";
      } catch (err) { settingsStatus.textContent = err.message; }
    }
    const settingsDialog = document.getElementById("global-settings");
    const settingsButtons = [...settingsDialog.querySelectorAll("[data-settings-section]")];
    function selectSettings(name) {
      for (const button of settingsButtons) button.setAttribute("aria-pressed", String(button.dataset.settingsSection === name));
      for (const section of settingsDialog.querySelectorAll("[data-settings-content]")) section.hidden = section.dataset.settingsContent !== name;
      if (name === "model") loadModels();
    }
    function openSettings(name = "model") {
      if (!settingsDialog.open) settingsDialog.showModal();
      settingsToggle.setAttribute("aria-expanded", "true");
      selectSettings(name);
    }
    settingsToggle.addEventListener("click", () => openSettings());
    for (const button of settingsButtons) button.addEventListener("click", () => selectSettings(button.dataset.settingsSection));
    for (const id of ["settings-close", "settings-done"]) document.getElementById(id).addEventListener("click", () => settingsDialog.close());
    settingsDialog.addEventListener("close", () => settingsToggle.setAttribute("aria-expanded", "false"));
    const currentQuery = new URLSearchParams(location.search);
    if (currentQuery.get("races_refresh") === "1") openSettings("race");
    if (currentQuery.get("athlete_refresh") === "1") openSettings("athlete");
    document.getElementById("killian-settings-reload").addEventListener("click", loadModels);
    // Persist settings when changed, and capture the live controls again at
    // submission time. Selecting a model no longer requires an Apply click.
    function currentSettings() {
      if (modelSelect.value && modelList.some(m => m.name === modelSelect.value)) {
        preferences = {model:modelSelect.value, reasoning:reasoningSelect.value, num_ctx:Number(contextSelect.value), num_predict:Number(outputSelect.value), keep_alive:keepSelect.value, agent_mode:agentMode.value, agent_rounds:Number(agentRounds.value), agent_calls:Number(agentCalls.value), agent_minutes:Number(agentMinutes.value)};
        try { localStorage.setItem("killian-settings-v21", JSON.stringify(preferences)); } catch (_) {}
      }
      return {...preferences};
    }
    for (const control of [modelSelect, reasoningSelect, contextSelect, outputSelect, keepSelect, agentMode, agentRounds, agentCalls, agentMinutes]) {
      control.addEventListener("change", () => { updateCapability(); currentSettings(); });
    }
    consoleToggle.addEventListener("click", () => {
      consoleBody.hidden = !consoleBody.hidden;
      consoleToggle.setAttribute("aria-expanded", String(!consoleBody.hidden));
      consoleArrow.textContent = consoleBody.hidden ? "▴" : "▾";
    });
    function addTrace(event) {
      const line = document.createElement("div");
      line.className = "killian-trace-line";
      const label = document.createElement("span");
      label.className = event.stage === "warning" ? "killian-trace-warning" : "killian-trace-tag";
      label.textContent = `${new Date().toLocaleTimeString()} [${event.stage}] `;
      line.append(label, document.createTextNode(event.message || ""));
      consoleBody.append(line);
      if (event.data) {
        const details = document.createElement("details");
        const summary = document.createElement("summary");
        summary.textContent = "Inspect input / output";
        const pre = document.createElement("pre");
        pre.textContent = JSON.stringify(event.data, null, 2);
        details.append(summary, pre);
        consoleBody.append(details);
      }
      consoleBody.scrollTop = consoleBody.scrollHeight;
    }
    function renderSources(sources) {
      sourcesBox.replaceChildren();
      sourcesBox.hidden = !sources.length;
      if (!sources.length) return;
      const heading = document.createElement("strong");
      heading.textContent = "Sources · Scientific research & local coaching knowledge";
      const list = document.createElement("ul");
      for (const source of sources) {
        if (source.source === "coaching_pdf") {
          const item = document.createElement("li");
          const locations = (source.locations || []).map(loc => `p. ${loc.page} · ${loc.section}`).join("; ");
          item.textContent = `${source.title} (${source.source_id}) · Coaching PDF · ${source.filename}${locations ? " · " + locations : ""}${source.cited ? " · Cited" : " · Retrieved"}`;
          list.append(item);
          continue;
        }
        if (!/^\d+$/.test(source.pmid)) continue;
        const item = document.createElement("li");
        const link = document.createElement("a");
        link.href = `https://pubmed.ncbi.nlm.nih.gov/${source.pmid}/`;
        link.target = "_blank"; link.rel = "noopener noreferrer";
        link.textContent = `${source.title} (PMID ${source.pmid})`;
        item.append(link, document.createTextNode((source.source === "local_full_text" ? " · Local full-text passages" : " · PubMed abstract") + (source.cited ? " · Cited" : " · Retrieved")));
        if (source.source === "local_full_text" && /^PMC\d+$/.test(source.pmcid || "")) {
          const full = document.createElement("a"); full.href = `https://pmc.ncbi.nlm.nih.gov/articles/${source.pmcid}/`;
          full.target = "_blank"; full.rel = "noopener noreferrer"; full.textContent = "Full article";
          item.append(document.createTextNode(" · "), full);
        }
        if (source.research_topic && /^https:\/\/www\.frontiersin\.org\/research-topics\//.test(source.research_topic_url || "")) {
          const collection = document.createElement("a");
          collection.href = source.research_topic_url;
          collection.target = "_blank"; collection.rel = "noopener noreferrer";
          collection.textContent = "Frontiers: " + source.research_topic;
          item.append(document.createTextNode(" · "), collection);
        }
        list.append(item);
      }
      sourcesBox.append(heading, list);
    }
    let analysisText = "";
    let pending = false;
    function resetAudio() {
      player.pause();
      player.removeAttribute("src");
      player.load();
      if (audioUrl) URL.revokeObjectURL(audioUrl);
      audioUrl = null;
      player.hidden = speaker.hidden = audioSpinner.hidden = true;
      audioStatus.textContent = "";
      analysisText = "";
    }
    speaker.addEventListener("click", async () => {
      if (audioPending || pending || !analysisText) return;
      if (audioUrl) {
        if (!player.paused) { player.pause(); return; }
        try { await player.play(); } catch (_) { audioStatus.textContent = "Press Play to listen."; }
        return;
      }
      audioPending = true;
      speaker.disabled = refresh.disabled = killianButton.disabled = askSubmit.disabled = true;
      speaker.setAttribute("aria-busy", "true");
      audioSpinner.hidden = false;
      audioStatus.textContent = "Generating Killian's voice locally…";
      try {
        const response = await fetch(speaker.dataset.url, {
          method:"POST", headers:{"Content-Type":"application/json"},
          body:JSON.stringify({text:analysisText}), cache:"no-store"
        });
        if (!response.ok) {
          const error = await response.json().catch(() => ({}));
          throw new Error(error.error || "Could not generate speech.");
        }
        audioUrl = URL.createObjectURL(await response.blob());
        player.src = audioUrl;
        player.hidden = false;
        audioStatus.textContent = "Kokoro speech · Existing analysis";
        try { await player.play(); } catch (_) { audioStatus.textContent += " · Press Play to listen."; }
      } catch (error) {
        audioStatus.textContent = error.message;
      } finally {
        audioPending = false;
        audioSpinner.hidden = true;
        speaker.disabled = refresh.disabled = killianButton.disabled = askSubmit.disabled = false;
        speaker.removeAttribute("aria-busy");
      }
    });
    window.addEventListener("pagehide", () => { if (audioUrl) URL.revokeObjectURL(audioUrl); });
    function renderAnswer(result, mode) {
        status.textContent = mode === "ask" ? "Ask Killian · Answer" : "Killian · Recovery & planned training";
        renderSources(result.sources || []);
        const count = result.activity_count === null ? "Activities unavailable" : `${result.activity_count} activities summarized · details on demand`;
        const cal = result.calendar_count === null ? "Calendar unavailable" : `${result.calendar_count} Garmin scheduled events`;
        const scope = result.personal_context === false ? "No personal Garmin context" : `${result.from_date} – ${result.date} · ${count} · ${cal}`;
        const budget = result.settings?.num_predict ?? 0;
        const budgetLabel = budget === -1 ? "uncapped generation" : budget === 0 ? "auto generation budget" : `${budget} generation tokens max`;
        meta.textContent = `${result.model} · ${result.settings?.thinking ? "Thinking on" : "Direct"} · ${result.settings?.num_ctx || 16384} context · ${budgetLabel} · ${result.settings?.agent_mode === "react" ? `ReAct (max ${result.settings.agent_rounds} rounds / ${result.settings.agent_calls} calls)` : "Single-pass"} · ${scope} · ${result.cached ? "Cached" : "Generated"} ${result.generated_at}`;
        warnings.textContent = (result.warnings || []).join(" ");
        warnings.hidden = !warnings.textContent;
        text.replaceChildren();
        for (const line of result.text.split("\n")) {
          const heading = /^(Recovery|Recent training|Planned training|Evidence|Evidence limitations)\s*:?$/i.test(line.trim());
          const node = document.createElement(heading ? "strong" : "span");
          node.textContent = line;
          text.append(node, document.createTextNode("\n"));
        }
        analysisText = result.text;
        speaker.hidden = !analysisText;
      hasAnswer = true;
    }
    // Restore only the last answer, not a conversation or an old execution trace.
    try {
      const saved = JSON.parse(sessionStorage.getItem(lastKey) || "null");
      if (saved && typeof saved.result?.text === "string") {
        lastMode = saved.mode;
        renderAnswer(saved.result, saved.mode);
        status.textContent += ` · ${saved.day} (last interaction)`;
        if (saved.question) {
          const previousQuestion = document.createElement("p");
          previousQuestion.className = "killian-meta";
          previousQuestion.textContent = `Question: ${saved.question}`;
          text.prepend(previousQuestion);
        }
        refresh.hidden = true; // A restored result is not a request to re-run on a different date.
        lastAnswer.hidden = false;
      }
    } catch (_) { /* Storage may be disabled. */ }
    // Both modes use the same NDJSON reader, source renderer and audio player.
    async function analyse(refreshContext, mode = "assessment") {
      if (pending || audioPending) return;
      const payload = {refresh:refreshContext, settings:currentSettings()};
      if (mode === "ask") {
        const question = questionInput.value.trim();
        if (!question) { questionInput.focus(); return; }
        Object.assign(payload, {question, system_prompt:promptInput.value, include_context:contextInput.checked, research:researchInput.checked, coaching:coachingInput.checked, allow_availability:contextInput.checked && !!availabilityInput?.checked});
      }
      lastMode = mode;
      pending = true;
      resetAudio();
      hasAnswer = false;
      showView("answer");
      askToggle.disabled = back.disabled = lastAnswer.disabled = true;
      killianButton.disabled = refresh.disabled = askSubmit.disabled = true;
      killianButton.setAttribute("aria-busy", "true");
      spinner.hidden = false;
      status.textContent = mode === "ask" ? "Killian is preparing your question…" : "Killian is reading recovery, training history and Garmin training calendar…";
      text.textContent = meta.textContent = warnings.textContent = "";
      warnings.hidden = true;
      refresh.hidden = true;
      sourcesBox.replaceChildren(); sourcesBox.hidden = true;
      consoleBody.replaceChildren(); consoleBox.hidden = false; consoleBody.hidden = false;
      consoleToggle.setAttribute("aria-expanded", "true"); consoleArrow.textContent = "▾";
      consoleState.textContent = "· Running";
      positionDock();
      addTrace({stage:"start",message:"Starting local agent. Only generic research topics go to PubMed."});
      try {
        const response = await fetch(killianButton.dataset.url, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload), cache:"no-store"});
        if (!response.ok) {
          const error = await response.json().catch(() => ({}));
          throw new Error(error.error || "Could not generate analysis.");
        }
        if (!response.body) throw new Error("Streaming is unavailable in this browser.");
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = ""; let result = null;
        function consume(line) {
          if (!line.trim()) return;
          const event = JSON.parse(line);
          if (event.type === "trace") {
            addTrace(event);
            status.textContent = event.stage === "tool_call" ? (event.message === "search_literature" ? "Killian is searching the local library…" : event.message === "search_pubmed" ? "Killian is searching PubMed…" : ["search_recovery", "summarize_recovery_history"].includes(event.message) ? "Killian is reading historical recovery…" : ["search_activities", "summarize_activity_history"].includes(event.message) ? "Killian is reading activity history…" : "Killian is reading the calendar…") : event.stage === "decision" ? "Killian is preparing the assessment…" : status.textContent;
          } else if (event.type === "reset") {
            text.textContent = "";
            status.textContent = "Killian is correcting evidence citations…";
          } else if (event.type === "token") {
            status.textContent = "Killian is writing…";
            text.append(document.createTextNode(event.text));
          } else if (event.type === "done") { result = event.result; }
          else if (event.type === "error") { throw new Error(event.message); }
        }
        try {
          while (true) {
            const {value, done} = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, {stream:true});
            const lines = buffer.split("\n"); buffer = lines.pop();
            for (const line of lines) consume(line);
          }
          buffer += decoder.decode();
          if (buffer.trim()) consume(buffer);
        } finally { await reader.cancel().catch(() => {}); reader.releaseLock(); }
        if (!result) throw new Error("The stream ended before the analysis completed.");
        renderAnswer(result, mode);
        if (mode === "ask") {
          const previousQuestion = document.createElement("p");
          previousQuestion.className = "killian-meta";
          previousQuestion.textContent = `Question: ${payload.question}`;
          text.prepend(previousQuestion);
        }
        consoleState.textContent = "· Complete";
        try {
          sessionStorage.setItem(lastKey, JSON.stringify({result, mode, question:mode === "ask" ? payload.question : "", day:dock.dataset.date}));
        } catch (_) { /* The current answer remains visible if storage is unavailable. */ }
      } catch (error) {
        status.textContent = "Killian could not complete the analysis.";
        consoleState.textContent = "· Failed";
        addTrace({stage:"warning",message:error.message});
        text.textContent = error.message;
      } finally {
        pending = false;
        askToggle.disabled = back.disabled = lastAnswer.disabled = false;
        spinner.hidden = true;
        killianButton.disabled = refresh.disabled = askSubmit.disabled = false;
        killianButton.removeAttribute("aria-busy");
        refresh.hidden = false;
        refresh.textContent = mode === "ask" ? "Ask again" : "Refresh analysis";
      }
    }
    killianButton.addEventListener("click", () => analyse(false));
    refresh.addEventListener("click", () => analyse(lastMode === "assessment", lastMode));
    askSubmit.addEventListener("click", () => analyse(false, "ask"));
  }

  // Format a local calendar date without converting it to UTC.
  function formatLocalDate(date) {
    const year = date.getFullYear();
    const month = String(date.getMonth() + 1).padStart(2, "0");
    const day = String(date.getDate()).padStart(2, "0");
    return `${year}-${month}-${day}`;
  }

  // Subtract calendar months, clamping to the last day of the target month.
  function monthsAgo(date, months) {
    const result = new Date(date.getFullYear(), date.getMonth() - months, 1);
    const lastDay = new Date(result.getFullYear(), result.getMonth() + 1, 0).getDate();
    result.setDate(Math.min(date.getDate(), lastDay));
    return result;
  }

  function applyDateRange(preset) {
    const today = new Date();
    const start = new Date(today.getFullYear(), today.getMonth(), today.getDate());
    let from = start;

    switch (preset) {
      case "today":
        break;
      case "this_week":
        // JavaScript numbers Sunday as 0. Convert to a Monday-based week.
        from.setDate(from.getDate() - (from.getDay() + 6) % 7);
        break;
      case "this_month":
        from.setDate(1);
        break;
      case "last_3_months":
        from = monthsAgo(today, 3);
        break;
      case "last_6_months":
        from = monthsAgo(today, 6);
        break;
      case "this_year":
        from = new Date(today.getFullYear(), 0, 1);
        break;
      case "since_2016":
        from = new Date(2016, 0, 1);
        break;
      default:
        return;
    }

    document.getElementById("start_date").value = formatLocalDate(from);
    document.getElementById("end_date").value = formatLocalDate(today);
  }

  // Synchronize the activity grid's upper scrollbar with its own scroll area.
  // Explicit buttons also work on macOS when native scrollbars auto-hide.
  const activityGridScroll = document.getElementById("activity-grid-scroll");
  if (activityGridScroll) {
    const top = document.getElementById("activity-grid-top");
    const controls = document.getElementById("activity-grid-controls");
    const left = document.getElementById("activity-grid-left");
    const right = document.getElementById("activity-grid-right");
    function updateActivityScrollButtons() {
      left.disabled = activityGridScroll.scrollLeft <= 1;
      right.disabled = activityGridScroll.scrollLeft >= activityGridScroll.scrollWidth - activityGridScroll.clientWidth - 1;
    }
    function measureActivityGrid() {
      const overflow = activityGridScroll.scrollWidth > activityGridScroll.clientWidth + 1;
      controls.hidden = false;
      top.hidden = !overflow;
      // The upper scrollbar's content width must account for any vertical
      // scrollbar in the actual grid, so both have the same travel distance.
      top.firstElementChild.style.width = `${activityGridScroll.scrollWidth - activityGridScroll.clientWidth + top.clientWidth}px`;
      top.scrollLeft = activityGridScroll.scrollLeft;
      updateActivityScrollButtons();
    }
    activityGridScroll.addEventListener("scroll", () => {
      if (Math.abs(top.scrollLeft - activityGridScroll.scrollLeft) > 0.5) top.scrollLeft = activityGridScroll.scrollLeft;
      updateActivityScrollButtons();
    }, {passive: true});
    top.addEventListener("scroll", () => {
      if (!top.hidden && Math.abs(top.scrollLeft - activityGridScroll.scrollLeft) > 0.5) activityGridScroll.scrollLeft = top.scrollLeft;
    }, {passive: true});
    left.addEventListener("click", () => activityGridScroll.scrollBy({left: -Math.max(150, activityGridScroll.clientWidth * 0.75)}));
    right.addEventListener("click", () => activityGridScroll.scrollBy({left: Math.max(150, activityGridScroll.clientWidth * 0.75)}));
    window.addEventListener("resize", measureActivityGrid);
    if (typeof ResizeObserver !== "undefined") {
      const activityResizeObserver = new ResizeObserver(measureActivityGrid);
      activityResizeObserver.observe(activityGridScroll);
      activityResizeObserver.observe(document.getElementById("activity-grid"));
    }
    measureActivityGrid();
  }

  // Keep the newest weeks in view when the histogram overflows horizontally.
  const weeklyScroll = document.querySelector(".weekly-scroll");
  if (weeklyScroll) {
    weeklyScroll.scrollLeft = weeklyScroll.scrollWidth;
    const tooltip = document.getElementById("weekly-tooltip");
    let activeBar = null;
    function closeWeeklyTooltip() {
      if (activeBar) {
        activeBar.setAttribute("aria-expanded", "false");
        activeBar.removeAttribute("aria-describedby");
      }
      activeBar = null;
      tooltip.hidden = true;
    }
    function showWeeklyTooltip(bar) {
      if (bar === activeBar) { closeWeeklyTooltip(); return; }
      closeWeeklyTooltip();
      activeBar = bar;
      tooltip.textContent = bar.dataset.tip;
      tooltip.hidden = false;
      bar.setAttribute("aria-expanded", "true");
      bar.setAttribute("aria-describedby", tooltip.id);
      positionWeeklyTooltip();
    }
    function positionWeeklyTooltip() {
      if (!activeBar) return;
      const anchor = activeBar.getBoundingClientRect();
      const bounds = weeklyScroll.getBoundingClientRect();
      if (anchor.bottom < 0 || anchor.top > window.innerHeight ||
          anchor.right <= bounds.left + 45 || anchor.left >= bounds.right) {
        closeWeeklyTooltip(); return;
      }
      const tip = tooltip.getBoundingClientRect();
      const left = Math.max(12, Math.min(anchor.left + anchor.width / 2 - tip.width / 2, window.innerWidth - tip.width - 12));
      let top = anchor.top - tip.height - 8;
      if (top < 12) top = anchor.bottom + 8;
      top = Math.max(12, Math.min(top, window.innerHeight - tip.height - 12));
      tooltip.style.left = `${left}px`;
      tooltip.style.top = `${top}px`;
    }
    weeklyScroll.addEventListener("click", event => {
      const bar = event.target.closest("button[data-tip]");
      if (bar) showWeeklyTooltip(bar);
    });
    document.addEventListener("click", event => {
      if (!event.target.closest(".weekly-scroll button[data-tip]")) closeWeeklyTooltip();
    });
    document.addEventListener("keydown", event => {
      if (event.key === "Escape") closeWeeklyTooltip();
    });
    window.addEventListener("resize", closeWeeklyTooltip);
    window.addEventListener("scroll", positionWeeklyTooltip, {passive: true, capture: true});
  }

  // Manual editing returns the dropdown to Custom range.
  for (const id of ["start_date", "end_date"]) {
    document.getElementById(id)?.addEventListener("input", () => {
      document.getElementById("date_range").value = "";
    });
  }


  // Effective VO2max: data and regression are calculated by Python across the
  // entire filtered search. SVG is just a local, dependency-free presentation.
  const trendOpen = document.getElementById("vo2-trend-open");
  if (trendOpen) {
    const dialog = document.getElementById("vo2-trend-dialog");
    const status = document.getElementById("vo2-trend-status");
    const wrap = document.getElementById("vo2-chart-wrap");
    const chart = document.getElementById("vo2-trend-chart");
    const tip = document.getElementById("vo2-trend-tip");
    const legend = document.getElementById("vo2-trend-legend");
    let data = null, loading = false;
    const dateNumber = date => Date.parse(`${date}T00:00:00Z`) / 86400000;
    const dateLabel = day => new Date(day * 86400000).toLocaleDateString(undefined, {day:"numeric", month:"short", year:"2-digit", timeZone:"UTC"});
    const svgNode = (tag, attrs = {}, text = "") => {
      const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
      for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, String(value));
      if (text) node.textContent = text;
      return node;
    };
    function drawTrend() {
      if (!data?.points?.length || !dialog.open) return;
      tip.hidden = true;
      chart.replaceChildren();
      const width = Math.max(260, wrap.clientWidth), height = Math.max(260, Math.min(430, window.innerHeight * .48));
      chart.setAttribute("viewBox", `0 0 ${width} ${height}`);
      const left = 48, right = width - 17, top = 18, bottom = height - 52;
      const values = [...data.points, ...data.trend].map(p => p.value);
      let minY = values.reduce((a,b) => Math.min(a,b),Infinity), maxY = values.reduce((a,b) => Math.max(a,b),-Infinity);
      const padding = Math.max(1, (maxY - minY) * .08);
      minY = Math.floor(minY - padding); maxY = Math.ceil(maxY + padding);
      let minX = dateNumber(data.points[0].date), maxX = dateNumber(data.points.at(-1).date);
      if (minX === maxX) { minX -= 1; maxX += 1; }
      const x = p => left + (dateNumber(p.date) - minX) / (maxX - minX) * (right - left);
      const y = p => bottom - (p.value - minY) / (maxY - minY) * (bottom - top);
      for (let i = 0; i <= 5; i++) {
        const value = minY + (maxY - minY) * i / 5, pos = y({value});
        chart.append(svgNode("line", {x1:left, y1:pos, x2:right, y2:pos, class:"grid"}),
                     svgNode("text", {x:left-8, y:pos+4, "text-anchor":"end"}, value.toFixed(1)));
      }
      const ticks = Math.max(1, Math.min(6, Math.floor((right-left)/105), Math.floor(maxX-minX)));
      for (let i = 0; i <= ticks; i++) {
        const day = Math.round(minX + (maxX-minX)*i/ticks), pos = left+(day-minX)/(maxX-minX)*(right-left);
        chart.append(svgNode("line", {x1:pos,y1:bottom,x2:pos,y2:bottom+5,class:"grid"}),
                     svgNode("text", {x:pos,y:bottom+21,"text-anchor":i===0?"start":i===ticks?"end":"middle"}, dateLabel(day)));
      }
      const coordinates = points => points.map(p => `${x(p)},${y(p)}`).join(" ");
      chart.append(svgNode("polyline", {points:coordinates(data.points),class:"activity-line"}));
      if (data.trend.length === 2) chart.append(svgNode("polyline", {points:coordinates(data.trend),class:"trend-line"}));
      // Every activity point can be inspected by pointer, keyboard or touch.
      function showTip(point, node) {
        tip.textContent = `${point.date}\n${point.value.toFixed(2)} ml/kg/min\n${point.name}`;
        tip.hidden = false;
        const bounds = wrap.getBoundingClientRect(), anchor = node.getBoundingClientRect();
        const px = anchor.left + anchor.width / 2 - bounds.left, py = anchor.top - bounds.top;
        tip.style.left = `${Math.max(0, Math.min(px - tip.offsetWidth/2, wrap.clientWidth - tip.offsetWidth))}px`;
        tip.style.top = `${py > tip.offsetHeight + 8 ? py-tip.offsetHeight-8 : py+12}px`;
      }
      for (const point of data.points) {
        const label = `${point.date}, ${point.value.toFixed(2)} ml/kg/min, ${point.name}`;
        const dot = svgNode("circle", {cx:x(point),cy:y(point),r:data.points.length>250?3:4.5,class:"activity-point",tabindex:"0", "aria-label":label});
        dot.append(svgNode("title", {}, label));
        dot.addEventListener("pointerenter", () => showTip(point,dot));
        dot.addEventListener("pointerleave", () => {tip.hidden=true;});
        dot.addEventListener("focus", () => showTip(point,dot));
        dot.addEventListener("blur", () => {tip.hidden=true;});
        dot.addEventListener("click", () => showTip(point,dot));
        chart.append(dot);
      }
    }
    trendOpen.addEventListener("click", async () => {
      if (!dialog.open) dialog.showModal();
      if (data) { drawTrend(); return; }
      if (loading) return;
      loading = true;
      status.textContent = "Calculating Effective VO₂max for the complete search…";
      wrap.hidden = legend.hidden = true;
      try {
        const response = await fetch(trendOpen.dataset.url, {cache:"no-store"});
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || "Trend unavailable.");
        data = result;
        const count = data.points.length;
        status.textContent = count ? `${count} plotted / ${data.matching_count} matching activities · ${data.missing_estimate} without an eligible estimate · ${data.missing_date} missing date${data.trend.length ? "" : " · Not enough distinct dates for a trend."}` : "No eligible dated Effective VO₂max estimates in these results. Trail activities are excluded; check the running HRmax and activity filters.";
        wrap.hidden = legend.hidden = !count;
        document.getElementById("vo2-linear-legend").hidden = !data.trend.length;
        drawTrend();
      } catch (error) { status.textContent = error.message; }
      finally { loading = false; }
    });
    document.getElementById("vo2-trend-close").addEventListener("click", () => dialog.close());
    dialog.addEventListener("close", () => {tip.hidden=true;});
    window.addEventListener("resize", drawTrend);
  }
