document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
        document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
    });
});

document.querySelectorAll(".chart-types").forEach((group) => {
    group.querySelectorAll(".chip").forEach((chip) => {
        chip.addEventListener("click", () => {
            group.querySelectorAll(".chip").forEach((c) => c.classList.remove("selected"));
            chip.classList.add("selected");
            const input = chip.querySelector("input");
            if (input) input.checked = true;
        });
    });
});

function setupDropZone(dropId, inputId, infoId) {
    const drop = document.getElementById(dropId);
    const input = document.getElementById(inputId);
    const info = document.getElementById(infoId);
    if (!drop || !input || !info) return;

    drop.addEventListener("click", () => input.click());
    drop.addEventListener("dragover", (e) => {
        e.preventDefault();
        drop.classList.add("dragover");
    });
    drop.addEventListener("dragleave", () => drop.classList.remove("dragover"));
    drop.addEventListener("drop", (e) => {
        e.preventDefault();
        drop.classList.remove("dragover");
        if (e.dataTransfer.files.length) {
            input.files = e.dataTransfer.files;
            info.textContent = "已选择：" + e.dataTransfer.files[0].name;
        }
    });
    input.addEventListener("change", () => {
        info.textContent = input.files.length ? "已选择：" + input.files[0].name : "";
    });
}

[
    ["reviewDrop", "reviewFile", "reviewFileInfo"],
    ["chartDrop", "chartFile", "chartFileInfo"],
    ["analysisDrop", "analysisFile", "analysisFileInfo"],
    ["docsDrop", "docsFile", "docsFileInfo"],
    ["verifyDrop", "verifyFile", "verifyFileInfo"],
].forEach((args) => setupDropZone(...args));

function showLoading(container, text = "正在执行，请稍候...") {
    container.classList.add("visible");
    container.innerHTML = `<div class="loading"><div class="spinner"></div><span>${text}</span></div>`;
}

async function openPath(path, isFolder) {
    const endpoint = isFolder ? "/api/open-folder" : "/api/open-file";
    const res = await fetch(endpoint + "?path=" + encodeURIComponent(path));
    const data = await res.json();
    if (!data.success) {
        alert((data.errors || ["无法打开"]).join(", "));
        return false;
    }
    return true;
}

async function copyPath(path) {
    await navigator.clipboard.writeText(path);
}

async function browseFolder(path, mountNode) {
    const res = await fetch("/api/list-folder?path=" + encodeURIComponent(path));
    const data = await res.json();
    if (!data.success) {
        alert((data.errors || ["无法读取目录"]).join(", "));
        return;
    }
    let html = `<div class="folder-browser"><div class="folder-title">目录：<code>${escapeHtml(data.path)}</code></div>`;
    if (!data.items.length) {
        html += '<div class="folder-empty">目录为空</div>';
    } else {
        html += '<div class="folder-list">';
        data.items.forEach((item) => {
            const icon = item.is_dir ? "DIR" : "FILE";
            const size = item.size == null ? "" : `${Math.ceil(item.size / 1024)} KB`;
            const view = item.url ? `<a href="${escapeHtml(item.url)}" target="_blank" class="artifact-link">view</a>` : "";
            html += `<div class="folder-row"><span class="artifact-icon">${icon}</span><span class="folder-name">${escapeHtml(item.name)}</span><span class="folder-size">${size}</span>${view}<button class="btn-open-sm js-copy-path" data-copy-path="${escapeHtml(item.path)}">Copy Path</button></div>`;
        });
        html += "</div>";
    }
    html += "</div>";
    mountNode.innerHTML = html;
}

function escapeHtml(text) {
    return String(text ?? "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
}

function jsArg(value) {
    return JSON.stringify(String(value ?? ""));
}

function renderResult(container, data) {
    let html = "";
    if (data.summary) {
        html += `<div class="${data.success ? "result-summary" : "result-summary error"}">${escapeHtml(data.summary)}</div>`;
    }
    if (data.errors && data.errors.length) {
        html += '<div class="result-summary error">';
        data.errors.forEach((e) => { html += `<p>${escapeHtml(e)}</p>`; });
        html += "</div>";
    }
    if (data.metrics && Object.keys(data.metrics).length) {
        html += '<div class="result-metrics">';
        for (const [k, v] of Object.entries(data.metrics)) {
            const display = typeof v === "number" ? (Number.isInteger(v) ? v : v.toFixed(4)) : v;
            html += `<div class="metric-card"><div class="metric-label">${escapeHtml(k)}</div><div class="metric-value">${escapeHtml(display)}</div></div>`;
        }
        html += "</div>";
    }
    if (data.output_path) {
        const safePath = escapeHtml(data.output_path);
        html += `<div class="output-path-bar"><span class="path-icon">OUTPUT</span><code class="output-path">${safePath}</code><button class="btn-open js-open-path" data-open-kind="folder" data-open-path="${escapeHtml(data.output_path)}">Open Folder</button><button class="btn-open js-browse-folder" data-folder-path="${escapeHtml(data.output_path)}">Browse Here</button><button class="btn-copy js-copy-path" data-copy-path="${escapeHtml(data.output_path)}">Copy Path</button></div><div class="folder-browser-mount"></div>`;
    }
    if (data.artifacts && data.artifacts.length) {
        html += '<div class="artifacts-list"><div class="artifacts-title">生成文件</div>';
        data.artifacts.forEach((a) => {
            const name = a.split("/").pop();
            const safeA = escapeHtml(a);
            const safeName = escapeHtml(name);
            if (/\.(png|jpg|jpeg|gif|svg)$/i.test(a)) {
                html += `<div class="artifact-row"><img src="${safeA}" class="artifact-img" alt="artifact"><span>${safeName}</span><a href="${safeA}" target="_blank" class="artifact-link">view</a><button class="btn-open-sm js-open-path" data-open-kind="file" data-open-path="${safeA}">Open</button></div>`;
            } else {
                html += `<div class="artifact-row"><span class="artifact-icon">FILE</span><span>${safeName}</span><a href="${safeA}" target="_blank" class="artifact-link">view</a><button class="btn-open-sm js-open-path" data-open-kind="file" data-open-path="${safeA}">Open</button></div>`;
            }
        });
        html += "</div>";
    }
    if (data.steps && data.steps.length) {
        html += '<div class="result-box"><h3>执行步骤</h3><table><thead><tr><th>#</th><th>Skill</th><th>状态</th><th>摘要</th></tr></thead><tbody>';
        data.steps.forEach((s) => {
            html += `<tr><td>${s.step}</td><td>${escapeHtml(s.skill)}</td><td>${s.success ? "OK" : "FAIL"}</td><td>${escapeHtml(s.summary || "")}</td></tr>`;
        });
        html += "</tbody></table></div>";
    }
    container.innerHTML = html || '<div class="result-summary">完成</div>';
    container.classList.add("visible");
}

document.addEventListener("click", async (event) => {
    const openButton = event.target.closest(".js-open-path");
    if (openButton) {
        event.preventDefault();
        const original = openButton.textContent;
        openButton.disabled = true;
        openButton.textContent = "Opening...";
        const ok = await openPath(openButton.dataset.openPath, openButton.dataset.openKind === "folder");
        openButton.textContent = ok ? "Request Sent" : original;
        setTimeout(() => {
            openButton.disabled = false;
            openButton.textContent = original;
        }, 1500);
        return;
    }

    const browseButton = event.target.closest(".js-browse-folder");
    if (browseButton) {
        event.preventDefault();
        const mount = browseButton.closest(".output-path-bar").nextElementSibling;
        browseButton.textContent = "Loading...";
        await browseFolder(browseButton.dataset.folderPath, mount);
        browseButton.textContent = "Refresh List";
        return;
    }

    const copyButton = event.target.closest(".js-copy-path");
    if (copyButton) {
        event.preventDefault();
        const original = copyButton.textContent;
        await copyPath(copyButton.dataset.copyPath);
        copyButton.textContent = "Copied";
        setTimeout(() => { copyButton.textContent = original; }, 1500);
    }
});

const agentChat = document.getElementById("agentChat");
const agentInput = document.getElementById("agentInput");
const agentSend = document.getElementById("agentSend");
const agentFileInput = document.getElementById("agentFile");
const agentFileName = document.getElementById("agentFileName");

agentFileInput?.addEventListener("change", () => {
    agentFileName.textContent = agentFileInput.files.length ? agentFileInput.files[0].name : "";
});

function addChatMsg(role, content) {
    const div = document.createElement("div");
    div.className = "chat-msg " + role;
    div.innerHTML = `<div class="msg-avatar">${role === "system" ? "DF" : "U"}</div><div class="msg-content">${content}</div>`;
    agentChat.appendChild(div);
    agentChat.scrollTop = agentChat.scrollHeight;
    return div;
}

async function sendAgentMessage() {
    const message = agentInput.value.trim();
    if (!message) return;
    addChatMsg("user", `<p>${escapeHtml(message)}</p>`);
    agentInput.value = "";
    const file = agentFileInput.files[0];
    agentFileInput.value = "";
    agentFileName.textContent = "";
    const loadingEl = addChatMsg("system", '<div class="loading"><div class="spinner"></div><span>正在分析...</span></div>');

    // SSE progress tracking
    let progressEl = null;
    let es = null;

    try {
        let res;
        if (file) {
            const form = new FormData();
            form.append("message", message);
            form.append("file", file);
            res = await fetch("/api/agent", { method: "POST", body: form });
        } else {
            res = await fetch("/api/agent", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ message }),
            });
        }
        const data = await res.json();

        // If multi-step, connect to SSE for progress
        if (data.task_id && data.steps && data.steps.length > 1) {
            const msgContent = loadingEl.querySelector(".msg-content");
            let progressHtml = '<div class="progress-tracker">';
            data.steps.forEach((s, i) => {
                const icon = s.success ? "&#10003;" : "&#10007;";
                const cls = s.success ? "step-ok" : (s.summary && s.summary.includes("No file") ? "step-fail" : "step-pending");
                progressHtml += `<div class="progress-step ${cls}"><span class="step-num">${i+1}</span><span class="step-name">${escapeHtml(s.skill)}</span><span class="step-icon">${icon}</span></div>`;
            });
            progressHtml += '</div>';
            msgContent.innerHTML = progressHtml;
        } else {
            const box = document.createElement("div");
            renderResult(box, data);
            loadingEl.querySelector(".msg-content").innerHTML = box.innerHTML;
        }
    } catch (err) {
        loadingEl.querySelector(".msg-content").innerHTML = `<p style="color:#ef4444;">请求失败：${escapeHtml(err.message)}</p>`;
    }
}

agentSend?.addEventListener("click", sendAgentMessage);
agentInput?.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendAgentMessage();
    }
});

document.getElementById("verifyForm")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const container = document.getElementById("verifyResult");
    const file = document.getElementById("verifyFile").files[0];
    if (!file) {
        container.innerHTML = '<div class="result-summary error">请上传论文文件</div>';
        container.classList.add("visible");
        return;
    }
    showLoading(container, "正在复现算法并审查创造逻辑，这可能需要几分钟...");
    const form = new FormData();
    form.append("file", file);
    form.append("project_dir", document.getElementById("verifyProjectDir").value.trim() || "paper_verify");
    form.append("localization_task", document.getElementById("verifyLocalizationTask").value);
    form.append("measurement_model", document.querySelector('input[name="measurementType"]:checked').value);
    form.append("matlab_path", document.getElementById("verifyMatlabPath").value.trim());
    form.append("threshold", document.getElementById("verifyThreshold").value.trim() || "3.0");
    form.append("timeout", document.getElementById("verifyTimeout").value.trim() || "600");
    try {
        const res = await fetch("/api/verify", { method: "POST", body: form });
        renderResult(container, await res.json());
    } catch (err) {
        container.innerHTML = `<div class="result-summary error">请求失败：${escapeHtml(err.message)}</div>`;
    }
});

document.getElementById("reviewForm")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const file = document.getElementById("reviewFile").files[0];
    if (!file) return alert("请选择论文文件");
    const container = document.getElementById("reviewResult");
    showLoading(container);
    const form = new FormData();
    form.append("file", file);
    form.append("review_standard", document.getElementById("reviewStandard").value);
    const res = await fetch("/api/review", { method: "POST", body: form });
    renderResult(container, await res.json());
});

document.getElementById("chartForm")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const container = document.getElementById("chartResult");
    showLoading(container);
    const form = new FormData();
    form.append("chart_type", document.querySelector('input[name="chartType"]:checked').value);
    const file = document.getElementById("chartFile").files[0];
    if (file) form.append("file", file);
    const res = await fetch("/api/chart", { method: "POST", body: form });
    renderResult(container, await res.json());
});

document.getElementById("analysisForm")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const container = document.getElementById("analysisResult");
    showLoading(container);
    const form = new FormData();
    const file = document.getElementById("analysisFile").files[0];
    if (file) form.append("file", file);
    const res = await fetch("/api/analysis", { method: "POST", body: form });
    renderResult(container, await res.json());
});

document.getElementById("researchForm")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const query = document.getElementById("researchQuery").value.trim();
    if (!query) return alert("请输入研究主题");
    const container = document.getElementById("researchResult");
    showLoading(container);
    const res = await fetch("/api/research", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query }),
    });
    renderResult(container, await res.json());
});

document.getElementById("docsForm")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const container = document.getElementById("docsResult");
    showLoading(container);
    const form = new FormData();
    const file = document.getElementById("docsFile").files[0];
    const dirPath = document.getElementById("docsDirPath").value.trim();
    if (file) form.append("file", file);
    else if (dirPath) form.append("dir_path", dirPath);
    else {
        container.innerHTML = '<div class="result-summary error">请上传文件或输入目录路径</div>';
        return;
    }
    form.append("format", document.getElementById("docsFormat").value);
    const res = await fetch("/api/docs", { method: "POST", body: form });
    renderResult(container, await res.json());
});

// ── Settings panel ──────────────────────────────────────────
async function checkLlmStatus() {
    const badge = document.getElementById("llmStatusBadge");
    if (!badge) return;
    try {
        const res = await fetch("/api/llm-status");
        const data = await res.json();
        if (data.available) {
            badge.style.background = "#ecfdf5";
            badge.style.color = "#166534";
            badge.textContent = "LLM 已连接 (" + (data.model || "auto") + ")";
        } else {
            badge.style.background = "#fef2f2";
            badge.style.color = "#991b1b";
            badge.textContent = "未配置 API Key (使用规则回退)";
        }
    } catch {
        badge.textContent = "检测失败";
    }
}

document.getElementById("settingsSave")?.addEventListener("click", async () => {
    const apiKey = document.getElementById("settingsApiKey").value.trim();
    const model = document.getElementById("settingsModel").value.trim();
    const btn = document.getElementById("settingsSave");
    btn.disabled = true;
    btn.textContent = "保存中...";
    try {
        await fetch("/api/llm-config", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ api_key: apiKey, model }),
        });
        await checkLlmStatus();
        btn.textContent = "已保存";
    } catch {
        btn.textContent = "保存失败";
    }
    setTimeout(() => { btn.disabled = false; btn.textContent = "保存配置"; }, 2000);
});

// Check LLM status on page load
checkLlmStatus();
