// Paiton panel: the image catalogue from GET /api/paiton, a `docker pull` (POST /api/paiton/pull),
// the weight download (POST /api/paiton/prepare) and the config itself (POST /api/paiton).
//
// A Paiton config is an image plus its entrypoint options -- there is no quant to pick and nothing
// for the manager to download -- so it is registered here rather than from the HF deploy form.
// Both long jobs are followed by polling: the pull moves 12 to 42 GB, and the prepare run
// downloads the image's weight set (44.6 GB for Qwen4-35B-A3B at 4-bit) and checksums it.
const Paiton = (() => {
    const POLL_MS = 3000;
    let info = { enabled: false, images: [], job: { running: false }, prepare: { exists: false, running: false } };
    let pollTimer = null;
    let editing = "";

    async function getJson(url, opts) {
        const res = await fetch(url, opts);
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
        return data;
    }

    function setMsg(text, isError) {
        const el = Utils.getEl("paitonMsg");
        el.textContent = text;
        el.className = `text-xs mt-2 ${isError ? "text-red-400" : "text-green-400"}`;
    }

    function gb(n) {
        return n ? `${n} GB` : "";
    }

    function imageHtml(e) {
        const busy = info.job.running || info.prepare.running;
        const pulled = e.pulled
            ? '<span class="text-green-400">pulled</span>'
            : '<span class="text-gray-500">not pulled</span>';
        const sizes = [e.image_gb ? `image ${gb(e.image_gb)}` : "", e.weights_gb ? `weights ${gb(e.weights_gb)}` : ""]
            .filter(Boolean).join(" + ");
        return `<div class="border border-gray-700 rounded p-2 text-xs space-y-1">
            <div class="flex justify-between items-baseline gap-2">
                <span class="font-bold text-gray-200">${Utils.escapeHtml(e.label)}</span>
                <span class="text-gray-500">${sizes} · ${pulled}</span>
            </div>
            <div class="font-mono text-[11px] text-blue-300 break-all">${Utils.escapeHtml(e.image)}</div>
            ${e.notes ? `<div class="text-gray-500">${Utils.escapeHtml(e.notes)}</div>` : ""}
            <div class="flex gap-2 pt-1">
                <button type="button" onclick="Paiton.use('${Utils.escapeHtml(e.image)}', '${Utils.escapeHtml(e.args || "")}')"
                    class="bg-gray-600 hover:bg-gray-500 text-white py-1 px-2 rounded transition">Use below</button>
                <button type="button" onclick="Paiton.pull('${Utils.escapeHtml(e.image)}')" ${busy ? "disabled" : ""}
                    class="bg-orange-600 hover:bg-orange-500 disabled:bg-gray-700 text-white py-1 px-2 rounded transition">${e.pulled ? "Pull again" : "Pull"}</button>
                <button type="button" onclick="Paiton.prepare('${Utils.escapeHtml(e.image)}', '${Utils.escapeHtml(e.args || "")}')" ${busy ? "disabled" : ""}
                    title="Downloads this image's weight set into the cache now, so the first request only has to load it"
                    class="bg-orange-900 hover:bg-orange-800 disabled:bg-gray-700 text-white py-1 px-2 rounded transition">Download weights</button>
            </div>
        </div>`;
    }

    function jobHtml() {
        const out = [];
        const j = info.job || {};
        if (j.image) {
            const state = j.running ? '<span class="text-yellow-400 animate-pulse">pulling</span>'
                : j.error ? `<span class="text-red-400">failed</span>`
                : '<span class="text-green-400">done</span>';
            out.push(`<div class="text-xs text-gray-400">docker pull ${Utils.escapeHtml(j.image)}: ${state}
                <span class="text-gray-500">${Utils.escapeHtml(j.status || "")}${j.layers ? ` (${j.layers} layers)` : ""}</span></div>`);
        }
        const p = info.prepare || {};
        if (p.exists) {
            const state = p.running ? '<span class="text-yellow-400 animate-pulse">running</span>'
                : p.exit_code === 0 ? '<span class="text-green-400">done</span>'
                : `<span class="text-red-400">failed (exit ${p.exit_code})</span>`;
            const lines = (p.log || []).map(l => Utils.escapeHtml(l)).join("\n");
            out.push(`<div class="text-xs text-gray-400 mt-2">Last weight download: ${state}</div>
                <pre class="mt-1 max-h-40 overflow-auto bg-gray-900 border border-gray-700 rounded p-2 text-[11px] text-gray-300 whitespace-pre-wrap">${lines}</pre>`);
        }
        return out.join("");
    }

    function render() {
        const panel = Utils.getEl("paitonPanel");
        if (!info.enabled) {
            panel.classList.add("hidden");
            return;
        }
        panel.classList.remove("hidden");
        const engine = (AppState.gpuInfo.defaults || {}).engine === "paiton";
        Utils.getEl("paitonTitle").textContent = engine ? "Paiton (default engine)" : "Paiton";
        Utils.getEl("paitonFree").textContent = info.free_bytes
            ? `${(info.free_bytes / 1e9).toFixed(0)} GB free under /models` : "";
        const box = Utils.getEl("paitonImages");
        const active = document.activeElement;
        if (!(box.contains(active) && ["INPUT", "SELECT", "TEXTAREA"].includes(active.tagName))) {
            box.innerHTML = info.images.map(imageHtml).join("");
        }
        showJobs();
    }

    function showJobs() {
        const box = Utils.getEl("paitonJob");
        box.innerHTML = jobHtml();
        const pre = box.querySelector("pre");
        if (pre) pre.scrollTop = pre.scrollHeight;
    }

    // Fill the form from a catalogue entry, naming the config after the image's tag.
    function use(image, args) {
        Utils.getEl("paiton_image").value = image;
        Utils.getEl("paiton_args").value = args || "";
        const name = Utils.getEl("paiton_name");
        if (!name.value) name.value = (image.split(":").pop() || "").split("-").slice(0, 3).join("-");
        name.focus();
    }

    // Edit an existing paiton config: the panel is its form, so load it and re-register on submit.
    function edit(name) {
        const conf = AppState.currentConfigs.find(c => c.name === name);
        if (!conf) return;
        editing = name;
        Utils.getEl("paiton_name").value = name;
        Utils.getEl("paiton_image").value = (conf.params || {}).image || "";
        Utils.getEl("paiton_args").value = (conf.params || {}).args || "";
        Utils.getEl("paiton_model").value = (conf.params || {}).model || "";
        Utils.getEl("paiton_submit").textContent = `Save "${name}"`;
        setMsg(`Editing ${name}.`, false);
        Utils.getEl("paitonPanel").scrollIntoView({ behavior: "smooth", block: "start" });
    }

    function reset() {
        editing = "";
        ["paiton_name", "paiton_image", "paiton_args", "paiton_model"].forEach(id => Utils.getEl(id).value = "");
        Utils.getEl("paiton_submit").textContent = "Serve";
        setMsg("", false);
    }

    async function pull(image) {
        try {
            const data = await getJson("/api/paiton/pull", {
                method: "POST", headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ image }),
            });
            setMsg(data.status, false);
            info.job = { running: true, image, status: "starting" };
            render();
            follow();
        } catch (e) {
            setMsg(e.message, true);
        }
    }

    async function prepare(image, args) {
        try {
            const data = await getJson("/api/paiton/prepare", {
                method: "POST", headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ image, args }),
            });
            setMsg(data.status, false);
            info.prepare = { exists: true, running: true, log: [] };
            render();
            follow();
        } catch (e) {
            setMsg(e.message, true);
        }
    }

    async function submit(event) {
        event.preventDefault();
        const body = {
            name: Utils.getEl("paiton_name").value.trim(),
            image: Utils.getEl("paiton_image").value.trim(),
            args: Utils.getEl("paiton_args").value.trim(),
            model: Utils.getEl("paiton_model").value.trim(),
            original_name: editing,
        };
        try {
            const data = await getJson("/api/paiton", {
                method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
            });
            setMsg(data.status, false);
            editing = "";
            Utils.getEl("paiton_submit").textContent = "Serve";
            refresh();
        } catch (e) {
            setMsg(e.message, true);
        }
    }

    function follow() {
        clearTimeout(pollTimer);
        pollTimer = setTimeout(async () => {
            await refresh(true);
            if ((info.job || {}).running || (info.prepare || {}).running) follow();
        }, POLL_MS);
    }

    async function refresh(quiet) {
        try {
            info = await getJson("/api/paiton");
            render();
            if ((info.job || {}).running || (info.prepare || {}).running) follow();
        } catch (e) {
            if (!quiet) setMsg(e.message, true);
        }
    }

    function init() {
        const form = Utils.getEl("paitonForm");
        if (form) form.addEventListener("submit", submit);
        refresh();
    }

    return { init, refresh, pull, prepare, use, edit, reset };
})();
window.Paiton = Paiton;
