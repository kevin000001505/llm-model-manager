// radiance panel: serve a .rad file from /models/rad (POST /api/radiance/local), and convert a
// checkpoint into a 4-bit .rad there (POST /api/radiance/convert). A convert job runs for an hour
// or more, so its log is followed from GET /api/radiance/convert until it ends.
const Radiance = (() => {
    const JOB_POLL_MS = 4000;
    const ACTIVE = ["starting", "downloading", "planning", "converting"];
    let files = [];
    let job = { exists: false };
    let pollTimer = null;
    let recipesLoaded = false;
    let open = false;

    async function getJson(url, opts) {
        const res = await fetch(url, opts);
        const data = await res.json();
        if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : `HTTP ${res.status}`);
        return data;
    }

    function post(url, body) {
        return getJson(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
    }

    function setMsg(id, text, isError) {
        const el = Utils.getEl(id);
        el.textContent = text;
        el.className = `text-xs ${isError ? "text-red-400" : "text-green-400"}`;
    }

    function toggle(force) {
        open = force === undefined ? !open : force;
        Utils.getEl("radiancePanelBody").classList.toggle("hidden", !open);
        Utils.getEl("radiancePanelArrow").innerHTML = open ? "&#9650;" : "&#9660;";
        if (open && !recipesLoaded) loadRecipes();
    }

    // --- Serve a local .rad ---
    function renderFiles(selected) {
        const select = Utils.getEl("rad_local_path");
        const current = selected || select.value;
        select.innerHTML = files.length
            ? files.map(f => `<option value="${Utils.escapeHtml(f.path)}">${Utils.escapeHtml(f.path)} (${Utils.escapeHtml(f.size_str)})</option>`).join("")
            : '<option value="">No .rad files yet: convert one below, or copy one in</option>';
        if (current && files.some(f => f.path === current)) select.value = current;
        select.disabled = files.length === 0;
    }

    function defaultName(path) {
        return (path || "").split("/").pop().replace(/\.rad$/, "");
    }

    function resetLocal() {
        Utils.getEl("rad_local_original").value = "";
        Utils.getEl("radLocalTitle").textContent = "Serve a local .rad file";
        Utils.getEl("rad_local_submit").textContent = "Serve";
        Utils.getEl("rad_local_params").value = JSON.stringify(AppState.getRadianceDefaultParams(), null, 2);
        Utils.syncDrafter(Utils.getEl("rad_local_drafter"), Utils.getEl("rad_local_params"));
        const path = Utils.getEl("rad_local_path").value;
        Utils.getEl("rad_local_name").value = defaultName(path);
        Utils.getEl("radLocalMsg").textContent = "";
    }

    // Edit (or duplicate) a local .rad config from its card.
    function edit(conf, duplicate) {
        toggle(true);
        renderFiles(conf.quant);
        if (!files.some(f => f.path === conf.quant)) {
            setMsg("radLocalMsg", `${conf.quant} is not under /models/rad any more: pick another file.`, true);
        } else {
            Utils.getEl("radLocalMsg").textContent = "";
        }
        Utils.getEl("rad_local_original").value = duplicate ? "" : conf.name;
        Utils.getEl("rad_local_name").value = duplicate ? `${conf.name}-COPY` : conf.name;
        Utils.getEl("radLocalTitle").textContent = duplicate ? `Duplicate ${conf.name}` : `Edit ${conf.name}`;
        Utils.getEl("rad_local_submit").textContent = duplicate ? "Serve the copy" : "Update";
        Utils.getEl("rad_local_params").value = JSON.stringify(conf.params || {}, null, 2);
        Utils.syncDrafter(Utils.getEl("rad_local_drafter"), Utils.getEl("rad_local_params"));
        Utils.getEl("radiancePanel").scrollIntoView({ behavior: "smooth" });
    }

    async function submitLocal(e) {
        e.preventDefault();
        const body = {
            path: Utils.getEl("rad_local_path").value,
            name: Utils.getEl("rad_local_name").value.trim(),
            parameters: Utils.getEl("rad_local_params").value,
            original_name: Utils.getEl("rad_local_original").value,
        };
        try {
            JSON.parse(body.parameters || "{}");
        } catch (err) {
            return setMsg("radLocalMsg", `Parameters are not valid JSON: ${err.message}`, true);
        }
        try {
            const data = await post("/api/radiance/local", body);
            setMsg("radLocalMsg", data.status, false);
            Utils.getEl("rad_local_original").value = "";
        } catch (err) {
            setMsg("radLocalMsg", err.message, true);
        }
    }

    // --- Convert ---
    async function loadRecipes() {
        recipesLoaded = true;
        try {
            const data = await getJson("/api/radiance/recipes");
            const select = Utils.getEl("rad_conv_method");
            const usable = data.recipes.filter(r => !r.calibration);
            const four = usable.filter(r => /(iq4|w4|q4|i4|int4)/i.test(r.name));
            const rest = usable.filter(r => !four.includes(r));
            const group = (label, list) => list.length
                ? `<optgroup label="${label}">${list.map(r => `<option value="${Utils.escapeHtml(r.name)}">${Utils.escapeHtml(r.name)}</option>`).join("")}</optgroup>`
                : "";
            select.insertAdjacentHTML("beforeend", group("stock 4-bit recipes (model-specific)", four) + group("other stock recipes", rest));
        } catch (err) {
            recipesLoaded = false;
            console.error("radiance recipes:", err);
        }
    }

    function jobHtml() {
        if (!job.exists) return "";
        const phase = job.phase;
        const state = ACTIVE.includes(phase) ? `<span class="text-yellow-400 animate-pulse">${Utils.escapeHtml(phase)}</span>`
            : phase === "done" ? '<span class="text-green-400">done</span>'
            : phase === "cancelled" ? '<span class="text-gray-400">cancelled</span>'
            : `<span class="text-red-400">failed${job.error ? ": " + Utils.escapeHtml(job.error) : ""}</span>`;
        const lines = (job.log || []).map(l => Utils.escapeHtml(l)).join("\n");
        const serve = phase === "done"
            ? ` <button type="button" onclick="Radiance.serveOutput()" class="ml-2 bg-green-700 hover:bg-green-600 text-white text-[11px] py-0.5 px-2 rounded">Serve it</button>` : "";
        const recipe = job.recipe ? ` · ${Utils.escapeHtml(job.recipe)}` : "";
        return `<div class="text-xs text-gray-400">${Utils.escapeHtml(job.source || "")} → ${Utils.escapeHtml(job.output || "")}: ${state}${recipe}${serve}</div>
            <pre class="mt-1 max-h-48 overflow-auto bg-gray-900 border border-gray-700 rounded p-2 text-[11px] text-gray-300 whitespace-pre-wrap">${lines}</pre>`;
    }

    function showJob() {
        const running = job.exists && ACTIVE.includes(job.phase);
        Utils.getEl("rad_conv_submit").disabled = running;
        Utils.getEl("rad_conv_cancel").classList.toggle("hidden", !running);
        const box = Utils.getEl("radConvJob");
        box.innerHTML = jobHtml();
        const pre = box.querySelector("pre");
        if (pre) pre.scrollTop = pre.scrollHeight;
    }

    function followJob() {
        clearTimeout(pollTimer);
        pollTimer = setTimeout(async () => {
            try {
                job = await getJson("/api/radiance/convert");
            } catch (err) {
                console.error("convert job status failed:", err);
            }
            showJob();
            if (job.exists && ACTIVE.includes(job.phase)) {
                followJob();
            } else {
                if (job.phase === "done") setMsg("radConvMsg", `${job.output} is ready.`, false);
                else if (job.phase === "error") setMsg("radConvMsg", "The convert job failed: see its log.", true);
                refresh();
            }
        }, JOB_POLL_MS);
    }

    async function submitConvert(e) {
        e.preventDefault();
        const body = {
            source: Utils.getEl("rad_conv_source").value.trim(),
            name: Utils.getEl("rad_conv_name").value.trim(),
            method: Utils.getEl("rad_conv_method").value,
        };
        try {
            const data = await post("/api/radiance/convert", body);
            setMsg("radConvMsg", data.status, false);
            job = Object.assign({ exists: true }, data.job);
            showJob();
            followJob();
        } catch (err) {
            setMsg("radConvMsg", err.message, true);
        }
    }

    async function cancelConvert() {
        if (!confirm("Cancel the convert job? The partial file is deleted.")) return;
        try {
            const data = await post("/api/radiance/convert/cancel");
            setMsg("radConvMsg", data.status, false);
        } catch (err) {
            setMsg("radConvMsg", err.message, true);
        }
    }

    // Prefill the serve form with the finished output.
    async function serveOutput() {
        await refresh();
        resetLocal();
        renderFiles(job.output);
        Utils.getEl("rad_local_name").value = defaultName(job.output);
        Utils.getEl("rad_local_name").focus();
    }

    async function refresh() {
        try {
            const data = await getJson("/api/radiance/local");
            if (!data.enabled) return;
            Utils.getEl("radiancePanel").classList.remove("hidden");
            Utils.getEl("radLocalDir").textContent = data.dir;
            files = data.files;
            renderFiles();
            if (!Utils.getEl("rad_local_name").value) {
                Utils.getEl("rad_local_name").value = defaultName(Utils.getEl("rad_local_path").value);
            }
            job = data.job;
            showJob();
            if (job.exists && ACTIVE.includes(job.phase)) followJob();
        } catch (err) {
            console.error("radiance panel:", err);
        }
    }

    function init() {
        const params = Utils.getEl("rad_local_params");
        params.value = JSON.stringify(AppState.getRadianceDefaultParams(), null, 2);
        Utils.bindDrafter(Utils.getEl("rad_local_drafter"), params);
        Utils.getEl("rad_local_path").addEventListener("change", e => {
            if (!Utils.getEl("rad_local_original").value) Utils.getEl("rad_local_name").value = defaultName(e.target.value);
        });
        Utils.getEl("radLocalForm").addEventListener("submit", submitLocal);
        Utils.getEl("radConvertForm").addEventListener("submit", submitConvert);
        refresh();
    }

    return { init, refresh, toggle, edit, resetLocal, cancelConvert, serveOutput };
})();
window.Radiance = Radiance;
