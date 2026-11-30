// Strata settings panel: the saved presets from GET /api/strata/presets, changed with
// POST /api/strata/apply. An apply is a run of minutes (it starts the engine once, and may tune),
// so its log is followed from GET /api/strata/job until it ends.
const Strata = (() => {
    const JOB_POLL_MS = 4000;
    let presets = [];
    let job = { exists: false, running: false };
    let pollTimer = null;

    const CHOICES = {
        context: [["32k", "32K"], ["64k", "64K"], ["128k", "128K"], ["256k", "256K (the model's trained maximum)"]],
        vision: [["off", "off"], ["on", "on (reader picked by VRAM)"], ["gpu", "on, GPU reader"], ["cpu", "on, CPU reader"]],
        kv: [["int8", "int8 (default)"], ["q4_0", "q4_0 (half the memory)"], ["k8v4", "k8v4"], ["fp16", "fp16"]],
        drafting: [["auto", "auto"], ["mtp", "MTP"], ["dflash2", "DFlash2"], ["off", "off"]],
        tune: [["quick", "quick, ~20 min"], ["thorough", "thorough, ≤2 h"], ["skip", "skip"]],
    };

    async function getJson(url, opts) {
        const res = await fetch(url, opts);
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
        return data;
    }

    function setMsg(text, isError) {
        const el = Utils.getEl("strataMsg");
        el.textContent = text;
        el.className = `text-xs mt-2 ${isError ? "text-red-400" : "text-green-400"}`;
    }

    function contextLabel(tokens) {
        if (!tokens) return "";
        return tokens % 1024 === 0 ? `${tokens / 1024}k` : String(tokens);
    }

    function select(id, options, current, defaultLabel) {
        const known = options.some(([v]) => v === current);
        const opts = [`<option value="">${Utils.escapeHtml(defaultLabel)}</option>`]
            .concat(!current || known ? [] : [`<option value="${Utils.escapeHtml(current)}" selected>${Utils.escapeHtml(current)}</option>`])
            .concat(options.map(([v, label]) =>
                `<option value="${v}"${v === current ? " selected" : ""}>${Utils.escapeHtml(label)}</option>`));
        return `<select id="${id}" class="mt-1 w-full bg-gray-700 border-gray-600 rounded p-1 text-white text-sm">${opts.join("")}</select>`;
    }

    function field(label, html, hint) {
        return `<label class="block text-xs text-gray-400">${label}${html}${hint ? `<span class="block text-gray-500 mt-0.5">${hint}</span>` : ""}</label>`;
    }

    function presetHtml(p) {
        const n = Utils.escapeHtml(p.name);
        const extra = Object.entries(p.extra || {}).map(([k, v]) => `${k}=${v}`).join("\n");
        const tuned = p.tuned_at ? `tuned ${Utils.escapeHtml(p.tuned_at)}` : "not tuned";
        return `<div class="border border-gray-700 rounded p-3 space-y-3" data-preset="${n}">
            <div class="flex justify-between items-baseline">
                <span class="font-bold text-gray-200">${n} <span class="text-xs font-mono text-blue-300">${Utils.escapeHtml(p.family || "")} ${Utils.escapeHtml(p.model || "")}</span></span>
                <span class="text-xs text-gray-500">${tuned}${p.no_key ? "" : ' · <span class="text-red-400">has an API key: llama-swap can\'t use it</span>'}</span>
            </div>
            <div class="grid grid-cols-2 xl:grid-cols-3 gap-3">
                ${field("Context", select(`st_context_${n}`, CHOICES.context, contextLabel(p.context), "keep"), "More context takes VRAM from the expert cache")}
                ${field("Parallel requests", `<input id="st_parallel_${n}" type="number" min="1" max="8" value="${p.parallel ?? ""}" placeholder="fit to card" class="mt-1 w-full bg-gray-700 border-gray-600 rounded p-1 text-white text-sm">`, "1 is fastest on one card")}
                ${field("Pictures", select(`st_vision_${n}`, CHOICES.vision, p.vision, "keep"), "")}
                ${field("KV format", select(`st_kv_${n}`, CHOICES.kv, p.kv, "default (int8)"), "")}
                ${field("Drafter", select(`st_drafting_${n}`, CHOICES.drafting, p.drafting, "default (auto)"), "")}
                ${field("Tuning", select(`st_tune_${n}`, CHOICES.tune, p.tune, "keep"), `<span class="inline-flex items-center gap-1"><input id="st_retune_${n}" type="checkbox" class="accent-orange-500"> measure again</span><span class="block">A tuned preset only measures again when this is ticked</span>`)}
            </div>
            ${field("Advanced engine settings (one KEY=VALUE per line)",
                `<textarea id="st_extra_${n}" rows="3" placeholder="none set (example: prefill=65536)" class="mt-1 w-full bg-gray-700 border-gray-600 rounded p-1 text-white text-xs font-mono">${Utils.escapeHtml(extra)}</textarea>`,
                "Engine flags or STRATA_* variables, as <code>strata launch --set</code>. Deleting a line keeps the saved value: set it to <code>off</code> to remove it.")}
            <button type="button" onclick="Strata.apply('${n}')" ${job.running ? "disabled" : ""}
                class="bg-orange-600 hover:bg-orange-500 disabled:bg-gray-600 text-white text-xs font-bold py-1 px-3 rounded transition">Apply (stops the model, restarts it once to check)</button>
        </div>`;
    }

    function jobHtml() {
        if (!job.exists) return "";
        const state = job.running ? '<span class="text-yellow-400 animate-pulse">running</span>'
            : job.exit_code === 0 ? '<span class="text-green-400">done</span>'
            : `<span class="text-red-400">failed (exit ${job.exit_code})</span>`;
        const lines = (job.log || []).map(l => Utils.escapeHtml(l)).join("\n");
        return `<div class="text-xs text-gray-400">Last apply / prepare run: ${state}</div>
            <pre class="mt-1 max-h-48 overflow-auto bg-gray-900 border border-gray-700 rounded p-2 text-[11px] text-gray-300 whitespace-pre-wrap">${lines}</pre>`;
    }

    function render() {
        const panel = Utils.getEl("strataPanel");
        panel.classList.remove("hidden");
        // Don't rebuild the form while the user is editing it; the job log has its own box.
        const editing = panel.contains(document.activeElement) && ["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName);
        if (!editing) {
            Utils.getEl("strataList").innerHTML = presets.length
                ? presets.map(presetHtml).join("")
                : '<p class="text-xs text-gray-500 italic">No Strata presets yet: run /etc/komodo/stacks/strata/prepare.sh.</p>';
            // A new tuning mode does nothing on a tuned preset unless it measures again (strata launch --retune).
            presets.forEach(p => {
                const sel = Utils.getEl(`st_tune_${p.name}`);
                if (sel) sel.onchange = () => { Utils.getEl(`st_retune_${p.name}`).checked = sel.value !== "" && sel.value !== "skip" && sel.value !== p.tune; };
            });
        }
        showJob();
    }

    // The job log box shows its newest lines.
    function showJob() {
        const box = Utils.getEl("strataJob");
        box.innerHTML = jobHtml();
        const pre = box.querySelector("pre");
        if (pre) pre.scrollTop = pre.scrollHeight;
    }

    function readForm(name) {
        const val = id => { const el = Utils.getEl(`${id}_${name}`); return el && el.value !== "" ? el.value : null; };
        const extra = {};
        for (const line of (Utils.getEl(`st_extra_${name}`).value || "").split("\n")) {
            const t = line.trim();
            if (!t) continue;
            const i = t.indexOf("=");
            if (i < 1) throw new Error(`Advanced setting "${t}" is not KEY=VALUE`);
            extra[t.slice(0, i).trim()] = t.slice(i + 1).trim();
        }
        const parallel = val("st_parallel");
        return {
            preset: name, context: val("st_context"), parallel: parallel === null ? null : Number(parallel),
            vision: val("st_vision"), kv: val("st_kv"), drafting: val("st_drafting"), tune: val("st_tune"),
            retune: Utils.getEl(`st_retune_${name}`).checked, extra,
        };
    }

    async function apply(name) {
        let body;
        try {
            body = readForm(name);
            const data = await getJson("/api/strata/apply", {
                method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
            });
            setMsg(data.status, false);
            job = { exists: true, running: true, log: [] };
            document.activeElement && document.activeElement.blur();
            render();
            followJob();
        } catch (e) {
            setMsg(e.message, true);
        }
    }

    function followJob() {
        clearTimeout(pollTimer);
        pollTimer = setTimeout(async () => {
            try {
                job = await getJson("/api/strata/job");
            } catch (e) {
                console.error("strata job status failed:", e);
            }
            if (job.running) {
                showJob();
                followJob();
            } else {
                setMsg(job.exit_code === 0 ? "Strata settings applied." : "The apply run failed: see its log.", job.exit_code !== 0);
                refresh();
            }
        }, JOB_POLL_MS);
    }

    async function refresh() {
        try {
            const data = await getJson("/api/strata/presets");
            if (!data.enabled) return;
            presets = data.presets;
            job = data.job;
            render();
            if (job.running) followJob();
        } catch (e) {
            Utils.getEl("strataPanel").classList.remove("hidden");
            setMsg(e.message, true);
        }
    }

    function init() {
        refresh();
    }

    return { init, refresh, apply };
})();
window.Strata = Strata;
