// Utility functions
const Utils = (() => {
    function debounce(fn, delay) {
        return function (...args) {
            clearTimeout(AppState.repoDebounceTimer);
            AppState.repoDebounceTimer = setTimeout(() => fn.apply(this, args), delay);
        };
    }

    function formatBytes(bytes) {
        if (bytes === 0) return "0 B";
        const k = 1024;
        const sizes = ["B", "KB", "MB", "GB", "TB"];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + " " + sizes[i];
    }

    function shortSha(sha, len) {
        return sha ? sha.substring(0, len || 12) : "";
    }

    function escapeHtml(str) {
        const div = document.createElement("div");
        div.textContent = str;
        return div.innerHTML;
    }

    function getEl(id) {
        return document.getElementById(id);
    }

    function showStatus(msg, type) {
        const el = getEl("statusMsg");
        const cls = type === "error" ? "text-red-400" : type === "warning" ? "text-yellow-400 font-bold" : "text-green-400";
        el.className = `text-sm mt-2 ${cls} block`;
        el.textContent = msg;
    }

    function hideStatus() {
        const el = getEl("statusMsg");
        el.className = "hidden";
    }

    function formatFileSize(sizeStr) {
        return sizeStr;
    }

    function hasRpc(conf) {
        return !!(conf.params && conf.params.rpc);
    }

    // radiance's drafter (MTP / DFlash2 / DSpark head built into the .rad) as one choice:
    //   auto     - the file's drafter at its own operating point (radiance's default)
    //   adaptive - the same as a ceiling, each request's window following its acceptance
    //   off      - no drafting; the head is not loaded (frees its VRAM)
    //   custom   - something else set by hand in the params (left alone)
    const DRAFTER_KEYS = ["num-speculative-tokens", "draft-window"];

    function drafterFromParams(params) {
        const n = params["num-speculative-tokens"];
        const w = params["draft-window"];
        const isAuto = n === undefined || n === "auto";
        if (n === 0 || n === "0") return w === undefined ? "off" : "custom";
        if (isAuto && w === undefined) return "auto";
        if (isAuto && w === "adaptive") return "adaptive";
        return "custom";
    }

    function applyDrafter(params, mode) {
        if (mode === "custom") return params;
        DRAFTER_KEYS.forEach(k => delete params[k]);
        if (mode === "adaptive") {
            params["num-speculative-tokens"] = "auto";
            params["draft-window"] = "adaptive";
        } else if (mode === "off") {
            params["num-speculative-tokens"] = 0;
        }
        return params;
    }

    // Keep a drafter <select> and a params <textarea> in step, both ways.
    function bindDrafter(select, textarea) {
        select.addEventListener("change", () => {
            try {
                const parsed = applyDrafter(JSON.parse(textarea.value || "{}"), select.value);
                textarea.value = JSON.stringify(parsed, null, 2);
                textarea.dispatchEvent(new Event("input"));
            } catch (e) {}
        });
        textarea.addEventListener("input", () => syncDrafter(select, textarea));
    }

    function syncDrafter(select, textarea) {
        try {
            select.value = drafterFromParams(JSON.parse(textarea.value || "{}"));
        } catch (e) {}
    }

    return {
        debounce,
        formatBytes,
        shortSha,
        escapeHtml,
        getEl,
        showStatus,
        hideStatus,
        formatFileSize,
        hasRpc,
        drafterFromParams,
        applyDrafter,
        bindDrafter,
        syncDrafter
    };
})();
