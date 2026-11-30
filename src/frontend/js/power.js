// GPU power limit panel: one slider per card from GET /api/power, applied with POST /api/power.
const Power = (() => {
    const POLL_MS = 5000;
    let gpus = [];
    // Values the user has moved but not applied yet, so polling doesn't snap the slider back.
    const pending = {};

    async function fetchStatus() {
        const res = await fetch("/api/power");
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
    }

    async function setLimit(gpu, watts) {
        const res = await fetch("/api/power", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ gpu, watts })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
        return data;
    }

    function setMsg(text, isError) {
        const el = Utils.getEl("powerMsg");
        el.textContent = text;
        el.className = `text-xs mt-2 ${isError ? "text-red-400" : "text-green-400"}`;
    }

    function rowHtml(g) {
        const name = Utils.escapeHtml(g.name);
        const draw = g.draw_w != null ? ` · ${g.draw_w} W now` : "";
        if (!g.available) {
            return `<div class="text-xs text-gray-500"><span class="font-bold text-gray-300">${name}</span> — no power1_cap found at ${Utils.escapeHtml(g.pci)}</div>`;
        }
        if (!g.controllable) {
            return `<div class="flex justify-between text-xs text-gray-400">
                <span><span class="font-bold text-gray-300">${name}</span> <span class="text-gray-500">(${Utils.escapeHtml(g.driver || "?")}, read-only)</span></span>
                <span>cap ${g.cap_w ?? "?"} W${draw}</span></div>`;
        }
        const value = pending[g.name] ?? g.cap_w;
        const isDefault = g.default_w != null && g.cap_w === g.default_w;
        return `<div class="space-y-1" data-gpu="${name}">
            <div class="flex justify-between items-baseline text-xs">
                <span class="font-bold text-gray-300 text-sm">${name}</span>
                <span class="text-gray-400">cap <span class="text-white font-mono">${g.cap_w} W</span>${isDefault ? " (default)" : ""}<span class="font-mono">${draw}</span></span>
            </div>
            <div class="flex flex-wrap items-center gap-2">
                <span class="text-xs text-gray-500 w-12 text-right">${g.min_w} W</span>
                <input type="range" id="power_range_${name}" min="${g.min_w}" max="${g.max_w}" step="5" value="${value}"
                    class="flex-1 min-w-32 accent-orange-500" oninput="Power.onInput('${name}', this.value)">
                <span class="text-xs text-gray-500 w-12">${g.max_w} W</span>
                <input type="number" id="power_num_${name}" min="${g.min_w}" max="${g.max_w}" step="5" value="${value}"
                    class="w-20 bg-gray-700 border-gray-600 rounded p-1 text-white text-sm" oninput="Power.onInput('${name}', this.value)">
                <button type="button" onclick="Power.apply('${name}')" class="bg-orange-600 hover:bg-orange-500 text-white text-xs font-bold py-1 px-3 rounded transition">Apply</button>
                <button type="button" onclick="Power.reset('${name}')" title="Reset to ${g.default_w} W" class="bg-gray-600 hover:bg-gray-500 text-white text-xs py-1 px-2 rounded transition">Reset</button>
            </div>
        </div>`;
    }

    function render() {
        const panel = Utils.getEl("powerPanel");
        const list = Utils.getEl("powerList");
        if (!gpus.length) {
            panel.classList.add("hidden");
            return;
        }
        panel.classList.remove("hidden");
        // Don't rebuild while the user is dragging or typing in this panel.
        if (panel.contains(document.activeElement) && document.activeElement.tagName === "INPUT") return;
        list.innerHTML = gpus.map(rowHtml).join("");
    }

    async function refresh() {
        try {
            const data = await fetchStatus();
            gpus = data.enabled ? data.gpus : [];
        } catch (e) {
            gpus = [];
            console.error("power status failed:", e);
        }
        render();
    }

    function onInput(name, value) {
        pending[name] = Number(value);
        const range = Utils.getEl(`power_range_${name}`);
        const num = Utils.getEl(`power_num_${name}`);
        if (range && range.value !== String(value)) range.value = value;
        if (num && num.value !== String(value)) num.value = value;
    }

    async function apply(name) {
        const g = gpus.find(x => x.name === name);
        const watts = pending[name] ?? (g && g.cap_w);
        if (watts == null) return;
        try {
            const data = await setLimit(name, Number(watts));
            delete pending[name];
            setMsg(data.status, false);
        } catch (e) {
            setMsg(e.message, true);
        }
        document.activeElement && document.activeElement.blur();
        refresh();
    }

    async function reset(name) {
        try {
            const data = await setLimit(name, null);
            delete pending[name];
            setMsg(data.status, false);
        } catch (e) {
            setMsg(e.message, true);
        }
        refresh();
    }

    function init() {
        refresh();
        setInterval(refresh, POLL_MS);
    }

    return { init, refresh, onInput, apply, reset };
})();
window.Power = Power;
