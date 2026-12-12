// Shared application state
const AppState = (() => {
    let currentConfigs = [];
    let localModels = [];
    let expandedConfigs = new Set();
    let expandedStorage = new Set();
    let repoDebounceTimer = null;
    let lastConfigStr = "";
    let lastStorageStr = "";
    let lastCommitsStr = "";
    let selectedBranch = "main";
    let gpuInfo = { defaults: { backend: "llama", gpu: "all" }, gpus: [], kinds: [], radiance: { enabled: false, gpu: "all" }, strata: { enabled: false, gpu: "all" }, paiton: { enabled: false, gpu: "all" } };
    let lastQuantData = null;

    return {
        get gpuInfo() { return gpuInfo; },
        set gpuInfo(val) { gpuInfo = val; },
        get lastQuantData() { return lastQuantData; },
        set lastQuantData(val) { lastQuantData = val; },
        get currentConfigs() { return currentConfigs; },
        set currentConfigs(val) { currentConfigs = val; },
        get localModels() { return localModels; },
        set localModels(val) { localModels = val; },
        get expandedConfigs() { return expandedConfigs; },
        get expandedStorage() { return expandedStorage; },
        get repoDebounceTimer() { return repoDebounceTimer; },
        set repoDebounceTimer(val) { repoDebounceTimer = val; },
        get lastConfigStr() { return lastConfigStr; },
        set lastConfigStr(val) { lastConfigStr = val; },
        get lastStorageStr() { return lastStorageStr; },
        set lastStorageStr(val) { lastStorageStr = val; },
        get lastCommitsStr() { return lastCommitsStr; },
        set lastCommitsStr(val) { lastCommitsStr = val; },
        get selectedBranch() { return selectedBranch; },
        set selectedBranch(val) { selectedBranch = val; },
        getDefaultParams() {
            return {
                "no-mmap": true,
                "fit": "on",
                "fitc": 16384,
                "fa": "on",
                "cache-type-k": "q8_0",
                "cache-type-v": "q8_0",
                "t": 8,
                "n": -1,
                "temp": 0.6,
                "top-p": 0.95,
                "top-k": 40,
                "min-p": 0
            };
        },
        // Embeddings: --embedding turns the endpoint on, -ngl 0 keeps the weights off the card
        // (the cpu placement also passes --device none). No "pooling": llama.cpp's default is
        // "use model default if unspecified", so the GGUF's own pooling type is the right one.
        // An embedding model is non-causal, so the batch sizes have to be at least the context.
        getEmbeddingDefaultParams() {
            return {
                "embedding": true,
                "ngl": 0,
                "t": 4,
                "c": 2048,
                "b": 2048,
                "ub": 2048
            };
        },
        // --reranking sets embedding mode AND pooling type RANK itself, so neither is repeated.
        getRerankDefaultParams() {
            return {
                "reranking": true,
                "ngl": 0,
                "t": 4
            };
        },
        // radiance.yaml keys, not llama-server flags: what radiance's own one-card R9700 fleet
        // (deploy/compose/tp1.radiance.yaml) gives a chat model. int8 KV halves the cache at
        // negligible loss; memory/scheduler go to the file's top level (sync.radiance_config).
        // The drafter is left at radiance's default (auto: the .rad's own MTP/DFlash2 head).
        getRadianceDefaultParams() {
            return {
                "tp": 1,
                "max-num-seqs": 8,
                "max-model-len": 200000,
                "kv-cache-dtype": "i8",
                "memory": { "gpu-headroom-mib": 160 },
                "scheduler": { "load-timeout": "600s" }
            };
        }
    };
})();
