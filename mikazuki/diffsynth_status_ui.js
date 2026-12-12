// Vue exports from the pinned VuePress bundle. This panel owns no training form state.
import { af as h, v as ref, C as onMounted, D as onBeforeUnmount } from "./app.547295de.js"

const labels = {
    missing: "未安装",
    incompatible: "版本不匹配",
    error: "检测失败",
    no_cuda: "CUDA 不可用",
    no_bf16: "不支持 BF16",
    ready: "环境可用",
}

const packages = {
    python: "Python", diffsynth: "DiffSynth", torch: "PyTorch", torchvision: "torchvision",
    transformers: "Transformers", accelerate: "Accelerate", peft: "PEFT",
}

function describe(data) {
    const text = []
    if (typeof data.device === "string" && data.device) text.push(data.device)
    if (data.cuda_available === true) {
        text.push(typeof data.cuda_version === "string" ? "CUDA " + data.cuda_version : "CUDA 可用")
    } else if (data.cuda_available === false) text.push("CUDA 不可用")
    if (typeof data.bf16_supported === "boolean") text.push(data.bf16_supported ? "支持 BF16" : "不支持 BF16")
    return text.join(" · ")
}

function details(data) {
    const versions = []
    for (const [key, name] of Object.entries(packages)) {
        const value = data.versions?.[key]
        if (typeof value === "string" && value) versions.push(name + " " + value)
    }
    const issues = Array.isArray(data.issues) ? data.issues.filter(item => typeof item === "string") : []
    if (!versions.length && !issues.length) return null
    return h("details", { style: { marginTop: "5px" } }, [
        h("summary", { style: { cursor: "pointer" } }, issues.length ? "查看问题与版本" : "设备与版本"),
        ...issues.map(issue => h("div", null, issue)),
        h("div", null, versions.join(" · ")),
    ])
}

export default {
    name: "DiffSynthStatus",
    setup() {
        const result = ref(null)
        let request, timer

        function cancel() {
            clearTimeout(timer)
            request?.abort()
        }

        async function check(refresh) {
            cancel()
            result.value = null
            request = new AbortController()
            const { signal } = request
            timer = setTimeout(() => {
                cancel()
                result.value = { status: "error", message: "环境检测超时，请稍后重试。" }
            }, 100000)
            try {
                const url = "/api/diffsynth/status" + (refresh ? "?refresh=true" : "")
                const response = await fetch(url, { signal, cache: "no-store" })
                if (!response.ok) throw new Error()
                const { status, data } = await response.json()
                if (status !== "success" || typeof data?.status !== "string" || !Object.hasOwn(labels, data.status)) {
                    throw new Error()
                }
                if (data.status === "ready" && (data.cuda_available !== true || data.bf16_supported !== true)) {
                    throw new Error()
                }
                if (!signal.aborted) result.value = data
            } catch {
                // Never expose a raw response, traceback or local path on a transport failure.
                if (!signal.aborted) result.value = { status: "error", message: "无法获取检测结果，请检查 WebUI 服务后重试。" }
            } finally {
                if (!signal.aborted) clearTimeout(timer)
            }
        }

        onMounted(() => check(false))
        onBeforeUnmount(cancel)
        return () => {
            const data = result.value
            const state = data?.status ?? "checking"
            const color = !data ? "var(--c-text-light)" : state === "ready" ? "var(--c-brand)" : "var(--el-color-warning)"
            const device = data && describe(data)
            return h("div", {
                class: "dts-diffsynth-status", "data-state": state,
                style: { borderLeft: "3px solid " + color, paddingLeft: "12px", margin: "12px 0",
                         fontSize: "14px", lineHeight: "1.55", overflowWrap: "anywhere" },
            }, [
                h("div", { style: { display: "flex", alignItems: "center", gap: "8px", flexWrap: "wrap" } }, [
                    h("strong", { role: "status" }, "DiffSynth · " + (data ? labels[state] : "正在检测…")),
                    h("button", { type: "button", class: "el-button el-button--small", disabled: !data,
                                  onClick: () => check(true) }, "重新检测"),
                ]),
                !data ? h("div", null, "首次检测可能较慢，期间可继续编辑和预览。")
                    : typeof data.message === "string" ? h("div", null, data.message) : null,
                device ? h("div", null, device) : null,
                state === "missing" || state === "incompatible"
                    ? h("div", null, ["在项目根目录运行 ", h("code", null, "python tools/install_diffsynth.py")])
                    : null,
                data && details(data),
            ])
        }
    },
}
