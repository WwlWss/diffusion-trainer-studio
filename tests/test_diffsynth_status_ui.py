"""Exercise the virtual DiffSynth panel without a browser or any worker dependencies."""

from pathlib import Path
import shutil
import subprocess
import unittest

from mikazuki.training_pages import DIFFSYNTH_PAGES, VIRTUAL_TRAINING_PAGES, virtual_asset


ROOT = Path(__file__).resolve().parents[1]
LAYOUT = ROOT / "frontend/dist/assets/layout.96d49288.js"


class DiffSynthStatusUI(unittest.TestCase):
    def test_environment_check_only_loads_on_diffsynth_pages(self):
        for page in VIRTUAL_TRAINING_PAGES:
            with self.subTest(page=page.path):
                source = virtual_asset(page.content_asset)
                expected = int(page in DIFFSYNTH_PAGES)
                self.assertEqual(source.count('from "./diffsynth-status.js"'), expected)
                self.assertEqual(source.count("v(Status)"), expected)
        self.assertIsNone(virtual_asset("../diffsynth-status.js"))
        self.assertIsNone(virtual_asset("diffsynth_status_ui.js"))

    @unittest.skipUnless(LAYOUT.is_file(), "frontend submodule is not initialized")
    def test_bundle_exports_match_pinned_layout(self):
        imports = LAYOUT.read_text(encoding="utf-8").split('from"./app.547295de.js"', 1)[0]
        for alias in ("af as h", "C as onMounted", "D as onBeforeUnmount", "v as ref", "d as createVNode"):
            self.assertIn(alias, imports)

    @unittest.skipUnless(shutil.which("node"), "requires Node.js")
    def test_status_refresh_timeout_and_leave(self):
        source = virtual_asset("diffsynth-status.js")
        self.assertNotIn("innerHTML", source)
        # Stub Vue's four bindings and drive the real render function and callbacks.
        script = """
import assert from "node:assert/strict"
let mount, unmount, timeout, pending
const onMounted = fn => { mount = fn }
const onBeforeUnmount = fn => { unmount = fn }
const ref = value => ({ value })
const h = (tag, props, children) => ({ tag, props, children })
globalThis.setTimeout = (fn, ms) => { assert.equal(ms, 100000); timeout = fn; return fn }
globalThis.clearTimeout = fn => { if (fn === timeout) timeout = undefined }
globalThis.fetch = (url, options) => new Promise(resolve => {
    assert.equal(options.cache, "no-store")
    pending = { url, signal: options.signal, respond: (data, ok = true) =>
        resolve({ ok, json: async () => ({ status: "success", data }) }) }
})
""" + source.split('from "./app.547295de.js"', 1)[1].replace('export default {', 'const panel = {') + """
const render = panel.setup()
const state = () => render().props["data-state"]
const button = () => render().children[0].children.find(node => node.tag === "button").props
const text = () => JSON.stringify(render())
const refresh = () => button().onClick()
const start = mount()
assert.equal(state(), "checking")
assert.equal(button().disabled, true)
assert.equal(pending.url, "/api/diffsynth/status")
pending.respond({status:"missing"})
await start
assert.equal(state(), "missing")
assert.match(text(), /python tools\\/install_diffsynth[.]py/)
assert.equal(button().type, "button")
assert.equal(button().disabled, false)
for (const status of ["error", "no_cuda", "no_bf16", "incompatible"]) {
    const check = refresh()
    assert.equal(pending.url, "/api/diffsynth/status?refresh=true")
    pending.respond({status, message: "检测说明", issues:["版本冲突"]})
    await check
    assert.equal(state(), status)
    assert.match(text(), /检测说明/)
    assert.match(text(), /版本冲突/)
}
const stale = refresh()
const slow = pending
timeout()
assert.equal(slow.signal.aborted, true)
assert.equal(state(), "error")
assert.match(text(), /超时/)
const next = refresh()
pending.respond({status:"ready", versions:{python:"3.11", torch:"2.10.0", diffsynth:"2.2.4"},
    device:"RTX 4090", cuda_available:true, cuda_version:"12.8", bf16_supported:true})
await next
slow.respond({status:"incompatible"})
await stale
assert.equal(state(), "ready")
for (const field of ["CUDA 12.8", "支持 BF16", "RTX 4090", "PyTorch 2.10.0", "DiffSynth 2.2.4"])
    assert.ok(text().includes(field))
for (const [ok, status] of [[true, "garbage"], [false, "error"], [true, "ready"]]) {
    const failed = refresh()
    pending.respond({status, message:"private details"}, ok)
    await failed
    assert.equal(state(), "error")
    assert.doesNotMatch(text(), /private details/)
}
const last = refresh()
unmount()
assert.equal(pending.signal.aborted, true)
assert.equal(timeout, undefined)
pending.respond({status:"ready"})
await last
assert.equal(state(), "checking")
"""
        result = subprocess.run(
            ["node", "--input-type=module", "-"], input=script, capture_output=True,
            encoding="utf-8", timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-1200:])
