"""Exercise the actual component form with a synthetic GPU inventory."""
import asyncio
import json
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import uvicorn

from mikazuki.app import app, training_api as api
from mikazuki.app.api import load_presets, load_schemas
from tests.test_anima_ddp_host import BACKEND, cli_check, component, write_mixed_plan
from tests.test_visit_plan_gui_api import LAYOUT


@unittest.skipUnless(LAYOUT.is_file() and find_spec("playwright"), "requires Playwright Chromium and frontend")
class ComponentBrowser(unittest.IsolatedAsyncioTestCase):
    async def test_current_gpu_selection_survives_portable_import_and_rebudgets(self):
        from playwright.async_api import async_playwright, expect

        await load_schemas()
        await load_presets()
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error", lifespan="off"))
        task = asyncio.create_task(server.serve())
        try:
            while not server.started:
                if task.done():
                    await task
                    self.fail("loopback server failed to start")
                await asyncio.sleep(0.02)
            base = "http://127.0.0.1:" + str(server.servers[0].sockets[0].getsockname()[1])
            with TemporaryDirectory() as tmp, patch.object(api, "materialize_sidecars"), \
                    patch.object(api, "run_prepared_train") as run:
                root = Path(tmp)
                raw = component(write_mixed_plan(root / "mixed"), gpu_ids=[])
                async with async_playwright() as engine:
                    browser = await engine.chromium.launch()
                    try:
                        page = await browser.new_page(locale="zh-CN", viewport={"width": 1600, "height": 1080})
                        errors = []
                        page.on("pageerror", lambda err: errors.append(str(err)))

                        async def local_only(route):
                            url = route.request.url
                            if not url.startswith(base + "/") or url.startswith(base + "/api/run"):
                                await route.abort()
                            elif url.startswith(base + "/api/graphic_cards"):
                                await route.fulfill(json={"status": "success", "data": {
                                    "cards": [f"GPU {i}: synthetic" for i in range(4)]}})
                            else:
                                await route.continue_()

                        await page.route("**/*", local_only)
                        async with page.expect_response("**/training/preview"):
                            await page.goto(f"{base}/finetune/anima.html")
                        payload = await page.request.post(base + "/api/training/preview",
                                                          data={"train_type": BACKEND, "config": raw})
                        original = json.loads((await payload.json())["data"]["bundle"])
                        saved = root / "input.dts.json"
                        saved.write_text(json.dumps(original), encoding="utf8")

                        async def load(path):
                            async with page.expect_file_chooser() as chooser:
                                await page.get_by_role("button", name="导入配置文件").click()
                            async with page.expect_response("**/training/preview") as preview:
                                await (await chooser.value).set_files(path)
                            data = await (await preview.value).json()
                            self.assertEqual(data["status"], "success", data["message"])
                            return data["data"]

                        def field(key):
                            return page.locator(".k-schema-item").filter(has=page.get_by_text(key, exact=True))

                        async def add_card(index):
                            # The center of a selected chip can be its remove button.
                            await field("gpu_ids").locator(".el-select input").first.press("Enter")
                            async with page.expect_response("**/training/preview") as preview:
                                await page.locator("li.el-select-dropdown__item:visible").filter(
                                    has_text=f"GPU {index}:").first.click()
                                await page.keyboard.press("Escape")
                            data = await (await preview.value).json()
                            self.assertEqual(data["status"], "success", data["message"])
                            self.assertTrue(data["data"]["runtime_ready"], data["data"]["runtime_blockers"])
                            return data["data"]["visit_plan"]

                        async def check():
                            async with page.expect_response("**/training/visit-plan/preflight") as checked:
                                await page.get_by_role("button", name="预检 Visit Plan（不启动训练）").click()
                            result = await (await checked.value).json()
                            self.assertEqual(result["status"], "success", result["message"])
                            return result["data"]["visit_plan"]["budget"]

                        await load(saved)
                        self.assertEqual((await add_card(3))["world_size"], 1)
                        first = await check()
                        body = page.locator("body")
                        await expect(body).to_contain_text("有效展示 4 / 4")
                        changed = await add_card(1)
                        self.assertEqual(changed["world_size"], 2)
                        self.assertIsNone(changed["budget"])
                        await expect(body).not_to_contain_text("有效展示 4 / 4")
                        await expect(body).to_contain_text("未核对资产")
                        second = await check()
                        self.assertEqual(second["nominal_effective_batch"], 2 * first["nominal_effective_batch"])
                        self.assertGreater(second["placeholders"], first["placeholders"])
                        async with page.expect_download() as download:
                            await page.get_by_role("button", name="下载配置文件").click()
                        exported = root / "exported.dts.json"
                        await (await download.value).save_as(exported)
                        bundle = json.loads(exported.read_text(encoding="utf8"))
                        self.assertNotIn("gpu_ids", bundle["toml"])
                        self.assertEqual(bundle["sidecars"], original["sidecars"])
                        async with page.expect_response("**/training/preview") as edited:
                            await field("train_batch_size").locator("input").first.fill("3")
                            await page.keyboard.press("Tab")
                        self.assertIsNone((await (await edited.value).json())["data"]["visit_plan"]["budget"])
                        await expect(body).not_to_contain_text("有效展示 4 / 4")
                        reloaded = await load(exported)
                        self.assertEqual(reloaded["visit_plan"]["world_size"], 2)
                        self.assertEqual(await check(), second)
                        async with page.expect_response("**/training/preview") as cache:
                            await field("anima_latent_cache_mode").locator("input").first.click()
                            await page.locator("li.el-select-dropdown__item:visible").filter(has_text="off").first.click()
                        fresh = (await (await cache.value).json())["data"]["visit_plan"]
                        self.assertEqual(fresh["latent_cache"], "off")
                        self.assertIsNone(fresh["budget"])
                        await expect(body).not_to_contain_text("有效展示 4 / 4")
                        self.assertEqual(await check(), second)
                        async with page.expect_response("**/training/preview") as accum:
                            await field("gradient_accumulation_steps").locator("input").first.fill("1")
                            await page.keyboard.press("Tab")
                        fresh = (await (await accum.value).json())["data"]["visit_plan"]
                        self.assertIsNone(fresh["budget"])
                        self.assertEqual(fresh["nominal_effective_batch"], 2)
                        self.assertEqual((await check())["optimizer_steps"], 4)
                        result = await asyncio.to_thread(cli_check, root, bundle, 2)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertEqual(json.loads(result.stdout)["budget"], second)

                        # Anima exposes loss settings through the custom TOML field.
                        custom = field("ui_custom_params").locator("textarea").first
                        if not await custom.is_visible():
                            await field("其他高级设置").get_by_role("button", name="展开以编辑").click()
                        async with page.expect_response("**/training/preview") as invalid:
                            await custom.fill('loss_type = "huber"')
                            await page.keyboard.press("Tab")
                        blocked = (await (await invalid.value).json())["data"]
                        self.assertFalse(blocked["runtime_ready"])
                        self.assertIn("huber_schedule", " ".join(blocked["runtime_blockers"]))
                        async with page.expect_response("**/training/visit-plan/preflight") as rejected:
                            await page.get_by_role("button", name="预检 Visit Plan（不启动训练）").click()
                        refusal = await (await rejected.value).json()
                        self.assertEqual(refusal["status"], "fail")
                        self.assertIn("constant", refusal["message"])
                        await expect(body).to_contain_text("预检失败")
                        async with page.expect_response("**/training/preview") as corrected:
                            await custom.fill('loss_type = "huber"\nhuber_schedule = "constant"')
                            await page.keyboard.press("Tab")
                        self.assertTrue((await (await corrected.value).json())["data"]["runtime_ready"])
                        self.assertEqual((await check())["optimizer_steps"], 4)
                        self.assertEqual(errors, [])
                        run.assert_not_called()
                    finally:
                        await browser.close()
        finally:
            server.should_exit = True
            await task
