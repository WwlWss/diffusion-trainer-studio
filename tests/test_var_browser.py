"""Exercise real Anima condition controls and HTTP traffic on loopback."""
import asyncio
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import toml
import uvicorn

from mikazuki.anima_var_config import TRAINER, VAR_FIELDS, VAR_TYPE
from mikazuki.app import app, training_api as api
from mikazuki.app.api import load_presets, load_schemas
from tests.test_visit_plan_gui_api import LAYOUT
from tools import anima_var_train


@unittest.skipUnless(LAYOUT.is_file() and find_spec("playwright"), "requires Playwright Chromium and frontend")
class VariableBrowser(unittest.IsolatedAsyncioTestCase):
    async def test_switch_caps_export_restore_actual_selection_and_backend(self):
        from playwright.async_api import async_playwright, expect
        from tests.test_var_gui import shared_config
        from tests.var_train_fixture import make_fixture, synthetic

        await load_schemas()
        await load_presets()
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, lifespan="off", log_level="error"))
        task = asyncio.create_task(server.serve())
        try:
            while not server.started:
                if task.done():
                    await task
                    self.fail("loopback server failed")
                await asyncio.sleep(.02)
            base = "http://127.0.0.1:" + str(server.servers[0].sockets[0].getsockname()[1])
            with TemporaryDirectory() as temp, synthetic(), patch.object(api, "materialize_sidecars"), \
                    patch.object(api, "run_prepared_train") as launch:
                root = Path(temp)
                path = make_fixture(root / "图文 验收")
                shared = shared_config(path)
                cli = anima_var_train.run(["--config_file", str(path), "--preflight", "--world-size", "2"])
                async with async_playwright() as engine:
                    browser = await engine.chromium.launch()
                    try:
                        page = await browser.new_page(locale="zh-CN", viewport={"width": 1600, "height": 1080})
                        errors = []
                        page.on("pageerror", lambda exc: errors.append(str(exc)))

                        async def restrict_to_loopback(route):
                            url = route.request.url
                            if url.startswith(base + "/api/run"):
                                errors.append("unexpected launch")
                                await route.abort()
                            elif not url.startswith(base + "/"):
                                await route.abort()
                            elif url.startswith(base + "/api/graphic_cards"):
                                cards = [f"GPU {i}: synthetic" for i in range(4)]
                                await route.fulfill(json={"status": "success", "data": {"cards": cards}})
                            else:
                                await route.continue_()

                        def field(key):
                            return page.locator(".k-schema-item").filter(has=page.get_by_text(key, exact=True))

                        async def success(response):
                            result = await response.json()
                            self.assertEqual(result["status"], "success", result["message"])
                            return result["data"]

                        async def load(path):
                            async with page.expect_file_chooser() as chooser:
                                await page.get_by_role("button", name="导入配置文件").click()
                            async with page.expect_response("**/training/preview") as preview:
                                await (await chooser.value).set_files(path)
                            return await success(await preview.value)

                        async def choose(mode):
                            await field("condition_type").locator("input").first.click()
                            async with page.expect_response("**/training/preview") as preview:
                                await page.locator("li.el-select-dropdown__item:visible").filter(has_text=mode).first.click()
                            return await preview.value

                        await page.route("**/*", restrict_to_loopback)
                        async with page.expect_response("**/training/preview"):
                            await page.goto(f"{base}/finetune/anima.html")
                        await load(shared)
                        async with page.expect_response("**/training/visit-plan/preflight") as checked:
                            await page.get_by_role("button", name="预检 Visit Plan（不启动训练）").click()
                        plan = (await success(await checked.value))["visit_plan"]
                        self.assertEqual(plan["feature_layout"], "shared-e")
                        self.assertTrue(plan["feature_storage"]["table_verified"])
                        await expect(page.locator("body")).to_contain_text("特征布局 shared-e")
                        await expect(page.locator("body")).to_contain_text("已有归档 20 次")
                        await load(path)
                        await expect(page.locator("body")).not_to_contain_text("特征布局 shared-e")
                        await expect(field("q35_max_tokens").locator("input").first).to_have_value("2048")
                        await expect(page.locator("body")).to_contain_text("上限含 EOS")
                        await expect(field("qwen3")).to_have_count(0)
                        for gpu in (1, 3):
                            await field("gpu_ids").locator(".el-select input").first.press("Enter")
                            async with page.expect_response("**/training/preview") as selected:
                                await page.locator("li.el-select-dropdown__item:visible").filter(
                                    has_text=f"GPU {gpu}:").first.click()
                                await page.keyboard.press("Escape")
                            data = await success(await selected.value)
                            self.assertTrue(data["runtime_ready"], data["runtime_blockers"])
                        async with page.expect_response("**/training/visit-plan/preflight") as checked:
                            await page.get_by_role("button", name="预检 Visit Plan（不启动训练）").click()
                        plan = (await success(await checked.value))["visit_plan"]
                        for key, value in cli.items():
                            self.assertEqual(plan[key], json.loads(json.dumps(value)), key)
                        self.assertEqual(plan["identity"]["world_size"], 2)
                        self.assertTrue(plan["features_checked"])
                        self.assertGreater(plan["step_costs"]["long_windows"], 0)
                        await expect(page.locator("body")).to_contain_text("特征布局 v1")
                        await expect(page.locator("body")).to_contain_text("各卡最大宽度")
                        async with page.expect_response("**/training/preview") as edited:
                            await field("q35_max_tokens").locator("input").first.fill("1024")
                            await page.keyboard.press("Tab")
                        data = await success(await edited.value)
                        self.assertEqual(data["effective_config"]["q35_max_tokens"], 1024)
                        self.assertFalse(data["visit_plan"]["checked"])
                        async with page.expect_response("**/training/visit-plan/preflight") as invalid:
                            await page.get_by_role("button", name="预检 Visit Plan（不启动训练）").click()
                        self.assertEqual((await (await invalid.value).json())["status"], "fail")
                        await expect(page.locator("body")).to_contain_text("预检失败")
                        async with page.expect_download() as download:
                            await page.get_by_role("button", name="下载配置文件").click()
                        exported = root / "exported.dts.json"
                        await (await download.value).save_as(exported)
                        bundle = json.loads(exported.read_text(encoding="utf8"))
                        self.assertNotIn("gpu_ids", bundle["toml"])
                        restored = await load(exported)
                        self.assertEqual(restored["effective_config"], toml.loads(bundle["toml"]))
                        self.assertEqual(restored["trainer"], TRAINER)
                        old = await choose("legacy")
                        old_data = await success(old)
                        self.assertNotEqual(old_data["trainer"], TRAINER)
                        self.assertFalse(VAR_FIELDS.intersection(old.request.post_data_json["config"]))
                        self.assertFalse(VAR_FIELDS.intersection(old_data["effective_config"]))
                        await expect(field("q35_max_tokens")).to_have_count(0)
                        current = await choose(VAR_TYPE)
                        sent = current.request.post_data_json["config"]
                        final = await success(current)
                        self.assertEqual(sent["gpu_ids"], ["GPU 1: synthetic", "GPU 3: synthetic"])
                        self.assertNotIn("qwen3", sent)
                        self.assertEqual(sent["condition_type"], VAR_TYPE)
                        self.assertEqual(final["effective_config"], restored["effective_config"])
                        self.assertEqual(final["visit_plan"]["world_size"], 2)
                        await expect(field("condition_type").locator("input").first).to_have_value(VAR_TYPE)
                        await expect(field("q35_max_tokens").locator("input").first).to_have_value("1024")
                        await field("gpu_ids").locator(".el-select input").first.press("Enter")
                        selection = page.locator("li.el-select-dropdown__item.selected:visible")
                        await expect(selection).to_have_text(sent["gpu_ids"])
                        self.assertEqual(errors, [])
                        launch.assert_not_called()
                    finally:
                        await browser.close()
        finally:
            server.should_exit = True
            await task
