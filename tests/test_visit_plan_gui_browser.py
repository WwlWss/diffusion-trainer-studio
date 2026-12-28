"""Optional browser acceptance. Uses local Chromium and a loopback-only test server."""

import asyncio
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import toml
import uvicorn

from mikazuki.app import app
from mikazuki.app.api import load_presets, load_schemas
from tests.test_visit_plan_gui_api import LAYOUT, write_plan


@unittest.skipUnless(LAYOUT.is_file() and find_spec("playwright"), "requires Playwright Chromium and frontend")
class VisitPlanBrowser(unittest.IsolatedAsyncioTestCase):
    async def test_switch_preflight_export_import(self):
        from playwright.async_api import async_playwright

        await load_schemas()
        await load_presets()
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error", lifespan="off"))
        task = asyncio.create_task(server.serve())
        try:
            while not server.started:
                if task.done():
                    await task
                    self.fail("Test server exited during startup")
                await asyncio.sleep(0.02)
            base = "http://127.0.0.1:" + str(server.servers[0].sockets[0].getsockname()[1])
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                manifest = write_plan(root / "合成 计划")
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
                            else:
                                await route.continue_()

                        await page.route("**/*", local_only)
                        for model in ("sdxl", "anima"):
                            with self.subTest(model=model):
                                await self.exercise(page, base, model, manifest, root / f"{model}.toml")
                        self.assertEqual(errors, [])
                    finally:
                        await browser.close()
        finally:
            server.should_exit = True
            await task

    async def exercise(self, page, base, model, manifest, saved):
        from playwright.async_api import expect

        def field(key):
            row = page.locator(".k-schema-item").filter(has=page.get_by_text(key, exact=True))
            return row.locator("input").first

        async def choose(key, value):
            await field(key).click()
            await page.locator("li.el-select-dropdown__item:visible").filter(has_text=value).first.click()

        async def set_disk(enabled):
            if model == "anima":
                await choose("anima_latent_cache_mode", "disk" if enabled else "memory")
            else:
                toggle = field("cache_latents_to_disk")
                if await toggle.is_checked() != enabled:
                    await toggle.locator("..").click()

        async with page.expect_response("**/training/preview"):
            await page.goto(f"{base}/finetune/{model}.html")
        if model == "anima":
            await choose("anima_model_variant", "2.9b")
        await field("train_data_dir").fill("historical")
        await choose("caption_mode", "multi")
        cache = field("visit_latent_cache_dir")
        await expect(cache).to_have_count(0)
        await choose("dataset_source", "visit_plan")
        await expect(field("train_data_dir")).to_have_count(0)
        await expect(field("caption_mode")).to_have_count(0)
        await field("visit_plan_config").fill(manifest)
        await field("visit_plan_config").press("Tab")
        body = page.locator("body")
        if model == "anima":
            await expect(body).to_contain_text("anima_text_encoder_cache_mode 请设为 off")
            await choose("anima_text_encoder_cache_mode", "off")
        await expect(body).to_contain_text("计划指纹 未检查")
        await expect(cache).to_be_visible()
        await expect(cache).to_have_value("")
        cache_path = r"D:\缓存 目录\图像"
        normalized = cache_path.replace("\\", "/")
        await cache.fill(cache_path)
        await cache.press("Tab")
        await expect(body).to_contain_text(f"缓存目录 {normalized}")
        async with page.expect_response("**/training/preview") as memory:
            await set_disk(False)
        await expect(cache).to_have_count(0)
        memory_report = (await (await memory.value).json())["data"]
        self.assertEqual(memory_report["visit_plan"]["latent_cache"], "memory")
        self.assertNotIn("visit_latent_cache_dir", memory_report["effective_config"])
        await set_disk(True)
        await expect(cache).to_have_value(cache_path)
        await expect(body).to_contain_text(f"缓存目录 {normalized}")
        button = page.get_by_role("button", name="预检 Visit Plan（不启动训练）")
        async with page.expect_response("**/training/visit-plan/preflight") as checked:
            await button.click()
        await expect(body).to_contain_text("有效展示 5 / 5")
        expected = (await (await checked.value).json())["data"]["effective_config"]
        self.assertEqual(expected["visit_latent_cache_dir"], normalized)
        self.assertNotIn("multi_caption_config", expected)
        async with page.expect_download() as download:
            await page.get_by_role("button", name="下载配置文件").click()
        await (await download.value).save_as(saved)
        self.assertEqual(toml.load(saved), expected)
        async with page.expect_response("**/training/preview") as switched:
            await choose("dataset_source", "standard")
        standard = (await (await switched.value).json())["data"]["effective_config"]
        self.assertEqual(standard["train_data_dir"], "historical")
        self.assertIn("multi_caption_config", standard)
        self.assertNotIn("visit_plan_config", standard)
        self.assertNotIn("visit_latent_cache_dir", standard)
        await expect(cache).to_have_count(0)
        await expect(button).to_have_count(0)
        await expect(body).not_to_contain_text("有效展示 5 / 5")
        async with page.expect_file_chooser() as chooser:
            await page.get_by_role("button", name="导入配置文件").click()
        async with page.expect_response("**/training/preview") as imported:
            await (await chooser.value).set_files(saved)
        self.assertEqual((await (await imported.value).json())["data"]["effective_config"], expected)
        await expect(field("visit_plan_config")).to_have_value(manifest)
        await expect(cache).to_have_value(normalized)
        await expect(body).to_contain_text("计划指纹 未检查")

        if model == "anima":
            await choose("anima_precision_mode", "mixed_bf16")
        await choose("optimizer_type", "AdamW")
        async with page.expect_response("**/training/parameter-policy/bootstrap") as boot:
            await choose("optimization_mode", "component")
        self.assertEqual((await (await boot.value).json())["status"], "success")
        await expect(field("optimization_mode")).to_have_value("component")
        async with page.expect_response("**/training/visit-plan/preflight") as component:
            await button.click()
        checked = (await (await component.value).json())["data"]
        self.assertTrue(checked["runtime_ready"], checked["runtime_blockers"])
        self.assertIn("parameter_policy_config", checked["effective_config"])
        self.assertEqual(checked["visit_plan"]["budget"]["scheduled_visits"], 5)
