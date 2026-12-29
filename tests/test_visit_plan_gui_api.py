"""Visit Plan across the real Schemastery pages and DTS HTTP handlers.

The launch boundary is intercepted before spawning a training process.
"""

import asyncio
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
import toml

from mikazuki.app import training_api as api
from mikazuki.app.models import APIResponseSuccess
from mikazuki.frontend_training_patch import patch_training_layout_js
from mikazuki.training_pages import VIRTUAL_TRAINING_PAGES
from tests.test_visit_plan_gui import PAGES, PLAN, WINDOWS_CACHE, disk_mode


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "frontend/dist/assets"
LAYOUT = ASSETS / "layout.96d49288.js"


def request(handler, page, config):
    class Request:
        async def body(self):
            return json.dumps({"train_type": page, "config": config}).encode()

    return asyncio.run(handler(Request()))


def form_values(page, **options):
    values = {**PLAN, "learning_rate": 1e-5, "memory_mode": "auto",
              "pretrained_model_name_or_path": "unmounted/model.safetensors"}
    if page == "anima-finetune":
        values.update(qwen3="qwen", vae="vae", anima_text_encoder_cache_mode="off", anima_model_variant="2.9b",
                      anima_precision_mode="mixed_bf16", anima_latent_cache_mode="memory", anima_checkpoint_mode="standard")
    return {**values, **options}


def write_plan(root, *, duplicate=False, image="a.png"):
    root.mkdir(exist_ok=True)
    Image.new("RGB", (128, 128)).save(root / "a.png")
    rows = [
        dict(cycle=c, pos=0 if duplicate else i, root="main", image=image, caption=f"synthetic caption {c} / {i}")
        for c, count in enumerate((3, 2), 1) for i in range(count)
    ]
    data = b"".join((json.dumps(row) + "\n").encode() for row in rows)
    (root / "visits.jsonl").write_bytes(data)
    manifest = dict(format="dts.visit_plan", version=1, source_variant="1024", roots={"main": "."},
                    cycle_counts=[3, 2], visits="visits.jsonl", visits_sha256=sha256(data).hexdigest())
    path = root / "plan.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path.as_posix()


class VisitPlanEndpoints(unittest.TestCase):
    def success(self, handler, page, raw):
        result = request(handler, page, raw)
        self.assertEqual(result.status, "success", result.message)
        return result.data

    def test_component_profiles_round_trip_and_keep_their_gpu_gate(self):
        for page, preset in (
            ("anima-finetune", "component-anima-finetune-muon.toml"),
            ("sdxl-full", "component-sdxl-finetune-split-lr.toml"),
        ):
            with self.subTest(page=page), patch.object(api, "materialize_sidecars"):
                raw = {**PLAN, **toml.load(ROOT / "config/presets" / preset)["data"], "memory_mode": "auto"}
                if page == "anima-finetune":
                    raw.update(anima_text_encoder_cache_mode="off", anima_latent_cache_mode="disk")
                preview = self.success(api.preview_training_config, page, raw)
                self.assertTrue(preview["runtime_ready"], preview["runtime_blockers"])
                self.assertIn("parameter_policy_config", preview["effective_config"])
                self.assertEqual(len(preview["sidecars"]), 1)
                gui = self.success(api.rehydrate_training_config, page, json.loads(preview["bundle"]))["gui_state"]
                restored = self.success(api.preview_training_config, page, gui)
                self.assertEqual(restored["parameter_policy_preview"], preview["parameter_policy_preview"])
                self.assertEqual(restored["effective_config"], preview["effective_config"])
                multi_gpu = self.success(api.preview_training_config, page, dict(raw, gpu_ids=["0", "1"]))
                self.assertEqual(multi_gpu["runtime_ready"], page == "anima-finetune")
                self.assertEqual(bool(multi_gpu["runtime_blockers"]), page != "anima-finetune")

    def test_unrelated_pages_reject_direct_and_nested_plan_injection(self):
        for page in ("lora-master", "sdxl-lora", "flux-finetune", "anima-lora", "sd3-lora"):
            for raw in (
                PLAN, {"ui_custom_params": '[training]\nvisit_plan_config = "unmounted.json"'},
                {"visit_latent_cache_dir": WINDOWS_CACHE, "cache_latents_to_disk": True},
                {**PLAN, "visit_latent_cache_dir": WINDOWS_CACHE, "cache_latents_to_disk": True},
                {"ui_custom_params": '[training]\nvisit_latent_cache_dir = "cache"'},
            ):
                with self.subTest(page=page, config=raw):
                    result = request(api.preview_training_config, page, raw)
                    self.assertEqual(result.status, "fail")
                    self.assertIn("Visit Plan", result.message)

    def test_disk_cache_preview_preflight_and_export_leave_cache_uncreated(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            plan = write_plan(root / "合成 计划")
            output = root / "模型 输出"
            for page in PAGES:
                for cache in (None, root / "公用 缓存"):
                    with self.subTest(page=page, cache=cache):
                        raw = form_values(page, visit_plan_config=plan, output_dir=str(output),
                                          max_train_steps=1, **disk_mode(page))
                        if cache:
                            raw["visit_latent_cache_dir"] = str(cache)
                        expected = (cache or output / ".visit-latents").as_posix()
                        for handler in (api.preview_training_config, api.preflight_visit_plan, api.export_training_config):
                            data = self.success(handler, page, raw)
                            report = data["visit_plan"]
                            self.assertEqual(report["text_encoder_cache"], "off")
                            self.assertEqual(report["latent_cache"], "disk")
                            self.assertEqual(report["latent_cache_scope"], "remaining_windows")
                            self.assertEqual(report["visit_latent_cache_dir"], expected)
                            self.assertIn(f"缓存目录 {expected}", report["summary"])
                            self.assertIn("剩余训练步", report["summary"])
                            self.assertIn("兼容性", report["summary"])
                            self.assertFalse(Path(expected).exists())
                            effective = toml.loads(data["toml"])
                            self.assertEqual(effective, data["effective_config"])
                            if cache:
                                self.assertEqual(effective["visit_latent_cache_dir"], expected)
                            else:
                                self.assertNotIn("visit_latent_cache_dir", effective)
                        for saved in (effective, json.loads(data["bundle"])):
                            gui = self.success(api.rehydrate_training_config, page, saved)["gui_state"]
                            restored = self.success(api.preview_training_config, page, gui)
                            self.assertEqual(restored["effective_config"], effective)

    def test_preview_export_rehydrate_and_launch_use_the_same_toml(self):
        with TemporaryDirectory() as temp:
            path = write_plan(Path(temp) / "计划 目录")
            for page, backend in PAGES.items():
                with self.subTest(page=page):
                    raw = form_values(page, visit_plan_config=path, max_train_steps=2, cache_latents=True)
                    with patch.object(api, "prepare_runtime_trainer") as stage, patch.object(
                        api, "run_prepared_train", return_value=APIResponseSuccess(message="mock launch", data={}),
                    ) as launch, patch.object(api, "_write_text_atomic") as write:
                        preview = self.success(api.preview_training_config, page, raw)
                        self.assertEqual(preview["train_type"], backend)
                        report = preview["visit_plan"]
                        self.assertIsNone(report["fingerprint"])
                        self.assertIn("未检查", report["summary"])
                        self.assertEqual(report["latent_cache"], "memory")
                        self.assertEqual(report["latent_cache_scope"], "remaining_windows")
                        self.assertIsNone(report["visit_latent_cache_dir"])
                        self.assertNotIn("缓存目录", report["summary"])
                        exported = self.success(api.export_training_config, page, raw)
                        self.assertIn("1 epoch", exported["toml"])
                        self.assertEqual(exported["toml"], preview["toml"])
                        self.assertEqual(exported["sidecars"], [])
                        self.assertNotIn("synthetic caption", exported["bundle"])
                        self.assertNotIn("visits.jsonl", exported["bundle"])
                        for saved in (toml.loads(exported["toml"]), json.loads(exported["bundle"])):
                            gui = self.success(api.rehydrate_training_config, page, saved)["gui_state"]
                            self.assertEqual(gui["dataset_source"], "visit_plan")
                            restored = self.success(api.preview_training_config, page, gui)
                            self.assertEqual(restored["effective_config"], preview["effective_config"])
                        stage.assert_not_called()
                        write.assert_not_called()
                        launch.assert_not_called()
                        with patch.object(api.train_utils, "validate_model", return_value=(True, "")), patch(
                            "os.path.exists", return_value=True,
                        ), patch.object(api.train_utils, "inspect_data_dir", side_effect=AssertionError):
                            self.success(api.create_toml_file, page, raw)
                        stage.assert_called_once()
                        write.assert_called_once()
                        launch.assert_called_once()
                        self.assertEqual(launch.call_args.args[:2], (write.call_args.args[0], preview["trainer"]))
                        self.assertEqual(toml.loads(write.call_args.args[1]), preview["effective_config"])

    def test_preflight_is_independent_and_respects_bucket_and_step_boundaries(self):
        with TemporaryDirectory() as temp, patch.object(api, "run_prepared_train") as launch, patch.object(
            api, "prepare_runtime_trainer",
        ) as stage, patch.object(api, "materialize_sidecars") as materialize:
            root = Path(temp)
            for page in PAGES:
                with self.subTest(page=page):
                    raw = form_values(page, visit_plan_config=write_plan(root), gpu_ids=["0", "1"],
                                      gradient_accumulation_steps=2, max_train_steps=1)
                    report = self.success(api.preflight_visit_plan, page, raw)["visit_plan"]
                    self.assertEqual(report["cycle_counts"], [3, 2])
                    self.assertEqual(report["source_variant"], "1024")
                    self.assertTrue(report["fingerprint"])
                    self.assertEqual(report["budget"]["optimizer_steps"], 1)
                    self.assertEqual(report["budget"]["full_optimizer_steps"], 2)
                    self.assertEqual(report["budget"]["scheduled_visits"], 3)
                    self.assertEqual(report["budget"]["remaining_visits"], 2)
                    self.assertEqual(report["budget"]["placeholders"], 1)
                    self.assertIn("提前结束", report["summary"])
                    self.assertNotIn("synthetic caption", json.dumps(report))
                    for error, flags in (
                        ("duplicate", {"duplicate": True}), ("(1, 0)", {"image": "../a.png"}),
                        ("(1, 0)", {"image": "missing.png"}), ("visits_sha256", {}),
                    ):
                        write_plan(root, **flags)
                        if not flags:
                            path = root / "visits.jsonl"
                            path.write_bytes(path.read_bytes().replace(b"synthetic", b"tampered"))
                        result = request(api.preflight_visit_plan, page, raw)
                        self.assertEqual(result.status, "fail")
                        self.assertIn(error, result.message)
                        self.assertEqual(result.data["stage"], "visit-plan-preflight")
            launch.assert_not_called()
            stage.assert_not_called()
            materialize.assert_not_called()

    def test_unmounted_preview_and_explicit_conflicts(self):
        for page in PAGES:
            report = self.success(api.preview_training_config, page, form_values(page))["visit_plan"]
            self.assertFalse(report["checked"])
            self.assertEqual(set(report["token_lengths"].values()), {225 if page == "sdxl-full" else 512})
            for conflict, field in (
                ({"caption_mode": "multi"}, "caption_mode"),
                ({"ui_custom_params": "cache_text_encoder_outputs_to_disk=true"}, "cache_text_encoder_outputs_to_disk"),
                ({"ui_custom_params": "max_train_epochs=2"}, "max_train_epochs"),
                ({"cache_latents": True, "random_crop": True}, "random_crop"),
            ):
                with self.subTest(page=page, field=field):
                    result = request(api.preview_training_config, page, form_values(page, **conflict))
                    self.assertEqual(result.status, "fail")
                    self.assertIn(field, result.message)


@unittest.skipUnless(LAYOUT.exists() and shutil.which("node"), "requires the pinned frontend and Node")
class VisitPlanForms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        app = (ASSETS / "app.547295de.js").read_text(encoding="utf-8")
        layout = patch_training_layout_js(LAYOUT.read_text(encoding="utf-8"))
        autosave = layout.index("const y=()=>{try{let _=localStorage.getItem(`configs-")
        history = layout.index("const I=()=>{const _=localStorage.getItem(`configs-")
        cls.storage = (layout[autosave:layout.index(",__resolveGuiState=", autosave)] + ";\n"
                       + layout[history:layout.index(",A=()=>{localStorage.setItem(`configs-", history)])
        # The shipped VuePress app embeds a standalone Schemastery instance.
        core = app[app.index("y4=Object.defineProperty,pt="):app.index(",B4=Object.defineProperty,Et=")]
        update = layout[layout.index("function UpdateSchema("):layout.index("class SchemaManager")]
        helpers = layout[layout.index("const __visitPending="):layout.index(",__isComponentMode=()=>")]
        cls.prelude = "var " + core + ";const Schema=Rs,ref=value=>({value});\n" + update + "\n" + helpers + ";\n"
        asyncio.run(api.legacy_api.load_schemas())
        cls.schemas = {s["name"]: s["schema"] for s in api.legacy_api.avaliable_schemas}

    def exercise(self, page, program):
        js = self.prelude + f"const t={json.dumps(page)},SHARED_SCHEMAS={self.schemas['shared']};\n"
        js += f"const n=ref({self.schemas[page]});\n" + program
        proc = subprocess.run(["node", "-"], input=js, encoding="utf-8", capture_output=True, timeout=20)
        self.assertEqual(proc.returncode, 0, proc.stderr[-1000:])
        return json.loads(proc.stdout)

    def test_real_pages_switch_and_round_trip(self):
        for page in PAGES:
            with self.subTest(page=page):
                self.assertIn(page, {route.train_type for route in VIRTUAL_TRAINING_PAGES})
                initial, plan, restored = self.exercise(page, """
                    const raw=n.value({train_data_dir:"images",caption_mode:"multi",shuffle_caption:true});
                    const selected={...raw,dataset_source:"visit_plan",visit_plan_config:"unmounted/plan.json"};
                    const plan=__visitForm(n.value(selected));
                    const restored=__visitForm(n.value({...selected,dataset_source:"standard"}));
                    console.log(JSON.stringify([raw,plan,restored]));
                """)
                for field in ("train_data_dir", "caption_mode", "shuffle_caption"):
                    self.assertNotIn(field, plan)
                    self.assertEqual(initial[field], restored[field])
                self.assertNotIn("visit_plan_config", restored)
                self.assertEqual(plan["dataset_source"], "visit_plan")
                if page == "anima-finetune":
                    self.assertEqual(plan["anima_text_encoder_cache_mode"], "disk")
                    self.assertEqual(request(api.preview_training_config, page, plan).status, "fail")
                    plan.update(anima_model_variant="2.9b", anima_text_encoder_cache_mode="off")
                else:
                    self.assertEqual(plan["max_token_length"], 225)
                result = request(api.export_training_config, page, plan)
                self.assertEqual(result.status, "success", result.message)
                effective = toml.loads(result.data["toml"])
                gui = request(api.rehydrate_training_config, page, effective).data["gui_state"]
                reloaded = self.exercise(page, f"console.log(JSON.stringify(__visitForm(n.value({json.dumps(gui)}))));")
                again = request(api.preview_training_config, page, reloaded)
                self.assertEqual(again.status, "success", again.message)
                self.assertEqual(again.data["effective_config"], effective)

    def test_legacy_local_storage_uses_standard_branch_before_schema_resolution(self):
        for page in PAGES:
            with self.subTest(page=page):
                folder, config = self.exercise(page, self.storage + """
                    const a=ref(null),l=ref([]),ElMessage={success(){}};
                    const localStorage={getItem:key=>JSON.stringify(key.endsWith("-autosave")
                        ? {dataset_source:"folder",train_data_dir:"legacy",dataset_config:"stale.toml"}
                        : [{value:{dataset_source:"config",dataset_config:"selected.toml"}}])};
                    I();y();
                    console.log(JSON.stringify([a.value,l.value[0].value].map(raw=>__visitForm(n.value(raw)))));
                """)
                for raw, field, value in ((folder, "train_data_dir", "legacy"), (config, "dataset_config", "selected.toml")):
                    self.assertEqual(raw["dataset_source"], "standard")
                    result = request(api.preview_training_config, page, raw)
                    self.assertEqual(result.status, "success", result.message)
                    self.assertEqual(result.data["effective_config"][field], value)
                    self.assertNotIn("visit_plan_config", result.data["effective_config"])

    def test_standard_sdxl_toml_reloads_into_the_same_page(self):
        page = "sdxl-full"
        raw = self.exercise(page, 'console.log(JSON.stringify(n.value({train_data_dir:"images"})));')
        effective = request(api.preview_training_config, page, raw).data["effective_config"]
        gui = request(api.rehydrate_training_config, page, effective).data["gui_state"]
        restored = self.exercise(page, f"console.log(JSON.stringify(__visitForm(n.value({json.dumps(gui)}))));")
        self.assertEqual(restored["dataset_source"], "standard")
        self.assertEqual(request(api.preview_training_config, page, restored).data["effective_config"], effective)

    def test_explicit_preflight_button_only_posts_preview_and_discards_stale_results(self):
        result = self.exercise("sdxl-full", """
            const requests=[],__previewGeneration=ref(1),ElMessage={success(){},error(m){throw Error(m)}};
            const T=()=>n.value({dataset_source:"visit_plan",visit_plan_config:"plan.json"});
            const post=async(url,body)=>{
                requests.push(url);
                return {ok:true,json:async()=>({status:"success",data:{toml:"config",visit_plan:{summary:"checked"}}})};
            };
            (async()=>{
                await __checkVisitPlan();
                const current=__visitPreview.value;
                const pending=__checkVisitPlan();
                ++__previewGeneration.value;
                await pending;
                console.log(JSON.stringify([requests,current,__visitPreview.value,__visitPending.value]));
            })();
        """)
        self.assertEqual(result, [["/api/training/visit-plan/preflight"] * 2, "# checked\n\nconfig", None, False])
