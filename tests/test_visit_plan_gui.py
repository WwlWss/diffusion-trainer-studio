"""The Visit Plan path is the only dataset input in effective full trainer TOML."""

import unittest

import toml

from mikazuki.training_config import prepare_training_config
from mikazuki.training_rehydrate import rehydrate_trainer_config
from mikazuki.training_validation import validate_prepared_config


MANIFEST = "计划 目录/plan.json"
PLAN = {"dataset_source": "visit_plan", "visit_plan_config": MANIFEST}
PAGES = {"sdxl-full": "sdxl-finetune", "anima-finetune": "anima-finetune"}
WINDOWS_CACHE = r"D:\图像 缓存\Visit Plan"


def disk_mode(page):
    return {"anima_latent_cache_mode": "disk"} if page == "anima-finetune" else {"cache_latents_to_disk": True}


def prepare(page, **values):
    return prepare_training_config(
        {"learning_rate": 1e-5, **PLAN, **values},
        page_train_type=page,
        resolve_backend=lambda config, train_type: (train_type, "trainer.py"),
    )


class VisitPlanConfigTests(unittest.TestCase):
    def test_disk_cache_round_trip_and_sparse_cli_defaults(self):
        for page in PAGES:
            with self.subTest(page=page):
                blank = prepare(page, visit_latent_cache_dir="", **disk_mode(page))
                self.assertNotIn("visit_latent_cache_dir", blank.config)
                compiled = prepare(page, visit_latent_cache_dir=WINDOWS_CACHE, **disk_mode(page))
                self.assertEqual(compiled.config["visit_latent_cache_dir"], WINDOWS_CACHE.replace("\\", "/"))
                self.assertIs(compiled.config["cache_latents_to_disk"], True)
                self.assertNotIn("anima_latent_cache_mode", compiled.config)
                cli = dict(visit_plan_config=MANIFEST, cache_latents_to_disk=True, visit_latent_cache_dir=WINDOWS_CACHE)
                gui = rehydrate_trainer_config(cli, page)
                for key, value in disk_mode(page).items():
                    self.assertEqual(gui[key], value)
                self.assertEqual(prepare(page, **gui).config["visit_latent_cache_dir"],
                                 compiled.config["visit_latent_cache_dir"])
                for enabled in (False, True):
                    raw = {"visit_plan_config": MANIFEST}
                    if enabled:
                        raw["cache_latents"] = True
                    gui = rehydrate_trainer_config(raw, page)
                    if page == "sdxl-full":
                        self.assertIs(gui["cache_latents_to_disk"], False)
                        self.assertIs(gui["cache_latents"], enabled)
                    else:
                        self.assertEqual(gui["anima_latent_cache_mode"], "memory" if enabled else "off")

    def test_cache_directory_requires_a_plan_and_disk_and_cannot_be_injected(self):
        directory = {"visit_latent_cache_dir": WINDOWS_CACHE}
        for page in PAGES:
            for conflict in (
                directory, dict(directory, cache_latents=True),
                dict(directory, cache_latents_to_disk="true"),
                dict(directory, cache_latents_to_disk=True, ui_custom_params="cache_latents_to_disk=false"),
                {"ui_custom_params": toml.dumps(directory), "cache_latents_to_disk": True},
                {"__ui_custom_overrides": directory, "cache_latents_to_disk": True},
                {"ui_custom_params": "[training]\n" + toml.dumps(directory)},
                *({"cache_latents_to_disk": True, "visit_latent_cache_dir": value}
                  for value in (" ", "bad\x00dir", 0, False, [])),
            ):
                with self.subTest(page=page, conflict=conflict):
                    with self.assertRaisesRegex(ValueError, "visit_latent_cache_dir|training"):
                        prepare(page, **conflict)
                    with self.assertRaisesRegex(ValueError, "visit_latent_cache_dir|training"):
                        rehydrate_trainer_config({"visit_plan_config": MANIFEST, **conflict}, page)
            with self.assertRaisesRegex(ValueError, "visit_latent_cache_dir"):
                prepare(page, dataset_source="standard", cache_latents_to_disk=True, **directory)
            with self.assertRaisesRegex(ValueError, "visit_latent_cache_dir"):
                rehydrate_trainer_config(dict(directory, cache_latents_to_disk=True), page)
            with self.assertRaisesRegex(ValueError, "cache_latents_to_disk"):
                rehydrate_trainer_config(dict(directory, visit_plan_config=MANIFEST,
                                               ui_custom_params="cache_latents_to_disk=true"), page)
        with self.assertRaisesRegex(ValueError, "visit_latent_cache_dir"):
            prepare("anima-finetune", anima_latent_cache_mode="memory", cache_latents_to_disk=True, **directory)
        with self.assertRaisesRegex(ValueError, "cache_latents_to_disk"):
            rehydrate_trainer_config(dict(directory, visit_plan_config=MANIFEST, anima_latent_cache_mode="disk"),
                                     "anima-finetune")

    def test_paths_and_source_switch(self):
        for page, backend in PAGES.items():
            with self.subTest(page=page):
                prepared = prepare(page, visit_plan_config=MANIFEST.replace("/", "\\"), train_data_dir="./train/aki")
                self.assertEqual(prepared.train_type, backend)
                self.assertEqual(prepared.config["visit_plan_config"], MANIFEST)
                self.assertNotIn("dataset_source", prepared.config)
                self.assertNotIn("train_data_dir", prepared.config)
                self.assertNotIn("max_train_steps", prepared.config)
                validate_prepared_config(prepared, False)
                for mode in ("folder", "config", "standard"):
                    switched = prepare(page, dataset_source=mode, train_data_dir="images", dataset_config="d.toml")
                    self.assertNotIn("visit_plan_config", switched.config)
                with self.assertRaisesRegex(ValueError, "visit_plan_config"):
                    prepare(page, visit_plan_config=" ")

    def test_cli_import_and_short_budget(self):
        for page in PAGES:
            with self.subTest(page=page):
                raw = {"visit_plan_config": MANIFEST, "max_train_steps": 2}
                gui = rehydrate_trainer_config(raw, page)
                self.assertEqual(gui["dataset_source"], "visit_plan")
                if page == "sdxl-full":
                    self.assertEqual(gui["max_token_length"], 75)
                else:
                    self.assertEqual(gui["anima_model_variant"], "2.9b")
                    self.assertEqual(gui["anima_text_encoder_cache_mode"], "off")
                prepared = prepare(page, **gui)
                self.assertEqual(prepared.config["max_train_steps"], 2)
                self.assertNotIn("max_train_epochs", prepared.config)
                self.assertNotIn("max_token_length", prepared.config)

    def test_flat_legacy_page_name_and_explicit_token_lengths(self):
        self.assertEqual(prepare(None, model_train_type="sdxl-full").train_type, "sdxl-finetune")
        for length in (75, 150, 225):
            with self.subTest(length=length):
                planned = prepare("sdxl-full", ui_custom_params=f"max_token_length={length}")
                self.assertEqual(planned.config.get("max_token_length", 75), length)
                reloaded = rehydrate_trainer_config(planned.config, "sdxl-full")
                self.assertEqual(reloaded["max_token_length"], length)
        for rejected in (76, 255, "225"):
            with self.assertRaisesRegex(ValueError, "max_token_length"):
                prepare("sdxl-full", max_token_length=rejected)

    def test_plan_budget_is_numeric_before_preview_and_after_import(self):
        for page in PAGES:
            for field in ("max_train_steps", "max_train_epochs", "train_batch_size", "gradient_accumulation_steps"):
                with self.subTest(page=page, field=field):
                    value = 1 if field == "max_train_epochs" else 2
                    prepared = prepare(page, ui_custom_params=f'{field}="{value}"')
                    self.assertEqual(prepared.config[field], value)
                    gui = rehydrate_trainer_config({"visit_plan_config": MANIFEST, field: str(value)}, page)
                    self.assertEqual(gui[field], value)
                    for invalid in (0, -1, 1.5, True):
                        with self.assertRaisesRegex(ValueError, field):
                            prepare(page, ui_custom_params=toml.dumps({field: invalid}))

    def test_custom_toml_cannot_change_gpu_topology_on_reload(self):
        for page in PAGES:
            with self.subTest(page=page):
                overlay = 'gpu_ids=["0","1"]'
                with self.assertRaisesRegex(ValueError, "gpu_ids"):
                    prepare(page, ui_custom_params=overlay)
                with self.assertRaisesRegex(ValueError, "gpu_ids"):
                    rehydrate_trainer_config({"visit_plan_config": MANIFEST, "ui_custom_params": overlay}, page)
                self.assertEqual(prepare(page, gpu_ids=["0", "1"]).gpu_ids, ["0", "1"])

    def test_explicit_conflicts_in_all_input_paths(self):
        for page in PAGES:
            for key, value in (
                ("train_data_dir", "other"), ("reg_data_dir", "reg"), ("in_json", "meta.json"),
                ("dataset_config", "other.toml"), ("dataset_class", "custom.Module"),
                ("multi_caption_config", "policy.json"), ("dataset_repeats", 2),
                ("caption_prefix", "extra"), ("shuffle_caption", True), ("enable_wildcard", True),
                ("caption_tag_dropout_rate", 0.2), ("caption_dropout_every_n_epochs", 1),
                ("token_warmup_step", 1), ("cache_text_encoder_outputs", True),
                ("cache_text_encoder_outputs_to_disk", True),
            ):
                conflict = {key: value}
                for overlay in (conflict, {"ui_custom_params": toml.dumps(conflict)},
                                {"__ui_custom_overrides": conflict}):
                    with self.subTest(page=page, field=key, override=list(overlay)):
                        with self.assertRaisesRegex(ValueError, key):
                            prepare(page, **overlay)
                with self.assertRaisesRegex(ValueError, key):
                    rehydrate_trainer_config({"visit_plan_config": MANIFEST, **conflict}, page)

    def test_inactive_source_cannot_be_forced_or_silently_downgraded(self):
        for page in ("anima-lora", "sdxl-lora", "flux-finetune", "sd3-lora"):
            with self.assertRaisesRegex(ValueError, "Visit Plan|visit_plan"):
                prepare(page)
        for overlay in (
            'dataset_source = "folder"', 'visit_plan_config = ""',
            '[training]\nshuffle_caption = true', '[training]\nvisit_plan_config = "plan.json"',
        ):
            with self.assertRaisesRegex(ValueError, "visit_plan_config|dataset_source|training"):
                prepare("sdxl-full", ui_custom_params=overlay)
        with self.assertRaisesRegex(ValueError, "anima_text_encoder_cache_mode"):
            prepare("anima-finetune", anima_text_encoder_cache_mode="disk")

    def test_launch_validates_only_the_selected_path_after_model_validation(self):
        for page in PAGES:
            with self.subTest(page=page):
                prepared = prepare(page, pretrained_model_name_or_path="stub", qwen3="q", vae="vae")
                args = dict(
                    exists=lambda path: True, validate_model=lambda *_: (True, ""),
                    is_dir=lambda path: self.fail("must not check directory datasets"),
                    inspect_data_dir=lambda path: self.fail("must not enumerate unplanned images"),
                )
                with self.assertRaisesRegex(ValueError, "visit_plan_config"):
                    validate_prepared_config(prepared, True, is_file=lambda path: False, **args)
                validate_prepared_config(prepared, True, is_file=lambda path: path == MANIFEST, **args)
