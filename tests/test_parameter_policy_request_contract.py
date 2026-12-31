import ast
import copy
from pathlib import Path
from types import SimpleNamespace
import unittest

from mikazuki.model_component_profiles import get_model_component_profile
from mikazuki.parameter_policy import (
    build_parameter_policy_sidecar,
    parameter_policy_runtime_blockers,
)
from mikazuki.parameter_policy_editor import (
    bootstrap_parameter_policy_editor,
    normalize_parameter_policy_editor_state,
)
from mikazuki.parameter_policy_admission import (
    ComponentAdmission, assess_component_training_admission,
)
from mikazuki.parameter_policy_matrix import PARAMETER_POLICY_RUNTIME_TRAIN_TYPES
from mikazuki.training_config import PAGE_BACKEND_MAP, RequestAdmissionIntent, prepare_training_config
from mikazuki.training_gui_args import parse_ui_custom_params


ROOT = Path(__file__).resolve().parents[1]
REQUEST = (ROOT / "mikazuki" / "training_request.py").read_text(encoding="utf-8")


def _load_prepare_request_config(**overrides):
    tree = ast.parse(REQUEST, filename="mikazuki/training_request.py")
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    module = ast.Module(
        body=[functions["_page_backend"], functions["prepare_request_config"]],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)

    namespace = {
        "PAGE_BACKEND_MAP": PAGE_BACKEND_MAP,
        "train_utils": SimpleNamespace(fix_config_types=lambda config: None),
        "normalize_parameter_policy_editor_state": lambda config: None,
        "build_parameter_policy_sidecar": lambda config, page_type: (None, {}, None),
        "build_multi_caption_sidecar": lambda config, page_type: (None, {}, None),
        "prepare_prompt_fields": lambda config, page_type: ({}, []),
        "prepare_training_config": None,
        "legacy_api": SimpleNamespace(resolve_training_backend=object()),
        "parameter_policy_runtime_blockers": lambda policy, **kwargs: [],
        "parameter_policy_gpu_selection_blockers": lambda gpu_ids: [],
        "PARAMETER_POLICY_RUNTIME_TRAIN_TYPES": frozenset({"sd-lora"}),
        "materialize_sidecars": lambda sidecars: None,
        "RequestAdmissionIntent": RequestAdmissionIntent,
        "ComponentAdmission": ComponentAdmission,
        "parse_ui_custom_params": parse_ui_custom_params,
        # Mock Policy intentionally lacks canonical fields. Return a real
        # validated inert diagnostic, never a None permission escape hatch;
        # real-pipeline suites inject the actual first-party classifier.
        "assess_component_training_admission": lambda policy, **kw: (
            ComponentAdmission(
                status="inactive",
                purpose=kw["purpose"],
                readiness=None,
                runtime_blockers=(),
                warnings=(),
                requires_experimental_ack=False,
                host_admissible=True,
            )
        ),
    }
    namespace.update(overrides)
    exec(compile(module, "mikazuki/training_request.py", "exec"), namespace)
    return namespace["prepare_request_config"]


def _component_gui_config(train_type, train_components, **extra):
    profile = get_model_component_profile(train_type)
    components = {
        component_id: {"train": False}
        for component_id in profile.components
    }
    for component_id in train_components:
        components[component_id] = {
            "train": True,
            "optimizer_profile": "main",
            "learning_rate": 1e-4,
        }
    config = {
        "optimization_mode": "component",
        "parameter_policy_profiles": {
            "main": {"type": "AdamW", "args": {}},
        },
        "parameter_policy_components": components,
        "optimizer_type": "AdamW",
        "learning_rate": 1e-4,
    }
    config.update(extra)
    return config


def _real_prepare_request(*, gpu_blockers=None, **overrides):
    resolver = lambda config, requested: (requested, f"trainer/{requested}.py")
    return _load_prepare_request_config(
        normalize_parameter_policy_editor_state=normalize_parameter_policy_editor_state,
        build_parameter_policy_sidecar=build_parameter_policy_sidecar,
        prepare_training_config=prepare_training_config,
        assess_component_training_admission=assess_component_training_admission,
        legacy_api=SimpleNamespace(resolve_training_backend=resolver),
        parameter_policy_runtime_blockers=parameter_policy_runtime_blockers,
        parameter_policy_gpu_selection_blockers=(
            gpu_blockers if gpu_blockers is not None else (lambda gpu_ids: [])
        ),
        PARAMETER_POLICY_RUNTIME_TRAIN_TYPES=PARAMETER_POLICY_RUNTIME_TRAIN_TYPES,
        **overrides,
    )


def _prepared(config=None, train_type="sd-lora"):
    return SimpleNamespace(
        train_type=train_type,
        config={} if config is None else dict(config),
        sidecars={},
        warnings=[],
        runtime_blockers=[],
        gpu_ids=None,
    )


class ParameterPolicyRealPipelineContractTests(unittest.TestCase):
    def test_sdxl_component_cache_follows_policy_on_request_pipeline(self):
        prepare = _real_prepare_request()
        frozen = prepare(
            _component_gui_config(
                "sdxl-lora",
                ["unet.attention.adapter"],
                lora_target="unet_text_encoder",
                cache_text_encoder_outputs=True,
            ),
            "sdxl-lora",
            launch=False,
        )
        self.assertEqual(frozen.runtime_blockers, [])

        trained = prepare(
            _component_gui_config(
                "sdxl-lora",
                ["text_encoder_1.adapter"],
                lora_target="unet_text_encoder",
                cache_text_encoder_outputs=True,
            ),
            "sdxl-lora",
            launch=False,
        )
        self.assertTrue(
            any(
                "text_encoder_1.adapter" in item
                and "cache_text_encoder_outputs" in item
                for item in trained.runtime_blockers
            ),
            trained.runtime_blockers,
        )

    def test_flux_chroma_sd3_component_cache_follows_policy_on_request_pipeline(self):
        prepare = _real_prepare_request()
        cases = (
            (
                "flux-lora",
                {"flux_lora_target": "dit_clip_l_t5xxl"},
                ["clip_l.adapter"],
                ["t5xxl.adapter"],
            ),
            (
                "chroma-lora",
                {"flux_lora_target": "dit_t5xxl"},
                ["transformer.double_stream.adapter"],
                ["t5xxl.adapter"],
            ),
            (
                "sd3-lora",
                {
                    "sd3_lora_target": "mmdit_text_encoder",
                    "train_t5xxl": True,
                },
                ["clip_l.adapter"],
                ["t5xxl.adapter"],
            ),
        )
        for train_type, target, frozen_train, t5_train in cases:
            with self.subTest(train_type=train_type, case="t5-frozen"):
                frozen = prepare(
                    _component_gui_config(
                        train_type,
                        frozen_train,
                        cache_text_encoder_outputs=True,
                        **target,
                    ),
                    train_type,
                    launch=False,
                )
                self.assertEqual(frozen.runtime_blockers, [])

            with self.subTest(train_type=train_type, case="t5-train"):
                trained = prepare(
                    _component_gui_config(
                        train_type,
                        t5_train,
                        cache_text_encoder_outputs=True,
                        **target,
                    ),
                    train_type,
                    launch=False,
                )
                self.assertTrue(
                    any(
                        "t5xxl.adapter" in item
                        and "cache_text_encoder_outputs" in item
                        for item in trained.runtime_blockers
                    ),
                    trained.runtime_blockers,
                )

    def test_anima_full_bf16_bootstrap_reaches_execution_gate_then_blocks_start(self):
        prepare = _real_prepare_request()
        resolver = lambda config, requested: (requested, f"trainer/{requested}.py")

        standard = {
            "optimizer_type": "AdamW",
            "anima_finetune_learning_rate": 1e-6,
            "anima_precision_mode": "full_bf16",
            "anima_latent_cache_mode": "off",
            "anima_text_encoder_cache_mode": "off",
            "anima_checkpoint_mode": "standard",
            "train_qwen3_text_encoder": False,
        }
        gui = bootstrap_parameter_policy_editor(
            standard,
            "anima-finetune",
            resolve_backend=resolver,
        )
        self.assertEqual(gui["optimization_mode"], "component")

        component_raw = dict(standard)
        component_raw.update(gui)
        preview_raw = dict(component_raw)
        start_raw = dict(component_raw)

        preview = prepare(
            preview_raw,
            "anima-finetune",
            launch=False,
        )
        self.assertEqual(preview.config["mixed_precision"], "bf16")
        self.assertTrue(preview.config["full_bf16"])
        self.assertTrue(
            any(
                "full_bf16" in blocker and "pending" in blocker
                for blocker in preview.runtime_blockers
            ),
            preview.runtime_blockers,
        )

        with self.assertRaisesRegex(ValueError, "full_bf16"):
            prepare(
                start_raw,
                "anima-finetune",
                launch=True,
            )

    def test_full_bf16_moves_to_execution_gate_without_opening_start(self):
        prepare = _real_prepare_request()
        prepared = prepare(
            _component_gui_config(
                "flux-finetune",
                ["transformer.double_stream"],
                full_bf16=True,
                mixed_precision="bf16",
            ),
            "flux-finetune",
            launch=False,
        )
        self.assertTrue(prepared.config["full_bf16"])
        self.assertTrue(
            any(
                "full_bf16" in blocker and "pending" in blocker
                for blocker in prepared.runtime_blockers
            ),
            prepared.runtime_blockers,
        )

        with self.assertRaisesRegex(ValueError, "full_bf16"):
            prepare(
                _component_gui_config(
                    "flux-finetune",
                    ["transformer.double_stream"],
                    full_bf16=True,
                    mixed_precision="bf16",
                ),
                "flux-finetune",
                launch=True,
            )

    def test_inactive_full_bf16_does_not_change_normal_component_readiness(self):
        prepare = _real_prepare_request()
        for raw in (False, 0, 0.0):
            with self.subTest(raw=raw):
                prepared = prepare(
                    _component_gui_config(
                        "flux-finetune",
                        ["transformer.double_stream"],
                        full_bf16=raw,
                        mixed_precision="bf16",
                    ),
                    "flux-finetune",
                    launch=False,
                )
                self.assertEqual(prepared.runtime_blockers, [])

    def test_quoted_false_full_bf16_is_a_blocker_not_inactive(self):
        prepare = _real_prepare_request()
        raw = _component_gui_config(
            "flux-finetune",
            ["transformer.double_stream"],
            mixed_precision="bf16",
            full_bf16=False,
        )
        raw["ui_custom_params"] = 'full_bf16 = "false"'
        prepared = prepare(copy.deepcopy(raw), "flux-finetune", launch=False)
        self.assertTrue(
            any("full_bf16" in blocker and "boolean" in blocker for blocker in prepared.runtime_blockers),
            prepared.runtime_blockers,
        )
        with self.assertRaisesRegex(ValueError, "full_bf16"):
            prepare(copy.deepcopy(raw), "flux-finetune", launch=True)

    def test_fp8_survives_bootstrap_then_blocks_runtime(self):
        prepare = _real_prepare_request()
        resolver = lambda config, requested: (requested, f"trainer/{requested}.py")
        cases = (
            ("flux-lora", {"flux_lora_target": "dit"}),
            ("chroma-lora", {"flux_lora_target": "dit"}),
            (
                "sd3-lora",
                {"sd3_lora_target": "mmdit", "train_t5xxl": False},
            ),
        )
        for train_type, target in cases:
            with self.subTest(train_type=train_type):
                raw = {
                    "optimizer_type": "AdamW",
                    "learning_rate": 1e-4,
                    "fp8_base": True,
                    **target,
                }
                original = dict(raw)
                gui = bootstrap_parameter_policy_editor(
                    raw,
                    train_type,
                    resolve_backend=resolver,
                )
                self.assertEqual(raw, original)

                component_raw = dict(raw)
                component_raw.update(gui)
                prepared = prepare(
                    component_raw,
                    train_type,
                    launch=False,
                )
                self.assertTrue(prepared.config["fp8_base"])
                self.assertTrue(
                    any("fp8_base" in item for item in prepared.runtime_blockers),
                    prepared.runtime_blockers,
                )


class ParameterPolicyEditorRequestContractTests(unittest.TestCase):
    def test_editor_normalization_precedes_policy_sidecar_compile(self):
        normalize = REQUEST.index("normalize_parameter_policy_editor_state(config)")
        sidecar = REQUEST.index("build_parameter_policy_sidecar(config, page_type)")
        self.assertLess(normalize, sidecar)


class ParameterPolicyRequestContractTests(unittest.TestCase):
    def test_component_start_disables_launch_staging_and_fails_before_materialization(self):
        calls = []

        def prepare_training_config(config, **kwargs):
            calls.append(("prepare", kwargs["launch"]))
            return _prepared({"parameter_policy_config": "policy.json"})

        def materialize_sidecars(sidecars):
            calls.append(("materialize", dict(sidecars)))

        prepare = _load_prepare_request_config(
            build_parameter_policy_sidecar=lambda config, page_type: (
                "policy.json",
                {"policy.json": "{}"},
                {"version": 1},
            ),
            prepare_training_config=prepare_training_config,
            parameter_policy_runtime_blockers=lambda policy, **kwargs: ["component runtime blocked"],
            materialize_sidecars=materialize_sidecars,
        )

        with self.assertRaisesRegex(ValueError, "component runtime blocked"):
            prepare({}, "lora-master", launch=True, materialize=True)

        self.assertEqual(calls, [("prepare", False)])

    def test_standard_start_keeps_launch_semantics_and_materializes_when_requested(self):
        calls = []

        def prepare_training_config(config, **kwargs):
            calls.append(("prepare", kwargs["launch"]))
            return _prepared()

        def materialize_sidecars(sidecars):
            calls.append(("materialize", dict(sidecars)))

        prepare = _load_prepare_request_config(
            prepare_training_config=prepare_training_config,
            materialize_sidecars=materialize_sidecars,
        )
        result = prepare({}, "lora-master", launch=True, materialize=True)

        self.assertIsNotNone(result)
        self.assertEqual(calls, [("prepare", True), ("materialize", {})])

    def test_component_preview_exposes_blocker_without_launch_or_materialization(self):
        calls = []

        def prepare_training_config(config, **kwargs):
            calls.append(("prepare", kwargs["launch"]))
            return _prepared({"parameter_policy_config": "policy.json"})

        prepare = _load_prepare_request_config(
            build_parameter_policy_sidecar=lambda config, page_type: (
                "policy.json",
                {"policy.json": "{}"},
                {"version": 1},
            ),
            prepare_training_config=prepare_training_config,
            parameter_policy_runtime_blockers=lambda policy, **kwargs: ["component runtime blocked"],
            materialize_sidecars=lambda sidecars: calls.append(("materialize", dict(sidecars))),
        )
        result = prepare({}, "lora-master", launch=False, materialize=False)

        self.assertEqual(calls, [("prepare", False)])
        self.assertEqual(result.runtime_blockers, ["component runtime blocked"])
        self.assertEqual(result.sidecars, {"policy.json": "{}"})

    def test_step5_runtime_is_not_wired_into_request_launch_path(self):
        self.assertNotIn("parameter_policy_torch", REQUEST)
        self.assertNotIn("compile_parameter_policy_runtime_spec", REQUEST)
        self.assertNotIn("build_parameter_policy_optimizer", REQUEST)
        self.assertNotIn("build_parameter_policy_scheduler", REQUEST)

    def test_step6f_gate_passes_effective_backend_config_and_release_matrix(self):
        calls = []

        def blockers(policy, **kwargs):
            calls.append(kwargs)
            return ["component runtime blocked"]

        prepare = _load_prepare_request_config(
            build_parameter_policy_sidecar=lambda config, page_type: (
                "policy.json",
                {"policy.json": "{}"},
                {"version": 1},
            ),
            prepare_training_config=lambda config, **kwargs: _prepared(
                {"parameter_policy_config": "policy.json", "marker": 1},
                train_type="flux-lora",
            ),
            parameter_policy_runtime_blockers=blockers,
            PARAMETER_POLICY_RUNTIME_TRAIN_TYPES=frozenset({"sd-lora"}),
        )
        result = prepare({}, "flux-lora", launch=False)

        self.assertEqual(result.runtime_blockers, ["component runtime blocked"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["train_type"], "flux-lora")
        self.assertEqual(calls[0]["effective_config"]["marker"], 1)
        self.assertEqual(calls[0]["integrated_train_types"], frozenset({"sd-lora"}))


    def test_component_start_opens_when_backend_and_gpu_have_no_blockers(self):
        calls = []

        def prepare_training_config(config, **kwargs):
            calls.append(("prepare", kwargs["launch"]))
            prepared = _prepared(
                {"parameter_policy_config": "policy.json"},
                train_type="sd-lora",
            )
            prepared.gpu_ids = ["0"]
            return prepared

        prepare = _load_prepare_request_config(
            build_parameter_policy_sidecar=lambda config, page_type: (
                "policy.json",
                {"policy.json": "{}"},
                {"version": 1},
            ),
            prepare_training_config=prepare_training_config,
            parameter_policy_runtime_blockers=lambda policy, **kwargs: [],
            parameter_policy_gpu_selection_blockers=lambda gpu_ids: [],
            materialize_sidecars=lambda sidecars: calls.append(
                ("materialize", dict(sidecars))
            ),
        )
        result = prepare({}, "lora-master", launch=True, materialize=True)

        self.assertEqual(
            calls,
            [("prepare", False), ("materialize", {"policy.json": "{}"})],
        )
        self.assertEqual(result.runtime_blockers, [])

    def test_component_start_rejects_explicit_multi_gpu_before_materialization(self):
        calls = []

        def prepare_training_config(config, **kwargs):
            calls.append(("prepare", kwargs["launch"]))
            prepared = _prepared(
                {"parameter_policy_config": "policy.json"},
                train_type="sd-lora",
            )
            prepared.gpu_ids = ["0", "1"]
            return prepared

        prepare = _load_prepare_request_config(
            build_parameter_policy_sidecar=lambda config, page_type: (
                "policy.json",
                {"policy.json": "{}"},
                {"version": 1},
            ),
            prepare_training_config=prepare_training_config,
            parameter_policy_runtime_blockers=lambda policy, **kwargs: [],
            parameter_policy_gpu_selection_blockers=lambda gpu_ids: [
                "multi GPU blocked"
            ],
            materialize_sidecars=lambda sidecars: calls.append(
                ("materialize", dict(sidecars))
            ),
        )

        with self.assertRaisesRegex(ValueError, "multi GPU blocked"):
            prepare({}, "lora-master", launch=True, materialize=True)

        self.assertEqual(calls, [("prepare", False)])

    def test_parameter_policy_sidecar_is_host_owned(self):
        self.assertIn(
            "parameter_policy_config 是 DTS 托管字段，不能通过 ui_custom_params 手工注入",
            REQUEST,
        )
        self.assertIn(
            "parameter_policy_config 是 DTS 托管字段，不能通过 ui_custom_params 覆盖",
            REQUEST,
        )

    def test_policy_sidecars_are_merged_without_replacing_existing_sidecars(self):
        policy_index = REQUEST.index("prepared.sidecars.update(policy_sidecars)")
        multi_index = REQUEST.index("prepared.sidecars.update(multi_sidecars)")
        prompt_index = REQUEST.index("prepared.sidecars.update(sidecars)")
        self.assertLess(policy_index, multi_index)
        self.assertLess(multi_index, prompt_index)


if __name__ == "__main__":
    unittest.main()
