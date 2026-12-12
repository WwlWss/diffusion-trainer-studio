"""Host-only checks for the saved SD3 mode and independent one-job consent."""
import asyncio
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import tomllib
import unittest
from unittest.mock import patch

from mikazuki import sd3_full_bf16_scope as scope
from mikazuki.frontend_training_patch import patch_training_layout_js
from mikazuki.training_config import RequestAdmissionIntent
from mikazuki.training_rehydrate import rehydrate_trainer_config
from tests.test_parameter_policy_qg2a2_api_red import _api_function, _helper_function, _Request
from tests.test_parameter_policy_request_contract import _component_gui_config, _real_prepare_request
from tests.test_sd3_full_bf16_scope import config, make_policy, r2_policy


LAYOUT = Path(__file__).resolve().parents[1] / "frontend/dist/assets/layout.96d49288.js"
SD3 = "sd3-lora"


def gui(accumulation=1, **extra):
    policy = make_policy() if accumulation == 1 else r2_policy()
    return dict(
        config(Path("model.safetensors"), accumulation=accumulation),
        optimization_mode="component", sd3_lora_target="mmdit", max_train_steps=2,
        parameter_policy_profiles=policy["optimizer_profiles"],
        parameter_policy_components=policy["components"], **extra,
    )


class SD3ReproducibleRequests(unittest.TestCase):
    def test_import_and_export_keep_only_the_mode(self):
        prepare = _real_prepare_request()
        consent = RequestAdmissionIntent(True, "webui_start")
        for acc in (1, 2):
            with self.subTest(acc=acc):
                original = prepare(gui(acc), SD3)
                self.assertFalse(original.config.get("sd3_reproducible", False))
                old = rehydrate_trainer_config(original.config, SD3, sidecars=original.sidecars)
                self.assertIs(old["sd3_reproducible"], False)
                with patch.object(scope, "sd3_full_bf16_asset_blockers", side_effect=AssertionError):
                    exported = prepare(gui(acc, sd3_reproducible=True), SD3,
                                       admission_purpose="export", admission_intent=consent)
                    self.assertEqual(exported.admission.status, "ack_required")
                    self.assertFalse(exported.admission_intent.experimental_full_bf16_ack)
                    self.assertIs(exported.config["sd3_reproducible"], True)
                    self.assertEqual(exported.sidecars, original.sidecars)
                    self.assertNotIn("experimental_full_bf16_ack", repr((exported.config, exported.sidecars)))
                    restored = rehydrate_trainer_config(exported.config, SD3, sidecars=exported.sidecars)
                    preview = prepare(deepcopy(restored), SD3)
                    self.assertIs(preview.config["sd3_reproducible"], True)
                    self.assertEqual(preview.admission.status, "ack_required")
                    self.assertEqual(len(preview.runtime_blockers), 1)
                with patch.object(scope, "sd3_full_bf16_asset_blockers", return_value=[]):
                    with self.assertRaisesRegex(ValueError, "per-job"):
                        prepare(deepcopy(restored), SD3, launch=True)
                    job = prepare(restored, SD3, launch=True, admission_intent=consent)
                    self.assertEqual(job.admission.status, "experimental_host_candidate")
                    self.assertEqual(job.config, preview.config)
                    self.assertNotIn("experimental_full_bf16_ack", job.config)

    def test_invisible_override_is_rejected_on_import(self):
        job = _real_prepare_request()(gui(sd3_reproducible=False), SD3)
        for hidden in (True, False):
            payload = dict(job.config, __ui_custom_overrides={"sd3_reproducible": hidden})
            with self.assertRaisesRegex(ValueError, "sd3_reproducible"):
                rehydrate_trainer_config(payload, SD3, sidecars=job.sidecars)

    def test_custom_overlay_is_effective_and_r1_r2_gate_remains(self):
        prepare = _real_prepare_request()
        raw = gui(sd3_reproducible=False, ui_custom_params="full_bf16=true\nsd3_reproducible=true")
        raw["full_bf16"] = False
        preview = prepare(raw, SD3)
        self.assertIs(preview.config["sd3_reproducible"], True)
        self.assertEqual(preview.admission.status, "ack_required")
        inverse = prepare(gui(sd3_reproducible=True, ui_custom_params="sd3_reproducible=false"), SD3)
        self.assertIs(inverse.config["sd3_reproducible"], False)
        invalid = gui(sd3_reproducible=True)
        invalid["network_dim"] = 8
        self.assertEqual(prepare(invalid, SD3).admission.status, "blocked")

    def test_profile_name_is_not_a_trainer_setting(self):
        raw = gui()
        profiles = raw["parameter_policy_profiles"]
        old = next(iter(profiles))
        profiles["sd3_reproducible"] = profiles.pop(old)
        for component in raw["parameter_policy_components"].values():
            if component.get("optimizer_profile") == old:
                component["optimizer_profile"] = "sd3_reproducible"
        job = _real_prepare_request()(raw, SD3)
        self.assertEqual(job.admission.status, "ack_required")
        self.assertNotIn("sd3_reproducible", job.config)

    def test_reject_invalid_controls_before_writes(self):
        writes = []
        prepare = _real_prepare_request(materialize_sidecars=writes.append)
        for changed in (
            *({"sd3_reproducible": v} for v in (None, 0, 1, "true", "false", {}, [])),
            {"sd3_reproducible": "true", "ui_custom_params": "sd3_reproducible=false"},
            {"__ui_custom_overrides": {"sd3_reproducible": 1}},
            {"sd3_reproducible": False, "__ui_custom_overrides": {"sd3_reproducible": True}},
            {"sd3_reproducible": True, "__ui_custom_overrides": {"sd3_reproducible": False}},
            {"ui_custom_params": 'sd3_reproducible="false"'},
            {"sd3_reproducible": True, "ui_custom_params": 'ui_custom_params="sd3_reproducible=false"'},
            {"sd3_reproducible": False, "ui_custom_params": 'ui_custom_params="sd3_reproducible=true"'},
            {"ui_custom_params": "[training]\nsd3_reproducible=true"},
            {"ui_custom_params": "[training]\nexperimental_full_bf16_ack=true"},
            {"sd3_reproducible": True, "ui_custom_params": "full_bf16=false"},
            {"sd3_reproducible": True, "xformers": True},
        ):
            with self.subTest(changed=changed):
                with self.assertRaisesRegex(ValueError, "sd3_reproducible|experimental_full_bf16_ack"):
                    prepare(gui(**changed), SD3, admission_purpose="export", materialize=True)
                with self.assertRaisesRegex(ValueError, "sd3_reproducible|experimental_full_bf16_ack"):
                    rehydrate_trainer_config(changed, SD3)
        for page, raw in ((SD3, {"ui_custom_params": "sd3_reproducible=true"}),
                          ("sdxl-lora", gui(sd3_reproducible=True))):
            with self.assertRaisesRegex(ValueError, "sd3_reproducible"):
                prepare(raw, page, launch=True, materialize=True)
        with self.assertRaisesRegex(ValueError, "sd3_reproducible"):
            _helper_function()(b'{"config":{}, "sd3_reproducible":true}', purpose="start")
        self.assertEqual(writes, [])

    def test_invalid_bundle_is_not_materialized(self):
        writes = []
        rehydrate = _api_function(
            "rehydrate_training_config", PAGE_BACKEND_MAP={}, toml=tomllib,
            _validated_bundle_sidecars=lambda value: value, materialize_sidecars=writes.append,
            rehydrate_trainer_config=rehydrate_trainer_config,
        )
        for text in ('sd3_reproducible="true"', "[t]\nsd3_reproducible=true",
                     "[t]\nexperimental_full_bf16_ack=true"):
            bundle = dict(format="dts-training-bundle-v1", toml=text, train_type=SD3)
            response = asyncio.run(rehydrate(_Request(dict(train_type=SD3, config=bundle))))
            self.assertEqual(response.status, "fail")
        job = _real_prepare_request()(gui(), SD3)
        policy_path = job.config["parameter_policy_config"]
        bundle = dict(
            format="dts-training-bundle-v1", train_type=SD3, sidecars=job.sidecars,
            toml=f'parameter_policy_config="{policy_path}"\n[training]\nnetwork_dim=256',
        )
        response = asyncio.run(rehydrate(_Request(dict(train_type=SD3, config=bundle))))
        self.assertEqual(response.status, "fail")
        self.assertIn("[training]", response.message)
        self.assertEqual(writes, [])

    def test_component_rejects_tables_after_removing_policy_editor(self):
        writes = []
        prepare = _real_prepare_request(materialize_sidecars=writes.append)
        for page, raw, message in (
            (SD3, gui(sd3_reproducible=True, ui_custom_params="[training]\nseed=123"), "sd3_reproducible"),
            (SD3, gui(sd3_reproducible=True, ui_custom_params='[training]\nparameter_policy_config="other.json"'), "sd3_reproducible"),
            (SD3, gui(sd3_reproducible=False, ui_custom_params="[training]\nnetwork_dim=256"), "Component"),
            (SD3, gui(training={"full_bf16": False}), "Component"),
            ("sdxl-lora", _component_gui_config(
                "sdxl-lora", ["unet.attention.adapter"], ui_custom_params='[training]\nparameter_policy_config=""',
            ), "Component"),
        ):
            for purpose in ("preview", "export", "start"):
                start = purpose == "start"
                consent = RequestAdmissionIntent(True, "webui_start") if start and page == SD3 else None
                with self.subTest(page=page, purpose=purpose, mode=message), self.assertRaisesRegex(
                    ValueError, rf"{message}.*\[training\]"
                ):
                    prepare(deepcopy(raw), page, launch=start, admission_purpose=purpose,
                            admission_intent=consent, materialize=purpose != "preview")
        self.assertEqual(writes, [])

    def test_standard_tables_cannot_add_host_controls_or_sidecars(self):
        writes = []
        prepare = _real_prepare_request(materialize_sidecars=writes.append)
        for key in ("parameter_policy_config", "multi_caption_config", "admission", "admission_intent"):
            text = f'[training]\n{key}="injected"'
            for raw in (tomllib.loads(text), {"ui_custom_params": text},
                        {"__ui_custom_overrides": tomllib.loads(text)}):
                with self.subTest(raw=raw):
                    with self.assertRaisesRegex(ValueError, key):
                        rehydrate_trainer_config(raw, SD3)
                    with self.assertRaisesRegex(ValueError, key):
                        prepare(raw, SD3, launch=True, materialize=True)
        self.assertEqual(writes, [])
        plain = {"training": {"seed": 42}}
        restored = rehydrate_trainer_config(plain, SD3)
        for raw in (restored, {"ui_custom_params": "[training]\nseed=42"}):
            self.assertEqual(prepare(raw, SD3).config["training"], plain["training"])

    @unittest.skipUnless(LAYOUT.is_file() and shutil.which("node"), "needs the pinned frontend and Node")
    def test_checkbox_uses_current_preview_and_never_confirms(self):
        src = patch_training_layout_js(LAYOUT.read_text(encoding="utf-8"))

        def section(start, end):
            i = src.index(start)
            return src[i:src.index(end, i)]

        code = section("function stringify(e)", "const pathParams=") + """
        (async()=>{
        const assert=require("node:assert/strict"), ref=value=>({value}), clone=structuredClone;
        let t="sd3-lora", a=ref({optimization_mode:"component",full_bf16:true}), w=[];
        const n=ref(raw=>{delete raw.sd3_reproducible;return raw}), computed=get=>({get value(){return get()}});
        const __experimentalFullBf16Ack=ref(true), __admission=ref(null);
        const __previewTimer=ref(null), __previewGeneration=ref(0), __runtimeReady=ref(false),
              __runtimeBlockers=ref([]), __policyBootstrapPending=ref(false), __policyBootstrapGeneration=ref(0),
              C=ref([]),d=ref([]),__effectiveToml=ref("");
        let timer,edit,response;
        const watch=(_,cb)=>edit=cb, setTimeout=cb=>timer=cb, clearTimeout=()=>{},
              nextTick=()=>{}, __syncPolicyMode=()=>edit(),
              post=async()=>({ok:true,json:async()=>response});
        const openBlock=()=>{},createElementBlock=(name,props,children)=>children[0],
              createBaseVNode=(name,props)=>props,createTextVNode=()=>{},createCommentVNode=()=>null;
        """ + "\n".join((
            "const " + section("__resolveGuiState=", ";computed(") + ";",
            section("const __ackForPreview=", ",__hasPolicyState=") + ";",
            "const render=()=>" + section('__sd3Mode.value?(openBlock()',
                                          ',__isComponentMode()&&__admission.value&&') + ";",
            "const " + section("__refreshPreview=()=>", "watch(()=>a.value&&a.value.optimization_mode"),
            "const " + section("__presetPolicyMode=", ",__isComponentPreset=") + ";",
            "const " + section("$=async _=>{const Pm=", ",W=_=>") + ";",
        )) + """
        const preview=async(mode,full=true)=>{
            response={status:"success",data:{
                effective_config:{full_bf16:full,sd3_reproducible:mode},runtime_ready:false,
                runtime_blockers:["confirm"],admission:{status:"ack_required",
                  requires_experimental_ack:true,runtime_blockers:["confirm"]}
            }};
            edit();await timer();
        };
        await preview(false);assert.equal(render().checked,false);
        __experimentalFullBf16Ack.value=true;
        render().onChange({target:{checked:true}}); edit();
        assert.equal(__admission.value,null);assert.equal(__experimentalFullBf16Ack.value,false);
        assert.equal(T().sd3_reproducible,true);assert.ok(!("experimental_full_bf16_ack" in T()));
        await preview(true);assert.equal(render().checked,true);
        a.value.ui_custom_params="foo =";edit();assert.equal(render().disabled,true);
        assert.equal(T().sd3_reproducible,true);delete a.value.ui_custom_params;
        t="sdxl-lora";assert.equal(render(),null);t="sd3-lora";
        a.value.optimization_mode="standard";edit();assert.ok(!T().sd3_reproducible);
        a.value.optimization_mode="component";await preview(false);assert.equal(render().checked,false);
        response={status:"fail",message:"resume mode mismatch"};edit();await timer();
        assert.equal(__admission.value,null);assert.equal(render().disabled,false);
        assert.deepEqual(d.value,["resume mode mismatch"]);
        a.value.full_bf16=false;a.value.ui_custom_params="full_bf16=true";
        render().onChange({target:{checked:true}});edit();assert.equal(T().sd3_reproducible,true);
        a.value.ui_custom_params="full_bf16=false";edit();assert.ok(!T().sd3_reproducible);
        await preview(false,false);assert.equal(render(),null);
        a.value.ui_custom_params="full_bf16=true\\nsd3_reproducible=true\\nseed=78";await preview(true);
        assert.equal(render().disabled,true);assert.equal(render().checked,true);
        const preset={optimization_mode:"component",parameter_policy_profiles:{one:{}},
                      parameter_policy_components:{one:{}},sd3_reproducible:false};
        await $(preset);
        assert.equal(render().disabled,false);assert.equal(render().checked,false);
        assert.deepEqual({...TomlParse(a.value.ui_custom_params)},{seed:78,full_bf16:true});
        render().onChange({target:{checked:true}});
        delete preset.sd3_reproducible;await $(preset);assert.equal(render().checked,false);
        await preview(true);assert.equal(render().checked,true);
        await preview(true,false);assert.equal(render(),null);
        })().catch(e=>{console.error(e);process.exit(1)});
        """
        result = subprocess.run(["node", "-"], input=code, text=True, encoding="utf-8", capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
