"""Fail-closed runtime patch for the pinned legacy training layout bundle."""

from __future__ import annotations

from pathlib import Path
import json
import re

import mikazuki.training_pages as training_pages
from mikazuki.anima_var_config import HIDDEN_CONTROLS, HIDDEN_PREFIXES
from mikazuki.optimizer_profiles import list_optimizer_capabilities

_LAYOUT_ASSET = "layout.96d49288.js"

# Schemastery keeps previously edited fields from hidden union branches.
# Prepare a separate request copy so switching back restores the original
# settings. Imported TOML and custom parameters go through host validation.
_VISIT_PLAN_FORM = r"""__visitForm=(raw)=>{
    if(!raw || (t!=="anima-finetune" && t!=="sdxl-full")) return raw;
    const config={...raw};
    if(t==="anima-finetune"){
        const native=config.condition_type==="q35_native_var_v1";
        if(native){
            for(const key of Object.keys(config)){
                if(__hiddenFields.includes(key) || __hiddenPrefixes.some(p=>key.startsWith(p))) delete config[key];
            }
            config.anima_text_encoder_cache_mode="off";
        }else if(!config.condition_type || config.condition_type==="legacy"){
            for(const key of ["condition_type","q35_max_tokens","q35_overflow","q35_adapter_manifest",
                "q35_feature_manifest"]) delete config[key];
        }
        if(config.parameter_policy_components){
            const rows={...config.parameter_policy_components};
            const projections=["dit.llm_adapter.query_proj","dit.llm_adapter.source_proj"];
            if(native){
                delete rows.qwen3;
                for(const key of projections) rows[key]??={train:false};
            }else if(projections.some(k=>k in rows)){
                for(const key of projections) delete rows[key];
                rows.qwen3??={train:false};
            }
            config.parameter_policy_components=rows;
        }
    }
    const disk=t==="anima-finetune" ? config.anima_latent_cache_mode==="disk" : config.cache_latents_to_disk===true;
    if(config.dataset_source!=="visit_plan" || !disk) delete config.visit_latent_cache_dir;
    if(config.dataset_source==="visit_plan"){
        for(const field of [
            "train_data_dir","reg_data_dir","in_json","dataset_config","prior_loss_weight",
            "caption_mode","caption_extension","caption_separator","secondary_separator",
            "shuffle_caption","keep_tokens","keep_tokens_separator","enable_wildcard",
            "caption_prefix","caption_suffix","token_warmup_min","token_warmup_step",
            "caption_dropout_rate","caption_dropout_every_n_epochs","caption_tag_dropout_rate"
        ]) delete config[field];
        for(const field of Object.keys(config)){
            if(field.startsWith("multi_caption_") && field!=="multi_caption_config") delete config[field];
        }
    }else if(config.dataset_source==="standard"){
        delete config.visit_plan_config;
    }
    return config;
}""".replace("__hiddenFields", json.dumps(HIDDEN_CONTROLS)).replace("__hiddenPrefixes", json.dumps(HIDDEN_PREFIXES))

_VISIT_PLAN_UI = r"""
const __visitPending=ref(false), __visitPreview=ref(null);
// Older imported trainer configs kept folder/config in browser storage.
// Upgrade those snapshots before Schemastery evaluates the new union.
const __restoreDatasetSource=raw=>{
    if(!raw || (t!=="anima-finetune" && t!=="sdxl-full")) return raw;
    if(raw.dataset_source==="folder" || (raw.dataset_source==="config" && raw.dataset_config)){
        if(raw.dataset_source==="folder") delete raw.dataset_config;
        raw.dataset_source="standard";
        if(t==="sdxl-full"){
            for(const key of ["learning_rate","learning_rate_te1","learning_rate_te2"]){
                if(typeof raw[key]==="number") raw[key]=String(raw[key]);
            }
        }
    }
    return raw;
};
const __checkVisitPlan=async()=>{
    if(__visitPending.value) return;
    const generation=__previewGeneration.value;
    __visitPending.value=true;
    __visitPreview.value=null;
    try{
        const result=await __requestEffective(T(),"/api/training/visit-plan/preflight");
        if(generation!==__previewGeneration.value) return;
        __visitPreview.value=result.toml;
        ElMessage.success("预检完成，请查看预览中的展示数和训练预算。未启动训练。");
    }catch(error){
        if(generation!==__previewGeneration.value) return;
        const message=error.message||String(error);
        __visitPreview.value="# Visit Plan 预检失败\n# "+message;
        ElMessage.error(message);
    }finally{
        __visitPending.value=false;
    }
};
"""
_ELIGIBILITY_OPTIMIZER_TYPES_JS = json.dumps(
    [
        capability.name.casefold()
        for capability in list_optimizer_capabilities()
        if capability.requires_parameter_eligibility
    ],
    ensure_ascii=False,
    separators=(",", ":"),
)


def _replace_once(content: str, old: str, new: str, label: str) -> str:
    count = content.count(old)
    if count != 1:
        raise RuntimeError(f"Legacy frontend patch anchor {label!r} expected once, found {count}")
    return content.replace(old, new, 1)


def _replace_span_once(content: str, start: str, end: str, new: str, label: str) -> str:
    pattern = re.escape(start) + r".*?" + re.escape(end)
    replaced, count = re.subn(pattern, lambda _: new + end, content, count=1, flags=re.S)
    if count != 1:
        raise RuntimeError(f"Legacy frontend patch span {label!r} expected once, found {count}")
    return replaced


def patch_training_layout_js(content: str) -> str:
    content = _replace_once(
        content,
        'async loadServerSchema(){let t=await(await get("/api/schemas/all")).json();t.status=="success"&&(localStorage.setItem("schemas",JSON.stringify(t.data.schemas)),this.schemas=t.data.schemas)}',
        'async loadServerSchema(){let t=await(await get("/api/schemas/all")).json();t.status=="success"&&(localStorage.setItem("schemas",JSON.stringify(t.data.schemas)),this.schemas=t.data.schemas,this.schemas.forEach(s=>{delete s.schemaObject}),SHARED_SCHEMAS=void 0,this.loadSharedSchema())}',
        "schema hot reload",
    )

    # Vue does not await async onBeforeMount hooks. Do not let a direct
    # training-page visit bind an empty or stale schema before the fetch ends.
    content = _replace_once(
        content,
        'const t=usePageData();return onBeforeMount(async()=>{loadSharedToWindow(),schemaManagerInstance.loadLocalSchema(),await ',
        'const t=usePageData(),__schemasReady=ref(!1);return onBeforeMount(async()=>{loadSharedToWindow(),schemaManagerInstance.loadLocalSchema();try{await ',
        "start schema initialization",
    )
    content = _replace_once(
        content,
        'await schemaManagerInstance.loadServerSchema())}),(r,n)=>',
        'await schemaManagerInstance.loadServerSchema())}catch(error){ElMessage.error(error.message||String(error))}'
        'finally{__schemasReady.value=schemaManagerInstance.schemas.length>0}}),(r,n)=>',
        "finish schema initialization",
    )
    content = _replace_once(
        content,
        '(openBlock(),createBlock(MainPage,{key:unref(t).key}))',
        '__schemasReady.value?(openBlock(),createBlock(MainPage,{key:unref(t).key})):createCommentVNode("",!0)',
        "wait for schema before mounting the training page",
    )

    # This is part of the bundle's existing const declaration chain. Mutable
    # preview state therefore lives inside refs instead of being reassigned.
    content = _replace_once(
        content,
        'C=ref([]),d=ref([]),w=["network_args_custom","optimizer_args_custom"]',
        'C=ref([]),d=ref([]),__effectiveToml=ref("Loading..."),__previewTimer=ref(null),__previewGeneration=ref(0),__startPending=ref(!1),__experimentalFullBf16Ack=ref(!1),__admission=ref(null),__runtimeReady=ref(!0),__runtimeBlockers=ref([]),__policyBootstrapPending=ref(!1),__policyModeGuard=ref(!1),__policyBootstrapGeneration=ref(0),w=["network_args_custom","optimizer_args_custom"]',
        "effective preview state",
    )

    # Never mutate the deep-watched form while compiling a backend request.
    content = _replace_once(
        content,
        'T=()=>{let _=a.value;w.forEach(g=>{_&&_.hasOwnProperty(g)&&_[g]!=null&&(_[g]=_[g].map(N=>N||""))});let m=n.value(_);return w.forEach(g=>{m.hasOwnProperty(g)&&m[g].length==0&&delete m[g]}),m}',
        '__resolveGuiState=_=>{let R=clone(_);w.forEach(g=>{R&&R.hasOwnProperty(g)&&R[g]!=null&&(R[g]=R[g].map(N=>N||""))});let m=n.value(R);'
        'if(_&&"sd3_reproducible" in _)m.sd3_reproducible=_.sd3_reproducible;'
        'return w.forEach(g=>{m.hasOwnProperty(g)&&m[g].length==0&&delete m[g]}),m},T=()=>__resolveGuiState(a.value)',
        "pure raw gui normalization",
    )

    content = _replace_once(
        content,
        'onMounted(async()=>{I(),y()})',
        'onMounted(async()=>{I(),y(),await nextTick(),await __syncPolicyMode()})',
        "initial effective preview",
    )
    content = _replace_once(
        content,
        'onBeforeUnmount(()=>{localStorage.setItem(`configs-${t}-autosave`,JSON.stringify(clone(a.value)))})',
        'onBeforeUnmount(()=>{__experimentalFullBf16Ack.value=!1,window.__dtsPolicyProfileHooks===__policyProfileHookOwner&&delete window.__dtsPolicyProfileHooks,localStorage.setItem(`configs-${t}-autosave`,JSON.stringify(clone(a.value)))})',
        "policy profile hook cleanup",
    )

    content = _replace_once(
        content,
        'const x=()=>{if(n.value==null)return"Loading...";let _=T(),m=parseParams(_,t),g=checkParams(m);return C.value=g.warnings,d.value=g.errors,stringify(m)},L=computed(()=>{try{return x()}catch(_){console.log(_)}}),I=()=>',
        'const __trainingRequest=async(endpoint,raw,experimentalAck)=>{let body={train_type:t,config:raw};endpoint==="/api/run"&&experimentalAck===!0&&(body.experimental_full_bf16_ack=!0);let N=await post(endpoint,JSON.stringify(body),{"Content-Type":"application/json"});let D=await N.json();if(!N.ok||D.status!="success")throw new Error(D.message||"配置校验失败");return D},__requestEffective=async(raw=T(),endpoint="/api/training/preview")=>{if(n.value==null)return{toml:"Loading...",warnings:[]};let D=await __trainingRequest(endpoint,raw);return D.data||{}},__isComponentMode=()=>String(a.value&&a.value.optimization_mode||"standard").toLowerCase()=="component",__hasPolicyState=()=>{let P=a.value&&a.value.parameter_policy_profiles,Cc=a.value&&a.value.parameter_policy_components;return!!(P&&typeof P=="object"&&Object.keys(P).length&&Cc&&typeof Cc=="object"&&Object.keys(Cc).length)},__profileNames=()=>Object.keys(a.value&&a.value.parameter_policy_profiles||{}).filter(N=>String(N||"").trim()),__optimizerRequiresEligibility=T=>"+_ELIGIBILITY_OPTIMIZER_TYPES_JS+".includes(String(T||"").trim().toLowerCase()),__renamePolicyProfile=(O,N)=>{if(O===N)return!0;let P=a.value&&a.value.parameter_policy_profiles||{},F=String(N??"").trim();if(String(O||"").trim()&&!F){ElMessage.warning("Optimizer Profile 名称不能为空");return!1}let L=F.toLowerCase();if(L&&Object.keys(P).some(K=>K!==O&&String(K).trim().toLowerCase()===L)){ElMessage.warning("Optimizer Profile 名称已存在");return!1}let C=a.value&&a.value.parameter_policy_components||{};for(const R of Object.values(C)){if(!R||typeof R!="object")continue;R.optimizer_profile===O&&(R.optimizer_profile=N),R.fallback_optimizer_profile===O&&(R.fallback_optimizer_profile=N)}return!0},__canDeletePolicyProfile=N=>{let C=a.value&&a.value.parameter_policy_components||{},R=[];for(const[I,U]of Object.entries(C)){if(!U||typeof U!="object")continue;U.optimizer_profile===N&&R.push(I+": primary"),U.fallback_optimizer_profile===N&&R.push(I+": fallback")}return R.length?(ElMessage.warning("Profile "+N+" 仍被 "+R.length+" 个 Component 引用，请先修改引用。"),!1):!0},__policyProfileNameFromPrefix=P=>{let B="parameter_policy_profiles.",R=String(P||"");return R.startsWith(B)&&R.endsWith(".")?R.slice(B.length,-1):""},__onPolicyOptimizerTypeChanged=(P,O,N)=>{let K=__policyProfileNameFromPrefix(P);if(!K||O===N)return;let C=a.value&&a.value.parameter_policy_components||{},OM=__optimizerRequiresEligibility(O),NM=__optimizerRequiresEligibility(N);for(const R of Object.values(C)){if(!R||typeof R!="object")continue;OM&&!NM&&R.optimizer_profile===K&&(delete R.fallback_optimizer_profile,delete R.fallback_learning_rate),!OM&&NM&&R.fallback_optimizer_profile===K&&(delete R.fallback_optimizer_profile,delete R.fallback_learning_rate)}},__installPolicyProfileHooks=()=>{let H={rename:__renamePolicyProfile,canDelete:__canDeletePolicyProfile,optimizerTypeChanged:__onPolicyOptimizerTypeChanged,profileNames:__profileNames};return window.__dtsPolicyProfileHooks=H,H},__policyProfileHookOwner=__installPolicyProfileHooks(),__presetPolicyMode=_=>{let P=_&&_.parameter_policy_profiles,Cc=_&&_.parameter_policy_components,M=String(_&&_.optimization_mode||"standard").toLowerCase();if(M=="component")return P&&typeof P=="object"&&Object.keys(P).length&&Cc&&typeof Cc=="object"&&Object.keys(Cc).length?"component":"invalid-component";return"standard"},__isComponentPreset=_=>__presetPolicyMode(_)=="component",__policyBootstrapSnapshot=()=>{let R=clone(a.value||{});delete R.parameter_policy_profiles,delete R.parameter_policy_components,R.optimization_mode="standard";return __resolveGuiState(R)},__bootstrapPolicy=async()=>{if(__policyBootstrapPending.value||__policyModeGuard.value||!__isComponentMode()||__hasPolicyState())return;const G=++__policyBootstrapGeneration.value;clearTimeout(__previewTimer.value),++__previewGeneration.value,__policyBootstrapPending.value=!0,__runtimeReady.value=!1,__runtimeBlockers.value=[];try{let U=await __trainingRequest("/api/training/parameter-policy/bootstrap",__policyBootstrapSnapshot()),B=U.data&&U.data.gui_state;if(G!==__policyBootstrapGeneration.value||!__isComponentMode())return;if(!B||typeof B!="object"||!B.parameter_policy_profiles||!B.parameter_policy_components)throw new Error("Parameter Policy bootstrap 返回不完整 gui_state");__policyModeGuard.value=!0,Object.assign(a.value,{parameter_policy_profiles:clone(B.parameter_policy_profiles),parameter_policy_components:clone(B.parameter_policy_components)}),await nextTick()}catch(_){if(G!==__policyBootstrapGeneration.value||!__isComponentMode())return;__runtimeReady.value=!1,__runtimeBlockers.value=[_.message||String(_)],d.value=[_.message||String(_)]}finally{if(G===__policyBootstrapGeneration.value){__policyModeGuard.value=!1,__policyBootstrapPending.value=!1;if(__isComponentMode()&&__hasPolicyState())__refreshPreview()}}},__syncPolicyMode=async()=>{__experimentalFullBf16Ack.value=!1;if(__policyModeGuard.value)return;if(!__isComponentMode()){++__policyBootstrapGeneration.value,__policyBootstrapPending.value=!1,__admission.value=null,__runtimeReady.value=!0,__runtimeBlockers.value=[],__refreshPreview();return}__runtimeReady.value=!1;if(__hasPolicyState()){++__policyBootstrapGeneration.value,__policyBootstrapPending.value=!1,__refreshPreview();return}await __bootstrapPolicy()},__refreshPreview=()=>{clearTimeout(__previewTimer.value);const __generation=++__previewGeneration.value;__admission.value=null;if(__isComponentMode())__runtimeReady.value=!1;if(__policyBootstrapPending.value)return;__previewTimer.value=setTimeout(async()=>{try{let R=await __requestEffective();if(__generation!==__previewGeneration.value)return;C.value=R.warnings||[],__effectiveToml.value=R.toml||"",__admission.value=R.admission||null;if(__isComponentMode()){__runtimeReady.value=R.runtime_ready===!0,__runtimeBlockers.value=Array.isArray(R.runtime_blockers)?R.runtime_blockers:[],d.value=__runtimeReady.value?[]:(__runtimeBlockers.value.length?__runtimeBlockers.value:["Component runtime is not ready."])}else __runtimeReady.value=!0,__runtimeBlockers.value=[],d.value=[]}catch(_){if(__generation!==__previewGeneration.value)return;let M=_.message||String(_);__admission.value=null;if(__isComponentMode())__runtimeReady.value=!1,__runtimeBlockers.value=[M];d.value=[M],C.value=[],__effectiveToml.value="# 配置解析失败\\n# "+M}},300)},x=()=>__effectiveToml.value,L=computed(()=>x());watch(a,()=>{__experimentalFullBf16Ack.value=!1,__refreshPreview()},{deep:!0});watch(()=>a.value&&a.value.optimization_mode,__syncPolicyMode);const I=()=>',
        "backend-only effective preview",
    )
    content = _replace_once(
        content,
        '"+_ELIGIBILITY_OPTIMIZER_TYPES_JS+"',
        _ELIGIBILITY_OPTIMIZER_TYPES_JS,
        "optimizer eligibility registry",
    )

    new_start = 'O=async()=>{if(__startPending.value||__policyBootstrapPending.value||__isComponentMode()&&!__runtimeReady.value&&!(__admission.value&&__admission.value.status=="ack_required"&&__admission.value.requires_experimental_ack===!0&&__experimentalFullBf16Ack.value===!0))return;const __ack=__isComponentMode()&&__admission.value&&__admission.value.status=="ack_required"&&__admission.value.requires_experimental_ack===!0&&__experimentalFullBf16Ack.value===!0;__experimentalFullBf16Ack.value=!1;__startPending.value=!0;try{let g=await __trainingRequest("/api/run",T(),__ack);g.data&&g.data.task_id&&sessionStorage.setItem(`current-task:${t}`,String(g.data.task_id)),ElMessage.success("\\u8BAD\\u7EC3\\u4EFB\\u52A1\\u5DF2\\u63D0\\u4EA4\\u6210\\u529F\\uFF1A"+g.message)}catch(m){ElMessage.error(m.message||v("networkError")),console.error("There was a problem with the fetch operation:",m)}finally{__experimentalFullBf16Ack.value=!1,__startPending.value=!1}}'
    content = _replace_span_once(
        content,
        'O=async()=>{const _=parseParams(n.value(a.value),t);',
        ',K=async()=>',
        new_start,
        "raw start",
    )

    new_stop_prefix = 'K=async()=>{let _=null;try{const __remembered=sessionStorage.getItem(`current-task:${t}`);let V=(await(await fetch("/api/tasks")).json()).data.tasks.filter(k=>(k.status=="CREATED"||k.status=="RUNNING")&&(k.page_train_type===t||String(k.id)===String(__remembered)));if(V.length==0){ElMessage.warning("\\u5F53\\u524D\\u9875\\u9762\\u6CA1\\u6709\\u6B63\\u5728\\u542F\\u52A8\\u6216\\u8FD0\\u884C\\u7684\\u8BAD\\u7EC3\\u4EFB\\u52A1");return}_=V.find(k=>String(k.id)===String(__remembered))||V[0]'
    content = _replace_span_once(
        content,
        'K=async()=>{let _=null;try{let V=',
        '}catch(g){',
        new_stop_prefix,
        "backend task stop",
    )

    content = _replace_once(
        content,
        'E=()=>{const _=x(),g=`${new Date().getTime()}.toml`;P(g,_)}',
        'E=async()=>{try{const R=await __requestEffective(T(),"/api/training/export"),H=R.sidecars&&R.sidecars.length>0,g=`${new Date().getTime()}${H?".dts.json":".toml"}`;P(g,H?(R.bundle||JSON.stringify({format:"dts-training-bundle-v1",train_type:t,toml:R.toml||"",sidecars:{}})):(R.toml||""))}catch(_){ElMessage.error(_.message||String(_))}}',
        "effective config export",
    )

    new_import = 'S=()=>{const _=document.createElement("input");_.type="file",_.accept=".toml,.json",_.onchange=m=>{const g=m.target.files[0],N=new FileReader;N.onload=async D=>{const V=D.target.result;try{let k=g.name.toLowerCase().endsWith(".json")?JSON.parse(V):TomlParse(V),U=await __trainingRequest("/api/training/rehydrate",k),B=U.data&&U.data.gui_state;if(!B||typeof B!=="object")throw new Error("导入结果缺少 gui_state");++__policyBootstrapGeneration.value,a.value=clone(B),ElMessage.success("\\u5BFC\\u5165\\u6210\\u529F"),await nextTick(),await __syncPolicyMode()}catch(k){console.log(k),ElMessage.error(k.message||"\\u5BFC\\u5165\\u5931\\u8D25")}},N.readAsText(g)},_.click()}'
    # Preserve TOML int vs float and duplicate JSON keys through import.
    # JSON.parse/TomlParse followed by JSON.stringify would erase both.
    new_import = new_import.replace(
        'let k=g.name.toLowerCase()',
        'let k=t==="anima-finetune"?{format:"dts-training-text-v1",text:V,'
        'kind:g.name.toLowerCase().endsWith(".json")?"json":"toml"}:g.name.toLowerCase()',
    )
    content = _replace_span_once(
        content,
        'S=()=>{const _=document.createElement("input");',
        ',$=_=>',
        new_import,
        "trainer TOML rehydrate",
    )

    content = _replace_once(
        content,
        '$=_=>{let m=findChangedDataBySchema(_,n.value);a.value==null?a.value=clone(m):a.value=Object.assign({},a.value,m),console.log(a.value)}',
        '$=async _=>{const Pm=__presetPolicyMode(_);if(Pm=="invalid-component"){ElMessage.error("Component preset 缺少完整 Parameter Policy");return}++__policyBootstrapGeneration.value,__policyBootstrapPending.value=!1;const Pc=Pm=="component";let m=Pc?clone(_):findChangedDataBySchema(_,n.value);a.value==null?a.value=clone(m):a.value=Object.assign({},a.value,m),a.value.optimization_mode=Pm,__runtimeReady.value=!Pc,__runtimeBlockers.value=[],await nextTick(),await __syncPolicyMode(),console.log(a.value)}',
        "Preset policy-mode transition",
    )

    content = _replace_once(
        content,
        'Y=(_,m)=>{a.value=clone(m.value),i.value=!1,ElMessage.success("\\u5DF2\\u5C06\\u5386\\u53F2\\u53C2\\u6570\\u5E94\\u7528\\u81F3\\u5F53\\u524D\\u53C2\\u6570")}',
        'Y=async(_,m)=>{++__policyBootstrapGeneration.value,__policyBootstrapPending.value=!1,a.value=clone(m.value),__runtimeReady.value=!__isComponentMode(),__runtimeBlockers.value=[],i.value=!1,ElMessage.success("\\u5DF2\\u5C06\\u5386\\u53F2\\u53C2\\u6570\\u5E94\\u7528\\u81F3\\u5F53\\u524D\\u53C2\\u6570"),await nextTick(),await __syncPolicyMode()}',
        "history policy-mode transition",
    )

    content = _replace_once(
        content,
        'q=_=>{ElMessageBox.alert(stringify(_),"\\u9884\\u89C8",{confirmButtonText:"\\u786E\\u5B9A",customStyle:{whiteSpace:"pre-line"}})}',
        'q=async _=>{try{let m=n.value(clone(_)),R=await __requestEffective(m);ElMessageBox.alert(R.toml||"","\\u9884\\u89C8",{confirmButtonText:"\\u786E\\u5B9A",customStyle:{whiteSpace:"pre-line"}})}catch(m){ElMessage.error(m.message||String(m))}}',
        "preset effective preview",
    )
    content = _replace_once(
        content,
        'Z=(_,m)=>{const g=stringify(parseParams(n.value(clone(m.value)),t));ElMessageBox.alert(g,"\\u9884\\u89C8",{confirmButtonText:"\\u786E\\u5B9A",customStyle:{whiteSpace:"pre-line"}})}',
        'Z=async(_,m)=>{try{const R=await __requestEffective(n.value(clone(m.value)));ElMessageBox.alert(R.toml||"","\\u9884\\u89C8",{confirmButtonText:"\\u786E\\u5B9A",customStyle:{whiteSpace:"pre-line"}})}catch(g){ElMessage.error(g.message||String(g))}}',
        "history effective preview",
    )

    # Only expose actionable consent to the checkbox, disabled prop and
    # Start handler. Use the effective preview (including custom TOML), not
    # an earlier switch value. Other blockers must stay visible and binding.
    content = _replace_once(
        content,
        'const __trainingRequest=',
        'const __ackForPreview=R=>{const A=R.admission,B=R.runtime_blockers;'
        'return R.runtime_ready===!1&&R.effective_config&&R.effective_config.full_bf16===!0'
        '&&A&&A.status==="ack_required"&&A.requires_experimental_ack===!0'
        '&&Array.isArray(A.runtime_blockers)&&A.runtime_blockers.length===1'
        '&&Array.isArray(B)&&B.length===1&&typeof B[0]==="string"&&B[0]===A.runtime_blockers[0]?A:null};'
        'const __trainingRequest=',
        "match effective per-run consent and exclude extra blockers",
    )
    # A mismatched resume checkpoint can fail preview before admission, so
    # let users correct the mode using current form values plus custom TOML.
    # The pinned TomlParse returns undefined on incomplete input.
    content = _replace_once(
        content,
        ',__hasPolicyState=()=>',
        ',__sd3Effective=ref(null),__sd3Custom=()=>{const V=a.value&&a.value.ui_custom_params;'
        'if(!V)return {};try{return TomlParse(V)||null}catch(_){return null}},'
        '__sd3Mode=computed(()=>{if(t!=="sd3-lora"||!__isComponentMode())return null;'
        'const U=__sd3Custom(),E=__sd3Effective.value||{...a.value,...U};'
        'return E.full_bf16===!0?{checked:E.sd3_reproducible===!0,'
        'locked:!U||"sd3_reproducible" in U}:null}),'
        '__syncSd3Reproducible=()=>{const G=a.value;if(!G||G.sd3_reproducible!==!0)return;'
        'const U=__sd3Custom();if(t!=="sd3-lora"||!__isComponentMode()'
        '||U&&("sd3_reproducible" in U||(U.full_bf16??G.full_bf16)!==!0))'
        'delete G.sd3_reproducible},__hasPolicyState=()=>',
        "derive the SD3 mode separately from per-run consent",
    )
    content = _replace_once(
        content,
        'const __generation=++__previewGeneration.value;__admission.value=null;',
        'const __generation=++__previewGeneration.value;__admission.value=null;__sd3Effective.value=null;',
        "invalidate the old SD3 preview",
    )
    # A stale opt-in must not silently reactivate on a later mode edit.
    content = _replace_once(
        content,
        'watch(a,()=>{__experimentalFullBf16Ack.value=!1,__refreshPreview()}',
        'watch(a,()=>{__experimentalFullBf16Ack.value=!1,__syncSd3Reproducible(),__refreshPreview()}',
        "reset inapplicable SD3 reproducible mode",
    )
    content = _replace_once(
        content,
        'let m=Pc?clone(_):findChangedDataBySchema(_,n.value);',
        'let m=Pc?clone(_):findChangedDataBySchema(_,n.value);'
        'if(t==="sd3-lora"&&a.value){'
        'if(!("ui_custom_params" in m)){const U=__sd3Custom();'
        'if(U&&"sd3_reproducible" in U){delete U.sd3_reproducible;m.ui_custom_params=stringify(U)}}'
        'if(!("sd3_reproducible" in m))delete a.value.sd3_reproducible}',
        "presets cannot inherit an earlier SD3 reproducible opt-in",
    )
    content = _replace_once(
        content,
        '__admission.value=R.admission||null',
        '__sd3Effective.value=R.effective_config||null,__admission.value=__ackForPreview(R)',
        "share the actionable preview",
    )
    content = _replace_once(
        content,
        '["Component runtime is not ready."])}else',
        '["Component runtime is not ready."]);if(__admission.value)d.value=[]}else',
        "show pending consent separately from config errors",
    )
    # Keep Vue state separate from the pure consent check and make the
    # request helper self-contained for callers outside the training page.
    content = _replace_once(
        content,
        'const __ackForPreview=',
        _VISIT_PLAN_UI + 'const __ackForPreview=',
        "initialize visit preflight state",
    )
    content = _replace_once(
        content,
        'let m=JSON.parse(_);m!=null&&m!=null&&Object.keys(m).length>0',
        'let m=__restoreDatasetSource(JSON.parse(_));m!=null&&m!=null&&Object.keys(m).length>0',
        "restore pre-Visit Plan autosaves",
    )
    content = _replace_once(
        content,
        '++__policyBootstrapGeneration.value,a.value=clone(B),ElMessage.success',
        'if(B.visit_plan_config&&Array.isArray(a.value?.gpu_ids))B.gpu_ids=clone(a.value.gpu_ids);'
        '++__policyBootstrapGeneration.value,a.value=clone(B),ElMessage.success',
        "retain current host GPU selection when importing a portable plan",
    )
    content = _replace_once(
        content,
        'l.value=JSON.parse(_).map(m=>(!m.name&&m.value&&m.value.output_name',
        'l.value=JSON.parse(_).map(m=>(__restoreDatasetSource(m.value),!m.name&&m.value&&m.value.output_name',
        "restore pre-Visit Plan history",
    )
    content = _replace_once(
        content,
        'const __trainingRequest=async(endpoint,raw,experimentalAck)=>{let body={train_type:t,config:raw};',
        'const __trainingRequest=async(endpoint,raw,experimentalAck)=>{'
        'let body={train_type:t,config:endpoint==="/api/training/rehydrate"?raw:__visitForm(raw)};',
        "send only the active dataset branch",
    )
    content = _replace_once(
        content,
        ',__requestEffective=',
        ',' + _VISIT_PLAN_FORM + ',__requestEffective=',
        "declare dataset filtering with the request helper",
    )
    content = _replace_once(
        content,
        'let D=await __trainingRequest(endpoint,raw);return D.data||{}',
        'let D=await __trainingRequest(endpoint,raw);'
        'if(endpoint!=="/api/training/export"&&D.data?.visit_plan?.summary)'
        'D.data.toml="# "+D.data.visit_plan.summary.split("\\n").join("\\n# ")+"\\n\\n"+D.data.toml;'
        'return D.data||{}',
        "include visit budget in preview only",
    )
    content = _replace_once(
        content,
        'watch(()=>a.value&&a.value.optimization_mode,__syncPolicyMode);',
        'watch(()=>a.value&&a.value.optimization_mode,__syncPolicyMode);'
        'watch(__previewGeneration,()=>{__visitPreview.value=null;'
        'if(a.value?.dataset_source==="visit_plan")__effectiveToml.value="正在重新计算 Visit Plan 预览…";'
        '},{flush:"sync"});',
        "discard stale visit preflight on edit",
    )
    content = _replace_once(
        content,
        'x=()=>__effectiveToml.value,L=computed(()=>x())',
        'x=()=>__visitPreview.value??__effectiveToml.value,L=computed(()=>x())',
        "retain explicit preflight until the next change",
    )
    # Keep exactly one Vue block in both v-if branches. A plain VNode paired
    # with a block comment corrupts the parent's dynamicChildren on a toggle.
    start_row = (
        'createVNode(U,{gutter:10,style:{margin:"0px 20px 10px 20px"}},{default:withCtx(()=>['
        'createVNode(k,{span:12,style:{"padding-left":"0"}},{default:withCtx(()=>['
        'createVNode(g,{plain:"",class:"max-btn color-btn",type:"primary",'
    )
    preflight = (
        '(t==="sdxl-full"||t==="anima-finetune")&&a.value&&a.value.dataset_source==="visit_plan"'
        '?(openBlock(),createBlock(g,{key:"visit-plan-preflight",plain:"",'
        'style:{margin:"0 20px 10px",width:"calc(100% - 40px)"},'
        'disabled:__visitPending.value,loading:__visitPending.value,onClick:__checkVisitPlan},'
        '{default:withCtx(()=>[createTextVNode("预检 Visit Plan（不启动训练）")]),_:1},8,["disabled","loading"]))'
        ':createCommentVNode("",!0),'
    )
    reproducible = (
        '__sd3Mode.value'
        '?(openBlock(),createElementBlock("label",{key:"sd3-reproducible",'
        'style:{display:"flex",alignItems:"center",gap:"8px",margin:"0 20px 10px",lineHeight:"1.4"}},['
        'createBaseVNode("input",{type:"checkbox",checked:__sd3Mode.value.checked,'
        'disabled:__sd3Mode.value.locked,onChange:$event=>a.value.sd3_reproducible=$event.target.checked},'
        'null,8,["checked","disabled"]),'
        'createTextVNode("SD3.5 Medium 可复现模式。默认注意力已观察到数值漂移。勾选后 MMDiT 使用 MATH 注意力，可能增加显存占用和训练时间。"'
        '+(__sd3Mode.value.locked?" · 由自定义参数控制":""),1)]))'
        ':createCommentVNode("",!0),'
    )
    consent = (
        '__isComponentMode()&&__admission.value&&'
        '__admission.value.status=="ack_required"&&__admission.value.requires_experimental_ack===!0'
        '?(openBlock(),createElementBlock("label",{key:"experimental-bf16",'
        'style:{display:"flex",alignItems:"center",gap:"8px",margin:"0 20px 10px",lineHeight:"1.4"}},['
        'createBaseVNode("input",{type:"checkbox",checked:__experimentalFullBf16Ack.value,'
        'onChange:$event=>__experimentalFullBf16Ack.value=$event.target.checked},null,8,["checked"]),'
        'createTextVNode("我确认本次 Start 使用实验性 Full-BF16 路径；当前仍受后端准入门槛限制")]))'
        ':createCommentVNode("",!0),'
    )
    content = _replace_once(
        content,
        start_row + 'onClick:O}',
        preflight + reproducible + consent + start_row +
        'disabled:__startPending.value||__policyBootstrapPending.value||__isComponentMode()&&!__runtimeReady.value&&'
        '!(__admission.value&&__admission.value.status=="ack_required"&&__admission.value.requires_experimental_ack===!0&&__experimentalFullBf16Ack.value===!0),onClick:O}',
        "start pending disable",
    )

    # The original static button had no dynamic prop list, so optimized
    # updates skipped changes to disabled after import, edit and submission.
    start_slot = 'onClick:O},{default:withCtx(()=>[createTextVNode(toDisplayString(unref(v)("start_train")),1)]),_:1}'
    content = _replace_once(
        content,
        start_slot + ')',
        start_slot + ',8,["disabled"])',
        "reactive start button",
    )

    forbidden = (
        'm=parseParams(_,t),g=checkParams(m)',
        'O=async()=>{const _=parseParams(',
        'stringify(parseParams(n.value(clone(m.value)),t))',
        'a.value=Object.assign({},n.value(),B)',
        'T=()=>{let _=a.value;',
        '__policyBootstrapSnapshot=()=>{let R=clone(a.value||{});delete R.parameter_policy_profiles,delete R.parameter_policy_components,R.optimization_mode="standard";return R}',
        '__previewTimer=null',
        '__previewGeneration=0',
        '++__previewGeneration;',
        '__previewTimer=setTimeout',
        '__trainingRequest("/api/training/parameter-policy/bootstrap",T())',
        'a.value.experimental_full_bf16_ack',
        'localStorage.setItem("experimental_full_bf16_ack"',
    )
    for anchor in forbidden:
        if anchor in content:
            raise RuntimeError(f"Legacy/stale training callsite survived frontend patch: {anchor}")
    return content


def install_frontend_training_patch() -> None:
    original = training_pages.virtual_asset
    if getattr(original, "_mikazuki_effective_config_patch", False):
        return

    def virtual_asset(asset_name: str):
        generated = original(asset_name)
        if generated is not None:
            return generated
        if asset_name == _LAYOUT_ASSET:
            path = Path("frontend/dist/assets") / _LAYOUT_ASSET
            return patch_training_layout_js(path.read_text(encoding="utf-8"))
        return None

    virtual_asset._mikazuki_effective_config_patch = True
    virtual_asset.__wrapped__ = original
    training_pages.virtual_asset = virtual_asset
