"""Runtime page definitions for the prebuilt VuePress frontend.

The frontend submodule is a compiled distribution, so backend-specific training
pages are injected into its route/page-data maps at serve time. Keeping the page
contract here makes navigation, trainType/schema names and backend intent
reviewable without maintaining a fork of minified frontend sources.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re


@dataclass(frozen=True)
class TrainingPage:
    key: str
    path: str
    aliases: tuple[str, ...]
    title: str
    train_type: str
    file_path: str
    description: str

    @property
    def slug(self) -> str:
        return self.path.strip("/").replace("/", "-").replace(".html", "")

    @property
    def data_asset(self) -> str:
        return f"training-{self.slug}.data.js"

    @property
    def content_asset(self) -> str:
        return f"training-{self.slug}.page.js"


def _diffsynth_page(model: str, title: str, mode: str) -> TrainingPage:
    base = f"/{mode}/{model}"
    caption = "LoRA 训练" if mode == "lora" else "全参微调"
    minimum = "76" if model == "moss-image" else "191"
    target = ("只训练 DiT 的 LoRA 适配器" if mode == "lora"
              else f"训练整个 DiT，仅参数、梯度和 AdamW 状态即约需 {minimum} GiB 显存")
    return TrainingPage(
        key=f"v-train-{model}-{mode}",
        path=f"{base}.html",
        aliases=(base, f"{base}.md"),
        title=f"{title} {caption}",
        train_type=f"{model}-{mode}",
        file_path=f"{mode}/{model}.md",
        description=(
            f"实验功能，使用独立的 DiffSynth-Studio 环境。{target}，冻结文本编码器和 VAE。"
            "使用单卡 BF16 混合精度，每批一张图。"
        ),
    )


DIFFSYNTH_PAGES = tuple(
    _diffsynth_page(model, title, mode)
    for model, title in (("moss-image", "MOSS-Image"), ("krea2", "Krea 2 RAW"))
    for mode in ("lora", "finetune")
)


VIRTUAL_TRAINING_PAGES = (
    TrainingPage(
        key="v-train-chroma-lora",
        path="/lora/chroma.html",
        aliases=("/lora/chroma", "/lora/chroma.md"),
        title="Chroma LoRA 训练",
        train_type="chroma-lora",
        file_path="lora/chroma.md",
        description="Chroma LoRA：固定使用 flux_train_network.py 的 Chroma/T5 路径，不显示 Flux CLIP-L 参数。",
    ),
    TrainingPage(
        key="v-train-anima-lora",
        path="/lora/anima.html",
        aliases=("/lora/anima", "/lora/anima.md"),
        title="Anima LoRA 训练",
        train_type="anima-lora",
        file_path="lora/anima.md",
        description="Anima LoRA：固定使用 sd-scripts/anima_train_network.py。",
    ),
    TrainingPage(
        key="v-train-sdxl-finetune",
        path="/finetune/sdxl.html",
        aliases=("/finetune/sdxl", "/finetune/sdxl.md"),
        title="SDXL 全参微调",
        train_type="sdxl-full",
        file_path="finetune/sdxl.md",
        description="SDXL 全参微调：页面使用独立 sdxl-full schema，后端固定 scripts/stable/sdxl_train.py，不是 DreamBooth trainer。",
    ),
    TrainingPage(
        key="v-train-flux-finetune",
        path="/finetune/flux.html",
        aliases=("/finetune/flux", "/finetune/flux.md"),
        title="Flux 全参微调",
        train_type="flux-finetune",
        file_path="finetune/flux.md",
        description="Flux 全参微调：固定使用 scripts/dev/flux_train.py。",
    ),
    TrainingPage(
        key="v-train-anima-finetune",
        path="/finetune/anima.html",
        aliases=("/finetune/anima", "/finetune/anima.md"),
        title="Anima 全参微调",
        train_type="anima-finetune",
        file_path="finetune/anima.md",
        description="Anima 全参微调：固定使用 sd-scripts/anima_train.py。",
    ),
    *DIFFSYNTH_PAGES,
)

# Chroma deliberately has no full-finetune page: this repository currently has
# no Chroma full trainer. SD1.5/SD2 DreamBooth keeps its historical /dreambooth/
# URL for compatibility, but appears under the renamed 全参微调 sidebar group.


def _json_string(value: object) -> str:
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"))


def page_data_js(page: TrainingPage) -> str:
    payload = {
        "key": page.key,
        "path": page.path,
        "title": page.title,
        "lang": "en-US",
        "frontmatter": {"example": True, "trainType": page.train_type},
        "excerpt": "",
        "headers": [],
        "filePathRelative": page.file_path,
    }
    return f"const e=JSON.parse({_json_string(_json_string(payload))});export{{e as data}};\n"


def page_content_js(page: TrainingPage) -> str:
    title = _json_string(" " + page.title)
    description = _json_string(page.description)
    anchor = re.sub(r"[^a-z0-9-]+", "-", page.slug.lower()).strip("-") or "training"
    anchor_json = _json_string("#" + anchor)
    anchor_id = _json_string(anchor)
    # Only the four dedicated pages load the optional environment check.
    status_import = status_node = ""
    if page in DIFFSYNTH_PAGES:
        status_import = 'import Status from "./diffsynth-status.js";'
        status_node = 'v(Status),'
    return (
        'import{_ as o,o as t,c as a,a as e,b as l,d as v}from"./app.547295de.js";'
        f'{status_import}'
        f'const r={{}},s=e("h1",{{id:{anchor_id},tabindex:"-1"}},'
        f'[e("a",{{class:"header-anchor",href:{anchor_json},"aria-hidden":"true"}},"#"),l({title})],-1),'
        f'c=e("p",null,{description},-1);'
        f'function d(){{return t(),a("div",null,[s,{status_node}c])}}'
        'var h=o(r,[["render",d],["__file","runtime-training-page.vue"]]);export{h as default};\n'
    )


def virtual_asset(asset_name: str) -> str | None:
    if asset_name == "diffsynth-status.js":
        return Path(__file__).with_name("diffsynth_status_ui.js").read_text(encoding="utf-8")
    for page in VIRTUAL_TRAINING_PAGES:
        if asset_name == page.data_asset:
            return page_data_js(page)
        if asset_name == page.content_asset:
            return page_content_js(page)
    return None


def _route_tuple(page: TrainingPage) -> str:
    aliases = ",".join(_json_string(alias) for alias in page.aliases)
    return f'[{_json_string(page.key)},{_json_string(page.path)},{{title:{_json_string(page.title)}}},[{aliases}]]'


def _data_loader(page: TrainingPage) -> str:
    return f'{_json_string(page.key)}:()=>wt(()=>import("./{page.data_asset}"),[]).then(({{data:e}})=>e)'


def _content_loader(page: TrainingPage) -> str:
    return f'{_json_string(page.key)}:Jt(()=>wt(()=>import("./{page.content_asset}"),[]))'


def patch_frontend_app_js(content: str) -> str:
    """Patch navigation and inject virtual pages into the compiled app bundle.

    Every replacement is anchored to the pinned frontend build and fails closed
    if upstream changes invalidate an assumption. Silent partial navigation
    patches are more dangerous than refusing startup after a frontend update.

    The pinned Schemastery renderer flattens children of Schema.intersect by
    forcing extra.foldable=false. That makes a child object's collapse metadata
    unreachable: the heading renders, but its fields stay permanently expanded.
    DTS keeps the flat intersect shape so trainer keys remain top-level TOML
    keys. Only children that explicitly declare meta.collapse may inherit their
    own foldability; conditional Schema.union branches must remain non-foldable
    or union.vue renders empty selector/collapse rows.
    """

    # Schemastery's pinned union renderer normally selects the first branch for
    # which the *entire* branch validates. That is hostile to editable forms:
    # one temporarily-invalid child can make an explicit discriminator such as
    # optimization_mode=component, caption_mode=multi, type=Muon, or train=true
    # fall through to a broad fallback branch and make the visible editor
    # disappear. Prefer an explicit top-level const discriminator when present;
    # if no branch has an exact discriminator match, retain upstream validation
    # and default behavior unchanged.
    discriminator_anchor = (
        'function Zx(e,t){try{return Hr(e)(t),!0}catch{return!1}}'
        'function md(e,t){'
    )
    discriminator_replacement = (
        'function Zx(e,t){try{return Hr(e)(t),!0}catch{return!1}}'
        'function __dtsUnionDiscriminator(e,t){'
        'if(!t||typeof t!="object"||Array.isArray(t))return!1;'
        'const n=[];'
        'function r(o){'
        'if(!o)return;'
        'if(o.type==="transform")return r(o.inner);'
        'if(o.type==="intersect"){for(const a of o.list||[])r(a);return}'
        'if(o.type!=="object")return;'
        'for(const[a,l]of Object.entries(o.dict||{})){'
        'let i=l;for(;i&&i.type==="transform";)i=i.inner;'
        'i&&i.type==="const"&&n.push([a,i.value])'
        '}'
        '}'
        'return r(e),n.length>0&&n.every(([o,a])=>'
        'Object.prototype.hasOwnProperty.call(t,o)&&t[o]===a)'
        '}'
        'function __dtsOptimizerProfileUnion(e,t){'
        'if(!String(t||"").startsWith("parameter_policy_profiles."))return!1;'
        'if(!e||!Array.isArray(e.list)||!e.list.length)return!1;'
        'for(const n of e.list){'
        'let r=n;for(;r&&r.type==="transform";)r=r.inner;'
        'if(!r||r.type!=="object")return!1;'
        'let o=r.dict&&r.dict.type;'
        'for(;o&&o.type==="transform";)o=o.inner;'
        'if(!o||o.type!=="const")return!1'
        '}'
        'return!0'
        '}'
        'function __dtsPolicyProfileField(e){'
        'const t=String(e||"");'
        'return t.startsWith("parameter_policy_components.")&&'
        '(t.endsWith(".optimizer_profile.")||t.endsWith(".fallback_optimizer_profile."))'
        '}'
        'function __dtsPolicyProfileNames(){'
        'const e=window.__dtsPolicyProfileHooks;'
        'return e&&typeof e.profileNames==="function"?e.profileNames():[]'
        '}'
        'function md(e,t){'
    )
    discriminator_count = content.count(discriminator_anchor)
    if discriminator_count != 1:
        raise RuntimeError(
            "Frontend Schemastery discriminator helper anchor expected once, "
            f"found {discriminator_count}"
        )
    content = content.replace(
        discriminator_anchor,
        discriminator_replacement,
        1,
    )

    # Component Profile fields are plain strings at the schema layer so the
    # renderer can populate them from the live parameter_policy_profiles keys.
    # Keep free-form entry via Element Plus allow-create for imported/custom
    # profile names while surfacing all current Profile keys as suggestions.
    primitive_props_anchor = (
        'YA=se({__name:"primitive",'
        'props:{schema:{},modelValue:{},disabled:Boolean,minimal:Boolean},'
        'emits:["update:modelValue","focus","blur"]'
    )
    primitive_props_replacement = (
        'YA=se({__name:"primitive",'
        'props:{schema:{},modelValue:{},disabled:Boolean,minimal:Boolean,prefix:{}},'
        'emits:["update:modelValue","focus","blur"]'
    )
    primitive_props_count = content.count(primitive_props_anchor)
    if primitive_props_count != 1:
        raise RuntimeError(
            "Frontend Schemastery primitive-prefix anchor expected once, "
            f"found {primitive_props_count}"
        )
    content = content.replace(
        primitive_props_anchor,
        primitive_props_replacement,
        1,
    )

    primitive_call_anchor = (
        'ce(Uf,{key:0,schema:e.schema,disabled:r.value,'
        'modelValue:e.modelValue,"onUpdate:modelValue":u[2]||'
        '(u[2]=y=>i.$emit("update:modelValue",y))},null,8,'
        '["schema","disabled","modelValue"])'
    )
    primitive_call_replacement = (
        'ce(Uf,{key:0,schema:e.schema,disabled:r.value,prefix:e.prefix,'
        'modelValue:e.modelValue,"onUpdate:modelValue":u[2]||'
        '(u[2]=y=>i.$emit("update:modelValue",y))},null,8,'
        '["schema","disabled","prefix","modelValue"])'
    )
    primitive_call_count = content.count(primitive_call_anchor)
    if primitive_call_count != 1:
        raise RuntimeError(
            "Frontend Schemastery primitive-call prefix anchor expected once, "
            f"found {primitive_call_count}"
        )
    content = content.replace(
        primitive_call_anchor,
        primitive_call_replacement,
        1,
    )

    profile_string_anchor = (
        'e.schema.type==="string"?(x(),U(Pe,{key:2},['
        'e.schema.meta.role==="color"?'
    )
    profile_string_replacement = (
        'e.schema.type==="string"?(x(),U(Pe,{key:2},['
        '__dtsPolicyProfileField(e.prefix)?'
        '(x(),ce(M,{key:0,modelValue:c(o),'
        '"onUpdate:modelValue":H=>mt(o)?o.value=H:null,'
        'filterable:"","allow-create":"","default-first-option":"",'
        'disabled:e.disabled},{default:G(()=>['
        '(x(!0),U(Pe,null,it(__dtsPolicyProfileNames(),H=>'
        '(x(),ce(A,{key:H,value:H},{default:G(()=>[Je(Ee(H),1)]),'
        '_:2},1032,["value"]))),128))]),_:1},8,["modelValue","disabled"])):'
        'e.schema.meta.role==="color"?'
    )
    profile_string_count = content.count(profile_string_anchor)
    if profile_string_count != 1:
        raise RuntimeError(
            "Frontend Schemastery dynamic Profile selector anchor expected once, "
            f"found {profile_string_count}"
        )
    content = content.replace(
        profile_string_anchor,
        profile_string_replacement,
        1,
    )

    union_input_anchor = (
        'const l=oo({input(d){a.value=null;let f=!0,h=0;'
        'for(;!a.value&&f&&++h<10;){'
    )
    union_input_replacement = (
        'const l=oo({input(d){a.value=null;'
        'const __dtsPinned=t.schema.list.find(v=>'
        '!v.meta.hidden&&__dtsUnionDiscriminator(v,d));'
        'if(__dtsPinned)a.value=__dtsPinned;'
        'let f=!a.value,h=0;for(;!a.value&&f&&++h<10;){'
    )
    union_input_count = content.count(union_input_anchor)
    if union_input_count != 1:
        raise RuntimeError(
            "Frontend Schemastery union input anchor expected once, "
            f"found {union_input_count}"
        )
    content = content.replace(
        union_input_anchor,
        union_input_replacement,
        1,
    )

    # Dict entries pass their move/delete/insert controls through the value
    # schema's menu slot.  The pinned union renderer forwards title/desc/prefix/
    # suffix but accidentally drops menu, so a dict whose value is Schema.union
    # cannot delete or reorder entries.  Forward the slot unchanged.
    union_menu_anchor = (
        '},{title:G(()=>[pe(d.$slots,"title")]),'
        'desc:G(()=>[pe(d.$slots,"desc"'
    )
    union_menu_replacement = (
        '},{title:G(()=>[pe(d.$slots,"title")]),'
        'menu:G(()=>[pe(d.$slots,"menu")]),'
        'desc:G(()=>[pe(d.$slots,"desc"'
    )
    union_menu_count = content.count(union_menu_anchor)
    if union_menu_count != 1:
        raise RuntimeError(
            "Frontend Schemastery union menu-forwarding anchor expected once, "
            f"found {union_menu_count}"
        )
    content = content.replace(
        union_menu_anchor,
        union_menu_replacement,
        1,
    )

    # Parameter Policy profile names and optimizer types are independent
    # values. Render them as two explicit rows instead of overloading the dict
    # entry title with an invisible key editor next to the union selector.
    profile_entry_anchor = (
        'prefix:e.schema.type==="array"?`${e.prefix.slice(0,-1)}[${h}].`:e.prefix+h+".",'
        'extra:{foldable:!0'
    )
    profile_entry_replacement = (
        'prefix:e.schema.type==="array"?`${e.prefix.slice(0,-1)}[${h}].`:e.prefix+h+".",'
        'class:e.prefix==="parameter_policy_profiles."?"dts-profile-entry":void 0,'
        'extra:{foldable:!0'
    )
    profile_entry_count = content.count(profile_entry_anchor)
    if profile_entry_count != 1:
        raise RuntimeError(
            "Frontend Schemastery profile-entry class anchor expected once, "
            f"found {profile_entry_count}"
        )
    content = content.replace(
        profile_entry_anchor,
        profile_entry_replacement,
        1,
    )

    profile_name_label_anchor = 'K("span",fI,Ee(e.prefix.slice(0,-1)),1)'
    profile_name_label_replacement = (
        'K("span",fI,Ee(e.prefix==="parameter_policy_profiles."?'
        '"Profile \\u540D\\u79F0":e.prefix.slice(0,-1)),1)'
    )
    profile_name_label_count = content.count(profile_name_label_anchor)
    if profile_name_label_count != 1:
        raise RuntimeError(
            "Frontend Schemastery profile-name label anchor expected once, "
            f"found {profile_name_label_count}"
        )
    content = content.replace(
        profile_name_label_anchor,
        profile_name_label_replacement,
        1,
    )

    profile_key_span_anchor = (
        'K("span",pI,[c(t)[v][0]?'
        '(x(),U("span",mI,Ee(c(t)[v][0]),1)):'
        '(x(),U("span",hI,"\\xA0")),'
        'vt(K("input",{"onUpdate:modelValue":m=>c(t)[v][0]=m},null,8,vI),'
        '[[t0,c(t)[v][0]]])])'
    )
    profile_key_span_replacement = (
        'K("span",pI,[c(t)[v][0]?'
        '(x(),U("span",mI,Ee(c(t)[v][0]),1)):'
        '(x(),U("span",hI,e.prefix==="parameter_policy_profiles."?'
        '"例如 muon / fallback":"\\xA0")),'
        'vt(K("input",{placeholder:e.prefix==="parameter_policy_profiles."?'
        '"例如 muon / fallback":void 0,'
        '"onUpdate:modelValue":m=>{if(e.prefix==="parameter_policy_profiles."&&window.__dtsPolicyProfileHooks&&!window.__dtsPolicyProfileHooks.rename(c(t)[v][0],m))return;c(t)[v][0]=m}},null,8,vI),'
        '[[t0,c(t)[v][0]]])])'
    )
    profile_key_span_count = content.count(profile_key_span_anchor)
    if profile_key_span_count != 1:
        raise RuntimeError(
            "Frontend Schemastery profile-key span anchor expected once, "
            f"found {profile_key_span_count}"
        )
    content = content.replace(
        profile_key_span_anchor,
        profile_key_span_replacement,
        1,
    )

    profile_delete_anchor = 'onClick:m=>c(a)(v)'
    profile_delete_replacement = (
        'onClick:m=>{'
        'if(e.prefix==="parameter_policy_profiles."&&window.__dtsPolicyProfileHooks&&'
        '!window.__dtsPolicyProfileHooks.canDelete(h))return;'
        'c(a)(v)}'
    )
    profile_delete_count = content.count(profile_delete_anchor)
    if profile_delete_count != 1:
        raise RuntimeError(
            "Frontend Schemastery profile-delete anchor expected once, "
            f"found {profile_delete_count}"
        )
    content = content.replace(
        profile_delete_anchor,
        profile_delete_replacement,
        1,
    )

    profile_type_anchor = 'prefix:G(()=>[r.value.length>1?'
    profile_type_replacement = (
        'prefix:G(()=>['
        '__dtsOptimizerProfileUnion(e.schema,e.prefix)?'
        'K("span",{class:"dts-profile-type-label"},"Optimizer Type"):ye("",!0),'
        'r.value.length>1?'
    )
    profile_type_switch_anchor = (
        'set(d){a.value!==r.value[d]&&(l.value=o.value[d],a.value=r.value[d])}'
    )
    profile_type_switch_replacement = (
        'set(d){if(a.value===r.value[d])return;'
        'const f=l.value&&l.value.type,h=o.value[d]&&o.value[d].type;'
        '__dtsOptimizerProfileUnion(t.schema,t.prefix)&&window.__dtsPolicyProfileHooks&&'
        'window.__dtsPolicyProfileHooks.optimizerTypeChanged(t.prefix,f,h),'
        'l.value=o.value[d],a.value=r.value[d]}'
    )
    profile_type_switch_count = content.count(profile_type_switch_anchor)
    if profile_type_switch_count != 1:
        raise RuntimeError(
            "Frontend Schemastery optimizer-type switch anchor expected once, "
            f"found {profile_type_switch_count}"
        )
    content = content.replace(
        profile_type_switch_anchor,
        profile_type_switch_replacement,
        1,
    )

    profile_type_count = content.count(profile_type_anchor)
    if profile_type_count != 1:
        raise RuntimeError(
            "Frontend Schemastery profile-type label anchor expected once, "
            f"found {profile_type_count}"
        )
    content = content.replace(
        profile_type_anchor,
        profile_type_replacement,
        1,
    )
    foldable_anchor = 'extra:{foldable:!1}'
    foldable_count = content.count(foldable_anchor)
    if foldable_count != 1:
        raise RuntimeError(
            "Frontend Schemastery foldability anchor expected once, "
            f"found {foldable_count}"
        )
    content = content.replace(
        foldable_anchor,
        # Only explicit child groups with meta.collapse should inherit their
        # own foldability. Keep conditional Schema.union branches non-foldable;
        # union.vue otherwise renders an empty branch selector/collapse row.
        'extra:{foldable:h.meta.collapse?void 0:!1}',
        1,
    )

    # The pinned renderer only shows a visible "expand" button while a group is
    # collapsed. Once expanded, collapsing again is hidden inside the ellipsis
    # menu. Keep the same control visible in both states so the interaction is
    # symmetric: collapsed -> 展开以编辑, expanded -> 收起.
    collapsed_control_anchor = (
        'e.collapsible?(x(),U(Pe,{key:1},[n.value?'
        '(x(),ce(u,{key:0,onClick:i[0]||(i[0]=h=>n.value=!1)},'
        '{default:G(()=>[Je(Ee(c(o)("expand")),1)]),_:1}))'
        ':ye("",!0)],64)):ye("",!0)'
    )
    collapsed_control_replacement = (
        'e.collapsible?(x(),U(Pe,{key:1},[n.value?'
        '(x(),ce(u,{key:0,onClick:i[0]||(i[0]=h=>n.value=!1)},'
        '{default:G(()=>[Je(Ee(c(o)("expand")),1)]),_:1}))'
        ':(x(),ce(u,{key:1,onClick:h=>n.value=!0},'
        '{default:G(()=>[Je(Ee(c(o)("collapse")),1)]),_:1}))],64)):ye("",!0)'
    )
    control_count = content.count(collapsed_control_anchor)
    if control_count != 1:
        raise RuntimeError(
            "Frontend Schemastery visible collapse-control anchor expected once, "
            f"found {control_count}"
        )
    content = content.replace(
        collapsed_control_anchor,
        collapsed_control_replacement,
        1,
    )

    zh_collapse_anchor = 'collapse:"\\u6298\\u53E0\\u5B50\\u9879"'
    zh_collapse_count = content.count(zh_collapse_anchor)
    if zh_collapse_count != 1:
        raise RuntimeError(
            "Frontend Schemastery Chinese collapse label anchor expected once, "
            f"found {zh_collapse_count}"
        )
    content = content.replace(
        zh_collapse_anchor,
        'collapse:"\\u6536\\u8D77"',
        1,
    )
    old_lora_children = (
        '{"text":"LoRA\\u8BAD\\u7EC3","link":"/lora/index.md","collapsible":false,"children":['
        '{"text":"\\u65B0\\u624B\\uFF08SD1.5\\uFF09","link":"/lora/basic.md"},'
        '{"text":"\\u4E13\\u5BB6","link":"/lora/master.md"},'
        '{"text":"Flux","link":"/lora/flux.md"},'
        '{"text":"SD3.5","link":"/lora/sd3.md"},'
        '{"text":"\\u5DE5\\u5177","link":"/lora/tools.md"},'
        '{"text":"\\u53C2\\u6570\\u8BE6\\u89E3","link":"/lora/params.md"}]},'
        '{"text":"Dreambooth \\u8BAD\\u7EC3","link":"/dreambooth/index.md"}'
    )
    new_lora_children = (
        '{"text":"LoRA\\u8BAD\\u7EC3","collapsible":true,"children":['
        '{"text":"LoRA \\u6982\\u89C8","link":"/lora/index.md"},'
        '{"text":"\\u65B0\\u624B\\uFF08SD1.5\\uFF09","link":"/lora/basic.md"},'
        '{"text":"SD1.5 / SD2 LoRA","link":"/lora/master.md"},'
        '{"text":"SDXL LoRA","link":"/lora/sdxl.md"},'
        '{"text":"Flux LoRA","link":"/lora/flux.md"},'
        '{"text":"Chroma LoRA","link":"/lora/chroma.md"},'
        '{"text":"Anima LoRA","link":"/lora/anima.md"},'
        '{"text":"MOSS-Image LoRA","link":"/lora/moss-image.md"},'
        '{"text":"Krea 2 RAW LoRA","link":"/lora/krea2.md"},'
        '{"text":"SD3.5","link":"/lora/sd3.md"},'
        '{"text":"\\u5DE5\\u5177","link":"/lora/tools.md"},'
        '{"text":"\\u53C2\\u6570\\u8BE6\\u89E3","link":"/lora/params.md"}]},'
        '{"text":"\\u5168\\u53C2\\u5FAE\\u8C03","collapsible":true,"children":['
        '{"text":"SD1.5 / SD2 DreamBooth","link":"/dreambooth/index.md"},'
        '{"text":"SDXL Finetune","link":"/finetune/sdxl.md"},'
        '{"text":"Flux Finetune","link":"/finetune/flux.md"},'
        '{"text":"Anima Finetune","link":"/finetune/anima.md"},'
        '{"text":"MOSS-Image Finetune","link":"/finetune/moss-image.md"},'
        '{"text":"Krea 2 RAW Finetune","link":"/finetune/krea2.md"}]}'
    )
    if old_lora_children not in content:
        raise RuntimeError("Frontend sidebar anchor not found; pinned frontend layout changed")
    content = content.replace(old_lora_children, new_lora_children, 1)

    content = content.replace("Dreambooth \\u8BAD\\u7EC3 \\u4E13\\u5BB6\\u6A21\\u5F0F", "SD1.5 / SD2 DreamBooth \\u5168\\u53C2\\u5FAE\\u8C03")
    content = content.replace("Flux LoRA \\u8BAD\\u7EC3 \\u4E13\\u5BB6\\u6A21\\u5F0F", "Flux LoRA \\u8BAD\\u7EC3")
    content = content.replace("LoRA \\u8BAD\\u7EC3 \\u4E13\\u5BB6\\u6A21\\u5F0F", "SD1.5 / SD2 LoRA \\u8BAD\\u7EC3")

    data_anchor = '"v-3706649a":()=>wt(()=>import("./404.html.686caba0.js"),[]).then(({data:e})=>e)'
    if data_anchor not in content:
        raise RuntimeError("Frontend page-data loader anchor not found")
    data_insert = ",".join(_data_loader(page) for page in VIRTUAL_TRAINING_PAGES)
    content = content.replace(data_anchor, data_insert + "," + data_anchor, 1)

    content_anchor = '"v-3706649a":Jt(()=>wt(()=>import("./404.html.7a24a487.js"),[]))'
    if content_anchor not in content:
        raise RuntimeError("Frontend content loader anchor not found")
    content_insert = ",".join(_content_loader(page) for page in VIRTUAL_TRAINING_PAGES)
    content = content.replace(content_anchor, content_insert + "," + content_anchor, 1)

    route_anchor = '["v-3706649a","/404.html",{title:""},["/404"]]'
    if route_anchor not in content:
        raise RuntimeError("Frontend route-table anchor not found")
    route_insert = ",".join(_route_tuple(page) for page in VIRTUAL_TRAINING_PAGES)
    content = content.replace(route_anchor, route_insert + "," + route_anchor, 1)
    return content


def virtual_page_paths() -> set[str]:
    paths = set()
    for page in VIRTUAL_TRAINING_PAGES:
        paths.add(page.path)
        paths.update(page.aliases)
    return paths
