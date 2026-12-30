"""Bind a staged Anima full trainer to the DTS Visit Plan runtime.

This patch runs *after* the optional Qwen and Component patches. Only the
Visit Plan tree gets a dedicated data path. A missing plan in this tree must
fail before the first directory scan or model load.
"""

from __future__ import annotations

from pathlib import Path
from textwrap import indent

from tools.apply_anima_qwen3_sd_scripts_patch import replace_once


def _replace_section(text: str, start: str, end: str, replacement: str) -> str:
    """Replace a pinned block between unique anchors, keeping the end anchor."""
    if text.count(start) != 1 or text.count(end) != 1:
        raise RuntimeError(f"Anima Visit Plan: missing or ambiguous anchors {start!r}, {end!r}")
    left = text.index(start)
    right = text.index(end, left)
    return text[:left] + replacement + text[right:]


_HELPERS = '''
def validate_visit_args(args):
    # GUI launches use the isolated trainer under the DTS repository. Standalone
    # test trees can also import the package from their caller's Python path.
    import sys
    from pathlib import Path
    for parent in Path(__file__).resolve().parents:
        if (parent / "mikazuki" / "visit_plan_runtime.py").is_file():
            if str(parent) not in sys.path:
                sys.path.insert(0, str(parent))
            break
    from mikazuki.visit_plan import validate_config
    if not args.visit_plan_config:
        raise ValueError("This Anima trainer requires --visit_plan_config. Use the regular trainer for directory data.")
    if not str(getattr(args, "parameter_policy_config", "") or "").strip() and (
        os.environ.get("DTS_ANIMA_DDP_WORLD_SIZE")
        or str(getattr(args, "optimization_mode", "")).strip().lower() == "component"
    ):
        raise ValueError("Component training requires parameter_policy_config.")
    validate_config(vars(args), "anima-finetune")


def build_visit_runtime(args):
    from mikazuki.visit_plan_runtime import VisitRuntime
    return VisitRuntime(args, "anima-finetune", dataset_module=dataset_util)


def build_visit_tokenizer(args, qwen3_tokenizer=None):
    # The training loader already returned a Qwen tokenizer. Diagnostics use
    # the matching local tokenizer-only loader and never open model weights.
    return strategy_anima.AnimaTokenizeStrategy(
        qwen3_tokenizer=qwen3_tokenizer,
        qwen3_path=getattr(args, "qwen3", None) or "",
        t5_tokenizer_path=getattr(args, "t5_tokenizer_path", None),
        qwen3_max_length=getattr(args, "qwen3_max_token_length", None) or 512,
        t5_max_length=getattr(args, "t5_max_token_length", None) or 512,
    )


def create_visit_dataloader(visit, accelerator):
    visit.dataset.set_current_strategies()
    return visit.dataloader(accelerator)


def train(args):
'''


_DATASET = '''    # Only the plan enumerates assets and batches.
    visit = build_visit_runtime(args)
    if visit.finished and visit.world_size == 1:
        logger.info("Visit Plan has no remaining batches.")
        return
    train_dataset_group = visit.dataset
    train_dataset_group.verify_bucket_reso_steps(16)
    if args.debug_dataset and not visit.finished:
        # Same on-demand tokenization as training. No model loading or commit.
        strategy_base.TokenizeStrategy.set_strategy(build_visit_tokenizer(args))
        train_dataset_group.set_current_strategies()
        first = train_dataset_group[0]
        logger.info("Visit Plan first batch: IDs %s, token and mask shapes %s",
                    first["visit_ids"], [tuple(t.shape) for t in first["input_ids_list"]])
        return
    if cache_latents and not train_dataset_group.is_latent_cacheable():
        raise ValueError("cache_latents is incompatible with color_aug or random_crop.")

'''


def _component_ddp(text: str) -> str:
    """Join Component ownership and Visit Plan window/state lifecycles."""
    text = replace_once(text, "anima_ddp.preflight(args, visit_trainer=False)",
                        "anima_ddp.preflight(args, visit_trainer=True)", "Anima DDP data source")
    text = replace_once(
        text, "    visit.verify_ranks(accelerator)\n    if visit.finished:\n",
        '''    visit.verify_ranks(accelerator)
    component_ddp = parameter_policy_requested and visit.world_size > 1
    if parameter_policy_requested:
        anima_ddp.bind(args, visit, accelerator)

    def local_stage(name):
        from contextlib import nullcontext
        return anima_ddp.stage(accelerator, name) if component_ddp else nullcontext()

    # A completed Component DDP checkpoint still needs the model-aware
    # manifest and optimizer audits. Do not warm any finished assets.
    if visit.finished and not component_ddp:
''', "Anima DDP bind",
    )
    text = replace_once(text, "    if cache_latents:\n        vae.to(",
                        "    if cache_latents and not visit.finished:\n        vae.to(", "Anima DDP finished cache")
    # Surround local work only. The distributed cache and Visit Plan state
    # publisher have their own collective failure protocols.
    def wrap(stage: str, start: str, end: str) -> None:
        nonlocal text
        left = text.index(start)
        right = text.index(end, left)
        margin = start[:len(start) - len(start.lstrip())]
        block = text[left:right]
        text = replace_once(text, block, f'{margin}with local_stage("{stage}"):\n' + indent(block, "    "), stage)

    wrap("load encoders", "    # Load tokenizers and set strategies\n", "    if cache_latents and not visit.finished:")
    anchor = "    if cache_latents and not visit.finished:\n"
    text = replace_once(text, anchor, '''    if component_ddp:
        anima_ddp.bind_encoders(visit, accelerator, qwen3_text_encoder, vae, tokenize_strategy, weight_dtype)
''' + anchor, "Anima DDP frozen encoder identity")
    wrap("prepare VAE cache", "        vae.to(accelerator.device, dtype=weight_dtype)\n        vae.requires_grad_(False)",
         "        train_dataset_group.new_cache_latents(")
    wrap("release VAE", '        vae.to("cpu")\n        clean_memory_on_device(accelerator.device)\n',
         "        accelerator.wait_for_everyone()\n")
    wrap("create Component session", "    # Load DiT (MiniTrainDIT + optional LLM Adapter)\n",
         "    train_dataloader = create_visit_dataloader(")
    wrap("build scheduler", "    # lr scheduler\n", "    # Prepare with accelerator\n")
    anchor = "    # Prepare with accelerator\n"
    text = replace_once(text, anchor, '''    if component_ddp:
        anima_ddp.before_prepare(args, visit, accelerator, parameter_policy_session, model=dit)

''' + anchor, "Anima DDP ownership before wrapping")
    wrap("finalize Component", "    if parameter_policy_session is not None:\n        parameter_policy_session.finalize_after_prepare(",
         "    # Save-state compatibility marker." if "save_qwen3_mode_hook" in text else "    # resume\n")
    wrap("resume Component", "    # resume\n", "    if args.fused_backward_pass:\n")
    anchor = '    with local_stage("resume Component"):\n'
    operands = "args, visit, accelerator, parameter_policy_session, optimizer, lr_scheduler"
    text = replace_once(text, anchor, f'''    if component_ddp:
        anima_ddp.after_prepare({operands}, model=dit)
''' + anchor, "Anima DDP prepared ownership")
    anchor = "    if args.fused_backward_pass:\n        # use fused optimizer"
    text = replace_once(text, anchor, f'''    if component_ddp:
        anima_ddp.after_resume({operands}, model=dit)
        if visit.finished:
            accelerator.print("Completed Visit Plan and Component state verified.")
            accelerator.end_training()
            return
        window_finite = torch.ones((), dtype=torch.bool, device=accelerator.device)
        window_sum = torch.zeros((), dtype=torch.float64, device=accelerator.device)
        logged_total, logged_count = 0.0, 0

''' + anchor, "Anima DDP restored ownership")

    # Observe the objective before DDP/accumulation compensation. Do not
    # average rank means or count a padding forward as a real sample.
    text = replace_once(
        text, "                loss = visit.loss(loss, batch)\n",
        '''                if component_ddp and batch["visit_valid"]:
                    window_sum.add_(loss.detach().sum(dtype=torch.float64))
                loss = visit.loss(loss, batch)
''', "Anima DDP local metric",
    )
    text = replace_once(
        text, "            current_loss = loss.detach().item()\n",
        '''            if component_ddp:
                if not accelerator.sync_gradients:
                    continue
                torch.distributed.all_reduce(window_sum)
                window_count = visit.schedule.window(batch["visit_batch"])[2]
                window_value = window_sum.item()
                window_sum.zero_()
                current_loss = window_value / window_count
                logged_total += window_value
                logged_count += window_count
            else:
                current_loss = loss.detach().item()
''', "Anima DDP global metric",
    )
    # A short final window contributes only its real samples to the
    # running average. As upstream, this log covers the current invocation.
    text = replace_once(
        text, "            loss_recorder.add(epoch=epoch, step=step, loss=current_loss)\n",
        "            loss_recorder.add(epoch=epoch, step=global_step if component_ddp else step, loss=current_loss)\n",
        "Anima DDP successful update index",
    )
    text = replace_once(
        text, "            avr_loss: float = loss_recorder.moving_average\n",
        "            avr_loss: float = logged_total / logged_count if component_ddp else loss_recorder.moving_average\n",
        "Anima DDP weighted running metric",
    )
    text = replace_once(
        text, '            logs = {"loss/epoch": loss_recorder.moving_average, "epoch": epoch + 1}\n',
        '''            epoch_loss = logged_total / logged_count if component_ddp else loss_recorder.moving_average
            logs = {"loss/epoch": epoch_loss, "epoch": epoch + 1}
''', "Anima DDP weighted epoch metric",
    )
    # Preserve upstream NaN recovery for legacy jobs. Here an invalid input
    # or microbatch must abort the entire window before any child can step.
    for name in ("latents", "noisy_model_input"):
        text = replace_once(text, f"if torch.any(torch.isnan({name})):",
                            f"if not component_ddp and torch.any(torch.isnan({name})):",
                            f"Anima DDP finite {name}")
    text = replace_once(
        text, "                if not args.fused_backward_pass:\n",
        f'''                if component_ddp:
                    window_finite.logical_and_(torch.isfinite(loss.detach()))
                    if accelerator.sync_gradients:
                        checked_loss = torch.where(window_finite, loss.detach(), float("nan"))
                        anima_ddp.step({operands}, checked_loss)
                        window_finite.fill_(True)
                elif not args.fused_backward_pass:
''', "Anima DDP window update",
    )
    wrap("save step model", "                    if accelerator.is_main_process:\n                        anima_train_utils.save_anima",
         "                    if args.save_state:\n")
    wrap("save epoch model", "            if accelerator.is_main_process:\n                anima_train_utils.save_anima",
         "\n\n")
    return text


def patch_anima_train(text: str) -> str:
    text = replace_once(text, "def train(args):\n", _HELPERS, "Anima Visit Plan data helpers")
    preflight = "    validate_visit_args(args)\n"
    # TOML can create attributes absent from the staged parser. Reject mismatched
    # trees instead of silently dropping a requested training feature.
    for field, marker in (
        ("train_qwen3_text_encoder", "save_qwen3_mode_hook"),
        ("parameter_policy_config", "preflight_component_runtime_booleans"),
    ):
        if marker not in text:
            preflight += f'''    if getattr(args, "{field}", None):
        raise ValueError("{field} requires a matching runtime. Launch with python -m tools.anima_visit_plan.")
'''
    anchor = "    args_util.verify_training_args(args)\n"
    text = replace_once(text, anchor, preflight + anchor, "Anima Visit Plan preflight")
    text = replace_once(
        text,
        "    parser = argparse.ArgumentParser()\n",
        '''    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--visit_plan_config", help="DTS Visit Plan manifest (plan.json)")
    parser.add_argument(
        "--visit_latent_cache_dir",
        help="Shared Visit Plan latent cache directory. Requires --visit_plan_config and --cache_latents_to_disk.",
    )
    parser.add_argument("--anima_text_encoder_cache_mode", choices=("off",), default="off")
''',
        "Anima Visit Plan parser",
    )
    text = replace_once(
        text,
        "    return parser\n",
        "    parser.set_defaults(max_train_steps=None)  # default to one complete plan\n    return parser\n",
        "Anima Visit Plan budget",
    )
    anchor = "    args = args_util.read_config_from_file(args, parser)\n"
    text = replace_once(text, anchor, '''    if args.output_config:
        if not args.config_file:
            parser.error("--output_config requires --config_file")
        validate_visit_args(args)
''' + anchor, "Anima Visit Plan CLI export")
    text = _replace_section(text, "    # prepare dataset\n", "    # prepare accelerator\n", _DATASET)
    anchor = "    accelerator = accelerator_setup.prepare_accelerator(args)\n"
    text = replace_once(text, anchor, anchor + '''    visit.verify_ranks(accelerator)
    if visit.finished:
        accelerator.print("Visit Plan has no remaining batches.")
        accelerator.end_training()
        return
''', "Anima Visit Plan distributed identity")
    if "legacy_admission.after_normalization(" in text:
        # The session independently fingerprints all effective arguments before
        # applying a policy. Bind the final snapshot once the plan has resolved
        # its step budget, still before any tokenizer, model or cache loading.
        bind_snapshot = '''    if parameter_policy_requested:
        admission_snapshot = legacy_admission.after_normalization(
            args, initial_snapshot, admission_intent,
        )

'''
        text = replace_once(text, bind_snapshot, "", "Anima Component snapshot location")
        anchor = "    visit = build_visit_runtime(args)\n"
        text = replace_once(text, anchor, anchor + bind_snapshot, "Anima effective Visit Plan snapshot")
    for stale in (
        "from multiprocessing import Value\n",
        "    use_dreambooth_method = args.in_json is None\n",
        "        current_epoch.value = epoch + 1\n",
        "            current_step.value = global_step\n",
    ):
        text = replace_once(text, stale, "", "Anima Visit Plan removed collator dependency")
    text = _replace_section(
        text,
        "    t5_tokenizer = anima_utils.load_t5_tokenizer(args.t5_tokenizer_path)\n",
        "    strategy_base.TokenizeStrategy.set_strategy(tokenize_strategy)\n",
        "    tokenize_strategy = build_visit_tokenizer(args, qwen3_tokenizer)\n",
    )
    text = _replace_section(
        text,
        "    # Cache text encoder outputs\n",
        "    # Load VAE and cache latents\n",
        "    sample_prompts_te_outputs = None\n\n",
    )
    text = _replace_section(
        text,
        '                text_encoder_outputs_list = batch.get("text_encoder_outputs_list", None)\n',
        '                    # Encode on-the-fly\n',
        '''                if batch.get("text_encoder_outputs_list") is not None:
                    raise ValueError("Visit Plan does not accept cached text encoder outputs.")
                else:
''',
    )
    text = _replace_section(
        text,
        "    # prepare dataloader\n",
        "    # lr scheduler\n",
        '''    train_dataloader = create_visit_dataloader(visit, accelerator)
    train_dataset_group.set_max_train_steps(args.max_train_steps)

''',
    )
    # The plan already partitions batches. Prepare only the model, optimizer and
    # scheduler. Keep scheduler units in global updates, including integer warmup.
    text = replace_once(
        text,
        "optimizer_util.get_scheduler_fix(args, optimizer, accelerator.num_processes)",
        "optimizer_util.get_scheduler_fix(args, optimizer, 1)",
        "Anima Visit Plan scheduler",
    )
    if "make_legacy_scheduler_factory(" in text:
        text = replace_once(text, "num_processes=accelerator.num_processes,", "num_processes=1,",
                            "Anima Visit Plan Component scheduler")
    text = _replace_section(
        text, "    if args.deepspeed:\n        ds_model =", "    else:\n        if train_dit:\n            dit = accelerator.prepare(",
        '''    if args.deepspeed:
        raise ValueError("Visit Plan does not support deepspeed.")
''',
    )
    text = replace_once(
        text,
        "        optimizer, train_dataloader, lr_scheduler = accelerator.prepare(optimizer, train_dataloader, lr_scheduler)\n",
        '''        optimizer, lr_scheduler = accelerator.prepare(optimizer, lr_scheduler)
        lr_scheduler.split_batches = True
        if train_dit:
            training_models[0] = dit  # wrapped model for DDP no_sync
''',
        "Anima Visit Plan Accelerate preparation",
    )
    text = _replace_section(
        text,
        "    num_update_steps_per_epoch = math.ceil(",
        "    if (args.save_n_epoch_ratio is not None)",
        "    num_train_epochs = 1  # one epoch contains all cycles\n",
    )
    text = replace_once(text, "{len(train_dataloader)}", "{visit.total_batches}", "Anima total batches")
    text = replace_once(text, "    global_step = 0\n", "    global_step = visit.global_step\n    progress_bar.update(global_step)\n",
                        "Anima Visit Plan restore")
    text = replace_once(text, "accelerator.log({}, step=0)", "accelerator.log({}, step=global_step)",
                        "Anima Visit Plan tracker restore")
    text = replace_once(text, "with accelerator.accumulate(*training_models):",
                        "with visit.accumulate(accelerator, batch, *training_models):", "Anima Visit Plan accumulation")
    text = replace_once(
        text,
        '''                    loss = loss * weighting

                loss_weights = batch["loss_weights"]
                loss = loss * loss_weights
                loss = loss.mean()
''',
        '''                    # Sigmas have singleton spatial dimensions. Each
                    # weighting belongs to exactly one visit in this batch.
                    loss = loss * weighting.reshape(-1)

                loss = visit.loss(loss, batch)
''',
        "Anima Visit Plan loss",
    )
    text = replace_once(
        text,
        '''                progress_bar.update(1)
                global_step += 1
''',
        '''                previous_step = global_step
                global_step = visit.commit(batch, accelerator)
                if global_step == previous_step:  # AMP overflow consumed the window
                    continue
                progress_bar.update(1)
''',
        "Anima Visit Plan committed window",
    )
    # Keep model and Qwen sidecar writes on rank zero. Every rank must save
    # Accelerate's RNG state, before the process group is torn down.
    text = replace_once(
        text,
        "                        )\n                optimizer_train_fn()\n",
        '''                        )
                    if args.save_state:
                        checkpoint_io.save_and_remove_state_stepwise(args, accelerator, global_step, visit)
                optimizer_train_fn()
''',
        "Anima Visit Plan step save",
    )
    anchor = "        if args.save_every_n_epochs is not None:\n"
    text = replace_once(
        text, anchor,
        anchor + '''            if args.save_state and (epoch + 1) % args.save_every_n_epochs == 0:
                checkpoint_io.save_and_remove_state_on_epoch_end(args, accelerator, epoch + 1, visit)
''',
        "Anima Visit Plan epoch save",
    )
    text = replace_once(
        text,
        '''    accelerator.end_training()
    optimizer_eval_fn()

    if args.save_state or args.save_state_on_train_end:
        checkpoint_io.save_state_on_train_end(args, accelerator)
''',
        '''    optimizer_eval_fn()
    if args.save_state or args.save_state_on_train_end:
        checkpoint_io.save_state_on_train_end(args, accelerator, visit)
    accelerator.end_training()
''',
        "Anima Visit Plan final save",
    )
    return _component_ddp(text) if "make_legacy_scheduler_factory(" in text else text


def patch_checkpoint_io(text: str) -> str:
    text = _replace_section(
        text, "    if args.save_state:\n", "def save_and_remove_state_on_epoch_end(",
        "    # Visit Plan publishes training state from all ranks in the trainer.\n\n\n",
    )
    for signature in (
        "save_and_remove_state_on_epoch_end(args: argparse.Namespace, accelerator, epoch_no)",
        "save_and_remove_state_stepwise(args: argparse.Namespace, accelerator, step_no)",
        "save_state_on_train_end(args: argparse.Namespace, accelerator)",
    ):
        text = replace_once(text, "def " + signature, "def " + signature[:-1] + ", visit)", "Visit Plan state helper")
    anchor = "    accelerator.save_state(state_dir)\n"
    if text.count(anchor) != 3:
        raise RuntimeError("Anima Visit Plan: expected epoch, step and final state writers")
    return text.replace(anchor, '''    visit.save_state(accelerator, state_dir)
    if not accelerator.is_main_process:
        return
''')


def patch_args(text: str) -> str:
    text = replace_once(
        text, 'with open(config_path, "w") as f:', 'with open(config_path, "w", encoding="utf-8") as f:',
        "Anima Visit Plan UTF-8 TOML export",
    )
    anchor = "    config_args = argparse.Namespace(**ignore_nesting_dict)\n"
    text = replace_once(text, anchor, '''    if not hasattr(args, "visit_plan_config") and (
        "visit_plan_config" in ignore_nesting_dict or "visit_latent_cache_dir" in ignore_nesting_dict
        or ignore_nesting_dict.get("dataset_source") == "visit_plan"
    ):
        raise ValueError("visit_plan_config requires the Anima full Visit Plan trainer.")
''' + anchor, "Anima Visit Plan unsupported TOML guard")
    anchor = '        "train_data_dir",\n'
    if text.count(anchor) != 2:
        raise RuntimeError("Anima Visit Plan: expected both logging path filters")
    return text.replace(anchor, anchor + '        "visit_plan_config",\n        "visit_latent_cache_dir",\n')


_VISIT_FLIP = '''            flipped = getattr(image_info, "visit_flip", None)
            if flipped is None:
                flipped = subset.flip_aug and random.random() < 0.5
'''


def patch_dataset(text: str) -> str:
    # Select the native image, latent and mask together before any crop metadata
    # is assembled. Directory training uses the unmodified pinned source.
    anchor = "            flipped = subset.flip_aug and random.random() < 0.5  # not flipped or flipped with 50% chance\n"
    return replace_once(text, anchor, _VISIT_FLIP, "Anima Visit Plan per-visit flip")


def patch_files(root: Path) -> dict[Path, str]:
    patchers = {
        root / "anima_train.py": patch_anima_train,
        root / "library/checkpoint_io.py": patch_checkpoint_io,
        root / "library/args.py": patch_args,
        root / "library/dataset.py": patch_dataset,
    }
    return {path: patch(path.read_text(encoding="utf-8-sig")) for path, patch in patchers.items()}


def has_capability(root: Path) -> bool:
    required = {
        "anima_train.py": (
            "--visit_plan_config", "--visit_latent_cache_dir", "validate_visit_args(args)", "visit = build_visit_runtime(args)",
            "build_visit_tokenizer(args, qwen3_tokenizer)",
            "visit.verify_ranks(accelerator)", "visit.dataloader(accelerator)", "visit.accumulate(", "visit.loss(loss, batch)",
            "global_step = visit.commit(batch, accelerator)", "save_state_on_train_end(args, accelerator, visit)",
        ),
        "library/checkpoint_io.py": ("visit.save_state(accelerator, state_dir)",),
        "library/args.py": ('"visit_plan_config"', '"visit_latent_cache_dir"'),
        "library/dataset.py": (_VISIT_FLIP,),
    }
    for filename, markers in required.items():
        path = root / filename
        if not path.is_file():
            return False
        source = path.read_text(encoding="utf-8", errors="ignore")
        if any(marker not in source for marker in markers):
            return False
        if filename == "library/checkpoint_io.py" and source.count("visit.save_state(accelerator, state_dir)") != 3:
            return False
    return True
