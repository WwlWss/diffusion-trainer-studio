"""Adapter for native Anima and stable SDXL BaseDataset and Accelerate training loops."""
from __future__ import annotations

import contextlib
from copy import copy
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
import uuid

import torch

from .visit_plan import VisitPlan, VisitSchedule, validate_config, fingerprint, _require
from .visit_latent_cache import FORMAT, LatentStore, cache_root, encoder_identity, encoder_identities, latent_key

STATE_FILE = "dts_visit_progress.json"
SDXL_CACHED = "per-image-v1"
SDXL_ONLINE = "online-v1"
FLIP_POLICIES = {"anima-finetune": "anima-flip-v1", "sdxl-finetune": "sdxl-flip-v1"}


def _sdxl_sampling(backend, config):
    if backend == "sdxl-finetune":
        return SDXL_CACHED if config.get("cache_latents_to_disk") or config.get("cache_latents") else SDXL_ONLINE
    return None


def _verbatim(subset, caption):
    return caption


def _first(items):
    return items[0]


class VisitDataset(torch.utils.data.Dataset):
    """Project a batch into a *private* native dataset view. Never edit a shared caption."""

    def __init__(self, schedule, rank, args, backend, module, tokenizers):
        self.schedule = schedule
        self.rank = rank
        self.plan = schedule.plan
        self.num_train_images = len(self.plan)
        self.num_reg_images = 0
        self.batch_size = schedule.batch
        self._info_type = module.ImageInfo
        self._anima = backend == "anima-finetune"
        self._latent_fn = None if self._anima else module.cache_batch_latents
        opts = dict(resolution=schedule.buckets.resolution, network_multiplier=1.0, debug_dataset=False)
        if self._anima:
            self.base = module.BaseDataset(**opts, train_inpainting=False,
                                           resize_interpolation=getattr(args, "resize_interpolation", None))
        else:
            self.base = module.BaseDataset(**opts, tokenizer=tokenizers, max_token_length=getattr(args, "max_token_length", None))
        self.subset = SimpleNamespace(custom_attributes={}, face_crop_aug_range=None,
                                      **{k: bool(getattr(args, k, False)) for k in
                                         ("flip_aug", "alpha_mask", "color_aug", "random_crop")})
        self.flip_policy = FLIP_POLICIES[backend] if self.subset.flip_aug else None
        self.base.subsets = [self.subset]
        self.base.batch_size = self.batch_size
        self.base.bucket_reso_steps = schedule.buckets.stride
        # Even the fixed-resolution case uses native crop & resize with a single target size.
        self.base.enable_bucket = True
        self.base.prior_loss_weight = 1.0
        self.base.process_caption = _verbatim
        self.memory = {}
        self.disk = None
        self.cache_dir = cache_root(vars(args))
        self.cache_to_disk = bool(getattr(args, "cache_latents_to_disk", False))
        self.cache_enabled = self.cache_to_disk or bool(getattr(args, "cache_latents", False))
        self.sdxl_sampling = _sdxl_sampling(backend, vars(args))
        self.encoder_id = None
        self.encoder_ids = {}
        self.backend = backend
        self.interpolation = getattr(args, "resize_interpolation", None)
        self.store = None
        self.start_batch = 0

    @property
    def datasets(self):
        return [self.base]

    def set_current_strategies(self):
        if self._anima:
            self.base.set_current_strategies()
            self.base.text_encoder_output_caching_strategy = None

    def verify_bucket_reso_steps(self, minimum):
        self.base.verify_bucket_reso_steps(minimum)

    def is_latent_cacheable(self):
        return self.base.is_latent_cacheable()

    def is_text_encoder_output_cacheable(self, *args, **kwargs):
        return False

    def set_max_train_steps(self, steps):
        self.base.set_max_train_steps(steps)

    def __len__(self):
        return self.schedule.stop

    def _info(self, index, visit):
        plan = self.plan
        key = (visit.root, visit.image)
        if key in self.memory:
            item = copy(self.memory[key])
            item.caption = visit.caption
            return item
        path = plan.locate(visit)
        info = self._info_type(str(index), 1, visit.caption, False, str(path))
        info.image_size = tuple(self.schedule.sizes[2*index:2*index+2])
        info.bucket_reso, info.resized_size = self.schedule.buckets.select(*info.image_size)
        info.resize_interpolation = getattr(self.base, "resize_interpolation", None)
        identity = self.encoder_ids.get(self.plan.variant(visit.root))
        if identity:
            digest = latent_key(identity, info, key, self.schedule.image_digest(index))
            if self.store:
                info.latents_npz = str(self.store.path_for(digest))
            if not self._anima:
                info.visit_latent_seed = int(digest[:16], 16) & ((1 << 63) - 1)
        return info

    def _rank_results(self, value):
        if self.schedule.world_size == 1:
            return [value]
        results = [None] * self.schedule.world_size
        torch.distributed.all_gather_object(results, value)
        return results

    def _cache_folder(self, identities):
        """Folder under the cache root; byte-identical to the old single identity for v1 plans.
        Mixed plans use the first resolved variant identity so a compatible v1 single-source disk
        cache is reused; per-file keys already include the per-asset resolved identity, so the
        two versions never collide inside the shared folder."""
        return identities[sorted(identities)[0]]

    def _cache(self, disk, limit, encode, model):
        _require(self.is_latent_cacheable(), "cache_latents incompatible with crop/color augmentation")
        _require(type(limit) is int and limit > 0, "vae_batch_size must be positive")
        identities = None
        if disk or not self._anima:
            error = None
            try:
                # Component DDP already bound the frozen VAE before warming.
                # Consume its result once so a new task cannot inherit it.
                identities = vars(self).pop("_bound_vae_ids", None) or encoder_identities(
                    model, self.backend, self.plan.variants, flip=self.subset.flip_aug,
                    alpha=self.subset.alpha_mask, interpolation=self.interpolation,
                )
                if not self._anima:
                    _require(not self.plan.mixed, "mixed Visit Plan is verified for anima-finetune only")
                    _require(self.sdxl_sampling == SDXL_CACHED and disk == self.cache_to_disk,
                             "SDXL latent cache mode differs from configuration")
                    _require(self.encoder_id in (None, identities[self.plan.source_variant]),
                             "SDXL latent encoder changed since checkpoint; restore the original VAE and settings "
                             "or load weights only to start a new run")
            except Exception as exc:
                error = f"rank {self.rank}: {exc}"
            results = self._rank_results((error, identities))
            errors = [msg for msg, _ in results if msg]
            _require(not errors, f"cannot verify latent encoder: {errors}")
            _require(len({fingerprint(key) for _, key in results}) == 1, "ranks disagree on latent encoder")
            self.encoder_ids = identities
            if not self._anima:
                self.encoder_id = identities[self.plan.source_variant]
        if disk:
            self.disk = self.cache_dir / FORMAT / self._cache_folder(identities)[:24]
            self.store = LatentStore(self.disk, self._anima, self.subset.flip_aug, self.subset.alpha_mask)

        self.cache_stats = dict(assets=0, hits=0, encoded=0, invalid=0)
        indices = enumerate(self.schedule.warm_indices(self.start_batch))
        if self.schedule.world_size == 1:
            self._warm(limit, encode, indices)
        else:
            # After a partial warm-up, one rank may have all hits while its
            # peer has many misses. Bound the skew and propagate failures
            # without waiting for the rest of a million-image plan.
            local_assets = (self.schedule.memory_assets(self.start_batch, self.rank)
                            if self._anima and not disk and self.schedule.details["component"] else None)
            while chunk := list(islice(indices, 128 * self.schedule.world_size)):
                error = None
                try:
                    # Filter *inside* a global chunk. Even an empty rank must
                    # participate in the same number of failure exchanges.
                    if local_assets is not None:
                        chunk = [(i, idx) for i, idx in chunk if local_assets[self.schedule.asset_slot(idx)]]
                    self._warm(limit, encode, chunk)
                except Exception as exc:
                    error = f"rank {self.rank}: {exc}"
                errors = [msg for msg in self._rank_results(error) if msg]
                _require(not errors, f"latent cache warm-up failed: {errors}")
        if disk:
            results = self._rank_results(self.cache_stats)
            self.cache_stats = {k: sum(stats[k] for stats in results) for k in self.cache_stats}
        if self.rank == 0:
            print("Visit Plan latent cache", "disk" if disk else "memory per rank", self.cache_stats, flush=True)

    def _warm(self, limit, encode, indices):
        # The complete schedule remains available for diagnostics, but only
        # remaining optimizer windows can consume images during this run.
        schedule, store = self.schedule, self.store
        stats = self.cache_stats
        pending = []

        def flush():
            if not pending:
                return
            work = []
            try:
                for idx, asset, info in pending:
                    if self.encoder_ids:
                        info.image = LatentStore.verified_image(info, schedule.image_digest(idx), self.subset.alpha_mask)
                    if store:
                        target = Path(info.latents_npz)
                        temp = store.temporary(target)
                        info.latents_npz = str(temp)
                        work.append((temp, target, info))
                encode([info for _, _, info in pending])
                if store:
                    for temp, target, info in work:
                        store.publish(temp, target, info)
                else:
                    for _, asset, info in pending:
                        info.caption = ""
                        info.image = None
                        self.memory[asset] = info
                stats["encoded"] += len(pending)
            except Exception as exc:
                ids = [self.plan[idx].id for idx, _, _ in pending]
                raise RuntimeError(f"Visit Plan: latent cache failed for {ids}: {exc}") from exc
            finally:
                for temp, _, _ in work:
                    temp.unlink(missing_ok=True)
            pending.clear()

        for number, idx in indices:
            if store and number % schedule.world_size != self.rank:
                continue
            visit = self.plan[idx]
            asset = visit.root, visit.image
            if stats["assets"] and stats["assets"] % 1000 == 0:
                print(f"Visit Plan cache rank {self.rank}", stats, flush=True)
            stats["assets"] += 1
            info = self._info(idx, visit)
            if store:
                path = Path(info.latents_npz)
                if store.hit(path):
                    stats["hits"] += 1
                    continue
                if path.exists():
                    stats["invalid"] += 1
            if pending and (len(pending) >= limit or pending[0][2].bucket_reso != info.bucket_reso):
                flush()
            pending.append((idx, asset, info))
        flush()

    def new_cache_latents(self, model, accelerator):
        self.set_current_strategies()
        strategy = self.base.latents_caching_strategy
        sub = self.subset
        self._cache(strategy.cache_to_disk, strategy.batch_size or 1,
                    lambda batch: strategy.cache_batch_latents(model, batch, sub.flip_aug, sub.alpha_mask, False), model)

    def cache_latents(self, vae, vae_batch_size=1, cache_to_disk=False, is_main_process=True):
        sub = self.subset
        self._cache(cache_to_disk, vae_batch_size,
                    lambda batch: self._latent_fn(vae, cache_to_disk, batch, sub.flip_aug, sub.alpha_mask, False), vae)

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        local = self.schedule.local(index, self.rank)
        # Only a completely empty rank needs a shape-compatible forward. It gets no ID or gradient.
        indices = local or [self.schedule.order[self.schedule.starts[index]]]
        return self.read(indices, batch_number=index, placeholder=not local)

    def read(self, indices, *, batch_number=None, placeholder=False):
        """Same native path used by diagnostics. Reading has no effect on the training cursor."""
        view = copy(self.base)
        visits = [self.plan[i] for i in indices]
        keys = list(range(len(visits)))
        view.image_data = {k: self._info(i, v) for k, i, v in zip(keys, indices, visits)}
        if self.flip_policy:
            # A new loader after resume has a different worker RNG position.
            # Pick a side per visit, not per worker or per cached image.
            for k, visit in zip(keys, visits):
                digest = fingerprint([self.flip_policy, self.schedule.seed, visit.id])
                view.image_data[k].visit_flip = int(digest[:2], 16) < 128
        view.image_to_subset = dict.fromkeys(keys, self.subset)
        view.bucket_manager = SimpleNamespace(buckets=[keys])
        view.buckets_indices = [SimpleNamespace(bucket_index=0, bucket_batch_size=len(keys), batch_index=0)]
        try:
            batch = view[0]
        except Exception as exc:
            raise RuntimeError(f"Visit Plan: error loading {[v.id for v in visits]}: {exc}") from exc
        _require(batch["captions"] == [v.caption for v in visits], "trainer changed the scheduled caption")
        if self.flip_policy:
            _require(batch.get("flippeds") == [view.image_data[k].visit_flip for k in keys],
                     "trainer did not honor the scheduled horizontal flip; refresh the Visit Plan runtime")
        batch["visit_ids"] = [None if placeholder else v.id for v in visits]
        batch["visit_batch"] = batch_number
        batch["visit_valid"] = 0 if placeholder else len(visits)
        if placeholder:
            batch["loss_weights"].zero_()
        return batch


def _state_inventory(folder):
    result = {}
    for path in folder.rglob("*"):
        if not path.is_file() or path.name == STATE_FILE:
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        result[path.relative_to(folder).as_posix()] = [path.stat().st_size, digest.hexdigest()]
    return result


class VisitRuntime:
    def __init__(self, args, backend, *, dataset_module, tokenizer=None):
        config = vars(args)
        validate_config(config, backend)
        # Reject incompatible augmentation or sampling before indexing a potentially huge plan.
        folder = Path(args.resume) if getattr(args, "resume", None) else None
        if folder is not None:
            policy = FLIP_POLICIES[backend] if config.get("flip_aug") else None
            saved = self._read_progress(folder, _sdxl_sampling(backend, config), policy)
        self.plan = VisitPlan(args.visit_plan_config)
        _require(not (self.plan.mixed and backend != "anima-finetune"),
                 "mixed Visit Plan is verified for anima-finetune only")
        self.world_size = int(os.environ.get("WORLD_SIZE", "1"))
        self.rank = int(os.environ.get("RANK", "0"))
        _require(self.world_size > 0 and 0 <= self.rank < self.world_size, "invalid world size/rank")
        self.schedule = VisitSchedule(self.plan, config, backend, world_size=self.world_size)
        self.dataset = VisitDataset(self.schedule, self.rank, args, backend, dataset_module, tokenizer)
        self.total_batches = self.schedule.stop
        args.max_train_steps = self.schedule.steps
        args.max_train_epochs = None
        self.workers = min(getattr(args, "max_data_loader_n_workers", 0) or 0, os.cpu_count() or 1)
        self.persistent = bool(getattr(args, "persistent_data_loader_workers", False) and self.workers)
        self.global_step = self.next_batch = self.consumed_windows = 0
        if folder is not None:
            self._restore(folder, saved)
        self.dataset.start_batch = self.next_batch
        self._observed = self.next_batch
        if self.rank == 0:
            print("Visit Plan (one traversal, all cycles)", self.plan.fingerprint,
                  self.schedule.budget(), "next batch", self.next_batch, flush=True)

    @property
    def finished(self):
        return self.next_batch == self.total_batches

    def verify_ranks(self, accelerator):
        _require((accelerator.num_processes, accelerator.process_index) == (self.world_size, self.rank),
                 "accelerator topology does not match plan")
        if self.world_size > 1:
            # Equal counts alone do not imply equal schedules. Check before caching,
            # before the first batch, and before publishing a distributed snapshot.
            identities = [None] * self.world_size
            # Ranks must agree on who warms the cache within a run. The next
            # run can switch memory/disk because both use identical sampling.
            torch.distributed.all_gather_object(identities, fingerprint([
                self.progress(), self.dataset.cache_to_disk, self.dataset.cache_enabled,
            ]))
            _require(len(set(identities)) == 1, "ranks disagree on plan, images, schedule or checkpoint progress")

    def dataloader(self, accelerator):
        self.verify_ranks(accelerator)
        _require(accelerator.gradient_accumulation_steps == self.schedule.accumulation, "accumulation mismatch")
        # Do not call accelerator.prepare on this already rank-local loader. A separate
        # generator prevents an extra iterator after resume consuming the training RNG.
        return torch.utils.data.DataLoader(
            self.dataset, batch_size=1, sampler=range(self.next_batch, self.total_batches),
            collate_fn=_first, num_workers=self.workers, persistent_workers=self.persistent,
            generator=torch.Generator().manual_seed(self.schedule.seed),
        )

    @contextlib.contextmanager
    def accumulate(self, accelerator, batch, *models):
        from accelerate.utils import send_to_device
        number = batch["visit_batch"]
        _require(number == self._observed, "batch order drift")
        _, end, _ = self.schedule.window(number)
        sync = number + 1 == end
        # The loader is intentionally not an Accelerate DataLoaderShard. Explicitly
        # synchronize partial windows at cycle boundaries as well as the last batch.
        accelerator.gradient_state._set_sync_gradients(sync)
        for k, v in list(batch.items()):
            if isinstance(v, torch.Tensor) or k == "input_ids_list":
                batch[k] = send_to_device(v, accelerator.device)
        with contextlib.ExitStack() as stack:
            if not sync:
                for model in models:
                    # DDP's static reducer needs backward hooks on the first
                    # microbatch. Average each microbatch in this mode, while
                    # Accelerate still gates optimizer steps on the window end.
                    if not getattr(model, "static_graph", False):
                        stack.enter_context(accelerator.no_sync(model))
            yield
        self._observed += 1

    def loss(self, per_sample, batch):
        _, _, valid = self.schedule.window(batch["visit_batch"])
        _require(per_sample.numel() == len(batch["visit_ids"]), "expected a per-example loss")
        # DDP averages ranks and Accelerate.backward divides by accumulation_steps.
        # Undo both factors before dividing by the actual count over the entire window.
        scale = self.world_size * self.schedule.accumulation / valid if batch["visit_valid"] else 0.0
        return per_sample.sum() * scale

    def commit(self, batch, accelerator):
        _, end, _ = self.schedule.window(batch["visit_batch"])
        _require(accelerator.sync_gradients and self._observed == end and end > self.next_batch, "unsafe commit boundary")
        self.next_batch = end
        self.consumed_windows += 1
        if not accelerator.optimizer_step_was_skipped:
            self.global_step += 1
        return self.global_step

    def progress(self):
        sch = self.schedule
        cycle = (self.plan[sch.order[sch.starts[self.next_batch]]].cycle if self.next_batch < len(sch) else None)
        state = dict(version=1, traversal=1, plan_fingerprint=self.plan.fingerprint,
                     schedule_fingerprint=sch.fingerprint, schedule=sch.details, cycle=cycle,
                     next_batch=self.next_batch, committed_visits=sch.starts[self.next_batch],
                     consumed_windows=self.consumed_windows, global_step=self.global_step,
                     remaining_visits=len(self.plan) - sch.starts[self.next_batch])
        if self.dataset.flip_policy:
            state["visit_flip_policy"] = self.dataset.flip_policy
        if self.dataset.sdxl_sampling:
            state["sdxl_latent_sampling"] = self.dataset.sdxl_sampling
            if self.dataset.sdxl_sampling == SDXL_CACHED:
                state["sdxl_latent_encoder"] = self.dataset.encoder_id
        return state

    @staticmethod
    def _read_progress(folder, sampling, flip_policy):
        progress = folder / STATE_FILE
        _require(progress.is_file(), f"missing {STATE_FILE}; load weights only to start a new run")
        data = json.loads(progress.read_text(encoding="utf-8"))
        checksum = data.pop("progress_sha256", None)
        _require(checksum == fingerprint(data), "checkpoint progress checksum mismatch")
        if sampling:
            # Old SDXL states did not distinguish sequential, per-image and
            # online sampling. Even a matching schedule cannot disambiguate.
            _require(data.get("sdxl_latent_sampling") == sampling,
                     "SDXL latent sampling scheme missing or changed; exact resume cannot be guaranteed. "
                     "Use the original trainer and cache settings or load weights only to start a new run")
            if sampling == SDXL_CACHED:
                encoder = data.get("sdxl_latent_encoder")
                _require(isinstance(encoder, str) and len(encoder) == 64 and all(c in "0123456789abcdef" for c in encoder),
                         "missing or invalid SDXL latent encoder identity")
        if flip_policy and sampling == SDXL_CACHED and "visit_flip_policy" not in data:
            # ad8af23 already selected SDXL cached views by visit ID. Normalize
            # that known format in memory only, after checking its checksum.
            data["visit_flip_policy"] = "sdxl-flip-v1"
        _require(data.get("visit_flip_policy") == flip_policy,
                 "horizontal flip policy missing or changed; exact resume cannot be guaranteed. "
                 "Use the original trainer and settings or load weights only to start a new run")
        return data

    def _restore(self, folder, data):
        # The trainer loads the VAE later. Check its identity in _cache before
        # accepting any disk hits or sampling the first remaining image.
        if self.dataset.sdxl_sampling == SDXL_CACHED:
            self.dataset.encoder_id = data["sdxl_latent_encoder"]
            self.dataset.encoder_ids = {self.plan.source_variant: data["sdxl_latent_encoder"]}
        _require(data.get("plan_fingerprint") == self.plan.fingerprint, "plan fingerprint changed")
        if data.get("schedule_fingerprint") != self.schedule.fingerprint:
            changed = [key for key, value in self.schedule.details.items()
                       if fingerprint(data.get("schedule", {}).get(key)) != fingerprint(value)]
            raise ValueError(f"Visit Plan: schedule changed: {', '.join(changed)}")
        inventory = data.pop("state_files", None)
        _require(inventory and inventory == _state_inventory(folder), "incomplete trainer state")
        self._check_saved_files(inventory)
        # Do not include a resume path in the next portable snapshot. Compare
        # the verified files independently of where each process found them.
        self.resume_inventory_sha256 = fingerprint(inventory)
        for key in ("consumed_windows", "global_step", "next_batch"):
            _require(type(data.get(key)) is int, f"invalid state field {key}")
            setattr(self, key, data[key])
        _require(0 <= self.global_step <= self.consumed_windows <= self.schedule.steps and
                 self.next_batch == (self.schedule.ends[self.consumed_windows - 1] if self.consumed_windows else 0),
                 "invalid update boundary")
        _require(fingerprint(data) == fingerprint(self.progress()), "inconsistent Visit Plan state")

    def _check_saved_files(self, inventory, accelerator=None):
        # A checksum of the files that happened to be written cannot detect a
        # missing writer. Even a finished resume needs a model and optimizer.
        from accelerate.utils import SAFE_MODEL_NAME, OPTIMIZER_NAME, SCHEDULER_NAME, SCALER_NAME

        for rank in range(self.world_size):
            name = f"random_states_{rank}.pkl"
            _require(name in inventory, f"missing RNG state for rank {rank}: {name}")
        if (self.world_size > 1 and self.schedule.details["component"]
                and self.schedule.details["backend"] == "anima-finetune"):
            from .parameter_policy_trainer import PARAMETER_POLICY_CHECKPOINT_MANIFEST
            for name in (PARAMETER_POLICY_CHECKPOINT_MANIFEST, f"{SCHEDULER_NAME}.bin"):
                _require(name in inventory, f"missing Anima Component state: {name}")
        for name, (size, _) in inventory.items():
            _require(size > 0, f"empty trainer state: {name}")

        # At save time also check every object registered with Accelerate.
        for objects, stem, extension, minimum in (
            ("_models", SAFE_MODEL_NAME, ".safetensors", 1),
            ("_optimizers", OPTIMIZER_NAME, ".bin", 1),
            ("_schedulers", SCHEDULER_NAME, ".bin", 0),
        ):
            for i in range(max(minimum, len(getattr(accelerator, objects, ())))):
                suffix = f"_{i}" if i else ""
                name = f"{stem}{suffix}{extension}"
                _require(name in inventory, f"missing trainer state: {name}")
        if getattr(accelerator, "scaler", None) is not None:
            _require(SCALER_NAME in inventory, f"missing trainer state: {SCALER_NAME}")

    def save_state(self, accelerator, state_dir):
        from accelerate.utils import broadcast_object_list
        self.verify_ranks(accelerator)
        _require(self.dataset.sdxl_sampling != SDXL_CACHED or self.dataset.encoder_id,
                 "missing SDXL latent encoder identity before saving state")
        path = Path(state_dir)
        tmp_name = [str(path.with_name("." + path.name + "-" + uuid.uuid4().hex)) if self.rank == 0 else None]
        if self.world_size > 1:
            broadcast_object_list(tmp_name, from_process=0)
        tmp = Path(tmp_name[0])
        # A barrier would strand other ranks if one writer raised an exception.
        # Exchange outcomes instead, before rank zero reads any files.
        error = None
        try:
            _require(self._observed == self.next_batch, "save deferred until the update boundary")
            _require(not path.exists(), f"refusing to overwrite existing state {path}")
            writer = accelerator
            if self.rank and getattr(accelerator, "scaler", None) is not None:
                # Accelerate 1.6 writes scaler.pt unconditionally. Suppress the
                # duplicate write on a shallow view, keeping the live AMP scaler
                # and all registered save hooks and per-rank RNG writers intact.
                writer = copy(accelerator)
                writer.scaler = None
            if hasattr(self, "component_config"):
                from .anima_ddp_state import save_rank_state
                save_rank_state(writer, tmp)
            else:
                writer.save_state(str(tmp))
        except Exception as exc:
            error = f"rank {self.rank}: {exc}"
        errors = [error] * self.world_size
        if self.world_size > 1:
            torch.distributed.all_gather_object(errors, error)
        status = [next((e for e in errors if e), None)]
        if self.rank == 0 and not status[0]:
            try:
                inventory = _state_inventory(tmp)
                self._check_saved_files(inventory, accelerator)
                state = dict(self.progress(), state_files=inventory)
                state["progress_sha256"] = fingerprint(state)
                (tmp / STATE_FILE).write_text(json.dumps(state, indent=2), encoding="utf-8")
                tmp.rename(path)
            except Exception as exc:
                status[0] = str(exc)
        if self.world_size > 1:
            broadcast_object_list(status, from_process=0)
        if self.rank == 0 and status[0] is not None:
            shutil.rmtree(tmp, ignore_errors=True)
        _require(status[0] is None, f"cannot publish complete state: {status[0]}")
