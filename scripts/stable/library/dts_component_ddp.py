"""Single DDP owner for the stock SDXL U-Net LoRA forward."""

import copy
import random

import torch


def ddp_scheduler_args(args, world_size):
    """Match single-GPU update counts despite Accelerate's per-rank scheduler ticks."""
    result = copy.copy(args)
    for field in ("lr_warmup_steps", "lr_decay_steps"):
        value = getattr(args, field)
        if value is not None:
            updates = int(value * args.max_train_steps) if isinstance(value, float) else value
            setattr(result, field, updates * world_size)
    return result


class ShardedBucketDataset(torch.utils.data.Dataset):
    """Apply shared epoch/step counters before fetching a rank's first item.

    The stock collator updates the epoch *after* fetching. An epoch change
    reshuffles bucket indices, so mixing the first item of the old permutation
    with the rest of the new one can repeat and omit samples on each worker.
    """

    def __init__(self, dataset, epoch, step, *, seed, rank):
        self.dataset = dataset
        self.epoch = epoch
        self.step = step
        self.seed = seed
        self.rank = rank
        self.last_epoch = None

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        epoch = self.epoch.value
        if epoch != self.last_epoch:
            self.dataset.set_current_epoch(epoch)
            # shuffle_buckets resets Python's RNG identically on all workers.
            # Split augmentation streams only after the common permutation.
            worker = torch.utils.data.get_worker_info()
            random.seed(f"{self.seed}:{epoch}:{self.rank}:{worker.id if worker else 0}")
            self.last_epoch = epoch
        self.dataset.set_current_step(self.step.value)
        return self.dataset[index]


def unpack_bucket(examples):
    # Each dataset entry is already a full image batch.
    return examples[0]


class AdapterForward(torch.nn.Module):
    """Run the frozen U-Net inside the reducer's forward/backward boundary.

    Stock LoRA patches the base layers' forward methods. Only the network
    registers the adapters, and the network itself has no training forward.
    Keep the base callable out of the module tree so DDP never broadcasts the
    frozen U-Net, and the original network remains the weight export root.
    """

    def __init__(self, unet, network):
        super().__init__()
        if any(p.requires_grad for p in unet.parameters()):
            raise ValueError("Component DDP requires a frozen base U-Net.")
        if not any(p.requires_grad for p in network.parameters()):
            raise ValueError("Component DDP requires trainable U-Net adapters.")
        if any(getattr(module, "module_dropout", None) for module in network.modules()):
            raise ValueError("Component DDP cannot skip adapters with module_dropout.")
        self.network = network
        self._call_unet = unet.__call__

    def forward(self, *args, **kwargs):
        return self._call_unet(*args, **kwargs)


def prepare_adapter_ddp(accelerator, unet, network, optimizer, train_dataloader, lr_scheduler):
    unet.to(accelerator.device)
    model, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        AdapterForward(unet, network), optimizer, train_dataloader, lr_scheduler
    )
    if not isinstance(model, torch.nn.parallel.DistributedDataParallel):
        raise RuntimeError("Component DDP requires Accelerate to wrap the adapter forward in DDP.")
    if accelerator.unwrap_model(model).network is not network:
        raise RuntimeError("Component DDP replaced the adapter network during preparation.")
    return model, optimizer, train_dataloader, lr_scheduler
