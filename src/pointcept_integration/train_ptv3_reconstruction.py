#!/usr/bin/env python3
"""Staged reconstruction-domain fine-tuning for Pointcept PTv3+PPT.

This entry point reuses Pointcept v1.5.1's native Trainer, hooks, evaluator, and
checkpoint format while adding controlled parameter freezing:

- head: train only parameters outside the PTv3 backbone
- decoder: train the PPT/head parameters plus the PTv3 decoder
- all: train every parameter that the original model marks trainable

The launcher copies the companion config into Pointcept's configs/scannet folder
and calls this script from the pointcept-v151 environment.

Pointcept v1.5.1 imports ``pointops`` unconditionally from its evaluator module,
even though the semantic evaluator only calls ``pointops.knn_query`` when
``origin_coord`` interpolation is requested. The reconstruction validation config
does not use that path, so this entry point installs a guarded stub when pointops
is unavailable. This avoids compiling an unused CUDA extension while still
failing clearly if interpolation is enabled later.
"""

from __future__ import annotations

import os
import sys
import types
from collections import defaultdict

import torch
import torch.nn as nn


def _install_optional_pointops_stub() -> bool:
    """Make Pointcept semantic hooks importable when pointops is not installed.

    Returns True when the real extension is available and False when a guarded
    stub was installed. The current reconstruction validation pipeline never
    supplies ``origin_coord``, so ``knn_query`` is not called.
    """

    try:
        __import__("pointops")
        return True
    except ModuleNotFoundError:
        module = types.ModuleType("pointops")

        def _missing_knn_query(*args, **kwargs):
            raise RuntimeError(
                "pointops.knn_query was requested, but pointops is not installed. "
                "The reconstruction fine-tuning config should not use "
                "origin_coord interpolation. Remove origin_coord from validation "
                "or install Pointcept's pointops extension."
            )

        module.knn_query = _missing_knn_query
        module.__dict__["__occ3d_stub__"] = True
        sys.modules["pointops"] = module
        return False


POINTOPS_AVAILABLE = _install_optional_pointops_stub()

from pointcept.engines.defaults import (  # noqa: E402
    create_ddp_model,
    default_argument_parser,
    default_config_parser,
    default_setup,
)
from pointcept.engines.launch import launch  # noqa: E402
from pointcept.engines.train import TRAINERS, Trainer  # noqa: E402
from pointcept.models import build_model  # noqa: E402


def strip_module_prefix(name: str) -> str:
    return name[7:] if name.startswith("module.") else name


def is_decoder_parameter(name: str) -> bool:
    """Return True for PTv3 decoder parameters across common naming layouts."""
    name = strip_module_prefix(name)
    return (
        name.startswith("backbone.dec.")
        or ".dec." in name
        or name.startswith("backbone.decoder.")
        or ".decoder." in name
        or name.startswith("backbone.up.")
        or ".up." in name
        or "unpool" in name.lower()
    )


@TRAINERS.register_module("ReconFreezeTrainer")
class ReconFreezeTrainer(Trainer):
    """Pointcept trainer with explicit PTv3 staged unfreezing."""

    def build_model(self):
        model = build_model(self.cfg.model)
        stage = str(self.cfg.recon_finetune_stage).lower()
        if stage not in {"head", "decoder", "all"}:
            raise ValueError(
                f"Unsupported recon_finetune_stage={stage!r}; "
                "choose head, decoder, or all"
            )

        selected_names: list[str] = []
        frozen_names: list[str] = []
        trainable_by_group = defaultdict(int)

        # Preserve parameters intentionally frozen by the model itself, such as
        # any frozen language encoder components.
        original_requires_grad = {
            name: parameter.requires_grad for name, parameter in model.named_parameters()
        }

        for name, parameter in model.named_parameters():
            originally_trainable = original_requires_grad[name]
            in_backbone = name.startswith("backbone.")

            if stage == "head":
                selected = not in_backbone
            elif stage == "decoder":
                selected = (not in_backbone) or is_decoder_parameter(name)
            else:
                selected = True

            parameter.requires_grad = bool(originally_trainable and selected)

            if parameter.requires_grad:
                selected_names.append(name)
                group = "backbone_decoder" if in_backbone else "head_or_ppt"
                trainable_by_group[group] += parameter.numel()
            else:
                frozen_names.append(name)

        if not selected_names:
            raise RuntimeError(
                f"Fine-tuning stage {stage!r} selected zero trainable parameters"
            )

        if stage == "decoder" and not any(
            is_decoder_parameter(name) for name in selected_names
        ):
            decoder_examples = [
                name for name, _ in model.named_parameters() if "dec" in name.lower()
            ][:30]
            raise RuntimeError(
                "Decoder stage did not match any PTv3 decoder parameters. "
                f"Names containing 'dec': {decoder_examples}"
            )

        if self.cfg.sync_bn:
            model = nn.SyncBatchNorm.convert_sync_batchnorm(model)

        total_parameters = sum(parameter.numel() for parameter in model.parameters())
        trainable_parameters = sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        )

        self.logger.info(f"Fine-tuning stage: {stage}")
        self.logger.info(f"Total parameters: {total_parameters:,}")
        self.logger.info(f"Trainable parameters: {trainable_parameters:,}")
        self.logger.info(
            f"Trainable fraction: {100.0 * trainable_parameters / total_parameters:.3f}%"
        )
        self.logger.info(
            "pointops status: "
            + ("real extension available" if POINTOPS_AVAILABLE else "guarded semantic-only stub")
        )
        for group, count in sorted(trainable_by_group.items()):
            self.logger.info(f"Trainable group {group}: {count:,}")
        self.logger.info("First trainable parameter names:")
        for name in selected_names[:40]:
            self.logger.info(f"  {name}")

        self._recon_stage = stage
        model = create_ddp_model(
            model.cuda(),
            broadcast_buffers=False,
            find_unused_parameters=self.cfg.find_unused_parameters,
        )
        return model

    def build_optimizer(self):
        optimizer_cfg = dict(self.cfg.optimizer)
        optimizer_type = optimizer_cfg.pop("type")
        base_lr = float(optimizer_cfg.pop("lr"))
        backbone_scale = float(self.cfg.recon_backbone_lr_scale)

        head_parameters = []
        backbone_parameters = []
        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue
            clean_name = strip_module_prefix(name)
            if clean_name.startswith("backbone."):
                backbone_parameters.append(parameter)
            else:
                head_parameters.append(parameter)

        parameter_groups = []
        max_lrs = []
        if head_parameters:
            parameter_groups.append(
                {
                    "params": head_parameters,
                    "lr": base_lr,
                    "name": "head_or_ppt",
                }
            )
            max_lrs.append(base_lr)
        if backbone_parameters:
            backbone_lr = base_lr * backbone_scale
            parameter_groups.append(
                {
                    "params": backbone_parameters,
                    "lr": backbone_lr,
                    "name": "backbone_decoder",
                }
            )
            max_lrs.append(backbone_lr)

        if not parameter_groups:
            raise RuntimeError("No trainable parameters were supplied to the optimizer")

        try:
            optimizer_class = getattr(torch.optim, optimizer_type)
        except AttributeError as exc:
            raise ValueError(f"Unsupported torch optimizer: {optimizer_type}") from exc

        optimizer = optimizer_class(parameter_groups, **optimizer_cfg)
        self._recon_max_lrs = max_lrs

        for group, max_lr in zip(parameter_groups, max_lrs):
            parameter_count = sum(p.numel() for p in group["params"])
            self.logger.info(
                f"Optimizer group {group['name']}: "
                f"params={parameter_count:,}, max_lr={max_lr:.3e}"
            )
        return optimizer

    def build_scheduler(self):
        total_steps = len(self.train_loader) * int(self.cfg.eval_epoch)
        if total_steps <= 0:
            raise RuntimeError(
                f"Invalid OneCycleLR total_steps={total_steps}; "
                "verify the training data loader and eval_epoch"
            )

        scheduler_cfg = dict(self.cfg.scheduler)
        scheduler_type = scheduler_cfg.pop("type")
        if scheduler_type != "OneCycleLR":
            raise ValueError(
                "ReconFreezeTrainer currently supports scheduler.type='OneCycleLR' only"
            )
        scheduler_cfg.pop("max_lr", None)
        scheduler_cfg.pop("total_steps", None)

        self.logger.info(
            f"OneCycleLR: total_steps={total_steps}, max_lrs={self._recon_max_lrs}"
        )
        return torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=self._recon_max_lrs,
            total_steps=total_steps,
            **scheduler_cfg,
        )

    def _set_frozen_norms_to_eval(self) -> None:
        if not bool(self.cfg.recon_freeze_norms):
            return
        norm_types = (
            nn.BatchNorm1d,
            nn.BatchNorm2d,
            nn.BatchNorm3d,
            nn.SyncBatchNorm,
        )
        frozen_count = 0
        for module in self.model.modules():
            if not isinstance(module, norm_types):
                continue
            local_parameters = list(module.parameters(recurse=False))
            if local_parameters and not any(
                parameter.requires_grad for parameter in local_parameters
            ):
                module.eval()
                frozen_count += 1
        if self.epoch == self.start_epoch:
            self.logger.info(
                f"Frozen BatchNorm modules held in eval mode: {frozen_count}"
            )

    def before_epoch(self):
        # Trainer.train() calls model.train() immediately before before_epoch().
        # Restore eval mode for frozen BatchNorm layers to avoid unstable running
        # statistics from batch size one.
        self._set_frozen_norms_to_eval()
        super().before_epoch()


def main_worker(cfg):
    cfg = default_setup(cfg)
    trainer = TRAINERS.build(dict(type=cfg.train.type, cfg=cfg))
    trainer.train()


def main() -> None:
    args = default_argument_parser().parse_args()
    cfg = default_config_parser(args.config_file, args.options)
    launch(
        main_worker,
        num_gpus_per_machine=args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        cfg=(cfg,),
    )


if __name__ == "__main__":
    # Keep Pointcept and project imports deterministic when launched externally.
    os.environ.setdefault("PYTHONHASHSEED", "42")
    main()
