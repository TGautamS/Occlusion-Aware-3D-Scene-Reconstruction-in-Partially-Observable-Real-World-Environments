#!/usr/bin/env python3
"""Extract averaged ScanNet20 probabilities from a frozen PTv3+PPT model.

This is a separate inference entry point. It does not change Pointcept source files
or any earlier prediction directory. It mirrors Pointcept's fragment/TTA logic but
saves the full per-vertex probability vector instead of only argmax labels.

Environment variables set by run_extract_probabilities.sh:
  PTV3_PROB_ROOT   destination root
  PTV3_PROB_SPLIT  train, val, or heldout
  PTV3_PROB_FORCE  1 to overwrite existing probability files

Important: PTv3/spconv inference is intentionally run in float32 here. Pointcept's
released semantic tester also calls the model outside autocast. Enabling AMP around
spconv can cause ConvTunerSimple to fail with "can't find suitable algorithm for
0" on some CUDA/spconv builds, even when the same model works in normal Pointcept
inference. Probabilities are converted to float16 only after successful inference
for compact storage.
"""

from __future__ import annotations

import json
import os
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from pointcept.datasets import build_dataset, collate_fn
from pointcept.engines.defaults import (
    default_argument_parser,
    default_config_parser,
    default_setup,
)
from pointcept.engines.launch import launch
from pointcept.models import build_model
from pointcept.utils.logger import get_root_logger


def identity_collate(batch):
    return batch


def load_model(cfg):
    logger = get_root_logger()
    model = build_model(cfg.model).cuda().float()
    checkpoint_path = Path(cfg.weight)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    weight = OrderedDict()
    for key, value in checkpoint["state_dict"].items():
        clean_key = key[7:] if key.startswith("module.") else key
        weight[clean_key] = value.float() if torch.is_floating_point(value) else value
    model.load_state_dict(weight, strict=True)
    model.eval()
    logger.info(
        f"Loaded checkpoint {checkpoint_path} at epoch {checkpoint.get('epoch', 'unknown')}"
    )
    logger.info("Model inference precision: float32 (AMP disabled for spconv stability)")
    return model, checkpoint


def tensor_to_cuda(input_dict):
    for key, value in list(input_dict.items()):
        if isinstance(value, torch.Tensor):
            value = value.cuda(non_blocking=True)
            # Keep geometric indices/integer tensors untouched while ensuring all
            # floating input features use the same float32 precision as spconv.
            if torch.is_floating_point(value):
                value = value.float()
            input_dict[key] = value
    return input_dict


def size_of_segment(segment) -> int:
    if isinstance(segment, torch.Tensor):
        return int(segment.numel())
    return int(np.asarray(segment).size)


def fragment_diagnostics(input_dict) -> dict:
    diagnostics = {}
    for key in ("coord", "grid_coord", "feat", "index", "offset"):
        value = input_dict.get(key)
        if isinstance(value, torch.Tensor):
            diagnostics[key] = {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "device": str(value.device),
            }
            if value.numel() and key in {"grid_coord", "index", "offset"}:
                diagnostics[key]["min"] = int(value.min().item())
                diagnostics[key]["max"] = int(value.max().item())
    return diagnostics


def main_worker(cfg):
    cfg = default_setup(cfg)
    logger = get_root_logger(
        log_file=os.path.join(cfg.save_path, "probability_extraction.log"),
        file_mode="w",
    )

    destination_root = Path(
        os.environ.get("PTV3_PROB_ROOT", "outputs/ptv3_5class/probabilities")
    ).resolve()
    destination_split = os.environ.get("PTV3_PROB_SPLIT", "val")
    force = os.environ.get("PTV3_PROB_FORCE", "0") == "1"
    output_dir = destination_root / destination_split
    output_dir.mkdir(parents=True, exist_ok=True)

    # Match the successful released Pointcept tester: no autocast around PTv3 or
    # spconv. TF32 may still be used internally where supported, without changing
    # tensor dtype to float16.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model, checkpoint = load_model(cfg)
    dataset = build_dataset(cfg.data.test)
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=cfg.num_worker_per_gpu,
        pin_memory=True,
        collate_fn=identity_collate,
        persistent_workers=cfg.num_worker_per_gpu > 0,
    )

    logger.info("=" * 80)
    logger.info("Frozen PTv3 probability extraction")
    logger.info(f"Dataset scenes: {len(dataset)}")
    logger.info(f"Input data root: {cfg.data.test.data_root}")
    logger.info(f"Input split: {cfg.data.test.split}")
    logger.info(f"Destination: {output_dir}")
    logger.info(f"Classes: {cfg.data.num_classes}")
    logger.info("AMP/autocast: disabled")
    logger.info("=" * 80)

    summary = {}
    for scene_index, batch in enumerate(loader):
        started = time.time()
        data_dict = batch[0]
        fragment_list = data_dict.pop("fragment_list")
        segment = data_dict.pop("segment")
        scene_name = str(data_dict.pop("name"))
        n_vertices = size_of_segment(segment)

        probability_path = output_dir / f"{scene_name}_prob20.npy"
        prediction_path = output_dir / f"{scene_name}_pred20.npy"
        metadata_path = output_dir / f"{scene_name}_meta.json"
        if probability_path.exists() and not force:
            probabilities = np.load(probability_path, mmap_mode="r")
            logger.info(
                f"{scene_index + 1}/{len(loader)} {scene_name}: existing "
                f"probabilities {probabilities.shape}; skipped"
            )
            summary[scene_name] = {
                "status": "existing",
                "probability_file": str(probability_path),
                "shape": list(probabilities.shape),
            }
            continue

        if n_vertices <= 0:
            raise RuntimeError(f"{scene_name}: source scene contains zero vertices")
        if not fragment_list:
            raise RuntimeError(f"{scene_name}: Pointcept produced zero test fragments")

        probability_sum = torch.zeros(
            (n_vertices, int(cfg.data.num_classes)),
            dtype=torch.float32,
            device="cuda",
        )
        vote_count = torch.zeros((n_vertices, 1), dtype=torch.float32, device="cuda")

        for fragment_index, fragment in enumerate(fragment_list):
            input_dict = collate_fn([fragment])
            input_dict = tensor_to_cuda(input_dict)
            index = input_dict["index"].long()

            if index.numel() == 0:
                logger.warning(
                    f"{scene_name}: fragment {fragment_index + 1}/"
                    f"{len(fragment_list)} has zero points and was skipped"
                )
                continue
            if "feat" in input_dict and input_dict["feat"].shape[0] == 0:
                logger.warning(
                    f"{scene_name}: fragment {fragment_index + 1}/"
                    f"{len(fragment_list)} has empty features and was skipped"
                )
                continue

            try:
                with torch.inference_mode():
                    # Deliberately no torch.cuda.amp.autocast here. The released
                    # Pointcept SemSegTester also runs this call in normal precision.
                    logits = model(input_dict)["seg_logits"]
                    probabilities_part = F.softmax(logits.float(), dim=-1)
            except RuntimeError as error:
                message = str(error)
                if "can't find suitable algorithm for 0" in message or "ConvTunerSimple" in message:
                    diagnostics = fragment_diagnostics(input_dict)
                    logger.error(
                        f"spconv failed for {scene_name}, fragment "
                        f"{fragment_index + 1}/{len(fragment_list)}. "
                        f"Diagnostics: {json.dumps(diagnostics)}"
                    )
                    raise RuntimeError(
                        "spconv ConvTuner failed during full-precision inference. "
                        "The fragment diagnostics were written to "
                        f"{Path(cfg.save_path) / 'probability_extraction.log'}. "
                        "Verify the fragment is non-empty and rerun in a fresh process."
                    ) from error
                raise

            probability_sum.index_add_(0, index, probabilities_part)
            vote_count.index_add_(
                0,
                index,
                torch.ones((len(index), 1), dtype=torch.float32, device="cuda"),
            )
            if cfg.empty_cache:
                torch.cuda.empty_cache()

            logger.info(
                f"{scene_index + 1}/{len(loader)} {scene_name}: "
                f"fragment {fragment_index + 1}/{len(fragment_list)} "
                f"points={len(index):,}"
            )

        missing = vote_count[:, 0] == 0
        if bool(missing.any()):
            raise RuntimeError(
                f"{scene_name}: {int(missing.sum())} vertices received no PTv3 vote"
            )

        probabilities = probability_sum / vote_count
        probabilities = probabilities / probabilities.sum(dim=1, keepdim=True).clamp_min(1e-12)

        if "origin_segment" in data_dict:
            if "inverse" not in data_dict:
                raise KeyError(f"{scene_name}: origin_segment exists without inverse")
            inverse = data_dict["inverse"]
            if not isinstance(inverse, torch.Tensor):
                inverse = torch.as_tensor(inverse, dtype=torch.long, device="cuda")
            else:
                inverse = inverse.long().cuda()
            probabilities = probabilities[inverse]

        probabilities_np = probabilities.cpu().numpy().astype(np.float16)
        prediction_np = probabilities_np.argmax(axis=1).astype(np.uint8)
        np.save(probability_path, probabilities_np)
        np.save(prediction_path, prediction_np)

        elapsed = time.time() - started
        metadata = {
            "scene": scene_name,
            "n_vertices": int(len(probabilities_np)),
            "n_classes": int(probabilities_np.shape[1]),
            "n_fragments": int(len(fragment_list)),
            "probability_dtype": str(probabilities_np.dtype),
            "inference_dtype": "float32",
            "autocast_enabled": False,
            "mean_votes": float(vote_count.mean().item()),
            "min_votes": float(vote_count.min().item()),
            "max_votes": float(vote_count.max().item()),
            "checkpoint": str(cfg.weight),
            "checkpoint_epoch": checkpoint.get("epoch"),
            "elapsed_seconds": float(elapsed),
            "probability_file": str(probability_path),
            "prediction_file": str(prediction_path),
        }
        metadata_path.write_text(json.dumps(metadata, indent=2))
        summary[scene_name] = metadata
        logger.info(
            f"{scene_index + 1}/{len(loader)} {scene_name}: saved "
            f"{probabilities_np.shape} in {elapsed:.1f}s"
        )

    summary_path = destination_root / f"{destination_split}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    logger.info(f"Probability summary: {summary_path}")


def main():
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
    main()
