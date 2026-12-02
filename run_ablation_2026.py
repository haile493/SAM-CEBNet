"""
run_ablation_2026.py
Controlled progressive architectural ablation of SAM-CEBNet on the Hue City
benchmark under the Setting 2 (Direct Hue with pretrained backbones) protocol,
matching `outputs/single_image_9methods/sam_cebnet_resnet50`.
"""

import json
import os
import random
import time
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from ag_models import SAMCEBLoss, SAMCEBNet
from datasets.custom_datasets import SingleImageBuildingDataset, create_or_load_hue_splits
from run_pipeline import evaluate_or_infer, train_one_epoch


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def measure_cuda_latency_100(model: torch.nn.Module, device: torch.device, img_size: int = 256) -> float:
    model.eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    for _ in range(10):
        _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(100):
        _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return round(((time.perf_counter() - t0) * 1000.0) / 100.0, 2)


def run_ablation_config(
    key: str,
    label: str,
    use_sam: bool,
    use_cgfe_casc: bool,
    use_edge_branch: bool,
    output_root: str = "./outputs/ablation_2026",
    data_dir: str = "./dataset",
    img_size: int = 256,
    base_channels: int = 32,
    fpn_channels: int = 64,
    epochs: int = 20,
    batch_size: int = 2,
    lr: float = 1e-3,
    seed: int = 42,
) -> Dict[str, Any]:
    out_dir = os.path.join(output_root, key)
    metrics_path = os.path.join(out_dir, f"{key}_metrics.json")
    if os.path.isfile(metrics_path):
        print(f"[Ablation] Reusing cached metrics for {key}: {metrics_path}", flush=True)
        with open(metrics_path, "r", encoding="utf-8") as f:
            return json.load(f)["summary"]

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    create_or_load_hue_splits(data_dir, strategy="spatial_block")

    train_ds = SingleImageBuildingDataset(
        data_dir=data_dir,
        img_size=(img_size, img_size),
        augment=True,
        split="train",
        split_strategy="spatial_block",
    )
    val_ds = SingleImageBuildingDataset(
        data_dir=data_dir,
        img_size=(img_size, img_size),
        augment=False,
        split="val",
        split_strategy="spatial_block",
    )
    test_ds = SingleImageBuildingDataset(
        data_dir=data_dir,
        img_size=(img_size, img_size),
        augment=False,
        split="unseen_test",
        split_strategy="spatial_block",
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = SAMCEBNet(
        in_channels=3,
        num_classes=1,
        base_channels=base_channels,
        fpn_channels=fpn_channels,
        pretrained_backbone=True,
        pretrained_arch="resnet50",
        pretrained_sam=use_sam,
        sam_arch="sam2_hiera_tiny",
        sam_version="sam2",
        use_sam=use_sam,
        use_cgfe_casc=use_cgfe_casc,
        use_edge_branch=use_edge_branch,
    ).to(device)

    if use_sam and model.sam_adapter is not None:
        sam_enc_ids = {id(p) for p in model.sam_adapter.sam_encoder.parameters()}
        cnn_ids = {id(p) for p in model.cnn_backbone.parameters()}
        sam_enc_params = [p for p in model.sam_adapter.sam_encoder.parameters() if p.requires_grad]
        cnn_params = [p for p in model.cnn_backbone.parameters() if p.requires_grad]
        head_params = [
            p for p in model.parameters() if p.requires_grad and id(p) not in sam_enc_ids and id(p) not in cnn_ids
        ]
        optimizer = torch.optim.AdamW(
            [
                {"params": sam_enc_params, "lr": lr * 0.08},
                {"params": cnn_params, "lr": lr * 0.25},
                {"params": head_params, "lr": lr},
            ],
            weight_decay=1e-4,
        )
    else:
        cnn_ids = {id(p) for p in model.cnn_backbone.parameters()}
        cnn_params = [p for p in model.cnn_backbone.parameters() if p.requires_grad]
        head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in cnn_ids]
        optimizer = torch.optim.AdamW(
            [
                {"params": cnn_params, "lr": lr * 0.25},
                {"params": head_params, "lr": lr},
            ],
            weight_decay=1e-4,
        )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    os.makedirs(out_dir, exist_ok=True)
    best_ckpt = os.path.join(out_dir, f"{key}_best.pt")
    best_val_iou = -1.0
    val_stats_best: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []
    val_interval = max(1, epochs // 5)

    print("=" * 80, flush=True)
    print(f"[Ablation] Training {key}: {label}", flush=True)
    print(f"  use_sam={use_sam}, use_cgfe_casc={use_cgfe_casc}, use_edge_branch={use_edge_branch}", flush=True)
    print("=" * 80, flush=True)

    for ep in range(1, epochs + 1):
        tr_stats = train_one_epoch("sam_cebnet", model, train_loader, optimizer, device)
        scheduler.step()
        if ep == epochs or ep % val_interval == 0:
            val_cur = evaluate_or_infer("sam_cebnet", model, val_loader, val_ds, device, output_dir=None)
            cur_iou = val_cur.get("mean_iou", 0.0)
            if cur_iou >= best_val_iou:
                best_val_iou = cur_iou
                val_stats_best = val_cur
                model.save_checkpoint(best_ckpt, epoch=ep, metrics=val_cur)
            print(
                f"[{key} | Ep {ep:02d}/{epochs:02d}] loss={tr_stats['train_loss']:.4f} | "
                f"val_IoU={cur_iou*100:.2f}% | val_Dice={val_cur.get('mean_dice', 0)*100:.2f}% | "
                f"val_BF1={val_cur.get('boundary_f1', 0)*100:.2f}%",
                flush=True,
            )
        history.append({"epoch": ep, **tr_stats})

    model.load_checkpoint(best_ckpt, map_location=device)
    test_stats = evaluate_or_infer("sam_cebnet", model, test_loader, test_ds, device, output_dir=out_dir)
    lat_100 = measure_cuda_latency_100(model, device, img_size=img_size)
    test_stats["key"] = key
    test_stats["label"] = label
    test_stats["use_sam"] = use_sam
    test_stats["use_cgfe_casc"] = use_cgfe_casc
    test_stats["use_edge_branch"] = use_edge_branch
    test_stats["latency_100pass_bs1_ms"] = lat_100
    test_stats["val_metrics"] = val_stats_best

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({"summary": test_stats, "history": history}, f, indent=2)
    print(
        f"--> [{key}] TEST IoU={test_stats['mean_iou']*100:.2f}% | Dice={test_stats['mean_dice']*100:.2f}% | "
        f"B-F1={test_stats['boundary_f1']*100:.2f}% | Lat={test_stats['latency_ms_per_tile']:.2f}ms "
        f"(100-pass bs=1: {lat_100:.2f}ms) | Params={test_stats['params_m']:.2f}M",
        flush=True,
    )
    return test_stats


def main() -> None:
    output_root = "./outputs/ablation_2026"
    os.makedirs(output_root, exist_ok=True)

    c1 = run_ablation_config(
        key="base_resnet50",
        label="Baseline ResNet-50 (BiFPN + DSBR)",
        use_sam=False,
        use_cgfe_casc=False,
        use_edge_branch=False,
        output_root=output_root,
    )
    c2 = run_ablation_config(
        key="plus_sam2",
        label="+ SAM-2 Hiera Tiny Foundation",
        use_sam=True,
        use_cgfe_casc=False,
        use_edge_branch=False,
        output_root=output_root,
    )
    c3 = run_ablation_config(
        key="plus_cgfe_casc",
        label="+ Harris CGFE, CASC & LWCA",
        use_sam=True,
        use_cgfe_casc=True,
        use_edge_branch=False,
        output_root=output_root,
    )

    def load_certified(path: str, key: str, label: str, sam_type: str, use_sam: bool, use_cgfe: bool, use_edge: bool, two_stage: bool) -> Dict[str, Any]:
        with open(path, "r", encoding="utf-8") as f:
            s = json.load(f)["summary"]
        return {
            "key": key,
            "label": label,
            "foundation_type": sam_type,
            "use_sam": use_sam,
            "use_cgfe_casc": use_cgfe,
            "use_edge_branch": use_edge,
            "two_stage_whu": two_stage,
            "params_m": s["params_m"],
            "mean_iou": s["mean_iou"],
            "mean_dice": s["mean_dice"],
            "precision": s["precision"],
            "recall": s["recall"],
            "overall_accuracy": s["overall_accuracy"],
            "boundary_f1": s["boundary_f1"],
            "latency_ms_per_tile": s["latency_ms_per_tile"],
            "fps": s["fps"],
            "source_json": path,
        }

    summary = [
        {
            "key": c1["key"],
            "label": c1["label"],
            "foundation_type": "None (ResNet-50)",
            "use_sam": False,
            "use_cgfe_casc": False,
            "use_edge_branch": False,
            "two_stage_whu": False,
            "params_m": c1["params_m"],
            "mean_iou": c1["mean_iou"],
            "mean_dice": c1["mean_dice"],
            "precision": c1["precision"],
            "recall": c1["recall"],
            "overall_accuracy": c1["overall_accuracy"],
            "boundary_f1": c1["boundary_f1"],
            "latency_ms_per_tile": c1["latency_ms_per_tile"],
            "fps": c1["fps"],
            "source_json": f"{output_root}/base_resnet50/base_resnet50_metrics.json",
        },
        {
            "key": c2["key"],
            "label": c2["label"],
            "foundation_type": "SAM-2 Hiera Tiny",
            "use_sam": True,
            "use_cgfe_casc": False,
            "use_edge_branch": False,
            "two_stage_whu": False,
            "params_m": c2["params_m"],
            "mean_iou": c2["mean_iou"],
            "mean_dice": c2["mean_dice"],
            "precision": c2["precision"],
            "recall": c2["recall"],
            "overall_accuracy": c2["overall_accuracy"],
            "boundary_f1": c2["boundary_f1"],
            "latency_ms_per_tile": c2["latency_ms_per_tile"],
            "fps": c2["fps"],
            "source_json": f"{output_root}/plus_sam2/plus_sam2_metrics.json",
        },
        {
            "key": c3["key"],
            "label": c3["label"],
            "foundation_type": "SAM-2 Hiera Tiny",
            "use_sam": True,
            "use_cgfe_casc": True,
            "use_edge_branch": False,
            "two_stage_whu": False,
            "params_m": c3["params_m"],
            "mean_iou": c3["mean_iou"],
            "mean_dice": c3["mean_dice"],
            "precision": c3["precision"],
            "recall": c3["recall"],
            "overall_accuracy": c3["overall_accuracy"],
            "boundary_f1": c3["boundary_f1"],
            "latency_ms_per_tile": c3["latency_ms_per_tile"],
            "fps": c3["fps"],
            "source_json": f"{output_root}/plus_cgfe_casc/plus_cgfe_casc_metrics.json",
        },
        load_certified(
            "outputs/single_image_9methods/sam_cebnet_resnet50/sam_cebnet_metrics.json",
            "full_sam2_direct",
            "+ Sobel Edge Cross-Attn (Full SAM2-CEBNet)",
            "SAM-2 Hiera Tiny",
            True, True, True, False,
        ),
        load_certified(
            "outputs/single_image_9methods/sam_cebnet_resnet50_whu_pretrain/sam_cebnet_metrics.json",
            "full_sam2_2stage",
            "+ 2-Stage WHU->Hue Transfer (Full SAM2-CEBNet)",
            "SAM-2 Hiera Tiny",
            True, True, True, True,
        ),
        load_certified(
            "outputs/fair_comparison_2026/pretrained_direct_hue/sam3_cebnet/sam3_cebnet_metrics.json",
            "full_sam3_direct",
            "Full SAM3-CEBNet (Direct Hue)",
            "SAM-3 Perception",
            True, True, True, False,
        ),
        load_certified(
            "outputs/fair_comparison_2026/pretrained_whu_hue_2stage/sam3_cebnet/sam3_cebnet_metrics.json",
            "full_sam3_2stage",
            "Full SAM3-CEBNet (2-Stage WHU->Hue)",
            "SAM-3 Perception",
            True, True, True, True,
        ),
    ]

    summary_path = os.path.join(output_root, "ablation_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 100)
    print("COMPLETE ABLATION SUMMARY (Table 4)")
    print("=" * 100)
    for row in summary:
        print(
            f"{row['label']:<46} | {row['foundation_type']:<16} | "
            f"IoU={row['mean_iou']*100:5.2f}% | Dice={row['mean_dice']*100:5.2f}% | "
            f"B-F1={row['boundary_f1']*100:5.2f}% | Lat={row['latency_ms_per_tile']:5.2f} ms"
        )


if __name__ == "__main__":
    main()
