"""Reconstruction-domain adaptation of PTv3+PPT on OCC3D exported meshes.

This optional config is copied into Pointcept's configs/scannet directory by
``run_ptv3_recon_finetune.sh``. Runtime paths, stages, epochs, learning rates,
and batch sizes are overridden by the launcher. The default data root is aligned
with the cleaned OCC3D 50-scene export:

    outputs/pointcept_ptv3_occ3d50/
"""

_base_ = ["semseg-pt-v3m1-1-ppt-extreme.py"]

weight = None
resume = False
evaluate = True
test_only = False
seed = 42
save_path = "exp/occ3d-ptv3-recon-ft"

num_worker = 2
batch_size = 1
batch_size_val = 1
batch_size_test = 1

epoch = 12
eval_epoch = 12
sync_bn = False
enable_amp = True
empty_cache = False
find_unused_parameters = True
mix_prob = 0.0

# Consumed by ReconFreezeTrainer in train_ptv3_reconstruction.py.
recon_finetune_stage = "head"
recon_backbone_lr_scale = 0.1
recon_freeze_norms = True

train = dict(type="ReconFreezeTrainer")

optimizer = dict(type="AdamW", lr=5e-4, weight_decay=1e-2)
scheduler = dict(
    type="OneCycleLR",
    pct_start=0.10,
    anneal_strategy="cos",
    div_factor=10.0,
    final_div_factor=100.0,
)
param_dicts = None

OCC3D_POINTCEPT_DATA_ROOT = "outputs/pointcept_ptv3_occ3d50"

# Mild reconstruction-domain augmentation. Elastic distortion is omitted because
# inputs are reconstructed mesh vertices rather than raw sensor point clouds.
data = dict(
    _delete_=True,
    num_classes=20,
    ignore_index=-1,
    names=[
        "wall",
        "floor",
        "cabinet",
        "bed",
        "chair",
        "sofa",
        "table",
        "door",
        "window",
        "bookshelf",
        "picture",
        "counter",
        "desk",
        "curtain",
        "refridgerator",
        "shower curtain",
        "toilet",
        "sink",
        "bathtub",
        "otherfurniture",
    ],
    train=dict(
        type="ScanNetDataset",
        split="train",
        data_root=OCC3D_POINTCEPT_DATA_ROOT,
        transform=[
            dict(type="CenterShift", apply_z=True),
            dict(type="RandomDropout", dropout_ratio=0.15, dropout_application_ratio=0.20),
            dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=0.50),
            dict(type="RandomRotate", angle=[-1 / 96, 1 / 96], axis="x", p=0.25),
            dict(type="RandomRotate", angle=[-1 / 96, 1 / 96], axis="y", p=0.25),
            dict(type="RandomScale", scale=[0.95, 1.05]),
            dict(type="RandomFlip", p=0.50),
            dict(type="RandomJitter", sigma=0.003, clip=0.01),
            dict(type="ChromaticAutoContrast", p=0.20, blend_factor=None),
            dict(type="ChromaticTranslation", p=0.50, ratio=0.03),
            dict(type="ChromaticJitter", p=0.50, std=0.03),
            dict(type="GridSample", grid_size=0.02, hash_type="fnv", mode="train", return_grid_coord=True),
            dict(type="SphereCrop", point_max=120000, mode="random"),
            dict(type="CenterShift", apply_z=False),
            dict(type="NormalizeColor"),
            dict(type="ShufflePoint"),
            dict(type="Add", keys_dict={"condition": "ScanNet"}),
            dict(type="ToTensor"),
            dict(type="Collect", keys=("coord", "grid_coord", "segment", "condition"), feat_keys=("color", "normal")),
        ],
        test_mode=False,
        loop=1,
    ),
    val=dict(
        type="ScanNetDataset",
        split="val",
        data_root=OCC3D_POINTCEPT_DATA_ROOT,
        transform=[
            dict(type="CenterShift", apply_z=True),
            dict(type="GridSample", grid_size=0.02, hash_type="fnv", mode="train", return_grid_coord=True),
            dict(type="CenterShift", apply_z=False),
            dict(type="NormalizeColor"),
            dict(type="ToTensor"),
            dict(type="Add", keys_dict={"condition": "ScanNet"}),
            dict(type="Collect", keys=("coord", "grid_coord", "segment", "condition"), feat_keys=("color", "normal")),
        ],
        test_mode=False,
    ),
    test=dict(
        type="ScanNetDataset",
        split="test",
        data_root=OCC3D_POINTCEPT_DATA_ROOT,
        transform=[
            dict(type="CenterShift", apply_z=True),
            dict(type="NormalizeColor"),
        ],
        test_mode=True,
        test_cfg=dict(
            voxelize=dict(
                type="GridSample",
                grid_size=0.02,
                hash_type="fnv",
                mode="test",
                keys=("coord", "color", "normal"),
                return_grid_coord=True,
            ),
            crop=None,
            post_transform=[
                dict(type="CenterShift", apply_z=False),
                dict(type="Add", keys_dict={"condition": "ScanNet"}),
                dict(type="ToTensor"),
                dict(type="Collect", keys=("coord", "grid_coord", "index", "condition"), feat_keys=("color", "normal")),
            ],
            aug_transform=[
                [dict(type="RandomRotateTargetAngle", angle=[0], axis="z", center=[0, 0, 0], p=1)]
            ],
        ),
    ),
)
