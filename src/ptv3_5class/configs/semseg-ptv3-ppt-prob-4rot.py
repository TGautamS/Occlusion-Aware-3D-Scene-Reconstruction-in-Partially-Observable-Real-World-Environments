"""Four-rotation test config for frozen PTv3 probability extraction.

Copied into Pointcept's configs/scannet folder by the additive launcher. It keeps
the released model and preprocessing but reduces the original 13-view TTA to four
z-axis rotations, providing a practical train/val/test probability extraction
budget for the five-class head.
"""

_base_ = ["semseg-pt-v3m1-1-ppt-extreme.py"]

data = dict(
    test=dict(
        test_cfg=dict(
            aug_transform=[
                [
                    dict(
                        type="RandomRotateTargetAngle",
                        angle=[0],
                        axis="z",
                        center=[0, 0, 0],
                        p=1,
                    )
                ],
                [
                    dict(
                        type="RandomRotateTargetAngle",
                        angle=[1 / 2],
                        axis="z",
                        center=[0, 0, 0],
                        p=1,
                    )
                ],
                [
                    dict(
                        type="RandomRotateTargetAngle",
                        angle=[1],
                        axis="z",
                        center=[0, 0, 0],
                        p=1,
                    )
                ],
                [
                    dict(
                        type="RandomRotateTargetAngle",
                        angle=[3 / 2],
                        axis="z",
                        center=[0, 0, 0],
                        p=1,
                    )
                ],
            ]
        )
    )
)
