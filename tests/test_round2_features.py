"""CPU tests for Round-2 opt-in features (all default-off)."""
from __future__ import annotations
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import dataset as D  # noqa: E402
import train  # noqa: E402
from models.aux_cls import AuxClsWrapper  # noqa: E402


def test_round2_cli_defaults_off():
    args = train.parse_args(["--arch", "segformer_b4"])
    assert args.ood_robust is False
    assert args.aux_cls_head is False
    assert args.aux_cls_weight == 0.0
    assert args.loss_reduction == "batch"


def test_ood_robust_only_adds_ops_when_enabled():
    plain = D.build_train_aug(False)
    robust = D.build_train_aug(True)
    assert len(robust.transforms) > len(plain.transforms)


def test_aux_cls_wrapper_forward_and_cls_shape():
    class Dummy(torch.nn.Module):
        def forward(self, x):
            return torch.zeros((x.shape[0], 1, 8, 8))
    m = AuxClsWrapper(Dummy())
    x = torch.zeros((2, 3, 8, 8))
    assert m(x).shape == (2, 1, 8, 8)
    assert m.forward_cls(x).shape == (2,)


def test_phash5_split_is_balanced_and_leak_free_file():
    p = ROOT / "splits/folds_phash5.csv"
    if not p.exists():
        return
    df = pd.read_csv(p, dtype={"ID": str})
    assert len(df) == 5000
    counts = df.fold.value_counts().to_dict()
    assert sorted(counts.keys()) == [0, 1, 2, 3, 4]
    assert all(v == 1000 for v in counts.values())


def test_segdataset_supports_empty_negative_mask():
    import dataset as D
    paths = D.dataset_paths()
    meta = D.meta_lookup(D.load_train_meta())
    rid = next(iter(meta))
    h, w, _ = meta[rid]
    ds = D.SegDataset([rid], {rid: (h, w, "")}, paths["train_images"], None,
                      train_aug=False)
    item = ds[0]
    assert float(item["mask"].sum()) == 0.0
