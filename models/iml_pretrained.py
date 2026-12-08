"""TruFor IML pretrained wrapper (official code/weights; no modifications to architecture)."""
from __future__ import annotations
import sys
from pathlib import Path
import torch
import torch.nn as nn
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRUFOR_ROOT = ROOT / "third_party/TruFor/TruFor_train_test"
if str(TRUFOR_ROOT) not in sys.path:
    sys.path.insert(0, str(TRUFOR_ROOT))


class TruForIML(nn.Module):
    def __init__(self, weights_path=None, device="cpu"):
        super().__init__()
        weights_path = Path(weights_path or ROOT / "pretrained/TruFor_weights/weights/trufor.pth.tar")
        if not weights_path.exists():
            raise FileNotFoundError(f"TruFor weights not found: {weights_path}")
        from lib.config import config
        config.defrost()
        config.merge_from_file(str(TRUFOR_ROOT / "lib/config/trufor_ph3.yaml"))
        config.MODEL.PRETRAINED = ""
        config.MODEL.EXTRA.NP_WEIGHTS = ""
        config.freeze()
        from lib.utils import get_model
        self.net = get_model(config)
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
        state = ckpt.get("state_dict", ckpt)
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
        self.net.load_state_dict(state)
        self.net.to(device)
        self.net.eval()
        self.np_out_ch = int(getattr(self.net, "np_out_ch", 1))

    def forward(self, rgb_01: torch.Tensor) -> torch.Tensor:
        # Official builder expects RGB in [0,1]; prepro=imagenet is applied internally.
        out, conf, det, npp = self.net(rgb_01, save_np=False)
        if out.shape[1] == 2:
            return out[:, 1:2] - out[:, 0:1]
        return out[:, :1]

    def forward_prob(self, rgb_01: torch.Tensor) -> torch.Tensor:
        out, conf, det, npp = self.net(rgb_01, save_np=False)
        if out.shape[1] == 2:
            return torch.softmax(out, dim=1)[:, 1:2]
        return torch.sigmoid(out[:, :1])

    def noiseprint(self, rgb_01: torch.Tensor) -> torch.Tensor:
        return self.net.dncnn(rgb_01)

    @torch.no_grad()
    def predict_native(self, rgb: np.ndarray, tile_size: int = 512,
                       overlap: float = 0.25, batch_size: int = 2) -> np.ndarray:
        """1:1 Gaussian sliding-window probability map (uint8 RGB input)."""
        from inference.sliding_window import sliding_window_predict
        self.eval()
        dev = next(self.parameters()).device

        def predict_tiles(tiles):
            x = torch.from_numpy(tiles).permute(0, 3, 1, 2).float().to(dev) / 256.0
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                prob = self.forward_prob(x)
            return prob[:, 0].float().cpu().numpy()

        return sliding_window_predict(predict_tiles, rgb, tile_size=tile_size,
                                      overlap=overlap, batch_size=batch_size)

    def param_groups(self):
        return {
            "noiseprint": list(self.net.dncnn.parameters()),
            "encoder": list(self.net.backbone.parameters()),
            "head": [p for n, p in self.net.named_parameters()
                     if not n.startswith("dncnn.") and not n.startswith("backbone.")],
        }
