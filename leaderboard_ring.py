"""inv2 network and three-crop scoring from the leaderboard training notebook."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from leaderboard_features import L_IN, prep_nn

TTA_OFFS = (0, 16, 32)
CLIP = 10.0

class RingConv(nn.Module):
    def __init__(self, cin, cout, kh, kw, sw=1, dh=1):
        super().__init__()
        self.ph, self.pw = dh * (kh - 1) // 2, (kw - 1) // 2
        self.conv = nn.Conv2d(cin, cout, (kh, kw), stride=(1, sw), dilation=(dh, 1), bias=False)
    def forward(self, x):
        x = F.pad(x, (self.pw, self.pw, 0, 0))
        if self.ph:
            x = torch.cat([x[:, :, -self.ph:], x, x[:, :, :self.ph]], 2)
        return self.conv(x)

def cbr2(cin, cout, k, s=(1, 1), p=(0, 0)):
    return [nn.Conv2d(cin, cout, k, stride=s, padding=p, bias=False), nn.BatchNorm2d(cout), nn.GELU()]

def cbr1(cin, cout, k, s=1):
    return [nn.Conv1d(cin, cout, k, stride=s, padding=k // 2, bias=False), nn.BatchNorm1d(cout), nn.GELU()]

class RingNet(nn.Module):
    def __init__(self, head='inv', width=48, drop=0.3, emg_scale=1.0, imu_scale=np.ones(6)):
        super().__init__()
        self.head = head
        self.register_buffer('emg_scale', torch.tensor(float(emg_scale)))
        self.register_buffer('imu_scale', torch.tensor(np.asarray(imu_scale, np.float32)).view(1, 6, 1))
        W = width
        self.temporal = nn.Sequential(*cbr2(1, 16, (1, 7), p=(0, 3)), *cbr2(16, 32, (1, 7), (1, 2), (0, 3)),
                                      *cbr2(32, 32, (1, 5), (1, 2), (0, 2)))
        self.ring = nn.Sequential(RingConv(32, W, 3, 5, sw=2), nn.BatchNorm2d(W), nn.GELU(),
                                  RingConv(W, W, 3, 3), nn.BatchNorm2d(W), nn.GELU(),
                                  RingConv(W, W, 3, 3, dh=2), nn.BatchNorm2d(W), nn.GELU())
        self.imu = nn.Sequential(*cbr1(6, 16, 7), *cbr1(16, 32, 5, 2), *cbr1(32, 32, 5, 2))
        d = (4 * W if head == 'inv' else 2 * W * 8) + 64
        self.cls = nn.Sequential(nn.Dropout(drop), nn.Linear(d, 64), nn.GELU(), nn.Dropout(drop), nn.Linear(64, 6))
    def forward(self, emg, imu):
        e = CLIP * torch.tanh(emg / (self.emg_scale * CLIP))
        i = CLIP * torch.tanh(imu / (self.imu_scale * CLIP))
        x = self.ring(self.temporal(e.unsqueeze(1)))
        f = torch.cat([x.mean(3), x.amax(3)], 1)
        h = torch.cat([f.mean(2), f.amax(2)], 1) if self.head == 'inv' else f.flatten(1)
        z = self.imu(i)
        z = torch.cat([z.mean(2), z.amax(2)], 1)
        return self.cls(torch.cat([h, z], 1))


@torch.inference_mode()
def score_ring(windows, folder, device):
    inputs = torch.from_numpy(np.stack([prep_nn(w) for w in windows])).to(device)
    model = RingNet().to(device).eval()
    predictions = []
    for split in range(4):
        folds = []
        for fold in range(14):
            path = folder / f'f{split}/base_fold{fold:02d}_s0.pt'
            model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
            with torch.autocast('cuda', dtype=torch.float16, enabled=device.startswith('cuda')):
                crops = []
                for start in TTA_OFFS:
                    crop = inputs[:, :, start:start + L_IN]
                    logits = model(crop[:, :8], crop[:, 8:])
                    crops.append(F.softmax(logits.float(), 1))
                folds.append(torch.stack(crops).mean(0).cpu().numpy())
        predictions.append(np.mean(folds, 0))
    return np.mean(predictions, 0)
