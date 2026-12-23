"""Lightweight 2D-ResNet neural receiver for an OFDM link (PyTorch).

The network works on the OFDM resource grid [symbols x subcarriers] like an image
and outputs one logit (= bit LLR) per coded bit of every resource element.

Two input modes, so the benchmark can show what the network really needs:

  mode="raw"  : Re(y), Im(y), pilot mask, log10(noise variance)               ->  4 channels
  mode="cond" : raw inputs + Re/Im(LS channel estimate) + Re/Im(1-tap
                equalised y = y * conj(h) / (|h|^2 + no))                       ->  8 channels

forward(y, no, pilot_mask, h_ls=None) -> logits [B, S, F, bits_per_symbol]
The pilot mask is passed in at call time (not stored in the model), so the same
weights can be evaluated on grids with a different pilot layout (stress test).
"""
import torch
import torch.nn as nn

# GroupNorm (not BatchNorm): statistics are computed per sample, so training and inference behave identically.
# BatchNorm failed here because every training batch had a single Eb/N0 (batch stats != running stats at test time).
NUM_GROUPS = 8


class ResBlock2D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.GroupNorm(NUM_GROUPS, channels)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.GroupNorm(NUM_GROUPS, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + x)


class NeuralReceiver2D(nn.Module):
    IN_CHANNELS = {"raw": 4, "cond": 8}

    def __init__(self, mode: str = "cond", bits_per_symbol: int = 4,
                 channels: int = 64, num_blocks: int = 3):
        super().__init__()
        if mode not in self.IN_CHANNELS:
            raise ValueError(f"mode must be one of {list(self.IN_CHANNELS)}, got {mode!r}")
        self.mode = mode
        self.stem = nn.Sequential(
            nn.Conv2d(self.IN_CHANNELS[mode], channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(NUM_GROUPS, channels),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(*[ResBlock2D(channels) for _ in range(num_blocks)])
        self.head = nn.Conv2d(channels, bits_per_symbol, kernel_size=1)

    def build_features(self, y, no, pilot_mask, h_ls=None) -> torch.Tensor:
        if y.ndim != 3 or not torch.is_complex(y):
            raise ValueError(f"y must be a complex tensor [B,S,F], got {tuple(y.shape)} {y.dtype}")
        B, S, F = y.shape
        no_t = torch.as_tensor(no, dtype=torch.float32, device=y.device).reshape(-1)
        if no_t.numel() == 1:
            no_t = no_t.expand(B)
        if no_t.numel() != B:
            raise ValueError("no must be a scalar or have one value per batch item")
        noise_map = torch.log10(no_t.clamp_min(1e-10)).view(B, 1, 1, 1).expand(B, 1, S, F)
        pmask = pilot_mask.to(device=y.device, dtype=torch.float32).view(1, 1, S, F).expand(B, 1, S, F)
        feats = [y.real.unsqueeze(1), y.imag.unsqueeze(1), pmask, noise_map]
        if self.mode == "cond":
            if h_ls is None:
                raise ValueError('mode="cond" needs the LS channel estimate h_ls')
            h = h_ls.reshape(B, S, F)
            x_eq = y * torch.conj(h) / (h.real ** 2 + h.imag ** 2 + no_t.view(B, 1, 1))
            feats += [h.real.unsqueeze(1), h.imag.unsqueeze(1),
                      x_eq.real.unsqueeze(1), x_eq.imag.unsqueeze(1)]
        return torch.cat(feats, dim=1)

    def forward(self, y, no, pilot_mask, h_ls=None) -> torch.Tensor:
        x = self.build_features(y, no, pilot_mask, h_ls)
        logits = self.head(self.blocks(self.stem(x)))
        return logits.permute(0, 2, 3, 1).contiguous()
