"""Mạng actor-critic cho ảnh Mario (TODO).

Giao diện mà train.py và evaluate.py dùng (giữ nguyên tên và chữ ký):
  ActorCritic(n_actions, in_channels=4)
  forward(obs)  : obs uint8 (B, C, 84, 84) -> (logits (B, n_actions) float32, value (B,) float32)
  act(obs)      : lấy mẫu hành động, trả (action long (B,), logp (B,), value (B,)) trên CPU, không gradient
Nhóm được tự chọn kiến trúc (số lớp, kênh, IMPALA-CNN, ...) miễn giữ giao diện trên.
"""
import numpy as np
import torch
from torch import nn


_ACTIVATIONS = {
    "relu": (nn.ReLU, np.sqrt(2)),
    "tanh": (nn.Tanh, 5.0 / 3.0),
    "silu": (nn.SiLU, np.sqrt(2)),
    "gelu": (nn.GELU, np.sqrt(2)),
    "elu": (nn.ELU, np.sqrt(2)),
}


def _init(layer, gain=np.sqrt(2)):
    """Khởi tạo trực giao, bias bằng 0 (thường dùng cho PPO)."""
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


def _build_trunk(in_channels, hidden_dim, act_cls, gain):
    """Tạo một thân Nature-CNN 3 lớp Conv2d + 1 lớp Linear."""
    return nn.Sequential(
        _init(nn.Conv2d(in_channels, 32, kernel_size=8, stride=4), gain),
        act_cls(),
        _init(nn.Conv2d(32, 64, kernel_size=4, stride=2), gain),
        act_cls(),
        _init(nn.Conv2d(64, 64, kernel_size=3, stride=1), gain),
        act_cls(),
        nn.Flatten(),
        _init(nn.Linear(64 * 7 * 7, hidden_dim), gain),
        act_cls(),
    )


class ActorCritic(nn.Module):
    """Thân CNN dùng chung (hoặc tách riêng), hai đầu ra: logits của chính sách và giá trị trạng thái.

    Mục đích: một mạng vừa là actor (chọn hành động) vừa là critic (ước lượng giá trị cho GAE).
    Tham số tùy chọn qua cfg.model:
      - hidden_dim: số chiều tầng Linear cuối thân (mặc định 512).
      - separate_trunk: True để tách riêng thân CNN cho actor và critic (mặc định False).
      - activation: hàm kích hoạt của thân ("relu", "tanh", "silu", "gelu", "elu").
    """

    def __init__(self, n_actions, in_channels=4, hidden_dim=512, separate_trunk=False, activation="relu"):
        super().__init__()
        act_key = str(activation).lower()
        if act_key not in _ACTIVATIONS:
            raise ValueError(f"Unsupported activation {activation!r}; choose from {sorted(_ACTIVATIONS)}")
        act_cls, gain = _ACTIVATIONS[act_key]

        self.separate_trunk = bool(separate_trunk)
        if self.separate_trunk:
            self.actor_trunk = _build_trunk(in_channels, hidden_dim, act_cls, gain)
            self.critic_trunk = _build_trunk(in_channels, hidden_dim, act_cls, gain)
        else:
            self.trunk = _build_trunk(in_channels, hidden_dim, act_cls, gain)

        self.policy = _init(nn.Linear(hidden_dim, n_actions), gain=0.01)
        self.value = _init(nn.Linear(hidden_dim, 1), gain=1.0)

    def forward(self, obs):
        x = obs.to(dtype=torch.float32) / 255.0
        if self.separate_trunk:
            h_pi = self.actor_trunk(x)
            h_v = self.critic_trunk(x)
        else:
            h_pi = h_v = self.trunk(x)
        return self.policy(h_pi), self.value(h_v).squeeze(-1)

    @torch.no_grad()
    def act(self, obs):
        """CÓ SẴN. Lấy mẫu từ chính sách hiện tại; nhận obs ở thiết bị bất kỳ, trả tensor CPU."""
        device = next(self.parameters()).device
        logits, value = self(obs.to(device))
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        return action.cpu(), dist.log_prob(action).cpu(), value.cpu()
