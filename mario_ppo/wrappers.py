"""Wrapper Gymnasium cho mo-supermario-v0.

Phần CÓ SẴN (không cần sửa): chuyển hành động, sửa lỗi của môi trường gốc, xuất phát ngẫu nhiên, ghi khung hình.
Phần TODO: FrameSkip, GrayResize, ScalarizeReward. Có thể thêm wrapper riêng của nhóm ở cuối tệp
(ví dụ cắt lượt khi Mario đứng yên, thưởng khi chạm cờ, ...) và bật chúng trong env.py.
"""
import cv2
import gymnasium as gym
import numpy as np
from gym_super_mario_bros.actions import COMPLEX_MOVEMENT, RIGHT_ONLY, SIMPLE_MOVEMENT

# Các tập hành động có thể chọn qua cấu hình env.actions. Hành động 0 luôn là NOOP.
ACTION_SETS = {
    "right_only": RIGHT_ONLY,
    "simple": SIMPLE_MOVEMENT,
    "simple_down": SIMPLE_MOVEMENT + [["down"]],  # thêm DOWN để chui ống
    "complex": COMPLEX_MOVEMENT,
}

_BUTTON_BITS = {"right": 0x80, "left": 0x40, "down": 0x20, "up": 0x10,
                "start": 0x08, "select": 0x04, "B": 0x02, "A": 0x01, "NOOP": 0x00}


# ---------------------------------------------------------------------------------------------------------
# CÓ SẴN
# ---------------------------------------------------------------------------------------------------------

class ButtonActions(gym.ActionWrapper):
    """Discrete(256) (mặt nạ bit của tay cầm NES) -> Discrete(len(movements))."""

    def __init__(self, env, movements=SIMPLE_MOVEMENT):
        super().__init__(env)
        self._masks = [sum(_BUTTON_BITS[b] for b in combo) for combo in movements]
        self.action_space = gym.spaces.Discrete(len(self._masks))

    def action(self, action):
        return self._masks[int(action)]


class DeathPenaltyFix(gym.Wrapper):
    """Môi trường gốc kết thúc lượt ngay khi Mario bắt đầu chết, trước khi số mạng giảm, nên thành phần
    phần thưởng 'death' luôn bằng 0. Wrapper này trả lại phần phạt -25 (đã co giãn như các thành phần khác).
    Bọc trực tiếp môi trường gốc (trước FrameSkip)."""

    DEATH_INDEX = 2  # thứ tự mục tiêu: [x_pos, time, death, coin, enemy]

    def __init__(self, env):
        super().__init__(env)
        self.penalty = -25.0 * env.unwrapped.reward_space.shape[0] / 150.0

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if terminated and not info.get("flag_get", False):
            reward = np.array(reward, dtype=np.float32, copy=True)
            if reward[self.DEATH_INDEX] == 0.0:
                reward[self.DEATH_INDEX] = self.penalty
        return obs, reward, terminated, truncated, info


class XPosWrapFix(gym.Wrapper):
    """Tọa độ x 16 bit có thể tràn (lâu đài mê cung đưa Mario về bên trái x = 0), khiến môi trường trả một
    phần thưởng x khổng lồ trong một khung. Bỏ các bước nhảy x không thể có. Bọc môi trường gốc."""

    MAX_DX = 16

    def __init__(self, env):
        super().__init__(env)
        self.scale = env.unwrapped.reward_space.shape[0] / 150.0

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if abs(reward[0]) > self.MAX_DX * self.scale:
            reward = np.array(reward, dtype=np.float32, copy=True)
            reward[0] = 0.0
        x = info.get("x_pos")
        if x is not None and x >= 0x8000:
            info = dict(info, x_pos=int(x) - 0x10000)
        return obs, reward, terminated, truncated, info


class RandomNoopStart(gym.Wrapper):
    """Mỗi lượt bắt đầu sau một số ngẫu nhiên 0..max_noops bước NOOP, để chính sách không học thuộc một
    nhịp thời gian duy nhất. Script đánh giá dùng cùng ý tưởng với các số NOOP cố định theo seed."""

    NOOP = 0

    def __init__(self, env, max_noops):
        super().__init__(env)
        self.max_noops = max_noops

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        for _ in range(int(self.np_random.integers(0, self.max_noops + 1))):
            obs, _, terminated, truncated, info = self.env.step(self.NOOP)
            if terminated or truncated:
                return self.env.reset()
        return obs, info


class RecordFrames(gym.Wrapper):
    """Giữ mọi khung hình RGB của lượt hiện tại trong self.frames (để ghi video)."""

    def __init__(self, env):
        super().__init__(env)
        self.frames = []

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.frames = [obs.copy()]
        return obs, info

    def step(self, action):
        out = self.env.step(action)
        self.frames.append(out[0].copy())
        return out


# ---------------------------------------------------------------------------------------------------------
# TODO
# ---------------------------------------------------------------------------------------------------------

class FrameSkip(gym.Wrapper):
    """Lặp lại một hành động `skip` khung hình liên tiếp.

    Mục đích: mỗi quyết định của tác tử kéo dài nhiều khung, giảm số bước cần học và tăng tốc thu dữ liệu.

    step(action) phải:
      - gọi self.env.step(action) tối đa `skip` lần, dừng sớm nếu lượt kết thúc hoặc bị cắt;
      - trả tổng phần thưởng véc-tơ (np.float32, cùng shape với phần thưởng gốc);
      - trả quan sát là max theo từng điểm ảnh của HAI khung cuối (NES nhấp nháy sprite giữa các khung);
        nếu chỉ chạy được một khung thì trả khung đó;
      - trả terminated, truncated, info của khung cuối cùng.
    """

    def __init__(self, env, skip=4, max_pool=True):
        super().__init__(env)
        self.skip = skip
        self.max_pool = bool(max_pool)

    def step(self, action):
        total_reward = None
        prev_obs = None
        last_obs = None
        for _ in range(self.skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            if total_reward is None:
                total_reward = np.zeros_like(reward, dtype=np.float32)
            total_reward += np.asarray(reward, dtype=np.float32)
            prev_obs, last_obs = last_obs, obs.copy()
            if terminated or truncated:
                break
        if not self.max_pool or prev_obs is None:
            pooled_obs = last_obs
        else:
            pooled_obs = np.maximum(prev_obs, last_obs)
        return pooled_obs, total_reward, terminated, truncated, info


class GrayResize(gym.ObservationWrapper):
    """Ảnh RGB (H, W, 3) uint8 -> ảnh xám (size, size) uint8.

    Mục đích: giảm kích thước đầu vào của mạng (240x256x3 -> 84x84) mà vẫn giữ đủ thông tin để chơi.
    Ảnh xám phải theo độ sáng (luminance, như cv2.COLOR_RGB2GRAY), không phải trung bình ba kênh.
    Cập nhật self.observation_space cho đúng shape mới.
    """

    def __init__(self, env, size=84, mode="luminance"):
        super().__init__(env)
        if mode not in ("luminance", "mean"):
            raise ValueError(f"Unsupported gray mode: {mode!r}")
        self.size = size
        self.mode = mode
        self.observation_space = gym.spaces.Box(0, 255, (size, size), dtype=np.uint8)

    def observation(self, obs):
        if self.mode == "mean":
            gray = np.rint(obs.astype(np.float32).mean(axis=-1)).astype(np.uint8)
        else:
            gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        return cv2.resize(gray, (self.size, self.size), interpolation=cv2.INTER_AREA)


class ScalarizeReward(gym.Wrapper):
    """Phần thưởng véc-tơ 5 mục tiêu [x_pos, time, death, coin, enemy] -> số thực w · r.

    Mục đích: PPO cần phần thưởng vô hướng; trọng số w quyết định tác tử ưu tiên điều gì.
    - __init__: lưu trọng số; ném ValueError nếu số trọng số khác số mục tiêu
      (env.unwrapped.reward_space.shape[0], hoặc 5 nếu môi trường không có reward_space).
    - step: trả phần thưởng kiểu float của Python; giữ véc-tơ gốc trong info["vector_reward"].
    """

    def __init__(self, env, weights):
        super().__init__(env)
        reward_space = getattr(env.unwrapped, "reward_space", None)
        n_obj = reward_space.shape[0] if reward_space is not None else 5
        w = np.asarray(weights, dtype=np.float32)
        if w.shape != (n_obj,):
            raise ValueError(f"Expected {n_obj} weights, got shape {w.shape}")
        self.weights = w

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        vec = np.asarray(reward, dtype=np.float32)
        info = dict(info, vector_reward=vec)
        return obs, float(np.dot(self.weights, vec)), terminated, truncated, info


# ---------------------------------------------------------------------------------------------------------
# Wrapper bổ sung của nhóm (tùy chọn) - thêm ở đây
# ---------------------------------------------------------------------------------------------------------

class NoProgressTruncation(gym.Wrapper):
    """Cắt lượt huấn luyện khi Mario không vượt vị trí x xa nhất trong nhiều bước tác tử."""

    def __init__(self, env, max_steps=180, as_terminated=False):
        super().__init__(env)
        self.max_steps = max_steps
        self.as_terminated = bool(as_terminated)
        self._max_x = -1
        self._stalled = 0

    def reset(self, **kwargs):
        self._max_x = -1
        self._stalled = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        x = int(info.get("x_pos", 0))
        if x > self._max_x:
            self._max_x = x
            self._stalled = 0
        else:
            self._stalled += 1
        if not terminated and self._stalled >= self.max_steps:
            if self.as_terminated:
                terminated = True
            else:
                truncated = True
        return obs, reward, terminated, truncated, info


class MarioRewardShaping(gym.Wrapper):
    """Định hình riêng thành phần x_pos của reward khi huấn luyện."""

    def __init__(self, env, flag_bonus=0.0, stuck_penalty=0.0):
        super().__init__(env)
        self.flag_bonus = flag_bonus
        self.stuck_penalty = stuck_penalty

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        shaped_reward = np.array(reward, dtype=np.float32, copy=True)
        if info.get("flag_get", False):
            shaped_reward[0] += self.flag_bonus
        if shaped_reward[0] <= 0 and not terminated:
            shaped_reward[0] += self.stuck_penalty
        return obs, shaped_reward, terminated, truncated, info


class ProgressAndGraceShaping(gym.Wrapper):
    """Định hình phần thưởng theo mốc x xa nhất (chống farm lùi-tiến) và phạt đứng yên sau thời gian ân hạn."""

    def __init__(self, env, flag_bonus=0.0, progress_bonus=0.0, stall_grace_steps=30,
                 stall_penalty=0.0, max_dx_step=64):
        super().__init__(env)
        self.flag_bonus = float(flag_bonus)
        self.progress_bonus = float(progress_bonus)
        self.stall_grace_steps = int(stall_grace_steps)
        self.stall_penalty = abs(float(stall_penalty))
        self.max_dx_step = int(max_dx_step)
        self._best_x = None
        self._no_progress = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        x = info.get("x_pos")
        self._best_x = int(x) if x is not None else None
        self._no_progress = 0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        bonus = 0.0
        x = info.get("x_pos")
        if x is not None:
            x = int(x)
            if self._best_x is None:
                self._best_x = x
                self._no_progress = 0
            elif x > self._best_x:
                dx = x - self._best_x
                if self.progress_bonus != 0.0 and dx <= self.max_dx_step:
                    bonus += self.progress_bonus * dx
                self._best_x = x
                self._no_progress = 0
            else:
                self._no_progress += 1
                if self.stall_penalty != 0.0 and not terminated and self._no_progress > self.stall_grace_steps:
                    bonus -= self.stall_penalty
        if info.get("flag_get", False) and self.flag_bonus != 0.0:
            bonus += self.flag_bonus
        if bonus != 0.0:
            shaped_reward = np.array(reward, dtype=np.float32, copy=True)
            shaped_reward[0] += np.float32(bonus)
            reward = shaped_reward
        return obs, reward, terminated, truncated, info


class ClipReward(gym.RewardWrapper):
    """Kẹp phần thưởng vô hướng trong đoạn [low, high] khi huấn luyện."""

    def __init__(self, env, low=-2.0, high=2.0):
        super().__init__(env)
        self.low = float(low)
        self.high = float(high)

    def reward(self, reward):
        return float(np.clip(reward, self.low, self.high))


class CropHUD(gym.ObservationWrapper):
    """Cắt bỏ dải HUD phía trên (và tùy chọn phía dưới) của khung hình RGB trước khi GrayResize."""

    def __init__(self, env, top=32, bottom=0):
        super().__init__(env)
        self.top = int(top)
        self.bottom = int(bottom)
        h, w = env.observation_space.shape[:2]
        rest = env.observation_space.shape[2:]
        new_h = h - self.top - self.bottom
        if new_h <= 0:
            raise ValueError(f"Invalid crop top={self.top}, bottom={self.bottom} for height {h}")
        self.observation_space = gym.spaces.Box(0, 255, (new_h, w, *rest), dtype=np.uint8)

    def observation(self, obs):
        end = obs.shape[0] - self.bottom if self.bottom > 0 else obs.shape[0]
        return obs[self.top:end]
