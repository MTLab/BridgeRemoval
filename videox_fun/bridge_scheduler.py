import numpy as np
import torch


def _interpolate(snr, snr_left, snr_right, time_left, time_right):
    ratio = (snr - snr_left) / (snr_right - snr_left)
    return time_left + ratio * (time_right - time_left)


class BridgeScheduler:
    def __init__(self, device):
        self.timesteps = 1000
        beta_min, beta_max = 0.01, 50.0

        bridge_t = (np.arange(self.timesteps) + 1.0) / (self.timesteps + 1)
        sigma_final = ((beta_min + beta_max) / 2.0) ** 0.5
        sigma = (0.5 * (beta_max - beta_min) * bridge_t**2 + beta_min * bridge_t) ** 0.5
        sigma_bar = (sigma_final**2 - sigma**2) ** 0.5

        target_coef = torch.tensor(sigma_bar**2 / sigma_final**2, dtype=torch.float32)
        self.source_coef = torch.tensor(sigma**2 / sigma_final**2, dtype=torch.float32, device=device)
        noise_coef = torch.tensor(sigma_bar * sigma / sigma_final, dtype=torch.float32)
        self.sigma = torch.tensor(sigma, dtype=torch.float32, device=device)

        # 按 SNR 将桥时间步映射到 Wan 的扩散时间步，保留参考实现的边界插值。
        diffusion_t = np.linspace(0, 1, self.timesteps)
        diffusion_alpha = torch.tensor(1.0 - diffusion_t, dtype=torch.float32).clamp(min=1e-6)
        diffusion_sigma = torch.tensor(diffusion_t, dtype=torch.float32).clamp(min=1e-6)
        bridge_snr = target_coef / noise_coef
        diffusion_snr = diffusion_alpha / diffusion_sigma
        aligned = np.empty(self.timesteps)
        left = 0
        last = self.timesteps - 1
        for i, snr in enumerate(bridge_snr):
            if snr > diffusion_snr[1]:
                aligned[i] = _interpolate(snr, diffusion_snr[0] + bridge_snr[0], diffusion_snr[1], 0, 1)
                continue
            while left < last and snr < diffusion_snr[left + 1]:
                left += 1
            if snr < diffusion_snr[last]:
                aligned[i] = _interpolate(snr, diffusion_snr[last], 0.0, last, last + 1)
            else:
                aligned[i] = _interpolate(snr, diffusion_snr[left], diffusion_snr[left + 1], left, left + 1)

        self.aligned_t = torch.tensor(aligned, dtype=torch.float32, device=device)
        self.target_coef = target_coef.to(device)
        self.noise_coef = noise_coef.to(device)

    def align_marginal_and_timesteps(self, sample, timestep, source):
        a = self.target_coef[timestep].view(1, 1, 1, 1, 1)
        b = self.source_coef[timestep].view(1, 1, 1, 1, 1)
        c = self.noise_coef[timestep].view(1, 1, 1, 1, 1)
        # 移除源视频项并归一化，再用对齐后的时间步做速度预测。
        aligned_sample = (sample - b * source) / (a**2 + c**2).sqrt()
        return aligned_sample, self.aligned_t[timestep].view(1).long()

    def step(self, velocity, timestep, next_timestep, sample, source, generator):
        a = self.target_coef[timestep].view(1, 1, 1, 1, 1)
        b = self.source_coef[timestep].view(1, 1, 1, 1, 1)
        c = self.noise_coef[timestep].view(1, 1, 1, 1, 1)
        norm = (a**2 + c**2).sqrt()
        snr = a / c
        pred_target = (snr / norm * sample - snr * b / norm * source - velocity) / (norm / c)
        if next_timestep is None:
            return pred_target

        sigma_now = self.sigma[timestep].view(1, 1, 1, 1, 1)
        sigma_next = self.sigma[next_timestep].view(1, 1, 1, 1, 1)
        ratio = sigma_next**2 / sigma_now**2
        noise = torch.randn(sample.shape, device=sample.device, dtype=sample.dtype, generator=generator)
        return ratio * sample + (1.0 - ratio) * pred_target + sigma_next * (1.0 - ratio).sqrt() * noise
