"""条件扩散模型：像素空间残差扩散去雾。

设计（与 PROJECT_PLAN 一致）
  - 像素空间：不引入 VAE，避免压缩损失影响小目标
  - 残差参数化：令 x0 = clean - hazy，网络只学"差在哪"，学习难度大幅下降
  - 强条件：雾图直接与 x_t 拼接；可选再拼透射率 t̂ 与深度 d̂（深度条件）
  - ε 预测：标准 DDPM 目标，训练稳定
  - 采样：DDIM 支持任意步数（少步蒸馏的基线）

显存控制：训练时在已 resize 到 640 的图上随机裁剪 crop 尺寸的块，
保持目标尺度与推理一致，同时把显存降一个量级。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- 基础模块

def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


def _groups(ch: int, max_groups: int = 32) -> int:
    """取不超过 max_groups 且能整除 ch 的最大组数（GroupNorm 要求整除）。"""
    for g in range(min(max_groups, ch), 0, -1):
        if ch % g == 0:
            return g
    return 1


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, t_dim: int, groups: int = 32):
        super().__init__()
        self.norm1 = nn.GroupNorm(_groups(in_ch, groups), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.t_proj = nn.Linear(t_dim, out_ch)
        self.norm2 = nn.GroupNorm(_groups(out_ch, groups), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.t_proj(F.silu(t_emb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class AttnBlock(nn.Module):
    """**跨通道全局自注意力**（channel-wise / transposed attention）。

    实际计算
    --------
    q/k/v 形状为 ``(B, heads, C//heads, H*W)``，直接送入
    ``F.scaled_dot_product_attention``，于是 SDPA 把
      - 序列长度 L 解释为 ``C//heads``（**通道**）
      - 特征维   E 解释为 ``H*W``（**整幅空间图样**）
    注意力矩阵是 ``(C//heads, C//heads)``，即**通道之间的相关性**；
    每个输出通道是所有通道按整幅空间图样相似度加权求和的结果。

    这**不是**空间自注意力（那需要 ``(B, heads, H*W, C//heads)``，
    注意力矩阵为 ``H*W × H*W``）。两者差别是数量级的：

    ============  ==========================  ============================
    方案           复杂度                       640 输入 / level2(160×160)
    ============  ==========================  ============================
    本实现         O((C/h)² · H·W)，对空间线性    4096 元素，约 12 ms
    空间注意力     O((H·W)² · C/h)，对空间平方    6.55 亿元素/头，不可行
    ============  ==========================  ============================

    设计依据
    --------
    与 **Restormer 的 MDTA**（Multi-Dconv Head Transposed Attention,
    CVPR 2022）同型：在转置空间里做注意力，使复杂度对图像分辨率**线性**，
    正是高分辨率航拍/监控图像复原的常用选择。

    ⚠️ 该结构是本模型权重的组成部分（``runs/diff_256px_b64_x0``）。
    若要改成空间自注意力，必须**重新训练**，否则已训权重直接失效。
    """

    def __init__(self, ch: int, heads: int = 4):
        super().__init__()
        self.norm = nn.GroupNorm(_groups(ch), ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)
        self.heads = heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=1)
        # 通道维作为序列长度、空间 H*W 作为特征维 —— 这是 MDTA 的转置注意力，
        # 不要在此加 .transpose(-1, -2)，否则退化为 O((H*W)²) 的空间注意力。
        q = q.reshape(b, self.heads, c // self.heads, h * w)
        k = k.reshape(b, self.heads, c // self.heads, h * w)
        v = v.reshape(b, self.heads, c // self.heads, h * w)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.reshape(b, c, h, w)
        return x + self.proj(out)


class Down(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.op = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.op(x)


# ---------------------------------------------------------------- UNet

class ConditionalUNet(nn.Module):
    """以雾图为条件、预测噪声的 UNet。

    in_ch = 3(噪声图) + cond_ch(条件)；输出 3 通道（噪声）。
    """

    def __init__(self, base: int = 64, mults=(1, 2, 4, 8), cond_ch: int = 3,
                 attn_levels=(2, 3), num_res: int = 2):
        super().__init__()
        self.cond_ch = cond_ch
        t_dim = base * 4
        self.t_dim = t_dim
        self.t_mlp = nn.Sequential(nn.Linear(base, t_dim), nn.SiLU(),
                                   nn.Linear(t_dim, t_dim))

        in_ch = 3 + cond_ch
        self.in_conv = nn.Conv2d(in_ch, base, 3, padding=1)

        # 下采样路径
        self.down_blocks = nn.ModuleList()
        self.downs = nn.ModuleList()
        chs = [base * m for m in mults]
        prev = base
        self.skip_chs = []
        for lvl, ch in enumerate(chs):
            blocks = nn.ModuleList()
            for _ in range(num_res):
                blocks.append(ResBlock(prev, ch, t_dim))
                prev = ch
            if lvl in attn_levels:
                blocks.append(AttnBlock(ch))
            self.down_blocks.append(blocks)
            self.skip_chs.append(ch)
            if lvl < len(chs) - 1:
                self.downs.append(Down(ch))
                prev = ch
            else:
                self.downs.append(nn.Identity())

        # 中间
        self.mid1 = ResBlock(prev, prev, t_dim)
        self.mid_attn = AttnBlock(prev)
        self.mid2 = ResBlock(prev, prev, t_dim)

        # 上采样路径（尺寸对齐在 forward 里按 skip 的形状插值，避免错位）
        # 注意：每个 level 只有**第一个** block 接收拼接后的 prev+ch 通道，
        # 之后的 block 都接收 ch 通道。
        self.up_blocks = nn.ModuleList()
        for lvl in reversed(range(len(chs))):
            ch = chs[lvl]
            blocks = nn.ModuleList()
            for i in range(num_res + 1):
                in_c = (prev + ch) if i == 0 else ch
                blocks.append(ResBlock(in_c, ch, t_dim))
                prev = ch
            if lvl in attn_levels:
                blocks.append(AttnBlock(ch))
            self.up_blocks.append(blocks)

        self.out_norm = nn.GroupNorm(_groups(prev), prev)
        self.out_conv = nn.Conv2d(prev, 3, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor,
                cond: torch.Tensor) -> torch.Tensor:
        t_emb = self.t_mlp(timestep_embedding(t, self.t_mlp[0].in_features))
        h = self.in_conv(torch.cat([x_t, cond], dim=1))

        skips = []
        for blocks, down in zip(self.down_blocks, self.downs):
            for blk in blocks:
                h = blk(h, t_emb) if isinstance(blk, ResBlock) else blk(h)
            skips.append(h)
            h = down(h)

        h = self.mid1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid2(h, t_emb)

        for blocks in self.up_blocks:
            skip = skips.pop()
            h = F.interpolate(h, size=skip.shape[-2:], mode="nearest")
            h = torch.cat([h, skip], dim=1)
            for blk in blocks:
                h = blk(h, t_emb) if isinstance(blk, ResBlock) else blk(h)
        return self.out_conv(F.silu(self.out_norm(h)))


class TransmissionNet(nn.Module):
    """轻量透射率估计：雾图 → t̂ ∈ (0,1)。

    为什么不直接预测深度：t = exp(−β·d) 里的 β 是逐图不同的随机量，
    直接预测 t 可以让网络自己吸收 β 的变化，且 t 有界、易学。

    为什么需要它：官方只给了训练集的深度图，val/test/真实雾都没有。
    把深度当"输入条件"会导致模型在测试集上无法使用；
    改为让网络"自己预测"，推理时就完全不依赖外部输入。
    同时 t̂ 本身就是物理可解释的置信度图。
    """

    def __init__(self, base: int = 32):
        super().__init__()
        self.e1 = nn.Conv2d(3, base, 3, stride=2, padding=1)
        self.e2 = nn.Conv2d(base, base * 2, 3, stride=2, padding=1)
        self.e3 = nn.Conv2d(base * 2, base * 4, 3, stride=2, padding=1)
        self.mid = nn.Conv2d(base * 4, base * 4, 3, padding=1)
        self.d1 = nn.Conv2d(base * 4, base * 2, 3, padding=1)
        self.d2 = nn.Conv2d(base * 2, base, 3, padding=1)
        self.out = nn.Conv2d(base, 1, 3, padding=1)

    def forward(self, hazy: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.e1(hazy))
        h = F.silu(self.e2(h))
        h = F.silu(self.mid(F.silu(self.e3(h))))
        h = F.silu(self.d1(F.interpolate(h, scale_factor=2, mode="nearest")))
        h = F.silu(self.d2(F.interpolate(h, scale_factor=2, mode="nearest")))
        return torch.sigmoid(self.out(F.interpolate(h, size=hazy.shape[-2:], mode="nearest")))


class DehazeModel(nn.Module):
    """透射率预测 + 条件扩散去噪。推理不需要任何外部深度输入。

    forward(x_t, t, hazy) -> (eps, t_hat)
      eps   : 预测的噪声，[B,3,H,W]
      t_hat : 预测的透射率，[B,1,H,W]，同时用作条件通道与置信度图
    """

    def __init__(self, base: int = 64, mults=(1, 2, 4, 8), trans_base: int = 32,
                 use_trans: bool = True, attn_levels=(2, 3), num_res: int = 2):
        super().__init__()
        self.use_trans = use_trans
        self.trans_net = TransmissionNet(trans_base) if use_trans else None
        cond_ch = 3 + (1 if use_trans else 0)
        self.cond_ch = cond_ch
        self.unet = ConditionalUNet(base=base, mults=mults, cond_ch=cond_ch,
                                    attn_levels=attn_levels, num_res=num_res)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, hazy: torch.Tensor,
                t_hat: torch.Tensor | None = None, drop_cond: float = 0.0):
        """drop_cond: 无分类器引导用的条件丢弃率。

        注意：丢弃只作用于 UNet 的条件，**不能**作用于透射率网络的输入。
        透射率网络是确定性估计器，必须始终看到真实雾图；否则会出现
        "从全黑图预测真实透射率"这种自相矛盾的监督。
        """
        if self.use_trans:
            if t_hat is None:                 # 采样时可传入以复用，避免每步重算
                t_hat = self.trans_net(hazy)
            cond = torch.cat([hazy, t_hat], dim=1)
        else:
            t_hat = None
            cond = hazy
        if drop_cond > 0:
            keep = (torch.rand(cond.shape[0], 1, 1, 1,
                               device=cond.device) > drop_cond).float()
            cond = cond * keep
        return self.unet(x_t, t, cond), t_hat

    @torch.no_grad()
    def transmission(self, hazy: torch.Tensor) -> torch.Tensor | None:
        """单独取置信度图，用于界面展示。"""
        return self.trans_net(hazy) if self.use_trans else None


# ---------------------------------------------------------------- 扩散过程

class Diffusion:
    """DDPM 训练目标 + DDIM 采样；x0 定义为残差 (clean - hazy)。

    pred_type
    --------
    - ``"eps"``：网络预测噪声 ε，再用 x0 = (x_t − √(1−ᾱ)·ε) / √ᾱ 反推。
      这是最常见的做法，但在**小残差**任务上数值条件极差：
      本任务的残差 std 仅约 0.15，而 t=999 时 √ᾱ≈0.0064，
      要求 ε 精度达到 ~0.001 才能正确反推 x0——实测模型只有 0.028，
      于是采样轨迹从第一步就崩掉（实测 PSNR 从输入 10 dB 掉到 6 dB）。
    - ``"x0"``：网络**直接预测残差 x0**，采样时不做 √ᾱ 除法，
      彻底消除高 t 放大问题。强条件复原任务（超分/去雾）的常用选择。
    """

    def __init__(self, T: int = 1000, device: str = "cuda",
                 beta_start: float = 1e-4, beta_end: float = 2e-2,
                 pred_type: str = "eps"):
        if pred_type not in ("eps", "x0"):
            raise ValueError(f"pred_type 必须是 'eps' 或 'x0'，收到 {pred_type!r}")
        self.pred_type = pred_type
        self.T = T
        betas = torch.linspace(beta_start, beta_end, T, device=device)
        alphas = 1.0 - betas
        self.ac = torch.cumprod(alphas, dim=0)              # alpha_bar
        self.ac_prev = torch.cat([torch.ones(1, device=device), self.ac[:-1]])
        self.sqrt_ac = torch.sqrt(self.ac)
        self.sqrt_1mac = torch.sqrt(1 - self.ac)
        self.device = device

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor,
                 noise: torch.Tensor | None = None):
        noise = torch.randn_like(x0) if noise is None else noise
        a = self.sqrt_ac[t][:, None, None, None]
        b = self.sqrt_1mac[t][:, None, None, None]
        return a * x0 + b * noise, noise

    def x0_from_out(self, out: torch.Tensor, x_t: torch.Tensor,
                    t: torch.Tensor) -> torch.Tensor:
        """把网络输出统一换算为 x0（残差）。"""
        if self.pred_type == "x0":
            return out
        a = self.sqrt_ac[t][:, None, None, None]
        b = self.sqrt_1mac[t][:, None, None, None]
        return (x_t - b * out) / a

    def eps_from_x0(self, x0: torch.Tensor, x_t: torch.Tensor,
                    t: torch.Tensor) -> torch.Tensor:
        """由 x0 与 x_t 反算 ε（两种参数化下都成立）。"""
        a = self.sqrt_ac[t][:, None, None, None]
        b = self.sqrt_1mac[t][:, None, None, None]
        return (x_t - a * x0) / b

    def training_loss(self, model, hazy, clean, t_gt=None, lambda_t: float = 1.0,
                      cfg_drop: float = 0.1):
        """x0 = 残差；可选对透射率预测做监督（t_gt 由官方深度与估计的 β 导出）。

        cfg_drop 交给模型内部处理：只丢弃 UNet 的条件，
        透射率网络始终接收未被污染的雾图（否则它的监督目标自相矛盾）。
        """
        x0 = clean - hazy
        b = x0.shape[0]
        t = torch.randint(0, self.T, (b,), device=x0.device).long()
        x_t, noise = self.q_sample(x0, t)
        out, t_hat = model(x_t, t, hazy, drop_cond=cfg_drop)

        if self.pred_type == "eps":
            loss = F.mse_loss(out, noise)
        else:                                  # 直接监督残差
            loss = F.mse_loss(out, x0)

        parts = {"mse": float(loss.detach())}
        if t_gt is not None and t_hat is not None:
            lt = F.l1_loss(t_hat, t_gt)
            loss = loss + lambda_t * lt
            parts["trans"] = float(lt.detach())
        parts["total"] = float(loss.detach())
        return loss, parts

    @torch.no_grad()
    def ddim_sample(self, model, hazy, steps: int = 20, eta: float = 0.0,
                    clamp_res: float | None = None, return_trans: bool = False,
                    seed: int | None = None):
        """从噪声采样出残差，加回雾图得到复原结果；可一并返回置信度图 t̂。"""
        b, _, h, w = hazy.shape
        t_hat = model.transmission(hazy)      # 只算一次
        gen = (torch.Generator(device=hazy.device).manual_seed(int(seed))
               if seed is not None else None)
        x = torch.randn(b, 3, h, w, device=hazy.device, generator=gen)
        ts = torch.linspace(self.T - 1, 0, steps, device=hazy.device).long()
        for i in range(len(ts)):
            t = ts[i].expand(b)
            out, _ = model(x, t, hazy, t_hat=t_hat)
            ac_t = self.ac[ts[i]]
            ac_prev = (self.ac[ts[i + 1]] if i + 1 < len(ts)
                       else torch.ones((), device=hazy.device))
            # 两种参数化统一换算为 x0；x0 参数化下这一步是恒等（无 √ᾱ 除法）
            x0 = self.x0_from_out(out, x, t)
            if clamp_res is not None:
                x0 = x0.clamp(-clamp_res, clamp_res)
            if i + 1 == len(ts):
                x = x0
                break
            eps = self.eps_from_x0(x0, x, t)
            sigma = eta * torch.sqrt((1 - ac_prev) / (1 - ac_t) * (1 - ac_t / ac_prev))
            dir_xt = torch.sqrt(torch.clamp(1 - ac_prev - sigma ** 2, min=0)) * eps
            noise = (sigma * torch.randn(x.shape, device=x.device, dtype=x.dtype,
                                         generator=gen)
                     if eta > 0 else 0.0)
            x = torch.sqrt(ac_prev) * x0 + dir_xt + noise
        out = hazy + x
        return (out, t_hat) if return_trans else out

    @torch.no_grad()
    def dpmsolver_sample(self, model, hazy, steps: int = 4,
                         schedule: str = "logsnr",
                         clamp_res: float | None = None,
                         return_trans: bool = False,
                         seed: int | None = None):
        """二阶多步 DPM-Solver++ (2M) 采样器（针对 x0 数据预测参数化）。

        参考 Lu et al., "DPM-Solver++: Fast Solver for Guided Sampling of
        Diffusion Probabilistic Models" (2022), Eq.(11) & Algorithm 2。
        """
        b, _, h, w = hazy.shape
        t_hat = model.transmission(hazy)
        gen = (torch.Generator(device=hazy.device).manual_seed(int(seed))
               if seed is not None else None)
        x = torch.randn(b, 3, h, w, device=hazy.device, generator=gen)

        alpha_all = self.sqrt_ac
        sigma_all = self.sqrt_1mac
        lam_all = torch.log(alpha_all.clamp(min=1e-12) / sigma_all.clamp(min=1e-12))

        if schedule == "logsnr":
            # 在 log-SNR 空间均匀取 steps 个离散时间步（从高噪 T-1 到低噪 0）
            lam_grid = torch.linspace(float(lam_all[-1]), float(lam_all[0]),
                                      steps, device=hazy.device)
            ts = torch.argmin(torch.abs(lam_all[None, :] - lam_grid[:, None]), dim=1).long()
            ts[0] = self.T - 1
            ts[-1] = 0
        else:
            ts = torch.linspace(self.T - 1, 0, steps, device=hazy.device).long()

        prev_x0 = None
        prev_h = None
        for i in range(len(ts)):
            t_idx = int(ts[i].item())
            t = ts[i].expand(b)
            out, _ = model(x, t, hazy, t_hat=t_hat)
            x0 = self.x0_from_out(out, x, t)
            if clamp_res is not None:
                x0 = x0.clamp(-clamp_res, clamp_res)
            if i + 1 == len(ts):
                x = x0
                break

            t_next = int(ts[i + 1].item())
            a_next = alpha_all[t_next]
            s_cur = sigma_all[t_idx]
            s_next = sigma_all[t_next]
            h_cur = lam_all[t_next] - lam_all[t_idx]  # > 0

            if prev_x0 is None or prev_h is None or float(h_cur) <= 1e-6:
                d_val = x0
            else:
                r = prev_h / h_cur
                d_val = (1.0 + 0.5 / r) * x0 - (0.5 / r) * prev_x0

            x = (s_next / s_cur) * x + a_next * (1.0 - torch.exp(-h_cur)) * d_val
            prev_x0 = x0
            prev_h = h_cur

        out = hazy + x
        return (out, t_hat) if return_trans else out
