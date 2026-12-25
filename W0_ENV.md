# W0 环境记录（方案 A 扩散项目）

**状态：环境已完成并实测通过；两个冒烟测试未跑（用户要求装完即止 + 当时在占用 GPU 打游戏）。**

## 1. 环境位置与隔离性

| 项 | 值 |
|---|---|
| 路径 | `D:\bishe\.venv_diffusion` |
| Python | 3.11.15（uv 管理的 CPython） |
| 创建方式 | `uv venv D:\bishe\.venv_diffusion --python 3.11.15` |
| 管理器 | uv 0.11.28 —— **venv 内没有 pip**，所有依赖操作必须用 `uv pip` |
| 隔离性 | 现有 `D:\bishe\.venv`（PatchCore 用）**未被修改**，仅从中复制了 torch 相关包 |
| 体积 | 约 2.72 GB（torch 2.75 GB 占绝大部分） |

## 2. 关键决策（三个坑，都已避开）

### 坑 1：PyPI 默认的 torch 没有 cu130
实测：`uv pip install torch` 解析到 `torch==2.14.1`（**无 `+cu130` 后缀**）。
RTX 5070 是 `sm_120`（Blackwell），必须用带 cu130 的构建，否则 GPU 不可用。
必须指定 PyTorch 官方索引：

```
--index-url https://download.pytorch.org/whl/cu130
--extra-index-url https://pypi.org/simple
--index-strategy unsafe-best-match
```

### 坑 2：代理会掐断大文件传输（本次真正的阻塞点）
本机流量走 TUN 模式代理（连接目标显示为 `198.18.0.15x` 这类 fake-IP）。实测：

| 源 | 瞬时速度 | 结果 |
|---|---|---|
| `download-r2.pytorch.org` | 57 KB/s | 传输被截断，curl 报 `(18) end of response with 1251518307 bytes missing` |
| `mirror.sjtu.edu.cn/pytorch-wheels` | 首次 3.8 MB/s，随后跌至 101 KB/s | 同样被截断 |

1.85 GB 的 torch 轮子反复下载失败（10 分钟只落地 2.8 MB）。此外 uv 曾在下载中途**无限期挂起**（41 分钟仅消耗 0.875 秒 CPU，连接 ESTABLISHED 但无响应）。

**镜像可用性**：TUNA 与阿里云的 `pytorch-wheels` **都没有 cu130（404）**；SJTU 有（200）但速度不稳。

### 坑 3（解决方案）：直接复用已有 venv 里能用的 torch
现有 `.venv` 里的 `torch 2.13.0+cu130` 自身可用且 sm_120 正常，而 Windows 版 torch 是**自包含**的（CUDA DLL 全在 `torch/lib` 内，不依赖 `nvidia-*` 外部包）。两个 venv 同在 D 盘，于是直接复制，**完全绕开网络**：

```powershell
$old = 'D:\bishe\.venv\Lib\site-packages'
$new = 'D:\bishe\.venv_diffusion\Lib\site-packages'
foreach ($p in @('torch','torch-2.13.0+cu130.dist-info','torchvision',
                 'torchvision-0.28.0+cu130.dist-info','torchgen','functorch')) {
  robocopy "$old\$p" "$new\$p" /E /MT:16 /NFL /NDL /NJH /NJS /R:1 /W:1
}
```

完整性已校验：`torch` 文件数 12860 = 12860，`torchvision` 371 = 371。
（`robocopy` 退出码 1 表示"成功复制了文件"，0–7 都是成功码，≥8 才是失败。）

**代价（需在论文/交接中注明）**：新环境的 torch 是 **2.13.0+cu130 而非 2.14.1+cu130**。这不影响功能（sm_120 已实测可用），但与环境"标准安装"路径的版本不同。

## 3. 剩余依赖的安装（离线）

torch 复制完成后，其余包全部从 uv 缓存离线安装（缓存里已有 82/83 个包）：

```powershell
uv pip install --python D:\bishe\.venv_diffusion\Scripts\python.exe --offline `
  --constraint D:\bishe\uav_restore_project\constraints-w0.txt `
  diffusers transformers accelerate safetensors peft einops timm `
  lpips kornia albumentations tensorboard ultralytics
```

`constraints-w0.txt` 的作用：锁住 `torch==2.13.0+cu130` / `torchvision==0.28.0+cu130`，
防止 uv 去解析那个下载不下来的 2.14.1。**这个约束必须保留。**

## 4. 已装版本（实测输出）

| 包 | 版本 |
|---|---|
| torch | 2.13.0+cu130（archs: sm_75/80/86/90/100/**120**） |
| torchvision | 0.28.0+cu130 |
| diffusers | 0.41.0 |
| transformers | 5.18.0 |
| accelerate | 1.15.0 |
| safetensors | 0.8.0 |
| peft | 0.21.2 |
| einops | 0.8.2 |
| timm | 1.0.30 |
| kornia | 0.8.3 |
| opencv (cv2) | 5.0.0 |
| ultralytics | 8.4.173 |
| albumentations | 2.0.8 |
| tensorboard | 2.21.0 |

完整清单见 `requirements-w0.txt`（83 行，由 `uv pip freeze` 生成）。

## 5. 验证证据

```
torch 2.13.0+cu130 / torchvision 0.28.0+cu130 / cuda build 13.0
archs ['sm_75','sm_80','sm_86','sm_90','sm_100','sm_120']
全部 12 个栈内模块 import 成功（exit 0）
GPU: available=True / NVIDIA GeForce RTX 5070 / gpu matmul ok: True
（测试时游戏占用 4.5 GB 显存，空闲 7765 MB）
```

## 6. 网络健康时的标准复现路径

若日后代理恢复正常，可以一次性标准安装（本机 `--dry-run` 已验证可解析，83 包无冲突）：

```powershell
uv pip install --python D:\bishe\.venv_diffusion\Scripts\python.exe `
  --index-strategy unsafe-best-match `
  --index-url https://download.pytorch.org/whl/cu130 `
  --extra-index-url https://pypi.org/simple `
  torch torchvision diffusers transformers accelerate safetensors peft `
  einops timm lpips kornia albumentations tensorboard ultralytics
```

torch 轮子的备选下载源（支持断点续传）：
`https://mirror.sjtu.edu.cn/pytorch-wheels/cu130/torch-2.14.1%2Bcu130-cp311-cp311-win_amd64.whl`
（期望大小 1,990,594,787 字节）

## 7. 待办

- [ ] 冒烟测试 1：`python smoke_sd_img2img.py`（先跑默认 tiny 模型，零下载）
- [ ] 冒烟测试 2：`python smoke_yolo.py`
- [ ] 记录实测单图延时与峰值显存（决定方案 A 的实时性目标是否可行）
- [ ] 可选：用 `stabilityai/sd-turbo`（1–4 步蒸馏模型）复测，为 C3 加速章节打底

**注意**：这两个测试要用 GPU。跑之前确认没有游戏占用显存，否则会互相拖慢甚至 OOM。
