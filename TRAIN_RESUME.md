# 训练恢复说明

> 上次中断时间：2026-10-09 深夜。用户要求停止（训练耗时过长），改天再跑。
> 中断时状态：扩散训练刚跑完 ep1 的 200/2000 步，**未产生有效检查点**，需从头开始。

---

## 一、恢复训练的确切命令

```powershell
cd D:\bishe
$py = 'D:\bishe\.venv_diffusion\Scripts\python.exe'
$proj = 'D:\bishe\uav_restore_project'

& $py "$proj\restore\train.py" --epochs 60 --crop 256 --batch-size 4 --amp `
  --num-workers 4 --log-interval 200 --out "$proj\runs\diff_256px_b64"
```

**预计耗时 6.1 小时**（2000 步/epoch × 0.18 秒 × 60 epoch）。每 epoch 存一个检查点（约 200 MB），共约 12 GB。

建议挂后台跑，并重定向日志：

```powershell
$log = "$proj\w0_logs\diff_train.log"
& $py "$proj\restore\train.py" --epochs 60 --crop 256 --batch-size 4 --amp `
  --num-workers 4 --log-interval 200 --out "$proj\runs\diff_256px_b64" *>> $log
```

---

## 二、⚠️ 必须开 `--amp`，否则完全跑不动

实测对比（RTX 5070 12 GB）：

| 配置 | 峰值显存 | 秒/步 | 60 epoch 耗时 |
|---|---|---|---|
| crop320 batch8 base64 **无 AMP** | **16.70 GB（爆）** | **12.11 s** | 不可行 |
| crop320 batch4 base64 AMP | 7.71 GB | 0.38 s | 12.8 h |
| **crop256 batch4 base64 AMP** | **5.27 GB** | **0.18 s** | **6.1 h** |

**不开 AMP 会超出物理显存，驱动把数据倒腾到系统内存，慢 67 倍。**
（16.70 GB > 12 GB 物理显存，但 PyTorch 不报 OOM，只是变得极慢——这个坑很隐蔽。）

配置扫描脚本：`tools/probe_diff_config.py`，改配置前先跑它测显存。

---

## 三、已经完成、不需要重跑的东西

| 产出 | 路径 | 说明 |
|---|---|---|
| **β 反推（8000 张）** | `runs/beta_estimate.json` | β 均值 0.0258，A 均值 0.785（与论文 0.8 吻合），拟合残差 1e-5 |
| **固定检测器** | `runs/frcnn_r50_clean/last.pth` | Faster R-CNN R50-FPN，12 epoch 训完 |
| 检测器 Test 结果 | `runs/frcnn_r50_clean/eval_test.json` | **mAP 41.84**（官方表 2 baseline 39.5，**+2.34**） |
| 检测器 val 结果 | `.../eval_val.json` | mAP 40.26 |
| 检测器 RDDTS 结果 | `.../eval_real_test.json` | mAP 13.14（官方 21.5，跨域偏低，见下） |

**检测器不用重训**，扩散模型训练可直接复用。

---

## 四、训练完成后要做的评测

```powershell
# 1) 定量指标（PSNR/SSIM/LPIPS）+ 检测 AP
#    注意：评测 RDDTS 时检测器要喂雾图，用 --source hazy
& $py "$proj\det\eval.py" --ckpt "$proj\runs\frcnn_r50_clean\last.pth" `
  --split test --source hazy --out <结果.json>
```

要报的切片（只报总 mAP 会掩盖优势）：
- 合成 test vs RDDTS 真实雾 —— **分开报**
- 每类 AP（car / truck / bus）
- 按目标尺寸分桶（small / medium / large）
- 按雾浓度分档（薄 / 中 / 浓）
- 延时（4 步 vs 15 步 vs 50 步）

---

## 五、已知待解决问题

1. **RDDTS 跨域偏低（13.14 vs 官方 21.5）**：同域 +2.34、跨域 −8.36，判断是**检测器增强太弱导致过拟合合成域**（只用了水平翻转，官方用了 Mosaic + MixUp + RandomAffine）。可选修法：加增强后重训 1.5 小时。**不影响"雾图 vs 复原图"的内部对比有效性。**
2. **推理速度**：640×640 下 4 步 518 ms（1.9 fps，RTX 5070）。**不能声称"实时"**，应写"近实时"，并说明 + 蒸馏 + TensorRT 后的预期。
3. **训练/推理分辨率不一致**：训练裁剪 256，推理 640，注意力层的 token 数不同（64² vs 160²）。需在推理时验证是否有伪影；若有，改用滑窗分块推理。

---

## 六、参考：推理开销实测（640×640，含 AMP）

| 采样步数 | 峰值显存 | 单张延时（5070） |
|---|---|---|
| 4 | 1.43 GB | 518 ms |
| 8 | 1.43 GB | 990 ms |
| 15 | 1.43 GB | 1915 ms |
| 20 | 1.43 GB | 2508 ms |
| 50 | 1.43 GB | 6283 ms |

测量脚本：`tools/probe_inference.py`
