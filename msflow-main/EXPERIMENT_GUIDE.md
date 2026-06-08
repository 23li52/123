# 实验配置说明

## 数据集

### 主数据集：MVTec AD
- 15个物体/纹理类别
- 训练集：3629张正常图像
- 测试集：1725张图像（正常+异常）
- 任务：工业异常检测

### 扩展数据集：VisA
- 12个对象子集
- 10821张图像（9621正常 + 1200异常）
- 用于泛化验证

## 推荐实验类别

### MVTec AD（先跑5类）
| 类别 | 类型 | 建议理由 |
|------|------|----------|
| bottle | object | 容易跑出较高结果 |
| capsule | object | 小缺陷，能体现定位能力 |
| leather | texture | 纹理类代表 |
| tile | texture | 局部裂纹明显 |
| transistor | object | 结构复杂，能体现改进价值 |

### VisA（选3-5类做泛化）
| 类别 | 类型 | 说明 |
|------|------|------|
| candle | object | 与MVTec不同 |
| capsules | object | 类似MVTec capsule |
| pcb1 | texture-like | 电路板图案 |
| pcb2 | texture-like | 不同PCB图案 |
| macaroni1 | object | 食品 |

## 模型配置

### 基线模型（Baseline MSFlow）
```python
use_gmm_prior = False
use_palm_loss = False
use_attention = False
```

### 改进模型（Improved MSFlow）
```python
use_gmm_prior = True    # 高斯混合先验
use_palm_loss = True    # 伪异常似然间隔损失
use_attention = True    # 轻量注意力门控
```

## 运行实验

### 1. 快速开始（MVTec 5类对比）
```bash
# 基线模型
python main.py --mode train --dataset mvtec --class-names bottle capsule leather tile transistor --config baseline_msflow

# 改进模型
python main.py --mode train --dataset mvtec --class-names bottle capsule leather tile transistor --config improved_msflow
```

### 2. 使用实验脚本
```bash
# MVTec 5类基线对比
python run_baseline_comparison.py --experiment mvtec5 --gpu 0

# 仅运行基线
python run_baseline_comparison.py --experiment mvtec5 --gpu 0 --baseline-only

# 仅运行改进模型
python run_baseline_comparison.py --experiment mvtec5 --gpu 0 --improved-only

# 全部15类
python run_baseline_comparison.py --experiment mvtec_all --gpu 0

# VisA泛化实验
python run_baseline_comparison.py --experiment visa5 --gpu 0

# 消融实验
python run_baseline_comparison.py --experiment ablation --gpu 0

# 所有实验
python run_baseline_comparison.py --experiment all --gpu 0
```

### 3. 单独运行某个类别
```bash
# 基线
python main.py --mode train --dataset mvtec --class-names bottle --config baseline_msflow

# 改进
python main.py --mode train --dataset mvtec --class-names bottle --config improved_msflow
```

### 4. 使用AMP加速
```bash
python main.py --mode train --dataset mvtec --class-names bottle --config improved_msflow --amp_enable
```

## 消融实验

| 配置 | GMM | PALM | Attention | 目的 |
|------|-----|------|-----------|------|
| baseline_msflow | ❌ | ❌ | ❌ | 原始基线 |
| ablation_gmm_only | ✅ | ❌ | ❌ | GMM有效性 |
| ablation_palm_only | ❌ | ✅ | ❌ | PALM有效性 |
| ablation_attention_only | ❌ | ❌ | ✅ | Attention有效性 |
| ablation_gmm_palm | ✅ | ✅ | ❌ | 组合效果 |
| improved_msflow | ✅ | ✅ | ✅ | 最终模型 |

## 收集结果

```bash
python collect_results.py --work-dir ./work_dirs
```

## 辅助基线（Anomalib）

如需对比FastFlow和PatchCore：

```bash
# 安装Anomalib
pip install anomalib

# FastFlow
python -m anomalib train --model fastflow --dataset mvtec --category bottle

# PatchCore
python -m anomalib train --model patchcore --dataset mvtec --category bottle
```

## 实验顺序建议

1. **第一步**：MVTec 5类基线对比
   ```bash
   python run_baseline_comparison.py --experiment mvtec5 --gpu 0
   ```

2. **第二步**：消融实验（验证各模块有效性）
   ```bash
   python run_baseline_comparison.py --experiment ablation --gpu 0
   ```

3. **第三步**：MVTec全类别（如果时间允许）
   ```bash
   python run_baseline_comparison.py --experiment mvtec_all --gpu 0
   ```

4. **第四步**：VisA泛化验证
   ```bash
   python run_baseline_comparison.py --experiment visa5 --gpu 0
   ```

5. **第五步**：收集汇总结果
   ```bash
   python collect_results.py
   ```

## 预期结果

根据MSFlow论文，基线模型在MVTec AD上应达到：
- Det.AUROC: ~99.7%
- Loc.AUROC: ~98.8%
- Loc.PRO: ~97.1%

改进模型应在此基础上有所提升。
