# SCI标准实验设计文档

## 一、主对比实验

### 实验表格

| 方法 | 是否NF | 数据集 | 指标 |
|------|--------|--------|------|
| PatchCore | 否 | MVTec AD / VisA | I-AUROC, P-AUROC, PRO |
| FastFlow | 是 | MVTec AD / VisA | I-AUROC, P-AUROC, PRO |
| MSFlow原模型 | 是 | MVTec AD / VisA | I-AUROC, P-AUROC, PRO |
| **GM-Gated-MSFlow (本文)** | 是 | MVTec AD / VisA | I-AUROC, P-AUROC, PRO |

### 核心目标

本文模型至少需要在以下一项超过原MSFlow：
- 平均 image-level AUROC
- 平均 pixel-level AUROC
- 平均 PRO
- 小样本类别上更稳定
- 推理速度或参数量更优
- 多类别统一训练更好

---

## 二、消融实验设计

### 必做消融表

| 实验编号 | 模型结构 | GMM | Gate | PALM | 目的 |
|----------|----------|-----|------|------|------|
| A0 | MSFlow原模型 | ✗ | ✗ | ✗ | 原始基线 |
| A1 | MSFlow + GMM Prior | ✓ | ✗ | ✗ | 验证混合先验是否有效 |
| A2 | MSFlow + Gate Coupling | ✗ | ✓ | ✗ | 验证注意力门控是否有效 |
| A3 | MSFlow + Pseudo Anomaly Margin | ✗ | ✗ | ✓ | 验证伪异常间隔损失是否有效 |
| A4 | MSFlow + GMM + Gate | ✓ | ✓ | ✗ | 验证两个结构模块组合 |
| A5 | MSFlow + GMM + Gate + Margin | ✓ | ✓ | ✓ | 最终模型 |

### 配置文件对应

| 实验编号 | 配置文件 |
|----------|----------|
| A0 | `configs/ablation_A0_baseline.py` |
| A1 | `configs/ablation_A1_gmm.py` |
| A2 | `configs/ablation_A2_gate.py` |
| A3 | `configs/ablation_A3_palm.py` |
| A4 | `configs/ablation_A4_gmm_gate.py` |
| A5 | `configs/ablation_A5_full.py` |

---

## 三、参数敏感性实验

### GMM分量数 K

| K值 | 配置文件 |
|-----|----------|
| 1 | `configs/sensitivity_gmm_k1.py` |
| 2 | `configs/sensitivity_gmm_k2.py` |
| 4 | `configs/sensitivity_gmm_k4.py` |
| 8 | `configs/sensitivity_gmm_k8.py` |

### Margin m

| m值 | 配置文件 |
|-----|----------|
| 0.5 | `configs/sensitivity_margin_05.py` |
| 1.0 | `configs/sensitivity_margin_10.py` |
| 2.0 | `configs/sensitivity_margin_20.py` |

### 损失权重 λ

| λ值 | 配置文件 |
|-----|----------|
| 0 | `configs/sensitivity_weight_00.py` |
| 0.05 | `configs/sensitivity_weight_005.py` |
| 0.1 | `configs/sensitivity_weight_01.py` |
| 0.2 | `configs/sensitivity_weight_02.py` |

### 输入分辨率

| 分辨率 | 说明 |
|--------|------|
| 224×224 | 轻量输入 |
| 256×256 | 中等输入 |
| 512×512 | 标准输入 |

### Backbone

| Backbone | 参数量 | 说明 |
|----------|--------|------|
| ResNet18 | ~11M | 轻量级 |
| WideResNet50 | ~68M | 标准配置 |

---

## 四、运行实验

### 快速开始

```bash
# 查看实验设计
python run_sci_experiments.py --dry-run

# 运行消融实验 (推荐先跑)
python run_sci_experiments.py --experiment ablation --gpu 0 --classes bottle,capsule,leather

# 运行单个消融实验
python run_sci_experiments.py --experiment A0 --gpu 0 --class-name bottle
python run_sci_experiments.py --experiment A5 --gpu 0 --class-name bottle

# 运行参数敏感性实验
python run_sci_experiments.py --experiment sensitivity --gpu 0 --class-name bottle

# 运行backbone对比
python run_sci_experiments.py --experiment backbone --gpu 0 --class-name bottle

# 运行全部实验
python run_sci_experiments.py --experiment all --gpu 0
```

### 单独运行MSFlow实验

```bash
# A0: 基线
python main.py --mode train --dataset mvtec --class-names bottle --config ablation_A0_baseline

# A5: 最终模型
python main.py --mode train --dataset mvtec --class-names bottle --config ablation_A5_full
```

### 运行Anomalib基线 (PatchCore/FastFlow)

```bash
# 安装Anomalib
pip install anomalib

# PatchCore
python -m anomalib train --model patchcore --dataset mvtec --category bottle

# FastFlow
python -m anomalib train --model fastflow --dataset mvtec --category bottle
```

---

## 五、实验顺序建议

### 阶段一：验证改进有效性（消融实验）
```bash
# MVTec 5类消融实验
python run_sci_experiments.py --experiment ablation --gpu 0 --classes bottle,capsule,leather,tile,transistor
```

### 阶段二：参数敏感性分析
```bash
python run_sci_experiments.py --experiment sensitivity --gpu 0 --class-name bottle
```

### 阶段三：主对比实验
```bash
# MSFlow基线 vs 本文方法
python run_sci_experiments.py --experiment main --gpu 0
```

### 阶段四：全类别验证
```bash
# MVTec全15类
python main.py --mode train --dataset mvtec --class-names all --config ablation_A5_full

# VisA泛化
python main.py --mode train --dataset visa --class-names candle,capsules,pcb1,pcb2,macaroni1 --config ablation_A5_full
```

---

## 六、结果收集

```bash
python collect_results.py --work-dir ./work_dirs --output sci_results.csv
```

---

## 七、预期结果格式

### 主对比实验表格（论文用）

| 方法 | MVTec I-AUROC | MVTec P-AUROC | MVTec PRO | VisA I-AUROC | VisA P-AUROC |
|------|---------------|---------------|-----------|--------------|--------------|
| PatchCore | - | - | - | - | - |
| FastFlow | - | - | - | - | - |
| MSFlow | 99.7 | 98.8 | 97.1 | - | - |
| **Ours** | **?** | **?** | **?** | **?** | **?** |

### 消融实验表格（论文用）

| 方法 | I-AUROC | P-AUROC | PRO |
|------|---------|---------|-----|
| A0 (Baseline) | - | - | - |
| A1 (+GMM) | - | - | - |
| A2 (+Gate) | - | - | - |
| A3 (+PALM) | - | - | - |
| A4 (+GMM+Gate) | - | - | - |
| A5 (Full) | - | - | - |

### 参数敏感性表格（论文用）

| K | I-AUROC | P-AUROC |
|---|---------|---------|
| 1 | - | - |
| 2 | - | - |
| 4 | - | - |
| 8 | - | - |

| m | I-AUROC | P-AUROC |
|---|---------|---------|
| 0.5 | - | - |
| 1.0 | - | - |
| 2.0 | - | - |

| λ | I-AUROC | P-AUROC |
|---|---------|---------|
| 0 | - | - |
| 0.05 | - | - |
| 0.1 | - | - |
| 0.2 | - | - |
