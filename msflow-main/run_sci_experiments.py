"""
SCI标准实验运行器
=================
按照SCI论文标准结构运行完整实验。

实验设计：
1. 主对比实验：PatchCore, FastFlow, MSFlow原模型, GM-Gated-MSFlow
2. 消融实验：A0-A5
3. 参数敏感性实验：GMM K, margin m, 损失权重λ, 分辨率, backbone
"""

import os
import sys
import subprocess
import argparse
import time
from datetime import datetime

# ============================================================
# 实验配置定义
# ============================================================

# 主对比实验
MAIN_COMPARISON = {
    'PatchCore': {
        'type': 'anomalib',
        'model': 'patchcore',
        'description': 'PatchCore (非NF强基线)'
    },
    'FastFlow': {
        'type': 'anomalib',
        'model': 'fastflow',
        'description': 'FastFlow (NF基线)'
    },
    'MSFlow_Baseline': {
        'type': 'msflow',
        'config': 'ablation_A0_baseline',
        'description': 'MSFlow原模型 (NF基线)'
    },
    'GM_Gated_MSFlow': {
        'type': 'msflow',
        'config': 'ablation_A5_full',
        'description': 'GM-Gated-MSFlow (本文方法)'
    }
}

# 消融实验 A0-A5
ABLATION_STUDY = {
    'A0': {
        'config': 'ablation_A0_baseline',
        'description': 'MSFlow原模型 (原始基线)',
        'gmm': False, 'gate': False, 'palm': False
    },
    'A1': {
        'config': 'ablation_A1_gmm',
        'description': 'MSFlow + GMM Prior (验证混合先验)',
        'gmm': True, 'gate': False, 'palm': False
    },
    'A2': {
        'config': 'ablation_A2_gate',
        'description': 'MSFlow + Gate Coupling (验证注意力门控)',
        'gmm': False, 'gate': True, 'palm': False
    },
    'A3': {
        'config': 'ablation_A3_palm',
        'description': 'MSFlow + Pseudo Anomaly Margin (验证PALM)',
        'gmm': False, 'gate': False, 'palm': True
    },
    'A4': {
        'config': 'ablation_A4_gmm_gate',
        'description': 'MSFlow + GMM + Gate (两模块组合)',
        'gmm': True, 'gate': True, 'palm': False
    },
    'A5': {
        'config': 'ablation_A5_full',
        'description': 'MSFlow + GMM + Gate + Margin (最终模型)',
        'gmm': True, 'gate': True, 'palm': True
    }
}

# 参数敏感性实验
PARAM_SENSITIVITY = {
    # GMM分量数 K
    'GMM_K1': {'config': 'sensitivity_gmm_k1', 'param': 'K=1'},
    'GMM_K2': {'config': 'sensitivity_gmm_k2', 'param': 'K=2'},
    'GMM_K4': {'config': 'sensitivity_gmm_k4', 'param': 'K=4'},
    'GMM_K8': {'config': 'sensitivity_gmm_k8', 'param': 'K=8'},
    # Margin m
    'Margin_05': {'config': 'sensitivity_margin_05', 'param': 'm=0.5'},
    'Margin_10': {'config': 'sensitivity_margin_10', 'param': 'm=1.0'},
    'Margin_20': {'config': 'sensitivity_margin_20', 'param': 'm=2.0'},
    # 损失权重 λ
    'Weight_00': {'config': 'sensitivity_weight_00', 'param': 'λ=0'},
    'Weight_005': {'config': 'sensitivity_weight_005', 'param': 'λ=0.05'},
    'Weight_01': {'config': 'sensitivity_weight_01', 'param': 'λ=0.1'},
    'Weight_02': {'config': 'sensitivity_weight_02', 'param': 'λ=0.2'},
}

# Backbone实验
BACKBONE_EXPERIMENTS = {
    'ResNet18': {'extractor': 'resnet18', 'description': 'ResNet18 backbone'},
    'WideResNet50': {'extractor': 'wide_resnet50_2', 'description': 'WideResNet50 backbone'},
}

# 分辨率实验
RESOLUTION_EXPERIMENTS = {
    'Res224': {'input_size': (224, 224), 'description': '224x224 input'},
    'Res256': {'input_size': (256, 256), 'description': '256x256 input'},
    'Res512': {'input_size': (512, 512), 'description': '512x512 input'},
}


def run_command(cmd, cwd=None):
    """运行命令"""
    print(f"Running: {cmd}")
    process = subprocess.Popen(
        cmd, shell=True, cwd=cwd,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding='utf-8', errors='replace'
    )
    
    for line in process.stdout:
        print(line, end='')
    
    process.wait()
    return process.returncode


def run_msflow_experiment(config_name, dataset, class_name, gpu, extra_args=''):
    """运行MSFlow实验"""
    cmd = f"set CUDA_VISIBLE_DEVICES={gpu}&& {sys.executable} main.py --mode train --dataset {dataset} --class-names {class_name} --config {config_name} {extra_args}"
    return run_command(cmd)


def run_anomalib_experiment(model, dataset, class_name, gpu):
    """运行Anomalib实验 (PatchCore/FastFlow)"""
    cmd = f"set CUDA_VISIBLE_DEVICES={gpu}&& python -m anomalib train --model {model} --dataset {dataset} --category {class_name}"
    return run_command(cmd)


def print_experiment_table():
    """打印实验设计表格"""
    print("\n" + "="*80)
    print("SCI标准实验设计")
    print("="*80)
    
    # 主对比实验
    print("\n【主对比实验】")
    print("-"*60)
    print(f"{'方法':<25} {'是否NF':<10} {'数据集':<20}")
    print("-"*60)
    print(f"{'PatchCore':<25} {'否':<10} {'MVTec AD / VisA':<20}")
    print(f"{'FastFlow':<25} {'是':<10} {'MVTec AD / VisA':<20}")
    print(f"{'MSFlow原模型':<25} {'是':<10} {'MVTec AD / VisA':<20}")
    print(f"{'GM-Gated-MSFlow (本文)':<25} {'是':<10} {'MVTec AD / VisA':<20}")
    
    # 消融实验
    print("\n【消融实验 A0-A5】")
    print("-"*60)
    print(f"{'编号':<6} {'模型结构':<35} {'GMM':<6} {'Gate':<6} {'PALM':<6}")
    print("-"*60)
    for exp_id, exp in ABLATION_STUDY.items():
        gmm = '✓' if exp['gmm'] else '✗'
        gate = '✓' if exp['gate'] else '✗'
        palm = '✓' if exp['palm'] else '✗'
        print(f"{exp_id:<6} {exp['description']:<35} {gmm:<6} {gate:<6} {palm:<6}")
    
    # 参数敏感性
    print("\n【参数敏感性实验】")
    print("-"*60)
    print("GMM分量数 K: 1, 2, 4, 8")
    print("Margin m: 0.5, 1.0, 2.0")
    print("损失权重 λ: 0, 0.05, 0.1, 0.2")
    print("输入分辨率: 224, 256, 512")
    print("Backbone: ResNet18, WideResNet50")
    
    print("\n" + "="*80)


def main():
    parser = argparse.ArgumentParser(description='SCI标准实验运行器')
    parser.add_argument('--experiment', type=str, default='all',
                        choices=['all', 'main', 'ablation', 'sensitivity', 'backbone', 'resolution',
                                 'A0', 'A1', 'A2', 'A3', 'A4', 'A5'],
                        help='实验类型')
    parser.add_argument('--gpu', type=str, default='0', help='GPU设备')
    parser.add_argument('--dataset', type=str, default='mvtec', help='数据集')
    parser.add_argument('--class-name', type=str, default='bottle', help='类别')
    parser.add_argument('--classes', type=str, default='bottle,capsule,leather,tile,transistor',
                        help='多个类别(逗号分隔)')
    parser.add_argument('--amp', action='store_true', help='使用AMP')
    parser.add_argument('--dry-run', action='store_true', help='仅打印命令不执行')
    args = parser.parse_args()
    
    # 打印实验设计
    print_experiment_table()
    
    # 获取类别列表
    classes = args.classes.split(',')
    
    # AMP参数
    extra_args = '--amp_enable' if args.amp else ''
    
    print(f"\n实验设置:")
    print(f"  GPU: {args.gpu}")
    print(f"  数据集: {args.dataset}")
    print(f"  类别: {classes}")
    print(f"  AMP: {args.amp}")
    
    results = []
    
    if args.experiment == 'main':
        # 主对比实验
        print("\n" + "="*60)
        print("运行主对比实验")
        print("="*60)
        
        for exp_name, exp_config in MAIN_COMPARISON.items():
            for cls in classes:
                print(f"\n>>> {exp_name} - {cls}")
                
                if args.dry_run:
                    print(f"  [DRY RUN] Would run: {exp_name} on {cls}")
                    continue
                
                start = time.time()
                
                if exp_config['type'] == 'anomalib':
                    ret = run_anomalib_experiment(
                        exp_config['model'], args.dataset, cls, args.gpu
                    )
                else:
                    ret = run_msflow_experiment(
                        exp_config['config'], args.dataset, cls, args.gpu, extra_args
                    )
                
                elapsed = time.time() - start
                results.append({
                    'name': f"{exp_name}_{cls}",
                    'success': ret == 0,
                    'time': elapsed
                })
    
    elif args.experiment in ['ablation', 'all'] or args.experiment in ABLATION_STUDY:
        # 消融实验
        print("\n" + "="*60)
        print("运行消融实验")
        print("="*60)
        
        exps_to_run = [args.experiment] if args.experiment in ABLATION_STUDY else list(ABLATION_STUDY.keys())
        
        for exp_id in exps_to_run:
            exp = ABLATION_STUDY[exp_id]
            for cls in classes:
                print(f"\n>>> {exp_id}: {exp['description']} - {cls}")
                
                if args.dry_run:
                    print(f"  [DRY RUN] Would run: {exp_id} on {cls}")
                    continue
                
                start = time.time()
                ret = run_msflow_experiment(
                    exp['config'], args.dataset, cls, args.gpu, extra_args
                )
                elapsed = time.time() - start
                results.append({
                    'name': f"{exp_id}_{cls}",
                    'success': ret == 0,
                    'time': elapsed
                })
    
    elif args.experiment == 'sensitivity':
        # 参数敏感性实验
        print("\n" + "="*60)
        print("运行参数敏感性实验")
        print("="*60)
        
        for exp_name, exp in PARAM_SENSITIVITY.items():
            print(f"\n>>> {exp_name}: {exp['param']}")
            
            if args.dry_run:
                print(f"  [DRY RUN] Would run: {exp_name}")
                continue
            
            start = time.time()
            ret = run_msflow_experiment(
                exp['config'], args.dataset, args.class_name, args.gpu, extra_args
            )
            elapsed = time.time() - start
            results.append({
                'name': exp_name,
                'success': ret == 0,
                'time': elapsed
            })
    
    elif args.experiment == 'backbone':
        # Backbone实验
        print("\n" + "="*60)
        print("运行Backbone实验")
        print("="*60)
        
        for exp_name, exp in BACKBONE_EXPERIMENTS.items():
            print(f"\n>>> {exp_name}: {exp['description']}")
            
            if args.dry_run:
                print(f"  [DRY RUN] Would run with extractor: {exp['extractor']}")
                continue
            
            start = time.time()
            cmd = f"set CUDA_VISIBLE_DEVICES={args.gpu}&& {sys.executable} main.py --mode train --dataset {args.dataset} --class-names {args.class_name} --config ablation_A5_full --extractor {exp['extractor']} {extra_args}"
            ret = run_command(cmd)
            elapsed = time.time() - start
            results.append({
                'name': exp_name,
                'success': ret == 0,
                'time': elapsed
            })
    
    elif args.experiment == 'resolution':
        # 分辨率实验
        print("\n" + "="*60)
        print("运行分辨率实验")
        print("="*60)
        
        for exp_name, exp in RESOLUTION_EXPERIMENTS.items():
            print(f"\n>>> {exp_name}: {exp['description']}")
            
            if args.dry_run:
                print(f"  [DRY RUN] Would run with input_size: {exp['input_size']}")
                continue
            
            # 注意：需要修改default.py或通过代码设置input_size
            print(f"  请手动设置 input_size = {exp['input_size']} 在 default.py 中")
    
    # 打印结果摘要
    if results and not args.dry_run:
        print("\n" + "="*60)
        print("实验结果摘要")
        print("="*60)
        for r in results:
            status = "✓" if r['success'] else "✗"
            print(f"{status} {r['name']}: {r['time']/60:.1f} min")
        
        total = sum(r['time'] for r in results)
        success = sum(1 for r in results if r['success'])
        print(f"\n总计: {total/60:.1f} 分钟, 成功率: {success}/{len(results)}")


if __name__ == '__main__':
    main()
