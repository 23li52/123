"""
快速实验启动脚本
================
提供简单的命令行接口运行MSFlow实验

使用方法:
    python quick_run.py --dataset mvtec --class bottle --mode baseline
    python quick_run.py --dataset mvtec --class bottle --mode improved
    python quick_run.py --dataset visa --class candle --mode ablation
"""

import os
import sys
import subprocess
import argparse

# 数据集路径
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(PROJECT_ROOT)

MVTEC_PATH = os.path.join(PARENT_DIR, 'mvtec_anomaly_detection')
VISA_PATH = os.path.join(PARENT_DIR, 'VisA_20220922')

# MVTec AD类别
MVTEC_CLASSES = [
    'bottle', 'cable', 'capsule', 'carpet', 'grid',
    'hazelnut', 'leather', 'metal_nut', 'pill', 'screw',
    'tile', 'toothbrush', 'transistor', 'wood', 'zipper'
]

# VisA类别
VISA_CLASSES = [
    'candle', 'capsules', 'cashew', 'chewinggum', 
    'fryum', 'macaroni1', 'macaroni2', 
    'pcb1', 'pcb2', 'pcb3', 'pcb4', 'pipe_fryum'
]

# 推荐的5个MVTec类别
MVTEC_5_CLASSES = ['bottle', 'capsule', 'leather', 'tile', 'transistor']

# 推荐的5个VisA类别
VISA_5_CLASSES = ['candle', 'capsules', 'pcb1', 'pcb2', 'macaroni1']


def run_experiment(dataset, class_name, config, gpu='0', amp=False):
    """运行单个实验"""
    cmd = [
        sys.executable, 'main.py',
        '--mode', 'train',
        '--dataset', dataset,
        '--class-names', class_name,
        '--config', config,
    ]
    
    if amp:
        cmd.append('--amp_enable')
    
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = gpu
    
    print(f"\n运行: {' '.join(cmd)}")
    print(f"数据集: {dataset}, 类别: {class_name}, 配置: {config}")
    
    result = subprocess.run(cmd, env=env, cwd=PROJECT_ROOT)
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser(description='快速运行MSFlow实验')
    
    parser.add_argument('--dataset', type=str, default='mvtec', 
                        choices=['mvtec', 'visa'], help='数据集')
    parser.add_argument('--class', dest='class_name', type=str, default='bottle',
                        help='类别名称')
    parser.add_argument('--classes', type=str, default=None,
                        help='多个类别(逗号分隔), 如: bottle,capsule,leather')
    parser.add_argument('--mode', type=str, default='baseline',
                        choices=['baseline', 'improved', 'ablation', 'all'],
                        help='实验模式')
    parser.add_argument('--gpu', type=str, default='0', help='GPU设备')
    parser.add_argument('--amp', action='store_true', help='使用AMP加速')
    parser.add_argument('--list', action='store_true', help='列出可用类别')
    
    args = parser.parse_args()
    
    # 列出类别
    if args.list:
        print("\n可用类别:")
        print(f"\nMVTec AD ({len(MVTEC_CLASSES)}类):")
        print(f"  全部: {MVTEC_CLASSES}")
        print(f"  推荐5类: {MVTEC_5_CLASSES}")
        print(f"\nVisA ({len(VISA_CLASSES)}类):")
        print(f"  全部: {VISA_CLASSES}")
        print(f"  推荐5类: {VISA_5_CLASSES}")
        return
    
    # 验证数据集
    if args.dataset == 'mvtec':
        if not os.path.exists(MVTEC_PATH):
            print(f"错误: MVTec AD数据集不存在: {MVTEC_PATH}")
            return
        available_classes = MVTEC_CLASSES
    else:
        if not os.path.exists(VISA_PATH):
            print(f"错误: VisA数据集不存在: {VISA_PATH}")
            return
        available_classes = VISA_CLASSES
    
    # 获取类别列表
    if args.classes:
        classes = args.classes.split(',')
    else:
        classes = [args.class_name]
    
    # 验证类别
    for cls in classes:
        if cls not in available_classes:
            print(f"错误: 类别 '{cls}' 不在可用类别中")
            print(f"可用类别: {available_classes}")
            return
    
    # 配置映射
    config_map = {
        'baseline': 'ablation_A0_baseline',
        'improved': 'ablation_A5_full',
    }
    
    ablation_configs = [
        ('A0', 'ablation_A0_baseline', '基线'),
        ('A1', 'ablation_A1_gmm', '+GMM'),
        ('A2', 'ablation_A2_gate', '+Gate'),
        ('A3', 'ablation_A3_palm', '+PALM'),
        ('A4', 'ablation_A4_gmm_gate', '+GMM+Gate'),
        ('A5', 'ablation_A5_full', '完整模型'),
    ]
    
    print("="*60)
    print("MSFlow实验")
    print("="*60)
    print(f"数据集: {args.dataset}")
    print(f"类别: {classes}")
    print(f"模式: {args.mode}")
    print(f"GPU: {args.gpu}")
    print("="*60)
    
    results = []
    
    if args.mode in ['baseline', 'improved']:
        config = config_map[args.mode]
        for cls in classes:
            success = run_experiment(args.dataset, cls, config, args.gpu, args.amp)
            results.append((cls, args.mode, success))
    
    elif args.mode == 'ablation':
        for exp_id, config, desc in ablation_configs:
            for cls in classes:
                print(f"\n>>> {exp_id}: {desc}")
                success = run_experiment(args.dataset, cls, config, args.gpu, args.amp)
                results.append((cls, exp_id, success))
    
    elif args.mode == 'all':
        # 先跑基线和改进
        for mode in ['baseline', 'improved']:
            config = config_map[mode]
            for cls in classes:
                success = run_experiment(args.dataset, cls, config, args.gpu, args.amp)
                results.append((cls, mode, success))
    
    # 打印结果
    print("\n" + "="*60)
    print("实验结果")
    print("="*60)
    for cls, mode, success in results:
        status = "✓" if success else "✗"
        print(f"{status} {cls} - {mode}")


if __name__ == '__main__':
    main()
