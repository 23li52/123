"""
快速运行MVTec 5类消融实验
用于验证改进效果

使用方法:
    python run_ablation_quick.py --gpu 0
"""

import os
import sys
import subprocess
from datetime import datetime

# MVTec 5个推荐类别
MVTEC_5_CLASSES = ['bottle', 'capsule', 'leather', 'tile', 'transistor']

# 消融实验配置
ABLATION_CONFIGS = [
    ('A0', 'ablation_A0_baseline', '基线'),
    ('A1', 'ablation_A1_gmm', '+GMM'),
    ('A2', 'ablation_A2_gate', '+Gate'),
    ('A3', 'ablation_A3_palm', '+PALM'),
    ('A4', 'ablation_A4_gmm_gate', '+GMM+Gate'),
    ('A5', 'ablation_A5_full', '完整模型'),
]


def run_experiment(dataset, class_name, config, gpu='0'):
    """运行单个实验"""
    cmd = [
        sys.executable, 'main.py',
        '--mode', 'train',
        '--dataset', dataset,
        '--class-names', class_name,
        '--config', config,
    ]
    
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = gpu
    
    print(f"\n运行: {' '.join(cmd)}")
    result = subprocess.run(cmd, env=env, cwd=os.path.dirname(os.path.abspath(__file__)))
    return result.returncode == 0


def main():
    import argparse
    parser = argparse.ArgumentParser(description='快速运行MVTec 5类消融实验')
    parser.add_argument('--gpu', type=str, default='0', help='GPU设备')
    parser.add_argument('--start-from', type=str, default=None, 
                        choices=['A0', 'A1', 'A2', 'A3', 'A4', 'A5'],
                        help='从哪个实验开始')
    parser.add_argument('--class', dest='class_name', type=str, default=None,
                        help='只运行指定类别')
    
    args = parser.parse_args()
    
    classes = [args.class_name] if args.class_name else MVTEC_5_CLASSES
    
    print("="*70)
    print("MVTec 5类消融实验")
    print("="*70)
    print(f"类别: {classes}")
    print(f"GPU: {args.gpu}")
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)
    
    results = []
    
    # 确定起始点
    start_idx = 0
    if args.start_from:
        start_idx = next(i for i, (exp_id, _, _) in enumerate(ABLATION_CONFIGS) if exp_id == args.start_from)
    
    # 运行实验
    for exp_id, config, desc in ABLATION_CONFIGS[start_idx:]:
        print(f"\n{'='*70}")
        print(f"实验 {exp_id}: {desc}")
        print(f"{'='*70}")
        
        for cls in classes:
            print(f"\n>>> 类别: {cls}")
            success = run_experiment('mvtec', cls, config, args.gpu)
            results.append((exp_id, cls, desc, success))
    
    # 打印结果摘要
    print("\n" + "="*70)
    print("实验结果摘要")
    print("="*70)
    
    for exp_id, cls, desc, success in results:
        status = "✓" if success else "✗"
        print(f"{status} {exp_id} ({desc}) - {cls}")
    
    print(f"\n完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == '__main__':
    main()