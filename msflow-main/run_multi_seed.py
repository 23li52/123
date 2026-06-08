"""
多种子实验运行器
用于论文中的误差估计（均值±标准差）

使用方法:
    python run_multi_seed.py --dataset mvtec --class bottle --config ablation_A5_full --seeds 9826,1234,5678
"""

import os
import sys
import subprocess
import argparse
import json
import numpy as np
from datetime import datetime

# 推荐种子
DEFAULT_SEEDS = [9826, 1234, 5678]


def run_single_seed(dataset, class_name, config, seed, gpu='0'):
    """运行单个种子的实验"""
    cmd = [
        sys.executable, 'main.py',
        '--mode', 'train',
        '--dataset', dataset,
        '--class-names', class_name,
        '--config', config,
    ]
    
    # 通过环境变量传递种子
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = gpu
    env['EXPERIMENT_SEED'] = str(seed)
    
    print(f"\n运行种子 {seed}: {' '.join(cmd)}")
    
    result = subprocess.run(cmd, env=env, cwd=os.path.dirname(os.path.abspath(__file__)))
    return result.returncode == 0


def collect_results(dataset, class_name, config, seeds):
    """收集多种子实验结果"""
    results = []
    
    for seed in seeds:
        # 构造结果文件路径
        result_file = f"work_dirs/msflow_{dataset}_{class_name}_seed{seed}/results.json"
        
        if os.path.exists(result_file):
            with open(result_file, 'r') as f:
                data = json.load(f)
                results.append({
                    'seed': seed,
                    'det_auroc': data.get('det_auroc', 0),
                    'loc_auroc': data.get('loc_auroc', 0),
                    'loc_pro': data.get('loc_pro', 0),
                })
    
    return results


def compute_statistics(results):
    """计算统计量（均值±标准差）"""
    if not results:
        return None
    
    metrics = {
        'det_auroc': [r['det_auroc'] for r in results],
        'loc_auroc': [r['loc_auroc'] for r in results],
        'loc_pro': [r['loc_pro'] for r in results],
    }
    
    stats = {}
    for name, values in metrics.items():
        stats[name] = {
            'mean': np.mean(values),
            'std': np.std(values),
            'values': values,
        }
    
    return stats


def main():
    parser = argparse.ArgumentParser(description='多种子实验运行器')
    parser.add_argument('--dataset', type=str, default='mvtec', help='数据集')
    parser.add_argument('--class', dest='class_name', type=str, default='bottle', help='类别')
    parser.add_argument('--config', type=str, default='ablation_A5_full', help='配置文件')
    parser.add_argument('--seeds', type=str, default=None, help='种子列表(逗号分隔)')
    parser.add_argument('--gpu', type=str, default='0', help='GPU设备')
    parser.add_argument('--collect-only', action='store_true', help='仅收集结果')
    
    args = parser.parse_args()
    
    # 解析种子
    if args.seeds:
        seeds = [int(s) for s in args.seeds.split(',')]
    else:
        seeds = DEFAULT_SEEDS
    
    print("="*60)
    print("多种子实验")
    print("="*60)
    print(f"数据集: {args.dataset}")
    print(f"类别: {args.class_name}")
    print(f"配置: {args.config}")
    print(f"种子: {seeds}")
    print(f"GPU: {args.gpu}")
    print("="*60)
    
    if not args.collect_only:
        # 运行实验
        print(f"\n开始运行 {len(seeds)} 个种子的实验...")
        
        results = []
        for seed in seeds:
            success = run_single_seed(args.dataset, args.class_name, args.config, seed, args.gpu)
            results.append((seed, success))
        
        print("\n实验完成:")
        for seed, success in results:
            status = "✓" if success else "✗"
            print(f"  {status} 种子 {seed}")
    
    # 收集结果
    print("\n收集结果...")
    results = collect_results(args.dataset, args.class_name, args.config, seeds)
    
    if results:
        stats = compute_statistics(results)
        
        print("\n" + "="*60)
        print("统计结果 (均值 ± 标准差)")
        print("="*60)
        
        for metric in ['det_auroc', 'loc_auroc', 'loc_pro']:
            mean = stats[metric]['mean']
            std = stats[metric]['std']
            values = stats[metric]['values']
            print(f"\n{metric}:")
            print(f"  {mean:.3f} ± {std:.3f}")
            print(f"  原始值: {[f'{v:.3f}' for v in values]}")
        
        # 保存结果
        output_file = f"multi_seed_results_{args.dataset}_{args.class_name}_{args.config}.json"
        with open(output_file, 'w') as f:
            json.dump({
                'dataset': args.dataset,
                'class': args.class_name,
                'config': args.config,
                'seeds': seeds,
                'results': results,
                'statistics': stats,
                'timestamp': datetime.now().isoformat(),
            }, f, indent=2)
        
        print(f"\n结果已保存到: {output_file}")
    else:
        print("未找到结果文件")


if __name__ == '__main__':
    main()