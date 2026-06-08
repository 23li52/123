"""
Baseline Comparison Experiment Runner
=====================================
Run experiments for MSFlow baseline vs improved model comparison.

Usage:
    python run_baseline_comparison.py --experiment mvtec5 --gpu 0
    python run_baseline_comparison.py --experiment all --gpu 0
"""

import os
import sys
import subprocess
import argparse
import time
from datetime import datetime

# Experiment configurations
EXPERIMENTS = {
    # MVTec AD experiments
    'mvtec5_baseline': {
        'dataset': 'mvtec',
        'classes': ['bottle', 'capsule', 'leather', 'tile', 'transistor'],
        'model': 'baseline',
        'description': 'MVTec 5-class baseline MSFlow'
    },
    'mvtec5_improved': {
        'dataset': 'mvtec',
        'classes': ['bottle', 'capsule', 'leather', 'tile', 'transistor'],
        'model': 'improved',
        'description': 'MVTec 5-class improved MSFlow'
    },
    'mvtec_all_baseline': {
        'dataset': 'mvtec',
        'classes': 'all',
        'model': 'baseline',
        'description': 'MVTec full 15-class baseline MSFlow'
    },
    'mvtec_all_improved': {
        'dataset': 'mvtec',
        'classes': 'all',
        'model': 'improved',
        'description': 'MVTec full 15-class improved MSFlow'
    },
    # VisA experiments
    'visa5_baseline': {
        'dataset': 'visa',
        'classes': ['candle', 'capsules', 'pcb1', 'pcb2', 'macaroni1'],
        'model': 'baseline',
        'description': 'VisA 5-class baseline MSFlow'
    },
    'visa5_improved': {
        'dataset': 'visa',
        'classes': ['candle', 'capsules', 'pcb1', 'pcb2', 'macaroni1'],
        'model': 'improved',
        'description': 'VisA 5-class improved MSFlow'
    },
}

# Ablation experiments
ABLATION_EXPERIMENTS = {
    'ablation_gmm': {
        'dataset': 'mvtec',
        'classes': ['bottle', 'capsule', 'leather', 'tile', 'transistor'],
        'config': 'ablation_gmm_only',
        'description': 'Ablation: GMM prior only'
    },
    'ablation_palm': {
        'dataset': 'mvtec',
        'classes': ['bottle', 'capsule', 'leather', 'tile', 'transistor'],
        'config': 'ablation_palm_only',
        'description': 'Ablation: PALM loss only'
    },
    'ablation_attention': {
        'dataset': 'mvtec',
        'classes': ['bottle', 'capsule', 'leather', 'tile', 'transistor'],
        'config': 'ablation_attention_only',
        'description': 'Ablation: Attention gate only'
    },
    'ablation_gmm_palm': {
        'dataset': 'mvtec',
        'classes': ['bottle', 'capsule', 'leather', 'tile', 'transistor'],
        'config': 'ablation_gmm_palm',
        'description': 'Ablation: GMM + PALM'
    },
}


def run_command(cmd, env=None):
    """Run command and return output"""
    process = subprocess.Popen(
        cmd, 
        env=env, 
        shell=True,
        stdout=subprocess.PIPE, 
        stderr=subprocess.STDOUT,
        text=True,
        encoding='utf-8',
        errors='replace'
    )
    
    output = []
    for line in process.stdout:
        print(line, end='')
        output.append(line)
    
    process.wait()
    return process.returncode, ''.join(output)


def run_experiment(exp_name, exp_config, gpu='0', amp=False):
    """Run single experiment"""
    print(f"\n{'='*70}")
    print(f"Experiment: {exp_name}")
    print(f"Description: {exp_config['description']}")
    print(f"{'='*70}")
    
    # Build command
    cmd_parts = [
        f'set CUDA_VISIBLE_DEVICES={gpu} &&',
        sys.executable, 'main.py',
        '--mode', 'train',
        '--dataset', exp_config['dataset'],
    ]
    
    # Handle classes
    if exp_config['classes'] == 'all':
        cmd_parts.extend(['--class-names', 'all'])
    else:
        cmd_parts.extend(['--class-names'] + exp_config['classes'])
    
    # Model configuration
    if 'model' in exp_config:
        config_name = 'baseline_msflow' if exp_config['model'] == 'baseline' else 'improved_msflow'
        cmd_parts.extend(['--config', config_name])
    elif 'config' in exp_config:
        cmd_parts.extend(['--config', exp_config['config']])
    
    if amp:
        cmd_parts.append('--amp_enable')
    
    cmd = ' '.join(cmd_parts)
    print(f"Command: {cmd}\n")
    
    start_time = time.time()
    returncode, output = run_command(cmd)
    elapsed = time.time() - start_time
    
    result = {
        'name': exp_name,
        'returncode': returncode,
        'elapsed': elapsed,
        'success': returncode == 0
    }
    
    print(f"\nExperiment {exp_name} {'completed successfully' if result['success'] else 'failed'}")
    print(f"Time elapsed: {elapsed/60:.1f} minutes")
    
    return result


def main():
    parser = argparse.ArgumentParser(description='Run baseline comparison experiments')
    parser.add_argument('--experiment', type=str, default='mvtec5',
                        help='Experiment to run: mvtec5, mvtec_all, visa5, all, ablation')
    parser.add_argument('--gpu', type=str, default='0', help='GPU device')
    parser.add_argument('--amp', action='store_true', help='Use AMP')
    parser.add_argument('--baseline-only', action='store_true', help='Run baseline only')
    parser.add_argument('--improved-only', action='store_true', help='Run improved only')
    args = parser.parse_args()
    
    # Determine which experiments to run
    to_run = []
    
    if args.experiment == 'all':
        to_run = list(EXPERIMENTS.keys())
    elif args.experiment == 'ablation':
        to_run = list(ABLATION_EXPERIMENTS.keys())
    elif args.experiment == 'mvtec5':
        if args.baseline_only:
            to_run = ['mvtec5_baseline']
        elif args.improved_only:
            to_run = ['mvtec5_improved']
        else:
            to_run = ['mvtec5_baseline', 'mvtec5_improved']
    elif args.experiment == 'mvtec_all':
        if args.baseline_only:
            to_run = ['mvtec_all_baseline']
        elif args.improved_only:
            to_run = ['mvtec_all_improved']
        else:
            to_run = ['mvtec_all_baseline', 'mvtec_all_improved']
    elif args.experiment == 'visa5':
        if args.baseline_only:
            to_run = ['visa5_baseline']
        elif args.improved_only:
            to_run = ['visa5_improved']
        else:
            to_run = ['visa5_baseline', 'visa5_improved']
    else:
        if args.experiment in EXPERIMENTS:
            to_run = [args.experiment]
        elif args.experiment in ABLATION_EXPERIMENTS:
            to_run = [args.experiment]
        else:
            print(f"Unknown experiment: {args.experiment}")
            return
    
    # Print experiment plan
    print(f"\n{'#'*70}")
    print(f"Experiment Plan - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#'*70}")
    print(f"GPU: {args.gpu}")
    print(f"AMP: {args.amp}")
    print(f"\nExperiments to run ({len(to_run)}):")
    
    all_experiments = {**EXPERIMENTS, **ABLATION_EXPERIMENTS}
    for exp_name in to_run:
        exp = all_experiments.get(exp_name, {})
        print(f"  - {exp_name}: {exp.get('description', 'Unknown')}")
    
    print()
    
    # Run experiments
    results = []
    for exp_name in to_run:
        exp_config = all_experiments.get(exp_name)
        if exp_config:
            result = run_experiment(exp_name, exp_config, args.gpu, args.amp)
            results.append(result)
    
    # Print summary
    print(f"\n{'#'*70}")
    print("Experiment Summary")
    print(f"{'#'*70}")
    
    for result in results:
        status = "✓ SUCCESS" if result['success'] else "✗ FAILED"
        print(f"{result['name']}: {status} ({result['elapsed']/60:.1f} min)")
    
    total_time = sum(r['elapsed'] for r in results)
    print(f"\nTotal time: {total_time/60:.1f} minutes")
    print(f"Success rate: {sum(r['success'] for r in results)}/{len(results)}")


if __name__ == '__main__':
    main()
