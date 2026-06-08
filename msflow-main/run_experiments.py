"""Experiment runner for baseline comparison"""
import os
import subprocess
import argparse

def run_experiment(config_name, dataset='mvtec', class_names='all', gpu='0'):
    """Run experiment with specified configuration"""
    config_path = f'configs/{config_name}.py'
    
    if not os.path.exists(config_path):
        print(f"Error: Config file {config_path} not found!")
        return
    
    cmd = [
        'python', 'main.py',
        '--mode', 'train',
        '--dataset', dataset,
        '--class-names', class_names,
        '--config', config_name
    ]
    
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = gpu
    
    print(f"\n{'='*60}")
    print(f"Running experiment: {config_name}")
    print(f"Dataset: {dataset}")
    print(f"Command: {' '.join(cmd)}")
    print(f"{'='*60}")
    
    process = subprocess.Popen(cmd, env=env, cwd='.', stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    stdout, stderr = process.communicate()
    
    if process.returncode != 0:
        print(f"Error running {config_name}:")
        print(stderr)
    else:
        print(f"Experiment {config_name} completed successfully")
        print(stdout[-2000:] if len(stdout) > 2000 else stdout)

def main():
    parser = argparse.ArgumentParser(description='Run baseline comparison experiments')
    parser.add_argument('--gpu', default='0', type=str, help='GPU device to use')
    parser.add_argument('--dataset', default='mvtec', choices=['mvtec', 'visa'], help='Dataset')
    parser.add_argument('--class-names', default='all', type=str, help='Class names')
    parser.add_argument('--experiments', default='all', type=str, 
                        help='Experiments to run: all, baseline, improved, ablation')
    args = parser.parse_args()
    
    experiments = {
        'baseline_msflow': 'Baseline MSFlow (original)',
        'improved_msflow': 'Improved MSFlow (all enhancements)',
        'ablation_gmm_only': 'Ablation: GMM only',
        'ablation_palm_only': 'Ablation: PALM only',
        'ablation_attention_only': 'Ablation: Attention only',
        'ablation_gmm_palm': 'Ablation: GMM + PALM',
    }
    
    to_run = []
    if args.experiments == 'all':
        to_run = list(experiments.keys())
    elif args.experiments == 'baseline':
        to_run = ['baseline_msflow']
    elif args.experiments == 'improved':
        to_run = ['improved_msflow']
    elif args.experiments == 'ablation':
        to_run = ['ablation_gmm_only', 'ablation_palm_only', 'ablation_attention_only', 'ablation_gmm_palm']
    else:
        to_run = args.experiments.split(',')
    
    print(f"Running {len(to_run)} experiments:")
    for exp in to_run:
        print(f"  - {exp}: {experiments.get(exp, 'Unknown')}")
    
    for exp_name in to_run:
        run_experiment(exp_name, args.dataset, args.class_names, args.gpu)

if __name__ == '__main__':
    main()