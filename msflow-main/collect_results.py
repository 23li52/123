"""
Experiment Results Collector
============================
Collect and compare results from baseline experiments.
"""

import os
import re
import glob
import pandas as pd
from datetime import datetime


def parse_log_file(log_path):
    """Parse log file to extract metrics"""
    results = {
        'det_auroc': [],
        'loc_auroc': [],
        'loc_pro': []
    }
    
    if not os.path.exists(log_path):
        return None
    
    with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
    
    # Parse Det.AUROC
    det_matches = re.findall(r'Det\.AUROC:\s*([\d.]+)', content)
    if det_matches:
        results['det_auroc'] = [float(x) for x in det_matches]
    
    # Parse Loc.AUROC
    loc_matches = re.findall(r'Loc\.AUROC:\s*([\d.]+)', content)
    if loc_matches:
        results['loc_auroc'] = [float(x) for x in loc_matches]
    
    # Parse Loc.PRO
    pro_matches = re.findall(r'Loc\.PRO:\s*([\d.]+)', content)
    if pro_matches:
        results['loc_pro'] = [float(x) for x in pro_matches]
    
    return results


def get_best_results(results):
    """Get best results from parsed log"""
    if not results:
        return None
    
    best = {}
    if results['det_auroc']:
        best['det_auroc'] = max(results['det_auroc'])
    if results['loc_auroc']:
        best['loc_auroc'] = max(results['loc_auroc'])
    if results['loc_pro']:
        best['loc_pro'] = max(results['loc_pro'])
    
    return best


def collect_results(work_dir='./work_dirs'):
    """Collect all experiment results"""
    all_results = []
    
    if not os.path.exists(work_dir):
        print(f"Work directory not found: {work_dir}")
        return None
    
    # Find all result directories
    for version_dir in glob.glob(os.path.join(work_dir, 'msflow_*')):
        version_name = os.path.basename(version_dir)
        
        for dataset_dir in glob.glob(os.path.join(version_dir, '*')):
            dataset_name = os.path.basename(dataset_dir)
            
            for class_dir in glob.glob(os.path.join(dataset_dir, '*')):
                class_name = os.path.basename(class_dir)
                
                # Look for log files or result files
                log_files = glob.glob(os.path.join(class_dir, '*.log'))
                log_files += glob.glob(os.path.join(class_dir, '*.txt'))
                
                for log_file in log_files:
                    results = parse_log_file(log_file)
                    best = get_best_results(results)
                    
                    if best:
                        # Determine model type from version name
                        model_type = 'baseline'
                        if 'gmm' in version_name or 'palm' in version_name or 'attn' in version_name:
                            model_type = 'improved'
                        
                        all_results.append({
                            'version': version_name,
                            'dataset': dataset_name,
                            'class': class_name,
                            'model_type': model_type,
                            'det_auroc': best.get('det_auroc', 0),
                            'loc_auroc': best.get('loc_auroc', 0),
                            'loc_pro': best.get('loc_pro', 0),
                        })
    
    return pd.DataFrame(all_results) if all_results else None


def print_comparison_table(df):
    """Print comparison table"""
    if df is None or df.empty:
        print("No results found")
        return
    
    print("\n" + "="*80)
    print("Experiment Results Comparison")
    print("="*80)
    
    # Group by dataset and class
    for dataset in df['dataset'].unique():
        print(f"\nDataset: {dataset.upper()}")
        print("-"*60)
        
        dataset_df = df[df['dataset'] == dataset]
        
        for class_name in sorted(dataset_df['class'].unique()):
            class_df = dataset_df[dataset_df['class'] == class_name]
            
            baseline = class_df[class_df['model_type'] == 'baseline']
            improved = class_df[class_df['model_type'] == 'improved']
            
            print(f"\n  {class_name}:")
            
            if not baseline.empty:
                b = baseline.iloc[0]
                print(f"    Baseline:  Det={b['det_auroc']:.3f}  Loc={b['loc_auroc']:.3f}  PRO={b['loc_pro']:.3f}")
            
            if not improved.empty:
                i = improved.iloc[0]
                print(f"    Improved:  Det={i['det_auroc']:.3f}  Loc={i['loc_auroc']:.3f}  PRO={i['loc_pro']:.3f}")
            
            if not baseline.empty and not improved.empty:
                b = baseline.iloc[0]
                i = improved.iloc[0]
                print(f"    Δ (Imp-BL): Det={i['det_auroc']-b['det_auroc']:+.3f}  Loc={i['loc_auroc']-b['loc_auroc']:+.3f}  PRO={i['loc_pro']-b['loc_pro']:+.3f}")
    
    # Summary statistics
    print("\n" + "="*80)
    print("Summary Statistics")
    print("="*80)
    
    for model_type in ['baseline', 'improved']:
        model_df = df[df['model_type'] == model_type]
        if not model_df.empty:
            print(f"\n{model_type.upper()}:")
            print(f"  Avg Det.AUROC: {model_df['det_auroc'].mean():.3f}")
            print(f"  Avg Loc.AUROC: {model_df['loc_auroc'].mean():.3f}")
            print(f"  Avg Loc.PRO:   {model_df['loc_pro'].mean():.3f}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Collect and compare experiment results')
    parser.add_argument('--work-dir', default='./work_dirs', help='Work directory')
    parser.add_argument('--output', default='results_comparison.csv', help='Output CSV file')
    args = parser.parse_args()
    
    df = collect_results(args.work_dir)
    
    if df is not None:
        print_comparison_table(df)
        
        # Save to CSV
        df.to_csv(args.output, index=False)
        print(f"\nResults saved to: {args.output}")
    else:
        print("No results found")


if __name__ == '__main__':
    main()
