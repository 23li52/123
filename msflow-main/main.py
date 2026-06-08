import os, random
import numpy as np
import torch
import argparse
import wandb

from train import train

def init_seeds(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def parsing_args(c):
    parser = argparse.ArgumentParser(description='msflow')
    parser.add_argument('--dataset', default='mvtec', type=str, 
                        choices=['mvtec', 'visa'], help='dataset name')
    parser.add_argument('--mode', default='train', type=str, 
                        help='train or test.')
    parser.add_argument('--amp_enable', action='store_true', default=False, 
                        help='use amp or not.')
    parser.add_argument('--wandb_enable', action='store_true', default=False, 
                        help='use wandb for result logging or not.')
    parser.add_argument('--resume', action='store_true', default=False, 
                        help='resume training or not.')
    parser.add_argument('--eval_ckpt', default='', type=str, 
                        help='checkpoint path for evaluation.')
    parser.add_argument('--class-names', default=['all'], type=str, nargs='+', 
                        help='class names for training')
    parser.add_argument('--lr', default=1e-4, type=float, 
                        help='learning rate')
    parser.add_argument('--batch-size', default=8, type=int, 
                        help='train batch size')
    parser.add_argument('--meta-epochs', default=25, type=int,
                        help='number of meta epochs to train')
    parser.add_argument('--sub-epochs', default=4, type=int,
                        help='number of sub epochs to train')
    parser.add_argument('--extractor', default='wide_resnet50_2', type=str, 
                        help='feature extractor')
    parser.add_argument('--pool-type', default='avg', type=str, 
                        help='pool type for extracted feature maps')
    parser.add_argument('--parallel-blocks', default=[2, 5, 8], type=int, metavar='L', nargs='+',
                        help='number of flow blocks used in parallel flows.')
    parser.add_argument('--pro-eval', action='store_true', default=False, 
                        help='evaluate the pro score or not.')
    parser.add_argument('--pro-eval-interval', default=4, type=int, 
                        help='interval for pro evaluation.')
    
    # Model configuration
    parser.add_argument('--config', default='', type=str,
                        help='Configuration file name (without .py extension) in configs/')
    parser.add_argument('--use-gmm-prior', action='store_true', default=None,
                        help='Use GMM prior instead of single Gaussian')
    parser.add_argument('--use-palm-loss', action='store_true', default=None,
                        help='Use PALM loss')
    parser.add_argument('--use-attention', action='store_true', default=None,
                        help='Use attention gate in coupling subnet')

    args = parser.parse_args()

    for k, v in vars(args).items():
        setattr(c, k, v)
    
    # Load config file if specified
    if c.config:
        config_path = f'configs/{c.config}.py'
        if os.path.exists(config_path):
            print(f"Loading config: {config_path}")
            config_vars = {}
            exec(open(config_path).read(), config_vars)
            for key, value in config_vars.items():
                if not key.startswith('_'):
                    setattr(c, key, value)
    
    # Command line arguments override config file
    if args.use_gmm_prior is not None:
        setattr(c, 'use_gmm_prior', args.use_gmm_prior)
    if args.use_palm_loss is not None:
        setattr(c, 'use_palm_loss', args.use_palm_loss)
    if args.use_attention is not None:
        setattr(c, 'use_attention', args.use_attention)
    
    if c.dataset == 'mvtec':
        from datasets import MVTEC_CLASS_NAMES
        setattr(c, 'data_path', './data/MVTec')
        if c.class_names == ['all']:
            setattr(c, 'class_names', MVTEC_CLASS_NAMES)
    elif c.dataset == 'visa':
        from datasets import VISA_CLASS_NAMES
        setattr(c, 'data_path', './data/VisA_pytorch/1cls')
        if c.class_names == ['all']:
            setattr(c, 'class_names', VISA_CLASS_NAMES)
        
    c.input_size = (256, 256) if c.class_name == 'transistor' else (512, 512)

    return c

def main(c):
    c = parsing_args(c)
    
    # 支持从环境变量读取种子（用于多种子实验）
    if 'EXPERIMENT_SEED' in os.environ:
        c.seed = int(os.environ['EXPERIMENT_SEED'])
        print(f"Using seed from environment: {c.seed}")
    
    init_seeds(seed=c.seed)
    
    # Build version name with configuration info
    version_parts = ['msflow', c.extractor, f'{c.pool_type}pool', f'pl{"".join([str(x) for x in c.parallel_blocks])}']
    
    if getattr(c, 'use_gmm_prior', False):
        version_parts.append('gmm')
    if getattr(c, 'use_palm_loss', False):
        version_parts.append('palm')
    if getattr(c, 'use_attention', False):
        version_parts.append('attn')
    
    c.version_name = '_'.join(version_parts)
    print(c.class_names)
    for class_name in c.class_names:
        c.class_name = class_name
        print('-+'*5, class_name, '+-'*5)
        c.ckpt_dir = os.path.join(c.work_dir, c.version_name, c.dataset, c.class_name)
        train(c)

if __name__ == '__main__':
    import default as c
    main(c)