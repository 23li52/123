import torch
import os

# base
seed = 9826
gpu = '0'
device = torch.device("cuda")
mode = 'train'
eval_ckpt = ''
resume = False

# optimizer
meta_epochs = 25 # totally 100
sub_epochs = 4
lr = 1e-4
lr_decay_milestones = [15, 20]  # Adjusted for meta_epochs=25 (60% and 80% of training)
lr_decay_gamma = 0.33
lr_warmup = True
lr_warmup_from = 0.1
lr_warmup_epochs = 3
batch_size = 8  # Reduced for better memory usage
workers = 4


# dataset
dataset = 'mvtec' # [mvtec, visa]
class_name = 'bottle'
input_size = (224, 224)  # Reduced for better memory usage
img_mean, img_std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

# Data paths - 根据实际数据集位置设置
# 获取项目根目录
_project_root = os.path.dirname(os.path.abspath(__file__))
_parent_dir = os.path.dirname(_project_root)

# MVTec AD数据集路径 (需要下载)
mvtec_data_path = os.path.join(_parent_dir, 'mvtec_anomaly_detection')

# VisA数据集路径 (已存在于项目目录)
visa_data_path = os.path.join(_parent_dir, 'VisA_20220922')

# 根据数据集类型设置数据路径
data_path = mvtec_data_path if dataset == 'mvtec' else visa_data_path

# model
extractor = 'resnet18' # [resnet18, resnet34, resnet50, resnext50_32x4d, wide_resnet50_2]
pool_type = 'avg'
c_conds = [64, 64, 64]
parallel_blocks = [2, 5, 8]
clamp_alpha = 1.9

# Baseline vs Improved settings
# Set all to False for Baseline MSFlow
use_gmm_prior = False        # Enable Gaussian Mixture Model prior (vs single Gaussian)
use_palm_loss = False        # Enable Pseudo-Anomaly Likelihood Margin loss
use_attention = False        # Enable Lightweight Attention Gate in coupling subnet
use_separation_loss = False  # Enable separation loss for GMM components

# GMM prior settings (used when use_gmm_prior=True)
num_gmm_components = 4  # SCI recommended: 1, 2, 4, 8

# PALM loss settings (used when use_palm_loss=True)
palm_noise_scale = 0.05
palm_margin = 1.0       # SCI recommended: 0.5, 1.0, 2.0
palm_weight = 0.1       # SCI recommended: 0, 0.05, 0.1, 0.2

# Separation loss settings (used when use_separation_loss=True)
sep_weight = 1.0
sep_tau = 1.0

# evaluation
top_k = 0.03
pro_eval = True
pro_eval_interval = 6

# results
work_dir = './work_dirs'
