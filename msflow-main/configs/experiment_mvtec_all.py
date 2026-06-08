"""MVTec AD full 15-class experiment configuration"""

# Dataset settings
dataset = 'mvtec'
class_names = ['all']  # Will be expanded to all 15 classes

# Training settings
meta_epochs = 25
sub_epochs = 4
batch_size = 8
lr = 1e-4

# Model settings
extractor = 'wide_resnet50_2'
pool_type = 'avg'
parallel_blocks = [2, 5, 8]
clamp_alpha = 1.9

# Evaluation
pro_eval = True
pro_eval_interval = 4
