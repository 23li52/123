"""VisA 5-class generalization experiment configuration
Selected classes for generalization validation:
- candle: object, different from MVTec
- capsules: object, similar to MVTec capsule
- pcb1: texture-like, circuit board pattern
- pcb2: texture-like, different PCB pattern
- macaroni1: object, food item
"""

# Dataset settings
dataset = 'visa'
class_names = ['candle', 'capsules', 'pcb1', 'pcb2', 'macaroni1']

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
