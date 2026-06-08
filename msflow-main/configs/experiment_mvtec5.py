"""MVTec AD 5-class experiment configuration
Recommended classes for initial experiments:
- bottle: object, easy to achieve high results
- capsule: object, small defects, shows localization ability
- leather: texture, representative texture class
- tile: texture, obvious local cracks
- transistor: object, complex structure, shows improvement value
"""

# Dataset settings
dataset = 'mvtec'
class_names = ['bottle', 'capsule', 'leather', 'tile', 'transistor']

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
