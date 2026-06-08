"""Baseline MSFlow configuration - Original implementation"""

# Baseline vs Improved settings
use_gmm_prior = False
use_palm_loss = False
use_attention = False

# GMM prior settings
num_gmm_components = 5

# PALM loss settings
palm_noise_scale = 0.05
palm_margin = 1.0
palm_weight = 0.1