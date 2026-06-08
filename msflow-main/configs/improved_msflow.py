"""Improved MSFlow configuration - With all enhancements"""

# Baseline vs Improved settings
use_gmm_prior = True        # Gaussian Mixture Model prior
use_palm_loss = True        # Pseudo-Anomaly Likelihood Margin loss
use_attention = True        # Lightweight Attention Gate

# GMM prior settings
num_gmm_components = 5

# PALM loss settings
palm_noise_scale = 0.05
palm_margin = 1.0
palm_weight = 0.1