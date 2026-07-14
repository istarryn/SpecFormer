#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SpecFormer: Spectral-Aware Transformer for Recommendation Systems

Utility functions for spectral analysis and attention modules.

Sigma softening dataset-specific notes:
    - Power softening (sigma^tau): industrial datasets (alimama, criteo) best
    - Sigma_bar normalization (sigma_i / sigma_1): avazu best
"""

import tensorflow as tf


def svd_with_purification(inputs, clip_val=1e4, eps=1e-6):
    """
    SVD with NaN/Inf purification and row normalization.

    Args:
        inputs: [B, L, D] input tensor
        clip_val: absolute value clip threshold
        eps: small constant for numerical stability

    Returns:
        s: [B, r] singular values (stop_gradient applied)
        u: [B, L, r] left singular vectors (stop_gradient applied)
        v: [B, D, r] right singular vectors (stop_gradient applied)
    """
    # Purify NaN/Inf
    svd_input = tf.where(tf.is_nan(inputs), tf.zeros_like(inputs), inputs)
    svd_input = tf.where(tf.is_inf(svd_input), tf.zeros_like(svd_input), svd_input)
    svd_input = tf.clip_by_value(svd_input, -clip_val, clip_val)

    # Row normalization: divide each row by its L2 norm
    row_norm = tf.sqrt(tf.reduce_sum(tf.square(svd_input), axis=-1, keepdims=True) + eps)
    svd_input = svd_input / row_norm

    # SVD decomposition
    s, u, v = tf.svd(svd_input)

    # Stop gradient on SVD outputs to avoid ill-conditioned gradients
    s = tf.stop_gradient(s)
    u = tf.stop_gradient(u)
    v = tf.stop_gradient(v)

    # Clip singular values
    s = tf.maximum(s, 1e-8)
    s = tf.minimum(s, 1e4)

    return s, u, v


def sigma_bar_normalize(s, eps=1e-8):
    """
    Sigma_bar normalization softening: sigma_bar_i = sigma_i / sigma_1.

    Best on avazu dataset.

    Args:
        s: [B, r] singular values
        eps: small constant for numerical stability

    Returns:
        sigma_bar: [B, r] normalized singular values
        sigma_1: [B, 1] largest singular value
    """
    sigma_1 = s[:, 0:1] + eps
    sigma_bar = s / sigma_1
    return sigma_bar, sigma_1


def sigma_power_softening(s, tau=None, learnable=False, scope='sigma_alpha_logit',
                          tau_range=(0.1, 0.9), eps=1e-8):
    """
    Power softening: sigma_bar_i = sigma_i^tau.

    NOTE: industrial datasets (alimama, criteo) use power softening best.
          avazu uses sigma_bar normalization best.

    Args:
        s: [B, r] singular values
        tau: fixed power exponent (used when learnable=False)
        learnable: whether tau is learnable (tau = sigmoid(a), a init=0)
        scope: variable scope for learnable tau
        tau_range: clip range for learnable tau
        eps: small constant for numerical stability

    Returns:
        sigma_bar: [B, r] softened singular values
    """
    s_safe = tf.maximum(s, eps)
    if learnable:
        alpha_logit = tf.get_variable(scope, shape=[],
                                       initializer=tf.zeros_initializer(), dtype=tf.float32)
        tau = tf.nn.sigmoid(alpha_logit)
        tau = tf.clip_by_value(tau, tau_range[0], tau_range[1])
    else:
        tau = tau if tau is not None else 0.5
    sigma_bar = tf.pow(s_safe, tau)
    return sigma_bar


def compute_polynomial_spectral_bias(u, sigma_bar, sigma_1, poly_order=2,
                                      scope='spec_beta_poly'):
    """
    Compute polynomial spectral bias matrix A_poly = U M U^T.

    M_ij = sigma_1^2 * f(bar_i) * f(bar_j)
    f(sigma_bar) = sum_k beta_k * sigma_bar^k

    Args:
        u: [B, L, r] left singular vectors
        sigma_bar: [B, r] softened singular values
        sigma_1: [B, 1] largest singular value
        poly_order: polynomial order (default 2)
        scope: variable scope for beta coefficients

    Returns:
        A_poly: [B, L, L] spectral bias matrix
    """
    beta_coeffs = []
    for k in range(poly_order + 1):
        beta = tf.get_variable(
            '{}_{}'.format(scope, k), shape=[],
            initializer=tf.constant_initializer(1.0 if k == 1 else 0.0))
        beta_coeffs.append(beta)

    f_sigma_bar = beta_coeffs[0]
    sigma_bar_pow = tf.ones_like(sigma_bar)
    for k in range(1, poly_order + 1):
        sigma_bar_pow = sigma_bar_pow * sigma_bar
        f_sigma_bar = f_sigma_bar + beta_coeffs[k] * sigma_bar_pow

    sigma_1_sq = sigma_1 * sigma_1
    f_i = tf.expand_dims(f_sigma_bar, 2)  # [B, L, 1]
    f_j = tf.expand_dims(f_sigma_bar, 1)  # [B, 1, L]
    M_matrix = f_i * f_j * tf.expand_dims(sigma_1_sq, 1)  # [B, L, L]

    A_poly = tf.matmul(u, tf.matmul(M_matrix, u, transpose_b=True))  # [B, L, L]
    return A_poly
