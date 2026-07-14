#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SpecFormer: Spectral-Aware Multi-Head Attention Module

This module implements the core spectral attention mechanism for SpecFormer,
a spectral-aware Transformer designed for recommendation systems.

====================================================================
  DATASET-SPECIFIC OPTIMAL CONFIGURATIONS
====================================================================

Industrial-best:
    config = {
        'enable_spec_qk_from_hstar': True,     # Q/K from spectral-softened H*
        'enable_sigma_soft_power': True,        # Power softening sigma^tau
        'enable_sigma_soft_learnable_tau': True, # tau = Sigmoid(a) learnable
        'enable_spec_pos_enc_poly': True,       # Polynomial position encoding
        'enable_vanilla_fusion': True,          # Vanilla fusion branch
        'disable_v_proj': True,                 # V = inputs (no projection)
        'vanilla_fusion_beta_init': 0.5,
        'spectral_bias_alpha_init': 0.01,
        'pos_enc_init': 0.001,
    }
    Sigma softening: power (sigma^tau, tau learnable) — industrial-best
    NOTE: industrial datasets  use power softening best.

Avazu,Criteo-best :
    config = {
        'enable_spec_qk_from_hstar': True,    
        'enable_sigma_soft_power': False,       # Use sigma_bar normalization
        'enable_sigma_soft_learnable_tau': False,
        'enable_spec_pos_enc_poly': True,
        'enable_vanilla_fusion': True,
        'disable_v_proj': True,
        'vanilla_fusion_beta_init': 0.5,
        'spectral_bias_alpha_init': 0.01,
    }
    Sigma softening: sigma_bar normalization (sigma_i / sigma_1)
    NOTE: avazu uses sigma_bar normalization best.

====================================================================
  FULL CONFIGURATION REFERENCE
====================================================================

Core Architecture:
    enable_spec_qk_from_hstar: bool (default False)
        Q/K from spectral-softened H* (paper V1). When False, Q/K from original X (V2).
    disable_v_proj: bool (default False)
        V = inputs, no projection. Paper-best: True.
    enable_vanilla_fusion: bool (default False)
        Add vanilla attention score branch S_bias = H W_Q' (H W_K')^T.
    disable_s_freq: bool (default False)
        Disable main S_freq term (ablation only).

Sigma Softening:
    disable_sigma_soft: bool (default False)
        Use raw sigma values (ablation only).
    enable_sigma_soft_power: bool (default False)
        Power softening: sigma_bar = sigma^tau. Industrial datasets (alimama, criteo) best.
        NOTE: industrial datasets use power softening best,
              avazu uses sigma_bar normalization best.
    enable_sigma_soft_learnable_tau: bool (default False)
        Learnable tau = Sigmoid(a), a init=0 => tau_init=0.5.
        Must be used together with enable_sigma_soft_power.
    sigma_soft_power_tau: float (default 0.5)
        Fixed tau for power softening when learnable_tau is False.

Spectral Bias & Position Encoding:
    enable_spec_pos_enc_poly: bool (default False)
        Polynomial position encoding P_poly = U M_pos U^T (paper V1).
    spectral_bias_alpha_init: float (default 0.01)
        Initial value for alpha_bias scaling spectral bias.
    vanilla_fusion_beta_init: float (default 0.5)
        Initial value for beta_fusion scaling vanilla branch.
    pos_enc_init: float (default 0.001)
        Initial value for alpha_pos_enc scaling position encoding.
    spectral_bias_identity: bool (default False)
        Replace A_poly with identity matrix (ablation only).

V Softening (Ablation Only):
    enable_v_soft: bool (default False)
        V uses spectral-softened H* instead of raw inputs.
    enable_v_soft_no_proj: bool (default False)
        V = H* without additional projection.
    disable_v_soft_row_norm: bool (default False)
        Skip row normalization on H* for V.
    enable_v_soft_safe: bool (default False)
        Add NaN/Inf protection and gradient stopping on V soft.
====================================================================
"""

import tensorflow as tf
from tensorflow.contrib import layers


class SpectralMHAModule:
    """Spectral-Aware Multi-Head Attention module for SpecFormer."""

    def __init__(self, config=None):
        """
        Args:
            config: dict of configuration options. See module docstring for keys.
        """
        self.config = config or {}

    def _dense_layer(self, inputs, output_dim, activation=None, scope=''):
        """Standard dense projection layer."""
        return layers.fully_connected(
            inputs, output_dim,
            activation_fn=activation,
            scope=scope)

    def _pffn(self, hidden, hidden_dim, scope='pffn'):
        """Position-wise Feed-Forward Network."""
        inner_dim = hidden_dim * 4
        with tf.variable_scope(scope):
            inner = self._dense_layer(hidden, inner_dim, activation=tf.nn.relu, scope='inner')
            output = self._dense_layer(inner, hidden_dim, activation=None, scope='output')
        return output

    def _get_option(self, key, default=False):
        """Get boolean option from config."""
        return self.config.get(key, default)

    def _get_value(self, key, default=0.0):
        """Get float value from config."""
        return self.config.get(key, default)

    def spectral_mha(self, inputs, num_heads=8, name="spectral_mha",
                      use_spectral_bias=True):
        """
        Spectral Multi-Head Attention.

        Args:
            inputs: [B, L, D] input tensor
            num_heads: number of attention heads
            name: variable scope name
            use_spectral_bias: whether to apply spectral bias

        Returns:
            output: [B, L, D] attention output
        """
        with tf.variable_scope(name, reuse=tf.AUTO_REUSE):
            batch_size = tf.shape(inputs)[0]
            seq_len = tf.shape(inputs)[1]
            model_dim = inputs.get_shape().as_list()[2]
            head_dim = model_dim // num_heads

            # === Q/K projection ===
            # V1: Q/K from spectral-softened H*; V2: Q/K from original inputs
            use_qk_from_hstar = self._get_option('enable_spec_qk_from_hstar')

            if use_qk_from_hstar:
                # Compute H* first (needs SVD), then project Q/K
                # Placeholder: Q/K will be computed after SVD below
                Q = None
                K = None
            else:
                Q = self._dense_layer(inputs, num_heads * head_dim, None, scope="q_proj")
                K = self._dense_layer(inputs, num_heads * head_dim, None, scope="k_proj")

            # === V projection ===
            if self._get_option('disable_v_proj'):
                V = inputs  # Paper-best: no projection, no softening
            else:
                V = self._dense_layer(inputs, num_heads * head_dim, None, scope="v_proj")

            def split_heads(x):
                x = tf.reshape(x, [batch_size, seq_len, num_heads, head_dim])
                return tf.transpose(x, [0, 2, 1, 3])

            V_ = split_heads(V)
            scale = head_dim ** -0.5

            # === SVD + spectral-softened Q/K (V1 path) ===
            if use_qk_from_hstar:
                # SVD input purification
                svd_input_qk = tf.where(tf.is_nan(inputs), tf.zeros_like(inputs), inputs)
                svd_input_qk = tf.where(tf.is_inf(svd_input_qk), tf.zeros_like(svd_input_qk), svd_input_qk)
                svd_input_qk = tf.clip_by_value(svd_input_qk, -1e4, 1e4)
                svd_row_norm_qk = tf.sqrt(
                    tf.reduce_sum(tf.square(svd_input_qk), axis=-1, keepdims=True) + 1e-6)
                svd_input_qk = svd_input_qk / svd_row_norm_qk

                s_qk, u_qk, v_qk = tf.svd(svd_input_qk)
                s_qk = tf.stop_gradient(s_qk)
                u_qk = tf.stop_gradient(u_qk)
                v_qk = tf.stop_gradient(v_qk)
                s_qk = tf.maximum(s_qk, 1e-8)
                s_qk = tf.minimum(s_qk, 1e4)

                # Sigma softening for Q/K H*
                if self._get_option('enable_sigma_soft_power'):
                    # NOTE: industrial datasets use power softening best,
                    #       avazu uses sigma_bar normalization best
                    if self._get_option('enable_sigma_soft_learnable_tau'):
                        sigma_alpha_logit_qk = tf.get_variable(
                            'sigma_alpha_logit_qk', shape=[],
                            initializer=tf.zeros_initializer(), dtype=tf.float32)
                        sigma_alpha_qk = tf.nn.sigmoid(sigma_alpha_logit_qk)
                        sigma_alpha_qk = tf.clip_by_value(sigma_alpha_qk, 0.1, 0.9)
                        sigma_star_qk = tf.pow(tf.maximum(s_qk, 1e-8), sigma_alpha_qk)
                        tf.logging.info('[SpectralMHA] Q/K sigma: power (learnable tau=%s)',
                                        sigma_alpha_qk)
                    else:
                        tau = self._get_value('sigma_soft_power_tau', 0.5)
                        sigma_star_qk = tf.pow(tf.maximum(s_qk, 1e-8), tau)
                        tf.logging.info('[SpectralMHA] Q/K sigma: power (fixed tau=%s)', tau)
                else:
                    # Default: sigma_bar normalization (avazu-best)
                    sigma_1_qk = s_qk[:, 0:1] + 1e-8
                    sigma_star_qk = s_qk / sigma_1_qk
                    tf.logging.info('[SpectralMHA] Q/K sigma: sigma_bar (avazu default)')

                # Reconstruct H* = U Sigma* V^T
                u_scaled_qk = u_qk * tf.expand_dims(sigma_star_qk, 1)
                H_star_qk = tf.matmul(u_scaled_qk, v_qk, transpose_b=True)

                # Q/K from H*
                Q = self._dense_layer(H_star_qk, num_heads * head_dim, None, scope="q_proj")
                K = self._dense_layer(H_star_qk, num_heads * head_dim, None, scope="k_proj")

            Q_ = split_heads(Q)
            K_ = split_heads(K)

            # === S_freq computation ===
            if self._get_option('disable_s_freq'):
                scores = tf.zeros([batch_size, num_heads, seq_len, seq_len],
                                  dtype=tf.float32)
            else:
                scores = tf.matmul(Q_, K_, transpose_b=True) * scale

            # === Vanilla Fusion ===
            if self._get_option('enable_vanilla_fusion'):
                Q_vanilla = self._dense_layer(
                    inputs, num_heads * head_dim, None, scope="q_proj_vanilla_fusion")
                K_vanilla = self._dense_layer(
                    inputs, num_heads * head_dim, None, scope="k_proj_vanilla_fusion")
                Q_vanilla_ = split_heads(Q_vanilla)
                K_vanilla_ = split_heads(K_vanilla)
                vanilla_scores = tf.matmul(Q_vanilla_, K_vanilla_, transpose_b=True) * scale
                beta_init = self._get_value('vanilla_fusion_beta_init', 0.5)
                vanilla_fusion_beta = tf.get_variable(
                    'vanilla_fusion_beta', shape=[],
                    initializer=tf.constant_initializer(beta_init))
                scores = scores + vanilla_fusion_beta * vanilla_scores
                tf.logging.info('[SpectralMHA] vanilla fusion, beta_init=%s', beta_init)

            # === Spectral Bias ===
            if use_spectral_bias:
                # SVD input purification
                svd_input = tf.where(tf.is_nan(inputs), tf.zeros_like(inputs), inputs)
                svd_input = tf.where(tf.is_inf(svd_input), tf.zeros_like(svd_input), svd_input)
                svd_input = tf.clip_by_value(svd_input, -1e4, 1e4)
                svd_row_norm = tf.sqrt(
                    tf.reduce_sum(tf.square(svd_input), axis=-1, keepdims=True) + 1e-6)
                svd_input = svd_input / svd_row_norm

                s, u, v = tf.svd(svd_input)
                s = tf.stop_gradient(s)
                u = tf.stop_gradient(u)
                s = tf.maximum(s, 1e-8)
                s = tf.minimum(s, 1e4)

                # --- Sigma softening for spectral bias ---
                sigma_1 = s[:, 0:1] + 1e-8
                if self._get_option('disable_sigma_soft'):
                    sigma_bar = s
                elif self._get_option('enable_sigma_soft_power'):
                    # NOTE: industrial datasets use power softening best,
                    #       avazu uses sigma_bar normalization best
                    if self._get_option('enable_sigma_soft_learnable_tau'):
                        sigma_alpha_logit = tf.get_variable(
                            'sigma_alpha_logit', shape=[],
                            initializer=tf.zeros_initializer(), dtype=tf.float32)
                        sigma_alpha = tf.nn.sigmoid(sigma_alpha_logit)
                        sigma_alpha = tf.clip_by_value(sigma_alpha, 0.1, 0.9)
                        sigma_bar = tf.pow(tf.maximum(s, 1e-8), sigma_alpha)
                        tf.logging.info('[SpectralMHA] bias sigma: power (learnable tau=%s)',
                                        sigma_alpha)
                    else:
                        tau = self._get_value('sigma_soft_power_tau', 0.5)
                        sigma_bar = tf.pow(tf.maximum(s, 1e-8), tau)
                        tf.logging.info('[SpectralMHA] bias sigma: power (fixed tau=%s)', tau)
                else:
                    # Default: sigma_bar normalization (avazu-best)
                    sigma_bar = s / sigma_1
                    tf.logging.info('[SpectralMHA] bias sigma: sigma_bar (avazu default)')

                # --- Polynomial spectral bias ---
                # A_poly = U M U^T,  M_ij = sigma_1^2 * f(bar_i) * f(bar_j)
                # f(sigma_bar) = beta_0 + beta_1 * sigma_bar + beta_2 * sigma_bar^2
                poly_order = 2
                beta_coeffs = []
                for k in range(poly_order + 1):
                    beta = tf.get_variable(
                        'spec_beta_poly_{}'.format(k), shape=[],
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

                if self._get_option('spectral_bias_identity'):
                    A_poly = tf.eye(seq_len, batch_shape=[batch_size])
                else:
                    A_poly = tf.matmul(
                        u, tf.matmul(M_matrix, u, transpose_b=True))  # [B, L, L]

                # --- V softening (optional ablation) ---
                if self._get_option('enable_v_soft'):
                    _s_l2 = tf.sqrt(
                        tf.reduce_sum(tf.square(s), axis=1, keepdims=True) + 1e-8)
                    _sigma_star = s / _s_l2
                    _u_scaled = u * tf.expand_dims(_sigma_star, 1)
                    H_star_v = tf.matmul(_u_scaled, v, transpose_b=True)
                    if self._get_option('enable_v_soft_safe'):
                        H_star_v = tf.where(
                            tf.is_nan(H_star_v), tf.zeros_like(H_star_v), H_star_v)
                        H_star_v = tf.where(
                            tf.is_inf(H_star_v), tf.zeros_like(H_star_v), H_star_v)
                        H_star_v = tf.clip_by_value(H_star_v, -5.0, 5.0)
                        H_star_v = tf.stop_gradient(H_star_v)
                    if not self._get_option('disable_v_soft_row_norm'):
                        _h_norm_v = tf.sqrt(
                            tf.reduce_sum(tf.square(H_star_v),
                                          axis=-1, keepdims=True) + 1e-6)
                        H_star_v = H_star_v / _h_norm_v
                    if self._get_option('enable_v_soft_no_proj'):
                        V_soft = H_star_v
                    else:
                        V_soft = self._dense_layer(
                            H_star_v, num_heads * head_dim, None, scope="v_proj_soft")
                    V_ = split_heads(V_soft)

                # --- Alpha scaling for spectral bias ---
                alpha_init = self._get_value('spectral_bias_alpha_init', 0.01)
                alpha_bias = tf.get_variable(
                    'spec_alpha_bias', shape=[],
                    initializer=tf.constant_initializer(alpha_init))
                scores = scores + alpha_bias * tf.expand_dims(A_poly, 1)
                tf.logging.info('[SpectralMHA] spectral bias, alpha_init=%s', alpha_init)

                # --- Polynomial Position Encoding (V1) ---
                if self._get_option('enable_spec_pos_enc_poly'):
                    poly_order_pos = 2
                    beta_coeffs_pos = []
                    for k in range(poly_order_pos + 1):
                        beta_pos = tf.get_variable(
                            'spec_pos_beta_poly_{}'.format(k), shape=[],
                            initializer=tf.constant_initializer(
                                1.0 if k == 1 else 0.0))
                        beta_coeffs_pos.append(beta_pos)
                    f_sigma_bar_pos = beta_coeffs_pos[0]
                    sigma_bar_pow_pos = tf.ones_like(sigma_bar)
                    for k in range(1, poly_order_pos + 1):
                        sigma_bar_pow_pos = sigma_bar_pow_pos * sigma_bar
                        f_sigma_bar_pos = f_sigma_bar_pos + \
                            beta_coeffs_pos[k] * sigma_bar_pow_pos
                    sigma_1_sq_pos = sigma_1 * sigma_1
                    f_i_pos = tf.expand_dims(f_sigma_bar_pos, 2)
                    f_j_pos = tf.expand_dims(f_sigma_bar_pos, 1)
                    M_matrix_pos = f_i_pos * f_j_pos * \
                        tf.expand_dims(sigma_1_sq_pos, 1)
                    A_pos_poly = tf.matmul(
                        u, tf.matmul(M_matrix_pos, u, transpose_b=True))
                    pos_init = self._get_value('pos_enc_init', 0.001)
                    alpha_pos = tf.get_variable(
                        'alpha_spec_pos_enc', shape=[],
                        initializer=tf.constant_initializer(pos_init))
                    scores = scores + alpha_pos * tf.expand_dims(A_pos_poly, 1)
                    tf.logging.info('[SpectralMHA] pos_enc_poly, alpha_init=%s', pos_init)

            # === Output projection ===
            weights = tf.nn.softmax(scores, axis=-1)
            attn_output = tf.matmul(weights, V_)
            attn_output = tf.transpose(attn_output, [0, 2, 1, 3])
            attn_output = tf.reshape(attn_output,
                                      [batch_size, seq_len, num_heads * head_dim])
            output = self._dense_layer(attn_output, model_dim, None, scope='o_proj')
            return output

    def __call__(self, inputs, num_heads=8, name="spectral_mha",
                 use_spectral_bias=True):
        return self.spectral_mha(inputs, num_heads, name, use_spectral_bias)
