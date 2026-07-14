#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SpecFormer: Spectral-Aware Transformer for Recommendation Systems

Core implementation of the spectral multi-head attention module,
including spectral bias, vanilla fusion, sigma softening variants,
and optional V1-aligned features (Q/K from H*, power softening,
polynomial position encoding).

References:
    SpecFormer: Spectral-Aware Transformer for CTR Prediction

NOTE on sigma softening:
    - On industrial datasets (alimama, criteo), power softening (sigma^tau) works best.
    - On avazu, sigma_bar normalization (sigma_i / sigma_1) works best.
"""

from .spectral_mha import SpectralMHAModule
