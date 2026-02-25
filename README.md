# Depthwise Convolution CNN for CIFAR-10

A PyTorch implementation of an efficient CNN architecture using depthwise separable convolutions with Squeeze-and-Excitation (SE) blocks for image classification on the CIFAR-10 dataset.

## Overview

This project implements a lightweight convolutional neural network that combines:

- **Depthwise Separable Convolutions**: Reduce computational complexity while maintaining performance
- **Squeeze-and-Excitation Blocks**: Channel-wise attention mechanism to recalibrate feature maps
- **Efficient Architecture**: Inspired by MobileNet-style designs for resource-constrained environments

The model is trained and evaluated on CIFAR-10, achieving competitive accuracy with significantly fewer parameters than traditional CNNs.

## Architecture

The network consists of:

- Initial convolution layer (3 channels → 16 channels)
- Multiple inverted residual blocks with depthwise convolutions
- Selective use of SE blocks for attention
- Global average pooling + fully connected classifier

Key features:

- Stride-2 layers for spatial dimension reduction
- Expansion factor-based channel progression (16 → 24 → 40 → 48 → 96 → 1024)
- Batch normalization and ReLU activations throughout

## Dataset

- **CIFAR-10**: 60,000 32×32 color images across 10 classes
- **Augmentation**: Random crops, horizontal flips, rotation, normalization
- **Split**: 80% training, 20% validation/testing
- **Batch Size**: 64

## Training

- **Optimizer**: AdamW (lr=0.001)
- **Loss Function**: Cross-Entropy Loss
- **Epochs**: 100
- **Device**: GPU (CUDA) if available, otherwise CPU

## Requirements

- torch
- torchvision
- torchinfo
- numpy
- tqdm

## Results

The model is trained and evaluated using cross-entropy loss and top-1 accuracy metrics on the CIFAR-10 test set.

## References

- **Squeeze-and-Excitation Networks**: Hu et al., "Squeeze-and-Excitation Networks" (2018) - Channel-wise attention mechanism
  - Paper: https://arxiv.org/abs/1709.01507

- **MobileNetV3**: Howard et al., "Searching for MobileNetV3" (2019) - Efficient architecture with depthwise separable convolutions
  - Paper: https://arxiv.org/abs/1905.02175

