# Deep Learning Vision Pipeline

A modular, PyTorch-based deep learning pipeline designed for image classification tasks (benchmarked on the MNIST dataset). This project implements a full machine learning lifecycle, from custom model engineering and data augmentation to hardware profiling, hyperparameter optimization, and transfer learning.

##  Project Structure

* **`main.py`** – Single entry point orchestrating the training process.
* **`config.yaml`** – Centralized storage for all hyperparameters, hardware settings, and paths.
* **`preprocessing.py`** – Data loading pipeline and dynamic augmentations (e.g., random rotations, affine transformations).
* **`model.py`** – Model factory containing custom architectures (e.g., `SimpleCNN`, `ModernCNN`).
* **`moderResNet.py`** – Transfer Learning module containing the adapted ResNet-18 architecture and specific training strategies (Frozen, Partial Fine-tuning, From Scratch).
* **`train.py`** – Core training and validation logic, including support for Automatic Mixed Precision (AMP) and hardware performance profiling.
* **`utils.py`** – Technical setup, robust TensorBoard logging configuration, component initialization, and reproducibility controls.
* **`hparm_search.py`** – Hyperparameter optimization engine automating search trials to identify optimal training configurations.
* **`arch_search.py`** – Architecture engineering engine for systematically benchmarking different network topologies and their impact on parameter efficiency.
* **`ood_test.py`** – Standalone inference script for Out-of-Distribution (OOD) testing on custom, external inputs.

## Key Features

* **Experiment Tracking:** Full TensorBoard integration (scalars, image batches, and weight histograms).
* **Hardware Optimization:** Support for mixed precision (AMP) and PyTorch DataLoader multiprocessing (`num_workers`).
* **Transfer Learning:** ResNet-18 adaptation with support for feature extraction (frozen weights) and partial/full fine-tuning.
* **OOD Inference:** Testing robustness against out-of-distribution data inputs.

## Quick Start

**1. Standard Training Run**
To train the baseline SimpleCNN model with default parameters:
```bash
python3 main.py --model_type simple --optimizer SGD --lr 0.001 --batch_size 64 --epochs 5 --model_name "Baseline"