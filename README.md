# K2 - PyTorch Pipeline & Model Training
This project implements a complete, modular Deep Learning Pipeline in PyTorch with experiment tracking and dataset versioning using DVC.
The goal is to demonstrate a reproducible ML workflow including data loading, training, evaluation and experiment comparison.


## Project structure
```
main.py - Entry point to run the full pipeline
params.yaml - Hyperparameter configuration for experiments
runs/results.csv - Logged experiment reults
src/ 
    - datasets.py - Dataset and DataLoader
    - model.py - Neural network architecture
    - train.py - Training loop
    - evaluate.py - Evaluation logic
    - utils.py - Helper functions (e.g. CSV logging)
data.dvc - Dataset tracked with DVC 
pyproject.toml - Dependencies managed by uv
uv.lock - Locked environment
readme.md
```


## Environment Setup
This project uses uv for package and environment management.
Install dependencies and sync environment:
```bash
uv sync
```

## Dataset 
The project uses the CIFAR-10 dataset (image classification).
The dataset is downloaded via torchvision and tracked with DVC (raw data is not in Git)

The project initally used MNIST.
It has now been updated to CIFAR-10 (32x32 RGB images normalized using standard CIFAR-10 statistics).


## Running the Training Pipeline
Run the full pipeline (data loading -> training -> evaluation):
```bash
uv run main.py
```
The script will:
1. Load parameters from params.yaml
2. Detect GPU/CPU device
3. Load dataset via DataLoader
4. Train the model
5. Evaluate on test set
6. Log results to runs/results.csv


## Model
A simple fully connected neural network is used:
- Input 32x32 RGB
- Baseline: SimpleNN (MLP) on CIFAR-10
- Final: TinyCnn (2conv blocks) to capture spatial patterns, chosen to keep training fast and reproducible. 

## Experiments Configuration
Experiments are controlled through params.yaml.
Example:
```yaml
train: 
    epochs: 3
    batch_size: 64
    learning_rate: 0.001
    hidden_size: 128
```


## Experiment Reults
## Experiment Results (CIFAR-10)

| Exp | Model    | Augmentation | Epochs | Batch | LR     | Hidden | Final Test Acc |
|-----|----------|--------------|--------|-------|--------|--------|----------------|
| 1   | SimpleNN | No           | 5      | 128   | 0.0005 | 256    | ~0.52          |
| 2   | TinyCNN  | No           | 10     | 128   | 0.0005 | -      | ~0.73          |
| 3   | TinyCNN  | Crop+Flip    | 20     | 128   | 0.0005 | -      | 0.7467         |


All experiments were run on GPU (CUDA)

Observation:
TinyCnn clearly outperforms the MLP baseline on CIFAR-10. 
Data augmentation improves generalization when training longer.

## Reproducibility
This project ensures reproducibility by:
- Using uv.lock for environment consistency
- Tracking datasets with DVC 
- Logging experiment results automatically
- Running the entire workflow from a single entry point (main.py)