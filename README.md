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
The project uses the MNIST dataset (handwritten digit classification).
The dataset is downloaded automatically through torchvision and tracked using DVC to demonstrate data versioning practices.
DVC was initialized in this repository and the dataset directory is tracked without storing raw data in Git.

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
- Input 28x28 grayscale images
- Hidden layer: configurable size (hidden_size)
- Output: 10 classes (digits 0-9)

* Baseline: SimpleNN (MLP) on CIFAR-10
* Final: TinyCnn (2conv blocks) to capture spatial patterns, chosen to keep training fast and reproducible. 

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
| Experiment | Epochs | Batch Size | Learning Rate | Hidden Size | Final Train Loss | Final Test Accuracy |
|-----------|--------|------------|---------------|-------------|------------------|---------------------|
| Exp 1 | 3 | 64 | 0.001 | 128 | 0.1054 | 0.9705 |
| Exp 2 | 3 | 64 | 0.0005 | 256 | 0.1257 | 0.9653 |
| Exp 3 | 5 | 128 | 0.0005 | 256 | 0.1029 | 0.9684 |

All experiments were run on GPU (CUDA)

Observation:
Reducing the learning rate and increasing model size improved stability. More epochs (Exp 3) produced the best balance between training loss and accuracy. 

## Reproducibility
This project ensures reproducibility by:
- Using uv.lock for environment consistency
- Tracking datasets with DVC 
- Logging experiment results automatically
- Running the entire workflow from a single entry point (main.py)