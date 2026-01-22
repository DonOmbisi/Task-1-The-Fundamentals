# Task 1: Neural Network Fundamentals (NumPy Only)

## Overview
This project implements a simple neural network from scratch using NumPy to understand the internal mechanics of forward and backward propagation without relying on deep learning frameworks.

## Architecture
Input → Linear → ReLU → Linear → Output

## Linear Layer
Forward:
Z = XW + b

Backward gradients:
dW = Xᵀ · dZ  
db = Σ dZ  
dX = dZ · Wᵀ  

## ReLU Activation
Forward:
ReLU(x) = max(0, x)

Backward:
Gradient passes only where x > 0.

## Loss Function
Mean Squared Error (MSE):
L = (1/N) Σ (y_pred − y)²

Gradient:
dL/dy_pred = 2(y_pred − y) / N

## Training
A synthetic dataset with a linear relationship is used.
The model is trained using gradient descent for 100 epochs.
Loss decreases over time, demonstrating correct backpropagation.

## Key Takeaway
This implementation shows how gradients flow through a neural network and how parameters are updated during training, demystifying how modern ML frameworks work internally.

## Numerical Gradient Checking (Bonus)

To verify the correctness of backpropagation, numerical gradient checking was implemented using finite differences.

Each parameter was perturbed slightly, and the resulting loss difference was used to approximate gradients. These numerical gradients closely matched the analytically derived gradients, confirming correctness of the backward implementations.

## How to Run the Project

### virtual environment

```bash
python -m venv venv
source venv/bin/activate
```

### Requirements

- Python 3.8+

- NumPy

### Install dependencies

```bash
pip install numpy
```

### Run Training

Trains the neural network and prints the loss during training.

```bash
python train.py
```


Expected behavior:

Loss printed every 10 epochs

Loss decreases over time

### Run Numerical Gradient Checking

Validates analytical gradients against numerical approximations.

```bash
python grad_check.py
```
