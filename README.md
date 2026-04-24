# Self-Pruning Neural Network for CIFAR-10

Tredence AI Engineer Internship Case Study Submission

---

## Overview

This project implements a **self-pruning feed-forward neural network** using PyTorch.

Instead of pruning weights after training, the model learns to suppress unimportant connections during training using learnable gate parameters and sparsity regularization.

Each weight is associated with a sigmoid gate:

* Important connections keep higher gate values  
* Weak connections move toward zero  

This allows the neural network to dynamically optimize both:

* classification accuracy  
* model sparsity  

---

## Problem Statement

Build a feed-forward neural network for CIFAR-10 with a custom linear layer where:

* each weight has a learnable gate parameter  
* gates determine whether a connection remains active  
* sparsity is encouraged during training  

Total loss:

`Loss = CrossEntropy + λ × SparsityLoss`

---

## Tech Stack

* Python  
* PyTorch  
* Torchvision  
* NumPy  
* Matplotlib  
* Pandas  

---

## Project Structure

```
tredence-casestudy/
│── self_pruning_network.py
│── report.md
│── README.md
│── requirements.txt
│── outputs/
│   ├── results/
│   │   └── results.csv
│   └── plots/
│       └── gate_distribution.png
```

---

## How to Run

```
pip install -r requirements.txt
python self_pruning_network.py
```
---

## Final Results

| Lambda | Test Accuracy (%) | Sparsity Level (%) |
|--------|------------------|--------------------|
| 0.1    | 56.59            | 74.41              |
| 0.5    | 55.41            | 98.57              |
| 1.0    | 54.69            | 99.68              |

---

## Observations

* Increasing λ increases sparsity  
* Higher λ leads to aggressive pruning with slight accuracy drop  
* Moderate λ provides a good balance between accuracy and compression  

---

## Outputs

* `outputs/results/results.csv`  
* `outputs/plots/gate_distribution.png`  

---

## Author

Rashmika K S