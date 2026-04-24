# Self-Pruning Neural Network for CIFAR-10  
**Tredence AI Engineer Case Study**  
**Candidate:** Rashmika K S

---

# 1. Overview

The objective of this case study was to build a feed-forward neural network that can **learn to prune itself during training**.

Instead of removing weights after training, each connection in the network was assigned a learnable gate parameter. During training, the model learned which connections were less useful and gradually suppressed them.

This was implemented using a custom `PrunableLinear` layer where each weight is multiplied by a learnable sigmoid gate.

---

# 2. Methodology

## Custom Prunable Layer

For every weight \( w_{ij} \), a learnable gate score \( g_{ij} \) was introduced.

The effective gate value was computed using sigmoid:

L = σ(g)

The pruned weight becomes:

W_pruned = W × σ(G)

This allows gradients to flow through both:

- weight parameters
- gate parameters

during backpropagation.

---

## Loss Function

The total training loss used was:

Loss = CrossEntropyLoss + λ × SparsityLoss

Where:

- **CrossEntropyLoss** optimizes classification accuracy
- **SparsityLoss** penalizes active gates

The sparsity term was implemented as the average L1 penalty over gate values.

This encourages gates to move toward zero, reducing unnecessary connections.

---

# 3. Why L1 Penalty Encourages Sparsity

L1 regularization adds a cost proportional to the magnitude of gate values.

Unlike L2 regularization, L1 tends to push many parameters exactly or close to zero.

Since gate values directly control whether a connection remains active, minimizing the L1 penalty encourages the network to deactivate weak or redundant connections.

As a result, the model becomes smaller and more efficient.

---

# 4. Experimental Setup

- Dataset: CIFAR-10  
- Framework: PyTorch  
- Model Type: Feed-forward Neural Network  
- Training Epochs: 15  
- Optimizer: Adam  
- Batch Size: 128  

Three values of λ were tested to study the sparsity–accuracy trade-off:

- Low regularization: 2.0  
- Medium regularization: 5.0  
- High regularization: 10.0  

---

# 5. Results

| Lambda | Test Accuracy (%) | Sparsity Level (%) |
|--------|-------------------|--------------------|
| 2.0    | 55.57             | 0.66               |
| 5.0    | 56.00             | 1.50               |
| 10.0   | 56.17             | 9.09               |

---

# 6. Analysis

The experiments show that increasing λ increased network sparsity consistently.

- At λ = 2.0, only a small portion of weights were pruned.
- At λ = 10.0, over 9% of connections were effectively pruned.

Interestingly, test accuracy remained stable and slightly improved as sparsity increased.

This suggests that moderate pruning helped remove redundant connections and improved generalization.

---

# 7. Gate Value Distribution

The histogram of final gate values showed:

- a large concentration of gates near zero  
- a smaller group of higher-valued gates that remained active

This indicates that the model successfully learned to separate important and unimportant connections.

Saved plot:
outputs/plots/gate_distribution.png

# 8. Conclusion

This project successfully implemented a self-pruning neural network that learns sparse connectivity during training.

The experiments demonstrated that increasing sparsity regularization increased the number of suppressed connections while maintaining competitive classification accuracy.

Overall, the case study shows how learnable gates and L1 regularization can be used to build more efficient neural networks without requiring a separate post-training pruning step.