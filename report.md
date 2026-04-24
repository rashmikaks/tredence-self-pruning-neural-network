# Self-Pruning Neural Network for CIFAR-10

**Tredence AI Engineer Case Study**  
**Candidate:** Rashmika K S  

---

# 1. Overview

The objective of this case study was to build a feed-forward neural network that can learn to prune itself during training.

Instead of removing weights after training, each connection was assigned a learnable gate parameter. During optimization, the model learned which connections were less useful and gradually suppressed them.

This was implemented using a custom `PrunableLinear` layer where each weight is multiplied by a learnable sigmoid gate.

---

# 2. Methodology

## Custom Prunable Layer

For every weight (w_{ij}), a learnable gate score (g_{ij}) was introduced.

Gate values were computed using the sigmoid function:

gates = σ(G)

Pruned weights:

W_pruned = W ⊙ gates

(where ⊙ denotes element-wise multiplication)

This keeps the layer fully differentiable so gradients flow through both weight and gate parameters.

---

## Loss Function

The total loss used during training was:

Loss = CrossEntropyLoss + λ × SparsityLoss

Where:

* CrossEntropyLoss improves classification accuracy  
* SparsityLoss penalizes active gates  

The sparsity term uses an L1-style penalty over gate activations:

SparsityLoss = sum of all gate values across layers

This encourages many gates to move close to zero.

The sparsity loss is scaled during implementation to balance its magnitude relative to the classification loss.

---

# 3. Why L1 Penalty Encourages Sparsity

L1 regularization adds a linear penalty to gate magnitudes.

Unlike L2 regularization, L1 tends to drive many parameters exactly or near zero. Since gate values determine whether connections remain active, minimizing this penalty encourages the model to deactivate weak or redundant connections.

This results in a smaller and more efficient network.

---

# 4. Experimental Setup

* Dataset: CIFAR-10  
* Framework: PyTorch  
* Model Type: Feed-forward Neural Network  
* Training Epochs: 15  
* Optimizer: Adam  
* Batch Size: 128  

A feed-forward architecture was used to isolate and evaluate the pruning mechanism without additional complexity from convolutional layers.

Three λ values were tested:

* Low regularization: 0.1  
* Medium regularization: 0.5  
* High regularization: 1.0  

---

# 5. Results

| Lambda | Test Accuracy (%) | Sparsity Level (%) |
| ------ | ----------------- | ------------------ |
| 0.1    | 56.59             | 74.41              |
| 0.5    | 55.41             | 98.57              |
| 1.0    | 54.69             | 99.68              |

---

# 6. Analysis

Increasing λ consistently increased sparsity.

* At λ = 0.1, the network removed many weak connections while preserving the best accuracy.  
* At λ = 0.5, almost all unnecessary weights were pruned with only a small accuracy drop.  
* At λ = 1.0, the network became extremely sparse while still maintaining reasonable classification performance.  

This demonstrates the expected sparsity–accuracy tradeoff.

---

# 7. Gate Value Distribution

The histogram of final gate values showed:

* a large spike near zero  
* a smaller cluster of higher gate values that remained active  

This indicates successful separation between useful and unimportant connections.

A threshold of 0.035 was used to determine whether a gate is considered pruned when calculating sparsity.

Saved plot:

outputs/plots/gate_distribution.png

---

# 8. Conclusion

This project successfully implemented a self-pruning neural network that learns sparse connectivity during training.

The final experiments demonstrated that stronger sparsity regularization significantly increased pruning while maintaining competitive test accuracy.

Overall, learnable gates with L1 regularization provide an effective method for dynamic neural network compression without requiring a separate post-training pruning step.