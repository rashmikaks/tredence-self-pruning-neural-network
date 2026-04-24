# Imports 
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

import torchvision
import torchvision.transforms as transforms

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import random
import os

from tqdm import tqdm

# Reproducibility
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed()

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Create output folders
os.makedirs("outputs/plots", exist_ok=True)
os.makedirs("outputs/results", exist_ok=True)

# Custom Prunable Linear Layer
class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super(PrunableLinear, self).__init__()

        self.in_features = in_features
        self.out_features = out_features

        # Standard learnable weights
        self.weight = nn.Parameter(
            torch.Tensor(out_features, in_features)
        )

        # Standard learnable bias
        self.bias = nn.Parameter(
            torch.Tensor(out_features)
        )

        # Learnable gate scores (same shape as weights)
        self.gate_scores = nn.Parameter(
            torch.Tensor(out_features, in_features)
        )

        self.reset_parameters()

    def reset_parameters(self):
        # Xavier initialization for weights
        nn.init.xavier_uniform_(self.weight)

        # Zero bias
        nn.init.zeros_(self.bias)

        # Start gates at 0.5 (neutral initialization)
        nn.init.constant_(self.gate_scores, 0.0)

    def forward(self, x):
        # Convert scores into gates between 0 and 1
        gates = torch.sigmoid(self.gate_scores)

        # Element-wise pruning
        pruned_weights = self.weight * gates

        # Standard linear operation
        return F.linear(x, pruned_weights, self.bias)

    def get_gates(self):
        return torch.sigmoid(self.gate_scores)
    
# Self-Pruning Feed Forward Neural Network
class SelfPruningNet(nn.Module):
    def __init__(self):
        super(SelfPruningNet, self).__init__()

        # CIFAR-10 image = 32 x 32 x 3 = 3072
        self.fc1 = PrunableLinear(3072, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, 10)

        self.relu = nn.ReLU()

    def forward(self, x):
        # Flatten image
        x = x.view(x.size(0), -1)

        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)

        return x

    def sparsity_loss(self):
        loss = 0

        for layer in [self.fc1, self.fc2, self.fc3]:
            loss += layer.get_gates().sum() / 1000

        return loss

# Load CIFAR-10 Dataset
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5)
    )
])

train_dataset = torchvision.datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

test_dataset = torchvision.datasets.CIFAR10(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=128,
    shuffle=True
)

test_loader = torch.utils.data.DataLoader(
    test_dataset,
    batch_size=128,
    shuffle=False
)

# Evaluate Accuracy
def evaluate(model, loader):
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return 100 * correct / total

# Calculate Sparsity Percentage
def calculate_sparsity(model, threshold=0.035):
    total = 0
    pruned = 0

    for layer in [model.fc1, model.fc2, model.fc3]:
        gates = layer.get_gates().detach()

        total += gates.numel()
        pruned += (gates < threshold).sum().item()

    return 100 * pruned / total

# Train Model
def train_model(lambda_value, epochs=15):
    model = SelfPruningNet().to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(epochs):
        model.train()

        running_loss = 0.0

        loop = tqdm(train_loader, desc=f"Lambda={lambda_value} Epoch {epoch+1}/{epochs}")

        for images, labels in loop:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            classification_loss = criterion(outputs, labels)
            sparsity_loss = model.sparsity_loss()

            total_loss = classification_loss + lambda_value * sparsity_loss

            total_loss.backward()
            optimizer.step()

            running_loss += total_loss.item()

        avg_loss = running_loss / len(train_loader)
        print(f"Epoch {epoch+1}, Loss: {avg_loss:.4f}")

    accuracy = evaluate(model, test_loader)
    sparsity = calculate_sparsity(model)

    return model, accuracy, sparsity

# Plot Gate Distribution
def plot_gate_distribution(model, save_path):
    all_gates = []

    for layer in [model.fc1, model.fc2, model.fc3]:
        gates = layer.get_gates().detach().cpu().numpy().flatten()
        all_gates.extend(gates)

    plt.figure(figsize=(8, 5))
    plt.hist(all_gates, bins=50)
    plt.title("Distribution of Final Gate Values")
    plt.xlabel("Gate Value")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

# Main Execution
if __name__ == "__main__":

    lambda_values = [0.1, 0.5, 1.0]

    results = []
    best_model = None
    best_accuracy = 0

    for lam in lambda_values:
        print("\n" + "=" * 50)
        print(f"Training with lambda = {lam}")
        print("=" * 50)

        model, accuracy, sparsity = train_model(lam)

        results.append({
            "Lambda": lam,
            "Test Accuracy": round(accuracy, 2),
            "Sparsity Level (%)": round(sparsity, 2)
        })

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model

    # Save Results CSV
    df = pd.DataFrame(results)
    df.to_csv("outputs/results/results.csv", index=False)

    # Print Table
    print("\nFinal Results:")
    print(df)

    # Save Plot for Best Model
    plot_gate_distribution(
        best_model,
        "outputs/plots/gate_distribution.png"
    )

    print("\nSaved:")
    print("1. outputs/results/results.csv")
    print("2. outputs/plots/gate_distribution.png")