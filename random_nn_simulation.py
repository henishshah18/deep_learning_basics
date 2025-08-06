# Random Neural Network Simulation with Multiple Activation Functions

import numpy as np
import matplotlib.pyplot as plt

# Set random seed for reproducibility
np.random.seed(42)

# Activation functions
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def tanh(x):
    return np.tanh(x)

def relu(x):
    return np.maximum(0, x)

def leaky_relu(x):
    return np.where(x > 0, x, 0.01 * x)

activations = {
    "Sigmoid": sigmoid,
    "Tanh": tanh,
    "ReLU": relu,
    "Leaky ReLU": leaky_relu
}

# Randomly generate network structure
n_inputs = np.random.randint(3, 7)  # [3, 6]
n_hidden_layers = np.random.randint(1, 4)  # [1, 3]
neurons_per_layer = [np.random.randint(2, 6) for _ in range(n_hidden_layers)]
layers = [n_inputs] + neurons_per_layer + [1]  # Output layer has 1 neuron

# Print network structure
print("Network Structure:")
print(f"  Number of input features: {n_inputs}")
print(f"  Number of hidden layers: {n_hidden_layers}")
print(f"  Neurons per hidden layer: {neurons_per_layer}")
print(f"  Layers: {layers}")

# Randomly generate input features
inputs = np.random.uniform(-10, 10, n_inputs)
print(f"\nInput features: {np.round(inputs, 2)}")

# Randomly generate weights and biases for all layers
weights = []
biases = []
for i in range(len(layers) - 1):
    w = np.random.uniform(-1, 1, (layers[i+1], layers[i]))
    b = np.random.uniform(-1, 1, (layers[i+1],))
    weights.append(w)
    biases.append(b)
    print(f"\nLayer {i+1} weights (shape {w.shape}):\n{np.round(w, 2)}")
    print(f"Layer {i+1} biases:\n{np.round(b, 2)}")

# Forward pass function
def forward_pass(x, weights, biases, activation_func):
    a = x
    for i in range(len(weights)):
        z = np.dot(weights[i], a) + biases[i]
        a = activation_func(z)
    return a[0]  # Final output is a scalar

# Compute final outputs for each activation function
final_outputs = {}
for name, func in activations.items():
    out = forward_pass(inputs, weights, biases, func)
    final_outputs[name] = out
    print(f"\nFinal output with {name}: {out:.4f}")

# Plotting
plt.figure(figsize=(8, 5))
plt.bar(final_outputs.keys(), final_outputs.values(), color=['#4e79a7', '#f28e2b', '#76b7b2', '#e15759'])
plt.ylabel("Final Output")
plt.title("Final Output of Neural Network with Different Activation Functions")
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.show()
