import random
import math

def sigmoid(z):
    return 1 / (1 + math.exp(-z))

def relu(z):
    return max(0, z)

# User inputs
n = int(input("Enter number of inputs: "))
h = int(input("Enter number of hidden neurons: "))
activation_name = input("Enter activation (sigmoid/relu): ").strip().lower()

# Choose activation function
if activation_name == "sigmoid":
    activation = sigmoid
elif activation_name == "relu":
    activation = relu
else:
    print("Invalid activation function. Use 'sigmoid' or 'relu'.")
    exit()

# Generate random inputs
inputs = [round(random.uniform(-1, 1), 2) for _ in range(n)]

# Generate random weights and biases for hidden layer
hidden_weights = [[round(random.uniform(-1, 1), 2) for _ in range(n)] for _ in range(h)]
hidden_biases = [round(random.uniform(-1, 1), 2) for _ in range(h)]

# Compute hidden layer outputs
hidden_outputs = []
for i in range(h):
    z = sum(inputs[j] * hidden_weights[i][j] for j in range(n)) + hidden_biases[i]
    out = activation(z)
    hidden_outputs.append(round(out, 2))

# Output neuron: h weights and 1 bias
output_weights = [round(random.uniform(-1, 1), 2) for _ in range(h)]
output_bias = round(random.uniform(-1, 1), 2)

# Compute final output
z_out = sum(hidden_outputs[j] * output_weights[j] for j in range(h)) + output_bias
final_output = round(z_out, 3) if activation_name == "relu" else round(sigmoid(z_out), 3)

# Print all values
print(f"Inputs: {inputs}")
print(f"Hidden layer weights: {hidden_weights}")
print(f"Hidden biases: {hidden_biases}")
print(f"Hidden outputs ({activation_name.capitalize()}): {hidden_outputs}")
print(f"Output layer weights: {output_weights}")
print(f"Bias: {output_bias}")
print(f"Final Output: {final_output}")
