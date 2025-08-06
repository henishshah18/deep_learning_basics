import random
import math

def sigmoid(z):
    return 1 / (1 + math.exp(-z))

# Random inputs
x = [random.uniform(-1, 1) for _ in range(3)]

# Hidden layer: 2 neurons, each with 3 weights and 1 bias
w_hidden = [[random.uniform(-1, 1) for _ in range(3)] for _ in range(2)]
b_hidden = [random.uniform(-1, 1) for _ in range(2)]

# Hidden layer outputs
h = [sigmoid(sum(x[j]*w_hidden[i][j] for j in range(3)) + b_hidden[i]) for i in range(2)]

# Output layer: 1 neuron, 2 weights and 1 bias
w_out = [random.uniform(-1, 1) for _ in range(2)]
b_out = random.uniform(-1, 1)

# Final output
final = sigmoid(sum(h[i]*w_out[i] for i in range(2)) + b_out)

# Print results (rounded for readability)
print("Inputs:", [round(i,2) for i in x])
print("Hidden layer weights:", [[round(w,2) for w in ws] for ws in w_hidden])
print("Hidden layer biases:", [round(b,2) for b in b_hidden])
print("Hidden outputs:", [round(o,2) for o in h])
print("Output layer weights:", [round(w,2) for w in w_out])
print("Bias:", round(b_out,2))
print("Final Output:", round(final,3))
