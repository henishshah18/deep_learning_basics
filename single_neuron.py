import math

# Get inputs from user
x1, x2 = map(float, input("Enter x1, x2: ").split())
w1, w2 = map(float, input("Enter w1, w2: ").split())
b = float(input("Enter bias: "))

# Calculate z
z = x1 * w1 + x2 * w2 + b

# Sigmoid activation function
def sigmoid(z):
    return 1 / (1 + math.exp(-z))

# Calculate output
output = sigmoid(z)

# Print output rounded to 3 decimal places
print(f"Neuron output: {output:.3f}")
