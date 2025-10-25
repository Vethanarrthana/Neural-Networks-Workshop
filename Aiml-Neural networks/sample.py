import numpy as np

# -------------------------------
# Step 1: Input Data
# -------------------------------
# Features: [study_hours, attendance_percentage, assignment_score]
X = np.array([
    [2, 50, 40],   # Low study, low attendance, low assignment score
    [5, 80, 70],   # Moderate study, good attendance, good assignments
    [1, 30, 30],   # Very low values
    [8, 90, 90],   # Excellent values
    [3, 60, 50],   # Moderate-low
    [6, 85, 80],   # Good student
    [4, 70, 60]    # Moderate
])

# Target output: 1 = Pass, 0 = Fail
y = np.array([[0], [1], [0], [1], [0], [1], [1]])

# -------------------------------
# Step 2: Initialize Network Parameters
# -------------------------------
np.random.seed(42)  # For reproducibility

input_neurons = 3    # Number of features
hidden_neurons = 4   # Number of neurons in hidden layer
output_neurons = 1   # Single output (Pass/Fail)

# Randomly initialize weights
w1 = np.random.rand(input_neurons, hidden_neurons)
w2 = np.random.rand(hidden_neurons, output_neurons)

b1 = np.random.rand(1, hidden_neurons)
b2 = np.random.rand(1, output_neurons)


# -------------------------------
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)


learning_rate = 0.01
epochs = 10000

for i in range(epochs):
   
    hidden_input = np.dot(X, w1) + b1
    hidden_output = sigmoid(hidden_input)

    final_input = np.dot(hidden_output, w2) + b2
    final_output = sigmoid(final_input)

   
    error = y - final_output

    
    d_output = error * sigmoid_derivative(final_output)
    error_hidden = d_output.dot(w2.T)
    d_hidden = error_hidden * sigmoid_derivative(hidden_output)

 
    w2 += hidden_output.T.dot(d_output) * learning_rate
    b2 += np.sum(d_output, axis=0, keepdims=True) * learning_rate
    w1 += X.T.dot(d_hidden) * learning_rate
    b1 += np.sum(d_hidden, axis=0, keepdims=True) * learning_rate

   
    if i % 2000 == 0:
        loss = np.mean(error**2)
        print(f"Epoch {i}, Loss: {loss:.4f}")


predictions = final_output > 0.5  # Threshold at 0.5
print("\nPredicted Pass/Fail (1=Pass, 0=Fail):")
print(predictions.astype(int))


print("\nFinal Probabilities of Passing:")
print(final_output)