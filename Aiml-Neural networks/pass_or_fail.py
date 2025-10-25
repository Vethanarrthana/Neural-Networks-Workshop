import numpy as np

X = np.array([
    [5, 80, 70],
    [2, 50, 40],
    [8, 90, 85],
    [3, 60, 50],
    [10, 95, 90],
    [1, 30, 20]
])

y = np.array([[1], [0], [1], [0], [1], [0]])
X = X / np.max(X, axis=0) 

np.random.seed(42)
input_neurons = 3     # 3 features
hidden_neurons = 4    # hidden layer neurons
output_neurons = 1    # 1 output

w1 = np.random.rand(input_neurons, hidden_neurons)   # input → hidden
b1 = np.random.rand(hidden_neurons)
w2 = np.random.rand(hidden_neurons, output_neurons)  # hidden → output
b2 = np.random.rand(output_neurons)

lr = 0.1
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

epochs = 5000

for epoch in range(epochs):
    # Forward Propagation
    hidden_input = np.dot(X, w1) + b1
    hidden_output = sigmoid(hidden_input)
    
    final_input = np.dot(hidden_output, w2) + b2
    predicted_output = sigmoid(final_input)
    
    # Backpropagation
    error = y - predicted_output
    d_output = error * sigmoid_derivative(predicted_output)
    
    error_hidden = d_output.dot(w2.T)
    d_hidden = error_hidden * sigmoid_derivative(hidden_output)
    

    w2 += hidden_output.T.dot(d_output) * lr
    b2 += np.sum(d_output, axis=0) * lr
    w1 += X.T.dot(d_hidden) * lr
    b1 += np.sum(d_hidden, axis=0) * lr
    
    # Print loss every 500 epochs
    if epoch % 500 == 0:
        loss = np.mean(np.square(error))
        print(f"Epoch {epoch}, Loss: {loss:.4f}")

        print("\nFinal predicted outputs after training:")
for i in range(len(X)):
    print(f"Input: {X[i]} → Predicted Output: {predicted_output[i][0]:.4f}")

prediction_class = (predicted_output >= 0.5).astype(int)
new_student = np.array([[6, 85, 75]]) / np.array([10, 100, 100])  # normalize

hidden_output = sigmoid(np.dot(new_student, w1) + b1)
predicted_output = sigmoid(np.dot(hidden_output, w2) + b2)
print("Pass" if predicted_output >= 0.5 else "Fail")