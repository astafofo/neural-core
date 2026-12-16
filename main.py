"""Train a tiny NumPy neural network on XOR."""

import numpy as np


def sigmoid(values):
    values = np.clip(values, -500, 500)
    return 1.0 / (1.0 + np.exp(-values))


def sigmoid_derivative(activated):
    return activated * (1.0 - activated)


def tanh(values):
    return np.tanh(values)


def tanh_derivative(activated):
    return 1.0 - activated**2


class NeuralNetwork:
    def __init__(self, input_size=2, hidden_size=4, output_size=1, seed=7, activation="sigmoid"):
        if activation not in ("sigmoid", "tanh"):
            raise ValueError("activation must be 'sigmoid' or 'tanh'")
        rng = np.random.default_rng(seed)
        self.activation = activation
        self.weights1 = rng.normal(0, 1, (input_size, hidden_size))
        self.weights2 = rng.normal(0, 1, (hidden_size, output_size))
        self.bias1 = np.zeros((1, hidden_size))
        self.bias2 = np.zeros((1, output_size))

    def forward(self, inputs):
        hidden_values = inputs @ self.weights1 + self.bias1
        self.hidden = sigmoid(hidden_values) if self.activation == "sigmoid" else tanh(hidden_values)
        self.output = sigmoid(self.hidden @ self.weights2 + self.bias2)
        return self.output

    def backward(self, inputs, targets, learning_rate=1.0):
        prediction = self.forward(inputs)
        output_delta = (prediction - targets) * sigmoid_derivative(prediction)
        derivative = sigmoid_derivative if self.activation == "sigmoid" else tanh_derivative
        hidden_delta = (output_delta @ self.weights2.T) * derivative(self.hidden)
        self.weights2 -= learning_rate * (self.hidden.T @ output_delta) / len(inputs)
        self.bias2 -= learning_rate * output_delta.mean(axis=0, keepdims=True)
        self.weights1 -= learning_rate * (inputs.T @ hidden_delta) / len(inputs)
        self.bias1 -= learning_rate * hidden_delta.mean(axis=0, keepdims=True)

    def train(self, inputs, targets, epochs=12000, learning_rate=1.0):
        if epochs < 1 or learning_rate <= 0:
            raise ValueError("epochs and learning rate must be positive")
        for _ in range(epochs):
            self.backward(inputs, targets, learning_rate)


def main():
    inputs = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    targets = np.array([[0], [1], [1], [0]], dtype=float)
    network = NeuralNetwork()
    network.train(inputs, targets)
    print("XOR predictions (input -> probability, rounded output):")
    for row, probability in zip(inputs, network.forward(inputs)):
        print(f"{row.astype(int).tolist()} -> {probability[0]:.4f} ({int(probability[0] >= 0.5)})")


if __name__ == "__main__":
    main()
