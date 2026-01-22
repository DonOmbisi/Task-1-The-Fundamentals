import numpy as np
from layers import Linear, ReLU
from loss import mse_loss, mse_backward


def main():
    np.random.seed(42)

    # Dummy dataset
    X = np.random.randn(100, 2)
    true_W = np.array([[2.0], [-3.0]])
    Y = X @ true_W + 0.5

    # Model
    layer1 = Linear(2, 16)
    relu = ReLU()
    layer2 = Linear(16, 1)

    learning_rate = 0.01
    epochs = 100

    for epoch in range(epochs):
        # Forward pass
        out1 = layer1.forward(X)
        out2 = relu.forward(out1)
        y_pred = layer2.forward(out2)

        # Loss
        loss = mse_loss(y_pred, Y)

        # Backward pass
        d_loss = mse_backward(y_pred, Y)
        d_layer2 = layer2.backward(d_loss)
        d_relu = relu.backward(d_layer2)
        _ = layer1.backward(d_relu)

        # Parameter update
        layer1.W -= learning_rate * layer1.dW
        layer1.b -= learning_rate * layer1.db

        layer2.W -= learning_rate * layer2.dW
        layer2.b -= learning_rate * layer2.db

        if epoch % 10 == 0:
            print(f"Epoch {epoch} | Loss: {loss:.4f}")


if __name__ == "__main__":
    main()
