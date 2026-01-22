import numpy as np
from layers import Linear
from loss import mse_loss, mse_backward


def numerical_gradient(layer, X, Y, epsilon=1e-5):
    """
    Compute numerical gradients for W and b using finite differences
    """
    num_dW = np.zeros_like(layer.W)
    num_db = np.zeros_like(layer.b)

    # ----- Gradient for W -----
    for i in range(layer.W.shape[0]):
        for j in range(layer.W.shape[1]):
            original_value = layer.W[i, j]

            layer.W[i, j] = original_value + epsilon
            loss_plus = mse_loss(layer.forward(X), Y)

            layer.W[i, j] = original_value - epsilon
            loss_minus = mse_loss(layer.forward(X), Y)

            num_dW[i, j] = (loss_plus - loss_minus) / (2 * epsilon)
            layer.W[i, j] = original_value  # restore

    # ----- Gradient for b -----
    for j in range(layer.b.shape[0]):
        original_value = layer.b[j]

        layer.b[j] = original_value + epsilon
        loss_plus = mse_loss(layer.forward(X), Y)

        layer.b[j] = original_value - epsilon
        loss_minus = mse_loss(layer.forward(X), Y)

        num_db[j] = (loss_plus - loss_minus) / (2 * epsilon)
        layer.b[j] = original_value  # restore

    return num_dW, num_db


def main():
    np.random.seed(0)

    # Small dataset (important for gradient checking)
    X = np.random.randn(5, 3)
    Y = np.random.randn(5, 2)

    layer = Linear(3, 2)

    # Forward + backward (analytical gradients)
    preds = layer.forward(X)
    d_loss = mse_backward(preds, Y)
    layer.backward(d_loss)

    # Numerical gradients
    num_dW, num_db = numerical_gradient(layer, X, Y)

    # Compare
    w_diff = np.linalg.norm(layer.dW - num_dW)
    b_diff = np.linalg.norm(layer.db - num_db)

    print("Gradient Check Results")
    print("----------------------")
    print(f"W gradient difference: {w_diff:.8f}")
    print(f"b gradient difference: {b_diff:.8f}")

    if w_diff < 1e-5 and b_diff < 1e-5:
        print("✅ Gradients are correct!")
    else:
        print("❌ Gradients may be incorrect.")


if __name__ == "__main__":
    main()
