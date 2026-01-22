import numpy as np


class Linear:
    def __init__(self, input_dim, output_dim):
        # Weight initialization (He initialization)
        self.W = np.random.randn(input_dim, output_dim) * np.sqrt(2.0 / input_dim)
        self.b = np.zeros(output_dim)

    def forward(self, x):
        """
        x: (batch_size, input_dim)
        returns: (batch_size, output_dim)
        """
        self.x = x  # cache input for backward pass
        return x @ self.W + self.b

    def backward(self, d_out):
        """
        d_out: gradient from next layer (batch_size, output_dim)
        """
        # Gradients
        self.dW = self.x.T @ d_out
        self.db = np.sum(d_out, axis=0)

        # Gradient w.r.t input
        dX = d_out @ self.W.T
        return dX


class ReLU:
    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, d_out):
        return d_out * self.mask
