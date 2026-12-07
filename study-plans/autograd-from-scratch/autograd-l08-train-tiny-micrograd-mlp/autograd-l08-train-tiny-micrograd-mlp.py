import torch

def train_tiny_micrograd_mlp(inputs: torch.Tensor, targets: torch.Tensor, weights: list[torch.Tensor], biases: list[torch.Tensor], learning_rate: float, steps: int) -> tuple:
    """
    Returns final predictions, final loss, trained weights, trained biases, and pre-update loss history.
    """

    W = [w.clone() for w in weights]
    b = [bias.clone() for bias in biases]

    loss_history = []
    B = inputs.shape[0]

    def forward():
        h = inputs
        for w, bias in zip(W, b):
            h = torch.tanh(h @ w.T + bias)
        return h.squeeze(-1)

    for _ in range(steps):

        if B == 0:
            loss_history.append(inputs.new_zeros(()))
            continue

        activations = [inputs]
        h = inputs

        # Forward propagation
        for w, bias in zip(W, b):
            h = torch.tanh(h @ w.T + bias)
            activations.append(h)

        predictions = h.squeeze(-1)

        # Calculate loss
        error = predictions - targets
        loss = torch.sum(error ** 2)

        loss_history.append(loss.clone())

        # Backpropagation
        delta = (2 * error).unsqueeze(1)

        grad_W = [None] * len(W)
        grad_b = [None] * len(b)

        for layer in reversed(range(len(W))):

            delta = delta * (1 - activations[layer + 1] ** 2)

            grad_W[layer] = delta.T @ activations[layer]
            grad_b[layer] = torch.sum(delta, dim=0)

            if layer > 0:
                delta = delta @ W[layer]

        # Simultaneous parameter updates
        for layer in range(len(W)):
            W[layer] = W[layer] - learning_rate * grad_W[layer]
            b[layer] = b[layer] - learning_rate * grad_b[layer]

    # Final forward propagation
    predictions = forward()

    final_loss = torch.sum((predictions - targets) ** 2)

    return predictions, final_loss, W, b, loss_history