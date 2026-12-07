import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    positions = np.arange(seq_len)[:, np.newaxis]

    dimensions = np.arange(0, d_model, 2)

    angles = positions / (base ** (dimensions / d_model))

    encoding = np.zeros((seq_len, d_model), dtype=float)

    encoding[:, 0::2] = np.sin(angles)

    encoding[:, 1::2] = np.cos(angles[:, :d_model // 2])

    return encoding