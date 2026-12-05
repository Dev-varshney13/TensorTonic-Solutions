from collections import Counter
import numpy as np

def mean_median_mode(x: list) -> dict:
    """
    Returns a dictionary with mean, median, and mode.
    """
    # Calculate mean
    mean = np.mean(x)

    # Calculate median
    median = np.median(x)

    # Calculate mode
    frequency = Counter(x)
    max_freq = max(frequency.values())

    mode = min(
        key for key, value in frequency.items()
        if value == max_freq
    )

    return {
        "mean": float(mean),
        "median": float(median),
        "mode": float(mode)
    }