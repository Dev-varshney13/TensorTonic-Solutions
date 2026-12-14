import math

def gaussian_kernel(size: int, sigma: float) -> list:
    """
    Returns a normalized square Gaussian blur kernel.
    """
    center = size // 2

    kernel = []
    total = 0.0

    for i in range(size):
        row = []

        for j in range(size):
            x = j - center
            y = i - center

            val = math.exp(-(x*x + y*y) / (2 * sigma*sigma))

            row.append(val)
            total += val

        kernel.append(row)

    # Normalize the kernel
    for i in range(size):
        for j in range(size):
            kernel[i][j] /= total

    return kernel