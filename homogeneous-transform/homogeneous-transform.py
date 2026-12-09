import numpy as np

def apply_homogeneous_transform(T: list, points: list) -> np.ndarray:

    T = np.array(T, dtype=float)
    points = np.array(points, dtype=float)

    single = (points.ndim == 1)

    points = np.atleast_2d(points)

    ones = np.ones((points.shape[0], 1))
    points = np.hstack((points, ones))

    ans = points @ T.T

    ans = ans[:, :3]

    if single:
        return ans[0]

    return ans