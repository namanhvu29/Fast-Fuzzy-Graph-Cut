import numpy as np

def sqdist(a, b):
    """
    Computes squared Euclidean distance matrix between points in a and b.
    
    Args:
        a: numpy array of shape (features, n_samples_a)
        b: numpy array of shape (features, n_samples_b)
        
    Returns:
        d: numpy array of shape (n_samples_a, n_samples_b) containing squared Euclidean distances.
    """
    # Equivalent to a' in MATLAB (transpose)
    # The MATLAB code assumes a and b are (features, samples)
    
    aa = np.sum(a**2, axis=0)
    bb = np.sum(b**2, axis=0)
    ab = np.dot(a.T, b)
    
    # Using broadcasting to replicate behavior of repmat
    # aa[:, np.newaxis] is shape (n_samples_a, 1)
    # bb[np.newaxis, :] is shape (1, n_samples_b)
    
    d = np.abs(aa[:, np.newaxis] + bb[np.newaxis, :] - 2 * ab)
    
    return d
