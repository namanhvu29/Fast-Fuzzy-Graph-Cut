import numpy as np

def l2_distance_1(a, b):
    """
    Computes squared Euclidean distance matrix.
    ||A-B||^2 = ||A||^2 + ||B||^2 - 2*A'*B
    
    Args:
        a: numpy array of shape (features, n_samples_a)
        b: numpy array of shape (features, n_samples_b)
        
    Returns:
        d: numpy array of shape (n_samples_a, n_samples_b)
    """
    
    if a.shape[0] == 1:
        a = np.vstack((a, np.zeros((1, a.shape[1]))))
        b = np.vstack((b, np.zeros((1, b.shape[1]))))
        
    aa = np.sum(a**2, axis=0)
    bb = np.sum(b**2, axis=0)
    ab = np.dot(a.T, b)
    
    d = aa[:, np.newaxis] + bb[np.newaxis, :] - 2 * ab
    
    d = np.real(d)
    d = np.maximum(d, 0)
    
    return d
