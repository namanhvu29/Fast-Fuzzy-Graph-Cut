import numpy as np
from scipy import sparse
from functions.sqdist import sqdist

def construct_a_np(train_data, anchor, k):
    """
    Constructs the affinity matrix A.
    
    Args:
        train_data: numpy array (features, n_samples)
        anchor: numpy array (features, n_anchors)
        k: number of neighbors
        
    Returns:
        A: sparse matrix (n_samples, n_anchors)
    """
    
    # Calculate squared Euclidean distances (samples x anchors)
    # Note: sqdist expects (features, samples)
    dis = sqdist(train_data, anchor)
    
    # Sort distances row-wise
    idx = np.argsort(dis, axis=1)
    
    anchor_num = anchor.shape[1]
    num = train_data.shape[1]
    
    A = np.zeros((num, anchor_num))
    
    for i in range(num):
        # Indices of k+1 nearest anchors (0-indexed in Python)
        id_ = idx[i, :k+1]
        di = dis[i, id_]
        
        # Calculate weights
        # (d[k+1] - di) / (k * d[k+1] - sum(d[1:k]) + eps)
        # Note: In MATLAB 1:k is inclusive, corresponding to 0:k in Python (k elements)
        
        numerator = di[k] - di
        denominator = k * di[k] - np.sum(di[:k]) + np.finfo(float).eps
        
        A[i, id_] = numerator / denominator
        
    return sparse.csr_matrix(A)
