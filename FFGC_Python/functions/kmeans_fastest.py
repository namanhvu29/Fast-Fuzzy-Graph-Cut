import numpy as np
from scipy import sparse

def kmeans_fastest(X, k, label=None):
    """
    Fast K-Means algorithm.
    X: dim*n matrix, each column is a data point
    k: number of clusters
    label: initial labels (optional)
    """
    
    dim, n = X.shape
    last = np.array([])
    
    if label is None:
        label = np.ceil(k * np.random.rand(n)).astype(int) - 1 # 0-indexed
        # Ensure range 0 to k-1
        label = np.clip(label, 0, k-1)
    else:
        label = label.flatten() - 1 # Adjust to 0-indexed if input is 1-indexed
        
    iter_num = 0
    
    # Limit iterations to avoid infinite loops if convergence is slow
    max_iter = 100
    
    while not np.array_equal(label, last) and iter_num < max_iter:
        # unique labels to handle empty clusters?
        # MATLAB: [dumb,dumb1,label] = unique(label);
        # This re-indexes labels to be contiguous 1..k' if some are missing.
        
        unique_labels, inverse_indices = np.unique(label, return_inverse=True)
        label = inverse_indices # 0...len(unique)-1
        
        num_clusters = len(unique_labels)
        
        # Transform label into indicator matrix
        # E = sparse(1:n,label,1,n,k,n)
        
        row = np.arange(n)
        col = label
        data = np.ones(n)
        E = sparse.csr_matrix((data, (row, col)), shape=(n, num_clusters))
        
        # Compute center of each cluster
        # center = X*(E*spdiags(1./sum(E,1)',0,k,k));
        # sum(E, 1) is sum per column (cluster size)
        
        cluster_sizes = np.array(E.sum(axis=0)).flatten()
        inv_sizes = 1.0 / (cluster_sizes + 1e-10)
        
        # X is (dim, n), E is (n, k)
        center = X @ E @ sparse.diags(inv_sizes)
        
        last = label
        
        # Assign samples to nearest centers
        # [dumb,label] = max(bsxfun(@minus,center'*X,0.5*sum(center.^2,1)'),[],1);
        # This is maximizing: x'c - 0.5 c'c  <=> minimizing ||x-c||^2
        
        # center is (dim, k)
        # term1: center.T @ X -> (k, n)
        # term2: 0.5 * sum(center^2) -> (k, 1)
        
        term1 = center.T @ X
        term2 = 0.5 * np.sum(center**2, axis=0).reshape(-1, 1)
        
        scores = term1 - term2
        label = np.argmax(scores, axis=0) # indices 0..k-1
        
        iter_num += 1
        
    # Calculate sumd, obj if needed
    sumd = np.zeros(k) # Original k or current num_clusters? 
    # MATLAB: returns 'center' which might have fewer columns if clusters dropped
    # Python convention: better to return what we have.
    
    # Re-calculate final centers and objective
    # Note: 'center' from loop might be stale if label didn't change in last check? 
    # Actually last update of center corresponds to 'last' label.
    # Current 'label' resulted from those centers.
    
    final_centers = center
    
    # Calculate objective
    obj = 0
    # For consistent return shape with k? 
    # The MATLAB code might shrink k.
    
    # Let's compute sumd
    # for ii=1:k ...
    
    real_k = final_centers.shape[1]
    sumd = np.zeros(real_k)
    
    for ii in range(real_k):
        idxi = np.where(label == ii)[0]
        if len(idxi) > 0:
            Xi = X[:, idxi]
            ceni = final_centers[:, ii].reshape(-1, 1)
            
            # d2c = sum(Xi.^2) + c2 - 2*ceni'*Xi;
            dist_sq = np.sum(Xi**2, axis=0) + np.sum(ceni**2) - 2 * (ceni.T @ Xi)
            sumd[ii] = np.sum(dist_sq)
            
    obj = np.sum(sumd)
    
    # Return 1-based labels to match MATLAB expectation if needed?
    # Or stick to Python 0-indexed. Let's return 0-indexed.
    
    return label, iter_num, sumd, final_centers, obj
