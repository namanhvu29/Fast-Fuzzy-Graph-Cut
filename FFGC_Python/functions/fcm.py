import numpy as np
from functions.pdist2_ours import pdist2

def fcm(c, X, m):
    """
    Fuzzy C-means Algorithm
    
    Args:
        c: Number of clusters
        X: Data Matrix N_samples * N_features
        m: Fuzzifier
    
    Returns:
        prediction: Predicted labels (1D array)
        v: Center of clusters (c * N_features)
        U: Fuzzy partition matrix (c * N_samples)
        obj_fcm: Objective function values
    """
    
    # MATLAB: [n, no] = size(X);
    # X is N_samples * N_features in Python documentation, but MATLAB code says N_samples*N_features
    # Let's check logic: v = repmat(max(X), c, 1).*rand([c, no]); -> v is c * no.
    # line 31: sum((X(:, :).*repmat(U(i, :)'.^m, 1, no)),1) -> X is n*no.
    # So X is (n_samples, n_features).
    
    n, no = X.shape
    
    # Random initialization
    # v = np.tile(np.max(X, axis=0), (c, 1)) * np.random.rand(c, no)
    U = np.random.rand(c, n)
    
    # Normalize U
    # for j = 1:n
    #     U(:, j) = U(:, j)./sum(U(:, j));
    # end
    
    U = U / np.sum(U, axis=0) # Broadcasting handles the division correctly
    
    # Initial centers
    v = np.zeros((c, no))
    for i in range(c):
        # U[i, :] is (n,), U[i, :]' is (n,1)
        # X is (n, no)
        # repmat(U(i, :)'.^m, 1, no) makes it (n, no) with same weight for all features
        
        weights = (U[i, :]**m).reshape(-1, 1) # (n, 1)
        v[i, :] = np.sum(X * weights, axis=0) / np.sum(weights)

    v_old = v.copy()
    delta = 1e4
    k = 0
    Max = 1000
    tol = 1e-3
    obj_fcm = []
    
    # Metric is Euclidean by default (assumed from MATLAB code logic)
    
    while k < Max and delta > tol:
        # Update U
        # U(i, j) = 1/sum((metric(X(j, :), v(i, :))./metric(X(j, :), v)).^(2/(m-1)));
        
        # Calculate distances from all points to all centers
        # pdist2 returns (m, n) distance matrix. Here arguments are v (c, no) and X (n, no).
        # But wait, pdist2_ours(v, X) expects (m, p) and (n, p).
        # pdist2_ours in Python: (X, Y) -> (m, n).
        # So pdist2(v, X) returns (c, n) matrix of squared distances (if using our pdist2 implementation).
        # Actually our pdist2 returns squared euclidean distance?
        # Let's check pdist2_ours.m. D = XX + YY - 2XY. Yes, squared Euclidean.
        # But fcm.m uses metric function. Line 40 calls metric(...).
        # However line 51 uses pdist2 directly.
        
        # Standard FCM update:
        # u_ij = 1 / sum_k ( (d_ij / d_kj) ^ (2/(m-1)) )
        
        # Distances:
        # dists = pdist2(X, v) (n, c) or similar.
        # Let's use our pdist2 implementation.
        
        d2 = pdist2(X, v) # (n, c) squared distances
        d2 = np.maximum(d2, 1e-10) # Avoid division by zero
        d = np.sqrt(d2)
        
        power_exp = 2 / (m - 1)
        
        # Optimized calculation for U
        # U = zeros((c, n))
        # for i in range(c):
        #    for j in range(n):
        #       ...
        
        # Vectorized approach:
        # matrix of (d_ij / d_kj) ^ ...
        
        tmp = d ** (-power_exp) # (n, c)
        U = (tmp.T / np.sum(tmp, axis=1)).reshape(c, n) # (c, n)
        
        # Update v
        for i in range(c):
            weights = (U[i, :]**m).reshape(-1, 1)
            v[i, :] = np.sum(X * weights, axis=0) / np.sum(weights) # Check for zero sum?
            
        v_new = v
        delta = np.max(np.abs(v_new - v_old))
        v_old = v.copy()
        
        k += 1
        
        # calculate objective
        # obj_Fcm(k)=sum(sum((pdist2(v,X).^2).*(U.^m))); 
        # Wait, pdist2(v,X) returns SQUARED distance in our pdist2 implementation?
        # NO. standard pdist2 usually returns euclidean. Our pdist2_ours does squared.
        # BUT line 51 says (pdist2(v,X).^2). If pdist2 is already squared, this would be d^4.
        # Let's assume the MATLAB 'metric' was euclidean (sqrt(sqdist)). 
        # And pdist2 in line 51 is likely the built-in MATLAB pdist2 which returns Euclidean.
        # Our pdist2_ours returns SQUARED.
        # So if we use our pdist2_ours, we should use it directly without squaring, OR sqrt it.
        # Given "metric = @euclidean", it's distance, not squared distance.
        # So objective is sum(dist^2 * u^m).
        # Our pdist2_ours returns dist^2.
        
        dist_sq = pdist2(v, X) # (c, n)
        obj_val = np.sum(dist_sq * (U**m))
        obj_fcm.append(obj_val)

    prediction = np.argmax(U, axis=0)
    
    return prediction, v, U, obj_fcm
