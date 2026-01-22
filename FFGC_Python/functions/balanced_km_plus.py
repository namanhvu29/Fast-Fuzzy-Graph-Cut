import numpy as np
from functions.l2_distance_1 import l2_distance_1

def transform_l(label, class_num):
    # Helper to convert label vector to indicator matrix
    n = len(label)
    F = np.zeros((n, class_num))
    F[np.arange(n), label.astype(int) - 1] = 1 # assume 1-based label input
    return F

def balanced_km_plus(X, ratio=0.5):
    """
    Balanced K-Means Plus
    X: features x samples
    """
    class_num = 2
    dim, n = X.shape
    
    # Initialization
    # C=X(:,1+round(rand*(n-1)));
    idx = np.random.randint(0, n)
    C = X[:, idx:idx+1] # (dim, 1)
    
    StartInd = np.ones(n, dtype=int) # all 1s (index 0 for C initially?) 
    # In MATLAB: StartInd is 1 (index of first C). No, StartInd=ones(1,n) -> index 1.
    
    # Initialize centers using k-means++ like strategy?
    # Loop for i=2:class_num
    
    centers = np.zeros((dim, class_num))
    centers[:, 0] = C.flatten()
    
    for i in range(1, class_num): # i = 1 (second center)
        # D = X - C(:, StartInd) 
        # Wait, StartInd is vector of assignments?
        # MATLAB: C(:, StartInd) creates matrix of size X where each col is the assigned center.
        # But initially StartInd is all 1s. So D is X - C(:,1).
        
        assigned_centers = centers[:, StartInd - 1] # 0-indexed
        D = X - assigned_centers
        
        # D=cumsum(sqrt(dot(D,D,1))); -> Cumulative probability distribution
        sq_dists = np.sum(D**2, axis=0) # dot(D,D,1)
        probs = np.cumsum(np.sqrt(sq_dists))
        
        if probs[-1] == 0:
             # Randomly pick if all distances zero?
             centers[:, i] = X[:, np.random.randint(0, n)]
        else:
             r = np.random.rand() * probs[-1]
             # find(..., 1)
             new_center_idx = np.searchsorted(probs, r)
             centers[:, i] = X[:, new_center_idx]
        
        # Re-assign StartInd
        # [~,StartInd]=max(bsxfun(@minus,2*real(C'*X),dot(C,C,1).'));
        # Max of 2 C'X - C'C <=> min of ||X-C||^2
        
        term1 = 2 * np.dot(centers[:, :i+1].T, X) # (curr_k, n)
        term2 = np.sum(centers[:, :i+1]**2, axis=0).reshape(-1, 1)
        
        scores = term1 - term2
        StartInd = np.argmax(scores, axis=0) + 1 # 1-based index for loop
        
    InitF = transform_l(StartInd, class_num)
    
    ratio = np.clip(ratio, 0, 0.5)
    a = int(np.floor(n * ratio))
    
    F = InitF
    last = F[:, 0].copy()
    F_zeros = np.zeros((n, class_num))
    
    # Iterative update
    for iter_ in range(100):
        # C = X*F*inv(F'*F+eps*eye(2));
        # X (dim, n), F (n, 2)
        
        F_T_F = np.dot(F.T, F) + 1e-10 * np.eye(class_num)
        C = np.dot(X, F) @ np.linalg.inv(F_T_F)
        
        F = F_zeros.copy()
        
        Q = l2_distance_1(X, C) # (n, 2)
        q = Q[:, 0] - Q[:, 1]
        
        idx = np.argsort(q)
        cp = a
        
        # Assign first 'a' elements to class 1 (index 0)
        # In MATLAB: F(idx(1:cp),1) = 1;
        
        F[idx[:cp], 0] = 1
        F[:, 1] = 1 - F[:, 0]
        
        if np.array_equal(F[:, 0], last):
            break
            
        last = F[:, 0].copy()
        
    y = np.argmax(F, axis=1) # 0 or 1
    
    return centers, F, y
