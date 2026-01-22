import numpy as np
from functions.balanced_km_plus import balanced_km_plus

def hkm(X, idx0, k, count=1):
    """
    Hierarchical K-Means
    """
    
    # idx0 is list or array of indices (0-based)
    idx0 = np.array(idx0)
    X0 = X[:, idx0]
    
    centers = None
    y = None
    
    if k == 1:
        centers, _, y = balanced_km_plus(X0, 0.5)
    else:
        centers, _, y = balanced_km_plus(X0, 0.5)
        
    # ys = 2*count+1-y; 
    # y from balanced_km_plus is 0 or 1.
    # If y=0 (freq class?), logic from MATLAB?
    # ys = 2*count + 1 - (y+1) = 2*count - y?
    # MATLAB: [~, y] = max(F,[],2); returns 1 or 2.
    # Python: y is 0 or 1.
    # So MATLAB y=1 -> ys = 2*count.
    # MATLAB y=2 -> ys = 2*count-1.
    
    # Let's align:
    # Python y: 0 -> corresponds to MATLAB 1
    # Python y: 1 -> corresponds to MATLAB 2
    
    # We need to check MATLAB BalancedKM_plus output.
    # [~, y] = max(F,[],2); -> 1 if col 1 is max, 2 if col 2 is max.
    # In MATLAB BalancedKM: F(idx(1:cp),1) = 1; -> these are class 1.
    
    # So Python y=0 (class 1) corresponds to MATLAB y=1.
    
    # MATLAB logic: ys = 2*count + 1 - y
    # y=1 -> 2*count.
    # y=2 -> 2*count - 1.
    
    # Replicate this:
    ys = np.zeros(len(idx0), dtype=int)
    # where y=0 -> 2*count
    # where y=1 -> 2*count - 1
    
    ys[y == 0] = 2 * count
    ys[y == 1] = 2 * count - 1
    
    if k > 1:
        # id1 = find(y==1); -> Python y=0
        id1 = np.where(y == 0)[0]
        idx1 = idx0[id1]
        
        # recursive call
        # [ys1, centers1] = hKM(X,idx1,k-1,2*count-1); 
        # Wait, MATLAB: ys(id1) = ys1.
        # MATLAB logic: y=1 corresponds to 2*count. But recursive call uses 2*count-1???
        # Let's re-read MATLAB carefully.
        # ys = 2*count+1-y;
        # if y=1 -> ys = 2*count + 1 - 1 = 2*count.
        # Recursive: hKM(..., 2*count-1) ??? 
        # Maybe y=1 (class 1) goes to 2*count branch?
        # NO. id1 = find(y==1).
        
        # Logic is: 
        # Branch 1 (y=1): index goes to 2*count-1? NO recursive call uses 2*count-1.
        # But ys assignment uses 2*count.
        # This seems creating a heap-like numbering?
        
        # Let's trust logic:
        # Recursive 1 (for y=1 subset): pass 2*count-1
        # Recursive 2 (for y=2 subset): pass 2*count
        
        if len(idx1) > 0:
            ys1, centers1 = hkm(X, idx1, k-1, 2*count-1)
            ys[id1] = ys1
        else:
            centers1 = np.array([]).reshape(X.shape[0], 0)
            
        id2 = np.where(y == 1)[0]
        idx2 = idx0[id2]
        
        if len(idx2) > 0:
            ys2, centers2 = hkm(X, idx2, k-1, 2*count)
            ys[id2] = ys2
        else:
            centers2 = np.array([]).reshape(X.shape[0], 0)
            
        centers = np.hstack((centers1, centers2))
        
    return ys, centers
