import numpy as np

def eproj_simplex_new(v, k=1):
    """
    Problem:
    min  1/2 || x - v||^2
    s.t. x>=0, 1'x=k
    """
    ft = 1
    n = len(v)
    
    v0 = v - np.mean(v) + k/n
    
    vmin = np.min(v0)
    
    if vmin < 0:
        f = 1
        lambda_m = 0
        while abs(f) > 1e-10:
            v1 = v0 - lambda_m
            posidx = v1 > 0
            npos = np.sum(posidx)
            g = -npos
            f = np.sum(v1[posidx]) - k
            lambda_m = lambda_m - f/g
            ft += 1
            if ft > 100:
                x = np.maximum(v1, 0)
                break
        x = np.maximum(v0 - lambda_m, 0)
    else:
        x = v0
        
    return x, ft
