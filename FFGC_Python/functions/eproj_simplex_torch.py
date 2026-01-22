import torch

def eproj_simplex_torch(v, k=1):
    """
    Problem:
    min  1/2 || x - v||^2
    s.t. x>=0, 1'x=k
    
    PyTorch implementation.
    """
    # v is a 1D tensor usually, but let's handle it carefully.
    # The original was looping one by one. Can we vectorize?
    # Original function takes `v` (1D).
    # We will implement it for 1D input first to match signature, 
    # but optimized for tensor operations.
    
    ft = 1
    n = v.shape[0]
    
    v0 = v - torch.mean(v) + k/n
    
    vmin = torch.min(v0)
    
    if vmin < 0:
        f = 1
        lambda_m = 0.0
        # Newton's method
        
        # Casting to float for precision if needed, but assuming v is float
        
        while abs(f) > 1e-10:
            v1 = v0 - lambda_m
            posidx = v1 > 0
            npos = torch.sum(posidx)
            g = -npos
            # If npos is 0 (shouldn't happen in valid range?), avoid div by zero
            if npos == 0:
                break
                
            f = torch.sum(v1[posidx]) - k
            lambda_m = lambda_m - f/g
            ft += 1
            if ft > 100:
                x = torch.clamp(v1, min=0)
                break
        else:
            x = torch.clamp(v0 - lambda_m, min=0)
    else:
        x = v0
        
    return x, ft
