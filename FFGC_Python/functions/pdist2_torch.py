import torch

def pdist2_torch(X, Y):
    """
    Calculates the distance between sets of vectors using PyTorch.
    
    Args:
        X: torch.Tensor of shape (m, p)
        Y: torch.Tensor of shape (n, p)
        
    Returns:
        D: torch.Tensor of shape (m, n)
    """
    # Equivalent to:
    # Yt = Y.T
    # XX = np.sum(X**2, axis=1) # Shape (m,)
    # YY = np.sum(Yt**2, axis=0) # Shape (n,)
    # D = XX[:, np.newaxis] + YY[np.newaxis, :] - 2 * np.dot(X, Yt)
    
    # In PyTorch:
    # cd = torch.cdist(X, Y, p=2) 
    # But cdist returns Euclidean distance (sqrt). The original pdist2_ours returns Squared Euclidean?
    # Let's check pdist2_ours code again.
    # D = XX + YY - 2*X*Yt
    # This is (x-y)^2 = x^2 + y^2 - 2xy. This IS squared Euclidean distance.
    # torch.cdist returns 2-norm (sqrt of sum of squares).
    # So we can use (torch.cdist(X, Y))**2.
    # HOWEVER, doing it manually is often safer to match exact behavior and avoid sqrt->square precision loss.
    
    m, p = X.shape
    n, _ = Y.shape
    
    XX = torch.sum(X**2, dim=1, keepdim=True) # (m, 1)
    YY = torch.sum(Y**2, dim=1, keepdim=True).t() # (1, n)
    
    D = XX + YY - 2 * torch.mm(X, Y.t())
    
    return D
