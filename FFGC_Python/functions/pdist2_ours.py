import numpy as np

def pdist2(X, Y):
    """
    Calculates the distance between sets of vectors.
    
    Args:
        X: numpy array of shape (m, p)
        Y: numpy array of shape (n, p)
        
    Returns:
        D: numpy array of shape (m, n)
    """
    # MATLAB code:
    # Yt = Y';
    # XX = sum(X.*X,2);
    # YY = sum(Yt.*Yt,1);
    # D = bsxfun(@plus,XX,YY)-2*X*Yt;
    
    Yt = Y.T
    XX = np.sum(X**2, axis=1) # Shape (m,)
    YY = np.sum(Yt**2, axis=0) # Shape (n,)
    
    # bsxfun(@plus, XX, YY) is outer sum
    D = XX[:, np.newaxis] + YY[np.newaxis, :] - 2 * np.dot(X, Yt)
    
    return D
