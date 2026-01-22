import numpy as np
import scipy.io
from scipy import sparse
from functions.hkm import hkm
from functions.construct_a_np import construct_a_np
from algorithms.ffgc import ffgc1, ffgc2_ep
from measure.clustering_measure import clustering_measure
import time
import torch

def run_ffgc(ds, num_anchor, gamma, s, device='cpu'):
    # Load dataset
    # ds = dataset name
    # ds is path to .mat file
    try:
        mat_data = scipy.io.loadmat(ds)
    except Exception as e:
        print(f"Error loading {ds}: {e}")
        return [0, 0, 0], 0, 0
        
    X = mat_data['X']
    Y = mat_data['Y']
    
    # Check dimensions
    if X.shape[0] != Y.shape[0]:
        # Sometimes Y is col vector, X is rows
        # MATLAB code says X is num*dim
        pass
        
    # Ensure X is float
    X = X.astype(float)
    
    # Process labels
    Y = Y.flatten()
    min_y = np.min(Y)
    if min_y == 1:
        gnd = Y
    else:
        gnd = Y + 1 - min_y
        
    # Python 0-indexed labels for internal use, but metrics might expect specific format?
    # clustering_measure handles it.
    
    c = len(np.unique(gnd))
    # num_nearest_anchor = 5
    num_nearest_anchor = 5
    n = X.shape[0]
    
    # Normalization (commented out in MATLAB, so skipping here too)
    
    # Construct B
    # [~,locAnchor] = hKM(X',[1:n],numAnchor,1); 
    # X' is (dim, n). Our hkm expects X as (dim, n).
    # So pass X.T
    
    # hKM returns 1-based labels? 
    # My hkm returns ys (cluster assignment 1..k), centers (dim, k)
    # MATLAB: [~, locAnchor] = hKM... -> we want centers.
    
    _, loc_anchor = hkm(X.T, np.arange(n), int(np.log2(num_anchor)) if num_anchor > 10 else num_anchor, count=1) 
    
    # Wait, numAnchor in MATLAB loop is [6,7,8...] -> These are NOT powers of 2.
    # But hKM description says: k: 2^k cluster number???
    # Let's check hKM.m:
    # if k == 1 ... else ... k-1.
    # It recurses k times. So it produces 2^k clusters.
    # But in RunExp.m, numAnchor is passed as [6,7,8...].
    # So if numAnchor=6, it produces 2^6 = 64 anchors?
    # Yes. hKM builds a binary tree of depth k.
    
    # Wait, variable name in RunExp is numAnchor.
    # In run_FFGC it calls hKM(..., numAnchor, 1).
    # So yes, it means 2^numAnchor anchors.
    
    # My hkm implementation logic:
    # recursion depth k.
    
    # Z = ConstructA_NP(X',(locAnchor),numNearestAnchor); 
    # ConstructA_NP(TrainData, Anchor, k)
    # TrainData: X' (d, n)
    # Anchor: locAnchor (d, m)
    
    Z = construct_a_np(X.T, loc_anchor, num_nearest_anchor) # sparse (n, m)
    
    # B = (Z)*(diag(sqrtZ));
    # sumZ = sum(Z);
    # sqrtZ = sumZ.^(-0.5);
    
    sum_z = np.array(Z.sum(axis=0)).flatten() # (m,)
    sqrt_z = 1.0 / np.sqrt(sum_z + 1e-10)
    
    # diag(sqrtZ) is (m, m) diagonal
    # Z is (n, m)
    
    B = Z @ sparse.diags(sqrt_z) # (n, m)
    B = B.toarray() # dense for FFGC?
    
    # Init F
    # F=rand(n,c); F=F./repmat(sum(F,2),[1,c]);
    F = np.random.rand(n, c)
    F = F / np.sum(F, axis=1, keepdims=True)
    
    # --- GPU Conversion ---
    # Convert inputs to tensors and move to device
    B_tensor = torch.tensor(B, dtype=torch.float32).to(device)
    F_tensor = torch.tensor(F, dtype=torch.float32).to(device)
    
    obj = None
    runtime = 0
    
    if s == 1:
        F_res, obj, runtime = ffgc1(F_tensor, B_tensor, c, gamma)
    elif s == 2:
        F_res, obj, runtime = ffgc2_ep(F_tensor, B_tensor, c, gamma)
        
    # Convert result back to CPU numpy
    F = F_res.cpu().numpy()
    
    # [~,F]=max(F,[],2);
    prediction = np.argmax(F, axis=1) # 0-indexed
    
    # Result
    # gnd is 1-based (or adjusted).
    # prediction is 0-based.
    # ClusteringMeasure handles matching.
    
    result = clustering_measure(gnd, prediction) # (acc, nmi, purity)
    
    return result, runtime, obj

