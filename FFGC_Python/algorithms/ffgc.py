import numpy as np
import time
import torch
from functions.eproj_simplex_torch import eproj_simplex_torch
from functions.pdist2_torch import pdist2_torch

def ffgc1(F, B, c, gamma):
    """
    FFGC1 Fast Fuzzy Graph Clustering _ Fuzzy cmeans optimization
    PyTorch version.
    """
    nitr = 100
    n, m = B.shape
    
    # Ensure inputs are tensors on the correct device
    # F and B should essentially be tensors passed from run_ffgc
    # But just in case, we can assume they are.
    
    start_time = time.time()
    
    obj = []
    
    for iter_ in range(nitr):
        # update M
        # M= diag(sum(F).^(-1))*F'*B;
        
        sum_f = torch.sum(F, dim=0)
        inv_sum_f = 1.0 / (sum_f + 1e-10) # Avoid division by zero
        
        # M = diag(inv_sum_f) @ (F.T @ B)
        M = torch.mm(torch.diag(inv_sum_f), torch.mm(F.t(), B))
        
        # update F
        # distBM=pdist2(B,M);
        dist_bm = pdist2_torch(B, M)
        
        # for i=1:n
        #   hnew=-distBM(i,:)/(2*gamma);
        #   F(i,:)=EProjSimplex_new(hnew);
        
        hnew_all = -dist_bm / (2 * gamma)
        
        # Loop for projection (could be vectorized but keeping structure for now)
        # To optimize, we might need a batch version of eproj_simplex
        for i in range(n):
            F[i, :], _ = eproj_simplex_torch(hnew_all[i, :])
            
        # obj(iter)=trace(F'*distBM)+gamma*norm(F,'fro')^2;
        # trace(F' * distBM) = sum(sum(F .* distBM))
        
        term1 = torch.sum(F * dist_bm)
        term2 = gamma * (torch.norm(F, p='fro')**2)
        obj_val = term1 + term2
        obj.append(obj_val.item()) # Store as float
        
        if iter_ > 2:
            diff = abs((obj[-1] - obj[-2]) / obj[-1])
            if diff < 1e-10:
                break
                
        if iter_ > 30:
            pass 
            
    runtime = time.time() - start_time
    
    return F, obj, runtime


def ffgc2_ep(F, B, c, gamma):
    """
    FFGC2 Fast Fuzzy Graph clustering _ reweighted optimization
    PyTorch version.
    """
    nitr = 100
    nitr_rw = 100
    n, _ = F.shape
    
    # F and B should be tensors
    
    # s=zeros(c,1); BF2=zeros(c,1); FW=zeros(c,1);
    s = torch.zeros(c, device=F.device)
    bf2 = torch.zeros(c, device=F.device)
    fw = torch.zeros(c, device=F.device)
    
    # pre calculate
    sum_f = torch.sum(F, dim=0)
    bf = torch.mm(B.t(), F) # m by c
    
    # for j=1:c
    #   BF2(j)=(BF(:,j)'*BF(:,j))^(1/2);
    
    bf2 = torch.sqrt(torch.sum(bf**2, dim=0))
    
    start_time = time.time()
    objs = []
    
    for iter_ in range(nitr):
        # update s
        # s(j)=BF2(j)/sumF(j);
        s = bf2 / (sum_f + 1e-10)
        
        # update F % reweighted
        s2 = s**2
        
        objw = []
        
        for iter2 in range(nitr_rw):
            # update weight
            # BF2_=diag(1./BF2);% c by c
            # W=B*(BF*BF2_);% W in n by c
            
            bf2_inv = torch.diag(1.0 / (bf2 + 1e-10))
            W = torch.mm(B, torch.mm(bf, bf2_inv))
            
            # update F
            # E=2*W*diag(s);% n by c
            E = 2 * torch.mm(W, torch.diag(s))
            
            # hnew=(E(i,:)-s2')/(2*gamma);
            # F(i,:)=EProjSimplex_new(hnew);
            
            hnew_all = (E - s2) / (2 * gamma)
            
            for i in range(n):
                F[i, :], _ = eproj_simplex_torch(hnew_all[i, :])
            
            # Re-calculate vars for objective
            bf = torch.mm(B.t(), F)
            sum_f = torch.sum(F, dim=0)
            bf2 = torch.sqrt(torch.sum(bf**2, dim=0))
            
            # FW(j)=F(:,j)'*W(:,j);
            fw = torch.sum(F * W, dim=0)
            
            # objw(iter2)=2*s'*FW-(s.^2)'*sumF'-gamma*norm(F,'fro')^2;
            # 2*s'*FW is dot product
            term1 = 2 * torch.dot(s, fw)
            term2 = torch.dot(s**2, sum_f)
            term3 = gamma * (torch.norm(F, p='fro')**2)
            
            objw_val = term1 - term2 - term3
            objw.append(objw_val.item())
            
            if iter2 > 2:
                if abs((objw[-1] - objw[-2])/objw[-1]) < 1e-10:
                    break
        
        # objs(iter)= 2*s'*BF2-(s.^2)'*sumF'-gamma*norm(F,'fro')^2;
        term1_main = 2 * torch.dot(s, bf2)
        term2_main = torch.dot(s**2, sum_f)
        term3_main = gamma * (torch.norm(F, p='fro')**2)
        
        objs_val = term1_main - term2_main - term3_main
        objs.append(objs_val.item())
        
        if iter_ > 2:
            if abs((objs[-1] - objs[-2])/objs[-1]) < 1e-10:
                break
                
    runtime = time.time() - start_time
    
    return F, objs, runtime

