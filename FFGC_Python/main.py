import numpy as np
import os
import torch
from run_ffgc import run_ffgc

def main():
    # Clear equivalent? Not needed in Python script usually.
    
    # addpath equivalent -> ensure packages importable
    
    ds_name = 'isolet_uni.mat'
    # ds_path = os.path.join('datasets', ds_name)
    # Assuming running from FFGC_Python directory or using relative path
    ds_path = os.path.abspath(os.path.join(os.path.dirname(__file__), 'datasets', ds_name))
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Choose FFGC1 or FFGC2
    s = 1 
    # 1 or 2
    # 1 is for FFGC1
    # 2 is for FFGC2
    
    print(f"Result on {ds_name}")
    
    num_anchors = [6, 7, 8, 9, 10, 11]
    gammas = [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 1e1, 1e2]
    
    for num_anchor in num_anchors:
        print(f"Processing numAnchor={num_anchor}...")
        for gamma in gammas:
            results = []
            
            # Run 20 times (reduced to 1 for quick testing if needed, but original says 20)
            # using less iterations for demo? Keep 20 for fidelity.
            n_runs = 20
            
            accs = []
            nmis = []
            purities = []
            times = []
            
            for cnt in range(n_runs):
                res, runtime, obj = run_ffgc(ds_path, num_anchor, gamma, s, device=device)
                
                accs.append(res[0])
                nmis.append(res[1])
                purities.append(res[2])
                times.append(runtime)
                
                print(f"ours ACC = {res[0]:.4f} NMI = {res[1]:.4f} Purity = {res[2]:.4f} RunTime= {runtime:.4f} numAnchor={num_anchor} gamma={gamma}")
                
            mean_acc = np.mean(accs)
            mean_nmi = np.mean(nmis)
            mean_purity = np.mean(purities)
            mean_time = np.mean(times)
            
            std_acc = np.std(accs)
            std_nmi = np.std(nmis)
            std_purity = np.std(purities)
            std_time = np.std(times)
            
            print(f"ours1_meanresult ACC = {mean_acc:.4f} NMI = {mean_nmi:.4f}  Purity = {mean_purity:.4f} RunTime= {mean_time:.4f}  numAnchor={num_anchor} gamma={gamma}")
            print(f"ours1_stdresult ACC = {std_acc:.4f} NMI = {std_nmi:.4f}  Purity = {std_purity:.4f} RunTime= {std_time:.4f}   numAnchor={num_anchor} gamma={gamma}")

if __name__ == "__main__":
    main()
