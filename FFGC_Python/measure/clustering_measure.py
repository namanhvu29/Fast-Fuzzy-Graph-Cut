import numpy as np
from sklearn.metrics import normalized_mutual_info_score
from scipy.optimize import linear_sum_assignment

def clustering_measure(Y, pred_Y):
    """
    Evaluate clustering performance.
    
    Args:
        Y: ground truth labels
        pred_Y: predicted labels
        
    Returns:
        acc: Accuracy (using Hungarian matching)
        nmi: Normalized Mutual Information
        purity: Purity
    """
    
    if len(Y) != len(pred_Y):
        raise ValueError("Y and pred_Y must have the same length")
        
    # NMI
    nmi = normalized_mutual_info_score(Y, pred_Y)
    
    # Purity
    # Logic: for each cluster, find most frequent class
    
    # Re-map labels to 0-based integers for processing
    u_Y, map_Y = np.unique(Y, return_inverse=True)
    u_pred, map_pred = np.unique(pred_Y, return_inverse=True)
    
    # Confusion matrix
    n_classes = len(u_Y)
    n_clusters = len(u_pred)
    
    # Depending on implementation, purity is:
    # sum(max(intersection(class_i, cluster_j))) / N
    
    contingency_matrix = np.zeros((n_classes, n_clusters))
    for i in range(len(Y)):
        contingency_matrix[map_Y[i], map_pred[i]] += 1
        
    purity = np.sum(np.amax(contingency_matrix, axis=0)) / len(Y)
    
    # Accuracy with Hungarian algorithm (best mapping)
    # We want to match predicted clusters to ground truth classes to maximize accuracy.
    # Cost matrix is -contingency_matrix (since linear_sum_assignment finds min cost)
    # But wait, linear_sum_assignment expects square matrix? 
    # Usually n_clusters >= n_classes or vice versa.
    # If shapes mismatch, it matches min(n_classes, n_clusters).
    # Typically in clustering eval, we assume k is known or we map best subsets.
    
    # If sizes differ, expand simply with zeros?
    # standard method: make square by padding
    
    dim = max(n_classes, n_clusters)
    cost_matrix = np.zeros((dim, dim))
    cost_matrix[:n_classes, :n_clusters] = -contingency_matrix
    
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    # Sum of matched counts
    matched_count = -cost_matrix[row_ind, col_ind].sum()
    acc = matched_count / len(Y)
    
    return acc, nmi, purity
