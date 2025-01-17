import os
import numpy as np
import pandas as pd

###############################################################################
#                         Gustafson-Kessel Clustering
###############################################################################
def gustafson_kessel(
    X, 
    c=2,                 # number of clusters
    m=2.0,               # fuzziness exponent
    epsilon=1e-5,        # stop threshold
    max_iter=100,        # max number of iterations
    init='random',       # 'random' or 'kmeans' for center initialization
    verbose=False
):
    """
    A basic implementation of Gustafson–Kessel fuzzy clustering.
    Reference:
        'A new approach to fuzzy modeling and control' (Gustafson & Kessel, 1979)
    
    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
        Input data.
    c : int
        Number of clusters.
    m : float
        Fuzziness exponent. Usually 1.5 <= m <= 3.
    epsilon : float
        Convergence criterion on membership changes.
    max_iter : int
        Maximum number of iterations.
    init : str
        How to initialize the cluster centers: 'random' or 'kmeans'.
    verbose : bool
        Whether to print iteration info.
    
    Returns
    -------
    centers : np.ndarray, shape (c, n_features)
        Cluster centers.
    covariances : list of np.ndarray
        Covariance matrices for each cluster (shape (n_features, n_features)).
    U : np.ndarray, shape (c, n_samples)
        Final membership matrix. U[i,k] = membership of x_k in cluster i.
    """
    n_samples, n_features = X.shape
    
    # Step 1: Initialize membership matrix U
    if init == 'random':
        # Random initial membership, then normalize so each sample sums to 1
        U = np.random.rand(c, n_samples)
        U = U / np.sum(U, axis=0, keepdims=True)
    else:
        # Minimal "kmeans-like" initialization
        # randomly select c distinct points as initial centers
        rand_indices = np.random.choice(n_samples, c, replace=False)
        centers = X[rand_indices, :]
        
        dist = np.zeros((c, n_samples))
        for i in range(c):
            diff = X - centers[i, :]
            dist[i, :] = np.sum(diff**2, axis=1)
        
        dist = np.fmax(dist, 1e-10)
        U = 1.0 / dist
        U = U / np.sum(U, axis=0, keepdims=True)
    
    # Iteration
    for iteration in range(max_iter):
        U_old = U.copy()
        
        # Step 2: Compute cluster centers using GK formula
        um = U ** m  # membership exponent
        centers = np.zeros((c, n_features))
        
        for i in range(c):
            numerator = np.sum(um[i, :].reshape(-1,1) * X, axis=0)
            denominator = np.sum(um[i, :])
            centers[i, :] = numerator / denominator

        # Step 3: Compute covariance matrices
        covariances = []
        for i in range(c):
            diff = X - centers[i, :]
            numerator = np.zeros((n_features, n_features))
            for k in range(n_samples):
                xdiff = diff[k, :].reshape(-1, 1)
                numerator += um[i, k] * (xdiff @ xdiff.T)
            denominator = np.sum(um[i, :])
            cov_i = numerator / denominator
            
            # Regularization for numerical stability
            cov_i += np.eye(n_features) * 1e-7
            
            covariances.append(cov_i)
        
        # Step 4: Update membership U
        dist = np.zeros((c, n_samples))
        for i in range(c):
            inv_cov_i = np.linalg.inv(covariances[i])
            for k in range(n_samples):
                diff_k = X[k, :] - centers[i, :]
                dist[i, k] = diff_k @ inv_cov_i @ diff_k.T
        
        dist = np.fmax(dist, 1e-10)
        
        exponent = 1.0 / (m - 1.0)
        for k in range(n_samples):
            for i in range(c):
                ratio = (dist[i, k] / dist[:, k]) ** exponent
                U[i, k] = 1.0 / np.sum(ratio)
        
        # Step 5: Check convergence
        diff_U = np.linalg.norm(U - U_old)
        if verbose:
            print(f"Iteration {iteration+1}: diff_U = {diff_U:.6f}")
        
        if diff_U < epsilon:
            if verbose:
                print(f"Converged at iteration {iteration+1}")
            break
    
    return centers, covariances, U

###############################################################################
#                           Xie–Beni Index
###############################################################################
def xie_beni_index(X, U, centers, m=2.0):
    """
    Compute the Xie–Beni index for fuzzy clustering.
    
    XB = ( Sum_{i=1 to c} Sum_{k=1 to n} (u_{i,k}^m * ||x_k - c_i||^2 ) )
          / ( n * min_{i != j} ||c_i - c_j||^2 )
    
    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
    U : np.ndarray, shape (c, n_samples)
        Membership matrix.
    centers : np.ndarray, shape (c, n_features)
        Cluster centers.
    m : float
        Fuzziness exponent.
    
    Returns
    -------
    xb : float
        Xie–Beni validity index. Lower is better.
    """
    c, n_samples = U.shape
    n_features = X.shape[1]
    
    # Numerator
    numerator = 0.0
    for i in range(c):
        for k in range(n_samples):
            dist_sq = np.sum((X[k] - centers[i]) ** 2)
            numerator += (U[i, k] ** m) * dist_sq
    
    # Denominator: n_samples * min(||c_i - c_j||^2)
    min_center_dist_sq = np.inf
    for i in range(c):
        for j in range(i + 1, c):
            center_dist_sq = np.sum((centers[i] - centers[j]) ** 2)
            if center_dist_sq < min_center_dist_sq:
                min_center_dist_sq = center_dist_sq
    
    denominator = n_samples * min_center_dist_sq
    
    # Avoid division by zero
    if denominator < 1e-12:
        denominator = 1e-12
    
    xb = numerator / denominator
    return xb

###############################################################################
#                MAIN: Load data, vary c, compute XB, pick best c
###############################################################################
def main():
    # 1) Load your dataset from CSV (e.g., sinc_halved_freq_dataset.csv)
    csv_path = os.path.join("dataset", "sinc_halved_freq_dataset.csv")
    data = pd.read_csv(csv_path)  # columns: x, y, dummy1, dummy2, z
    
    # Use only inputs for clustering: x, y, dummy1, dummy2
    X = data.iloc[:, 0:4].values  # shape: (256,4)
    y = data.iloc[:, 4].values    # shape: (256,)

    print("Data loaded.")
    print(f"X shape: {X.shape}, y shape: {y.shape}\n")
    
    # 2) Try multiple cluster counts and compute Xie–Beni
    cluster_range = [2, 3, 4, 5, 6, 7, 8, 9, 10]
    xb_values = []
    
    for c in cluster_range:
        # Run GK with c clusters
        centers, covariances, U = gustafson_kessel(X, c=c, m=2.0, init='random', max_iter=100, verbose=False)
        
        # Compute Xie–Beni
        xb = xie_beni_index(X, U, centers, m=2.0)
        xb_values.append(xb)
        
        print(f"c = {c}, Xie–Beni = {xb:.6f}")
    
    # 3) Pick the best c (lowest XB index)
    best_c_idx = np.argmin(xb_values)
    best_c = cluster_range[best_c_idx]
    print(f"\nBest number of clusters based on Xie–Beni: c = {best_c} (XB = {xb_values[best_c_idx]:.6f})\n")
    
    # 4) (Optional) Re-run GK with the best c for final membership and centers
    best_centers, best_covariances, best_U = gustafson_kessel(X, c=best_c, m=2.0, init='random', max_iter=100, verbose=False)
    
    print("Final cluster centers (best c):")
    print(best_centers)
    
    print("\nFinal covariance matrices (best c):")
    for i, cov in enumerate(best_covariances):
        print(f"Cluster {i+1} cov:\n{cov}\n")

if __name__ == "__main__":
    main()
