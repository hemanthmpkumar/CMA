"""
Vector operations utilities for CMA
"""
import numpy as np
import torch
import torch.nn.functional as F
from typing import Union, List, Tuple
import faiss

def normalize_vector(vector: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
    """Normalize vector to unit length"""
    if isinstance(vector, torch.Tensor):
        return F.normalize(vector, p=2, dim=-1)
    else:
        norm = np.linalg.norm(vector)
        return vector / norm if norm > 0 else vector

def cosine_similarity(a: Union[np.ndarray, torch.Tensor],
                     b: Union[np.ndarray, torch.Tensor]) -> float:
    """Compute cosine similarity between two vectors"""
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()
    else:
        a_norm = normalize_vector(a)
        b_norm = normalize_vector(b)
        return np.dot(a_norm, b_norm)

def euclidean_distance(a: Union[np.ndarray, torch.Tensor],
                      b: Union[np.ndarray, torch.Tensor]) -> float:
    """Compute Euclidean distance between two vectors"""
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return torch.norm(a - b).item()
    else:
        return np.linalg.norm(a - b)

def angular_distance(a: Union[np.ndarray, torch.Tensor],
                    b: Union[np.ndarray, torch.Tensor]) -> float:
    """Compute angular distance (1 - cosine similarity)"""
    cos_sim = cosine_similarity(a, b)
    return 1.0 - cos_sim

def interpolate_vectors(v1: Union[np.ndarray, torch.Tensor],
                       v2: Union[np.ndarray, torch.Tensor],
                       alpha: float = 0.5) -> Union[np.ndarray, torch.Tensor]:
    """Linear interpolation between two vectors"""
    if isinstance(v1, torch.Tensor) and isinstance(v2, torch.Tensor):
        return alpha * v1 + (1 - alpha) * v2
    else:
        return alpha * v1 + (1 - alpha) * v2

def slerp(v1: Union[np.ndarray, torch.Tensor],
         v2: Union[np.ndarray, torch.Tensor],
         t: float = 0.5) -> Union[np.ndarray, torch.Tensor]:
    """
    Spherical linear interpolation (SLERP) between two vectors
    
    Args:
        v1: First vector
        v2: Second vector
        t: Interpolation parameter (0=v1, 1=v2)
        
    Returns:
        Interpolated vector
    """
    # Normalize vectors
    v1_norm = normalize_vector(v1)
    v2_norm = normalize_vector(v2)
    
    # Compute cosine of angle between vectors
    dot = np.dot(v1_norm, v2_norm) if isinstance(v1, np.ndarray) else torch.dot(v1_norm, v2_norm)
    dot = np.clip(dot, -1.0, 1.0)
    
    theta = np.arccos(dot) * t
    
    if abs(dot) > 0.9995:
        # Linear interpolation for very similar vectors
        return interpolate_vectors(v1, v2, 1 - t)
    
    v3 = v2_norm - v1_norm * dot
    v3 = normalize_vector(v3)
    
    if isinstance(v1, torch.Tensor):
        result = v1_norm * np.cos(theta) + v3 * np.sin(theta)
        return result.type(v1.dtype)
    else:
        return v1_norm * np.cos(theta) + v3 * np.sin(theta)

def calculate_variance(embeddings: Union[np.ndarray, torch.Tensor],
                      axis: int = 0) -> float:
    """Calculate variance of embeddings along specified axis"""
    if isinstance(embeddings, torch.Tensor):
        return torch.var(embeddings, dim=axis).mean().item()
    else:
        return np.var(embeddings, axis=axis).mean()

def calculate_covariance(embeddings: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
    """Calculate covariance matrix of embeddings"""
    if isinstance(embeddings, torch.Tensor):
        embeddings_np = embeddings.cpu().numpy()
    else:
        embeddings_np = embeddings
    
    # Center the embeddings
    mean = np.mean(embeddings_np, axis=0)
    centered = embeddings_np - mean
    
    # Compute covariance
    covariance = np.dot(centered.T, centered) / (embeddings_np.shape[0] - 1)
    return covariance

def decorrelate_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """
    Decorrelate embeddings using whitening transformation
    
    Args:
        embeddings: Input embeddings
        
    Returns:
        Decorrelated embeddings
    """
    # Calculate covariance
    cov = calculate_covariance(embeddings)
    
    # Eigen decomposition
    eigvals, eigvecs = np.linalg.eigh(cov)
    
    # Whitening transformation
    whitening = np.dot(eigvecs, np.diag(1.0 / np.sqrt(eigvals + 1e-8)))
    
    # Apply whitening
    centered = embeddings - np.mean(embeddings, axis=0)
    decorrelated = np.dot(centered, whitening)
    
    return decorrelated

def build_faiss_index(embeddings: np.ndarray,
                     index_type: str = 'IVF',
                     n_clusters: int = None,
                     use_gpu: bool = False) -> faiss.Index:
    """
    Build FAISS index for efficient similarity search
    
    Args:
        embeddings: Document embeddings
        index_type: Type of index ('Flat', 'IVF', 'HNSW')
        n_clusters: Number of clusters for IVF
        use_gpu: Whether to use GPU
        
    Returns:
        FAISS index
    """
    d = embeddings.shape[1]
    
    if index_type == 'Flat':
        index = faiss.IndexFlatIP(d)  # Inner product for cosine similarity
        
    elif index_type == 'IVF':
        if n_clusters is None:
            n_clusters = min(4096, int(np.sqrt(len(embeddings))))
        
        quantizer = faiss.IndexFlatIP(d)
        index = faiss.IndexIVFFlat(quantizer, d, n_clusters)
        
        # Train index
        index.train(embeddings)
        
    elif index_type == 'HNSW':
        index = faiss.IndexHNSWFlat(d, 32)  # 32 neighbors
        index.hnsw.efSearch = 128
        
    else:
        raise ValueError(f"Unknown index type: {index_type}")
    
    # Normalize embeddings for cosine similarity
    faiss.normalize_L2(embeddings)
    
    # Add to index
    index.add(embeddings)
    
    # Move to GPU if requested
    if use_gpu and faiss.get_num_gpus() > 0:
        res = faiss.StandardGpuResources()
        index = faiss.index_cpu_to_gpu(res, 0, index)
    
    return index

def knn_search(query: np.ndarray,
              index: faiss.Index,
              k: int = 10,
              n_probe: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    """
    Perform k-nearest neighbors search
    
    Args:
        query: Query vector
        index: FAISS index
        k: Number of neighbors
        n_probe: Number of IVF probes
        
    Returns:
        Distances and indices of nearest neighbors
    """
    # Set nprobe for IVF index
    if isinstance(index, faiss.IndexIVFFlat):
        index.nprobe = n_probe
    
    # Normalize query
    query_norm = query.astype('float32').reshape(1, -1)
    faiss.normalize_L2(query_norm)
    
    # Search
    distances, indices = index.search(query_norm, k)
    
    return distances[0], indices[0]

def compute_centroid(vectors: List[Union[np.ndarray, torch.Tensor]]) -> Union[np.ndarray, torch.Tensor]:
    """Compute centroid of multiple vectors"""
    if not vectors:
        raise ValueError("Cannot compute centroid of empty list")
    
    if isinstance(vectors[0], torch.Tensor):
        stacked = torch.stack(vectors)
        centroid = torch.mean(stacked, dim=0)
    else:
        stacked = np.stack(vectors)
        centroid = np.mean(stacked, axis=0)
    
    return centroid

def compute_pairwise_similarities(vectors: List[Union[np.ndarray, torch.Tensor]]) -> np.ndarray:
    """Compute pairwise cosine similarities between vectors"""
    n = len(vectors)
    similarities = np.zeros((n, n))
    
    for i in range(n):
        for j in range(i, n):
            sim = cosine_similarity(vectors[i], vectors[j])
            similarities[i, j] = sim
            similarities[j, i] = sim
    
    return similarities

def pca_reduction(vectors: np.ndarray, n_components: int = 2) -> np.ndarray:
    """Reduce dimensionality using PCA"""
    from sklearn.decomposition import PCA
    
    pca = PCA(n_components=n_components)
    reduced = pca.fit_transform(vectors)
    
    return reduced, pca.explained_variance_ratio_

def visualize_vector_space(vectors: np.ndarray,
                          labels: List[str] = None,
                          title: str = "Vector Space Visualization"):
    """Create 2D visualization of vector space using PCA"""
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    
    # Reduce to 2D
    pca = PCA(n_components=2)
    vectors_2d = pca.fit_transform(vectors)
    
    # Create plot
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(vectors_2d[:, 0], vectors_2d[:, 1], alpha=0.6)
    
    # Add labels if provided
    if labels:
        for i, label in enumerate(labels):
            plt.annotate(label, (vectors_2d[i, 0], vectors_2d[i, 1]), fontsize=9)
    
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)')
    plt.title(title)
    plt.grid(True, alpha=0.3)
    
    return plt.gcf()
