"""
Multi-Vector Retrieval Engine with Maximum Inner Product Search (MIPS)
"""
import torch
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Optional
try:
    import faiss
    HAS_FAISS = True
except Exception:
    faiss = None
    HAS_FAISS = False
import time
import platform

class MultiVectorRetrievalEngine:
    """
    Efficient k-NN search against high-dimensional document indices
    Implements Equation (5): Rank(D) = Top_k({z_hat_t · v_d | d ∈ D})
    """
    
    def __init__(self,
                 embedding_dim: int = 768,
                 index_type: str = "IVF",
                 n_probes: int = 64,
                 use_gpu: bool = False):
        """
        Args:
            embedding_dim: Dimension of document embeddings
            index_type: Type of FAISS index ("IVF", "HNSW", "Flat")
            n_probes: Number of IVF probes
            use_gpu: Whether to use GPU acceleration
        """
        self.embedding_dim = embedding_dim
        self.index_type = index_type
        self.n_probes = n_probes
        self.use_gpu = use_gpu
        
        self.index = None
        self.documents = []  # Store document texts
        self.document_embeddings = None
        self.is_trained = False
        
    def create_index(self, num_vectors: int) -> faiss.Index:
        """Create FAISS index based on configuration"""
        # On some macOS FAISS builds, IVF/HNSW can segfault during train/add.
        # Prefer Flat index as a safe default on macOS CPU builds unless GPU is explicitly requested.
        if platform.system().lower().startswith('darwin') and not self.use_gpu and self.index_type in ("IVF", "HNSW"):
            print("WARNING: running on macOS CPU — forcing Flat index to avoid FAISS CPU build instability")
            chosen = "Flat"
        else:
            chosen = self.index_type

        if not HAS_FAISS:
            # FAISS not available in this environment; we'll use a numpy-based fallback
            # The 'index' will remain None and search will use numpy dot-products.
            return None

        if chosen == "Flat":
            # Exact search index
            index = faiss.IndexFlatIP(self.embedding_dim)
            
        elif chosen == "IVF":
            # Inverted file index for approximate search
            quantizer = faiss.IndexFlatIP(self.embedding_dim)
            
            # Determine number of clusters (sqrt of dataset size)
            n_clusters = min(4096, int(np.sqrt(num_vectors)))
            index = faiss.IndexIVFFlat(quantizer, self.embedding_dim, n_clusters)
            index.nprobe = self.n_probes
            
        elif chosen == "HNSW":
            # Hierarchical Navigable Small World graph
            index = faiss.IndexHNSWFlat(self.embedding_dim, 32)  # 32 neighbors
            index.hnsw.efSearch = 128  # Search depth
            
        else:
            raise ValueError(f"Unsupported index type: {chosen}")
        
        # Move to GPU if requested and available
        if self.use_gpu and faiss.get_num_gpus() > 0:
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, index)
            
        return index
    
    def build_index(self,
                   documents: List[str],
                   embeddings: np.ndarray,
                   train_sample_size: int = 20000,
                   batch_size: int = 10000,
                   seed: int = 0):
        """
        Build search index from documents and embeddings
        
        Args:
            documents: List of document texts
            embeddings: Numpy array of document embeddings
        """
        self.documents = documents
        self.document_embeddings = embeddings.astype('float32')

        # Normalize embeddings for cosine similarity via dot product
        if HAS_FAISS:
            faiss.normalize_L2(self.document_embeddings)
        else:
            # numpy L2-normalize in-place
            norms = np.linalg.norm(self.document_embeddings, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self.document_embeddings = (self.document_embeddings / norms).astype('float32')

        # Create and train index
        num_vectors = len(embeddings)
        self.index = self.create_index(num_vectors)

        # Use a reproducible RNG for sampling
        rs = np.random.RandomState(seed)

        # If IVF, train on a sampled subset to reduce memory/time
        try:
            if isinstance(self.index, faiss.IndexIVFFlat):
                train_subset = self.document_embeddings
                if num_vectors > train_sample_size:
                    idxs = rs.choice(num_vectors, train_sample_size, replace=False)
                    train_subset = self.document_embeddings[idxs]

                # Ensure we have enough training points relative to number of clusters.
                # FAISS may crash if training set is too small for the requested nlist.
                try:
                    nlist = int(getattr(self.index, 'nlist', 0))
                except Exception:
                    nlist = 0

                if nlist > 0 and len(train_subset) < max(100, nlist * 3):
                    # Avoid calling FAISS train with too-small training set — it may segfault.
                    print(f"Insufficient training points ({len(train_subset)}) for nlist={nlist}; skipping IVF train and falling back to Flat index.")
                    raise RuntimeError("insufficient_training_points_for_ivf")

                print(f"Training IVF index with {getattr(self.index,'nlist', '?')} clusters on {len(train_subset)} vectors...")
                self.index.train(train_subset)

            # Add vectors to index in batches to avoid OOM on large corpora
            if self.index is None:
                # numpy fallback: nothing to add
                self.is_trained = True
                print(f"No FAISS available — using numpy fallback with {num_vectors} documents")
            else:
                effective_batch = max(1024, min(16384, int(batch_size)))
                added = 0
                for i in range(0, num_vectors, effective_batch):
                    end = min(i + effective_batch, num_vectors)
                    chunk = self.document_embeddings[i:end]
                    self.index.add(chunk)
                    added += len(chunk)

                self.is_trained = True
                print(f"Built index with {num_vectors} documents (added in {int(np.ceil(num_vectors/effective_batch))} batches)")

        except Exception as e:
            # FAISS training/addition can segfault on some builds/environments.
            # Fallback gracefully to a Flat index to ensure experiments continue.
            print("WARNING: FAISS index training/add failed:", str(e))
            print("Falling back to exact Flat index to continue experiments.")
            try:
                if not HAS_FAISS:
                    # FAISS truly not installed — use numpy fallback instead
                    self.is_trained = True
                    self.index = None
                    print(f"FAISS unavailable — using numpy fallback with {num_vectors} documents")
                else:
                    # Recreate a Flat CPU index and add all vectors
                    fallback = faiss.IndexFlatIP(self.embedding_dim)
                    if self.use_gpu and faiss.get_num_gpus() > 0:
                        res = faiss.StandardGpuResources()
                        fallback = faiss.index_cpu_to_gpu(res, 0, fallback)

                    # Add in batches to keep memory pressure lower
                    effective_batch = max(1024, min(16384, int(batch_size)))
                    for i in range(0, num_vectors, effective_batch):
                        end = min(i + effective_batch, num_vectors)
                        chunk = self.document_embeddings[i:end]
                        fallback.add(chunk)

                    self.index = fallback
                    self.is_trained = True
                    print(f"Built fallback Flat index with {num_vectors} documents")
            except Exception as e2:
                print("FATAL: fallback index build also failed:", str(e2))
                raise
        
    def search(self,
              query_embedding: np.ndarray,
              k: int = 10,
              return_scores: bool = True) -> Tuple[List[int], Optional[np.ndarray]]:
        """
        Perform k-NN search for query embedding
        
        Args:
            query_embedding: Query embedding vector
            k: Number of results to return
            return_scores: Whether to return similarity scores
            
        Returns:
            Indices of top-k documents and optional scores
        """
        if not self.is_trained:
            raise ValueError("Index must be built before searching")
            
        # Normalize query embedding and perform search
        query_np = query_embedding.astype('float32').reshape(1, -1)
        start_time = time.time()
        if HAS_FAISS and self.index is not None:
            faiss.normalize_L2(query_np)
            scores, indices = self.index.search(query_np, k)
            search_time = (time.time() - start_time) * 1000
            indices_list = indices[0].tolist()
            scores_list = scores[0].tolist() if return_scores else None
            return indices_list, scores_list, search_time
        else:
            # numpy fallback: normalized document embeddings are stored in self.document_embeddings
            q = query_np / (np.linalg.norm(query_np, axis=1, keepdims=True) + 1e-12)
            sims = (self.document_embeddings @ q.T).ravel()
            top_k_idx = np.argsort(-sims)[:k]
            top_k_scores = sims[top_k_idx]
            search_time = (time.time() - start_time) * 1000
            return top_k_idx.tolist(), top_k_scores.tolist() if return_scores else None, search_time
    
    def maximum_inner_product_search(self,
                                   intent_embedding: torch.Tensor,
                                   k: int = 10,
                                   filter_indices: Optional[List[int]] = None) -> List[Tuple[int, float]]:
        """
        Perform MIPS as described in Equation (5)
        
        Args:
            intent_embedding: Predicted intent embedding z_hat_t
            k: Number of results to return
            filter_indices: Optional list of indices to restrict search
            
        Returns:
            List of (document_index, score) pairs
        """
        # Convert to numpy
        query_np = intent_embedding.cpu().numpy().astype('float32')
        
        if filter_indices:
            # Restrict search to filtered documents
            filtered_embeddings = self.document_embeddings[filter_indices]
            
            # Compute dot products
            query_np_normalized = query_np / np.linalg.norm(query_np)
            scores = np.dot(filtered_embeddings, query_np_normalized.T).flatten()
            
            # Get top-k
            top_k_indices = np.argsort(scores)[-k:][::-1]
            top_k_scores = scores[top_k_indices]
            
            # Map back to original indices
            top_k_original = [(filter_indices[idx], score)
                             for idx, score in zip(top_k_indices, top_k_scores)]
            
            return top_k_original
            
        else:
            # Use FAISS or numpy fallback for full search
            indices, scores, _ = self.search(query_np, k)
            return list(zip(indices, scores))
    
    def rerank_with_transformer(self,
                               query: str,
                               candidate_indices: List[int],
                               reranker_model,
                               top_k: int = 5) -> List[Tuple[int, float]]:
        """
        Re-rank candidates using a transformer-based reranker
        
        Args:
            query: Original query text
            candidate_indices: Indices of candidate documents
            reranker_model: Transformer reranker model
            top_k: Number of final results
            
        Returns:
            Re-ranked list of (index, score) pairs
        """
        if not candidate_indices:
            return []
            
        # Get candidate documents
        candidates = [self.documents[i] for i in candidate_indices]
        
        # For simulation, return original scores
        # In practice, implement cross-encoder reranking
        scores = [1.0 / (i + 1) for i in range(len(candidates))]
        
        # Sort by score
        sorted_pairs = sorted(zip(candidate_indices, scores),
                            key=lambda x: x[1], reverse=True)
        
        return sorted_pairs[:top_k]
    
    def save_index(self, path: str):
        """Save FAISS index to disk"""
        if self.index:
            # For GPU index, convert to CPU first
            if self.use_gpu and hasattr(self.index, 'index_cpu_to_gpu'):
                index_cpu = faiss.index_gpu_to_cpu(self.index)
                faiss.write_index(index_cpu, path)
            else:
                faiss.write_index(self.index, path)
                
            # Save metadata
            metadata = {
                'documents': self.documents,
                'embedding_dim': self.embedding_dim,
                'index_type': self.index_type
            }
            import pickle
            with open(path + '.meta', 'wb') as f:
                pickle.dump(metadata, f)
    
    def load_index(self, path: str):
        """Load FAISS index from disk"""
        self.index = faiss.read_index(path)
        
        # Load metadata
        import pickle
        with open(path + '.meta', 'rb') as f:
            metadata = pickle.load(f)
            
        self.documents = metadata['documents']
        self.embedding_dim = metadata['embedding_dim']
        self.index_type = metadata['index_type']
        self.is_trained = True
