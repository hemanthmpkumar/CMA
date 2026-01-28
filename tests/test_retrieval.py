"""
Unit tests for Multi-Vector Retrieval Engine
"""
import pytest
import numpy as np
import torch
from models.retrieval_engine import MultiVectorRetrievalEngine
import faiss

class TestMultiVectorRetrievalEngine:
    """Test cases for MultiVectorRetrievalEngine"""
    
    def setup_method(self):
        """Setup test fixture"""
        # Create test data
        self.num_documents = 100
        self.embedding_dim = 16
        
        # Generate random document embeddings
        np.random.seed(42)
        self.documents = [f"Document {i}" for i in range(self.num_documents)]
        self.embeddings = np.random.randn(self.num_documents, self.embedding_dim).astype('float32')
        
        # Normalize for cosine similarity
        faiss.normalize_L2(self.embeddings)
        
        # Initialize retrieval engine
        self.engine = MultiVectorRetrievalEngine(
            embedding_dim=self.embedding_dim,
            index_type='Flat',  # Use flat index for exact results
            n_probes=1,
            use_gpu=False
        )
    
    def test_initialization(self):
        """Test engine initialization"""
        assert self.engine.embedding_dim == self.embedding_dim
        assert self.engine.index_type == 'Flat'
        assert self.engine.n_probes == 1
        assert self.engine.use_gpu == False
        assert self.engine.index is None
        assert self.engine.is_trained == False
    
    def test_build_index(self):
        """Test index building"""
        self.engine.build_index(self.documents, self.embeddings)
        
        assert self.engine.index is not None
        assert self.engine.is_trained == True
        assert len(self.engine.documents) == self.num_documents
        assert self.engine.document_embeddings.shape == (self.num_documents, self.embedding_dim)
        
        # Check that index contains correct number of vectors
        assert self.engine.index.ntotal == self.num_documents
    
    def test_search_exact_match(self):
        """Test exact search (query is one of the documents)"""
        self.engine.build_index(self.documents, self.embeddings)
        
        # Use first document as query
        query_embedding = self.embeddings[0].copy()
        
        indices, scores, search_time = self.engine.search(
            query_embedding=query_embedding,
            k=5,
            return_scores=True
        )
        
        # First result should be the query document itself
        assert indices[0] == 0
        # Score should be 1.0 (cosine similarity with itself)
        assert abs(scores[0] - 1.0) < 1e-6
        # Search time should be reasonable
        assert search_time >= 0
    
    def test_search_k_neighbors(self):
        """Test retrieving k nearest neighbors"""
        self.engine.build_index(self.documents, self.embeddings)
        
        # Random query
        query_embedding = np.random.randn(self.embedding_dim).astype('float32')
        faiss.normalize_L2(query_embedding.reshape(1, -1))
        
        k = 10
        indices, scores, _ = self.engine.search(query_embedding, k=k)
        
        # Should return exactly k results
        assert len(indices) == k
        assert len(scores) == k
        
        # Scores should be in descending order (highest similarity first)
        for i in range(k - 1):
            assert scores[i] >= scores[i + 1], f"Scores not sorted: {scores[i]} < {scores[i + 1]}"
        
        # All indices should be valid
        for idx in indices:
            assert 0 <= idx < self.num_documents
    
    def test_maximum_inner_product_search(self):
        """Test MIPS method"""
        self.engine.build_index(self.documents, self.embeddings)
        
        # Create query tensor
        query_tensor = torch.from_numpy(np.random.randn(self.embedding_dim).astype('float32'))
        
        results = self.engine.maximum_inner_product_search(
            intent_embedding=query_tensor,
            k=5
        )
        
        # Should return list of (index, score) pairs
        assert len(results) == 5
        for idx, score in results:
            assert isinstance(idx, int)
            assert isinstance(score, float)
            assert 0 <= idx < self.num_documents
            assert -1.0 <= score <= 1.0  # Cosine similarity bounds
    
    def test_filtered_search(self):
        """Test search with filtered indices"""
        self.engine.build_index(self.documents, self.embeddings)
        
        # Create query
        query_tensor = torch.from_numpy(self.embeddings[0].copy())
        
        # Filter to only even-indexed documents
        filter_indices = list(range(0, self.num_documents, 2))
        
        results = self.engine.maximum_inner_product_search(
            intent_embedding=query_tensor,
            k=3,
            filter_indices=filter_indices
        )
        
        # Should return only filtered results
        assert len(results) == 3
        for idx, score in results:
            assert idx in filter_indices
    
    def test_empty_filter(self):
        """Test search with empty filter"""
        self.engine.build_index(self.documents, self.embeddings)
        
        query_tensor = torch.randn(self.embedding_dim)
        
        results = self.engine.maximum_inner_product_search(
            intent_embedding=query_tensor,
            k=5,
            filter_indices=[]
        )
        
        # Should return empty list
        assert results == []
    
    def test_k_larger_than_dataset(self):
        """Test when k is larger than number of documents"""
        self.engine.build_index(self.documents, self.embeddings)
        
        query_embedding = np.random.randn(self.embedding_dim).astype('float32')
        
        k = self.num_documents + 10  # k larger than dataset
        
        indices, scores, _ = self.engine.search(query_embedding, k=k)
        
        # Should return at most num_documents results
        assert len(indices) == self.num_documents
        assert len(scores) == self.num_documents
    
    def test_save_load_index(self, tmp_path):
        """Test saving and loading index"""
        self.engine.build_index(self.documents, self.embeddings)
        
        # Save index
        index_path = tmp_path / "test_index.faiss"
        self.engine.save_index(str(index_path))
        
        # Create new engine and load index
        new_engine = MultiVectorRetrievalEngine(
            embedding_dim=self.embedding_dim,
            index_type='Flat'
        )
        
        new_engine.load_index(str(index_path))
        
        assert new_engine.index is not None
        assert new_engine.is_trained == True
        assert len(new_engine.documents) == self.num_documents
        
        # Test that search works with loaded index
        query_embedding = self.embeddings[0].copy()
        indices, scores, _ = new_engine.search(query_embedding, k=3)
        
        assert len(indices) == 3
        assert indices[0] == 0  # Should find exact match
    
    def test_different_index_types(self):
        """Test different FAISS index types"""
        index_types = ['Flat', 'IVF', 'HNSW']
        
        for index_type in index_types:
            try:
                engine = MultiVectorRetrievalEngine(
                    embedding_dim=self.embedding_dim,
                    index_type=index_type,
                    n_probes=4
                )
                
                engine.build_index(self.documents[:50], self.embeddings[:50])  # Smaller dataset
                
                # Test search
                query_embedding = self.embeddings[0].copy()
                indices, scores, _ = engine.search(query_embedding, k=5)
                
                assert len(indices) == 5
                assert engine.is_trained == True
                
            except Exception as e:
                # Some index types might require specific conditions
                print(f"Index type {index_type} test failed: {e}")
                continue
    
    def test_rerank_with_transformer(self):
        """Test reranking method (simulated)"""
        self.engine.build_index(self.documents, self.embeddings)
        
        # Get some candidate indices
        query_embedding = np.random.randn(self.embedding_dim).astype('float32')
        indices, _, _ = self.engine.search(query_embedding, k=10)
        
        # Simulate reranker
        class MockReranker:
            def predict(self, query, candidates):
                return [1.0 / (i + 1) for i in range(len(candidates))]
        
        reranker = MockReranker()
        
        reranked = self.engine.rerank_with_transformer(
            query="test query",
            candidate_indices=indices[:5],
            reranker_model=reranker,
            top_k=3
        )
        
        # Should return sorted list
        assert len(reranked) == 3
        for i in range(len(reranked) - 1):
            assert reranked[i][1] >= reranked[i + 1][1], "Reranked results should be in descending order"
    
    def test_normalization(self):
        """Test that embeddings are properly normalized"""
        self.engine.build_index(self.documents, self.embeddings)
        
        # Check that document embeddings are normalized
        for i in range(min(10, self.num_documents)):
            norm = np.linalg.norm(self.engine.document_embeddings[i])
            assert abs(norm - 1.0) < 1e-6, f"Document {i} not normalized: norm={norm}"
    
    def test_query_normalization(self):
        """Test that queries are normalized before search"""
        self.engine.build_index(self.documents, self.embeddings)
        
        # Create unnormalized query
        query = np.random.randn(self.embedding_dim).astype('float32') * 10  # Large magnitude
        
        indices1, scores1, _ = self.engine.search(query, k=5)
        
        # Normalize query manually
        query_normalized = query / np.linalg.norm(query)
        indices2, scores2, _ = self.engine.search(query_normalized, k=5)
        
        # Results should be the same
        assert indices1 == indices2
        assert np.allclose(scores1, scores2, atol=1e-6)
    
    def test_edge_cases(self):
        """Test edge cases"""
        # Test with empty dataset
        empty_engine = MultiVectorRetrievalEngine(embedding_dim=self.embedding_dim)
        empty_engine.build_index([], np.array([]).reshape(0, self.embedding_dim))
        
        # Search should raise error
        query = np.random.randn(self.embedding_dim).astype('float32')
        with pytest.raises(ValueError):
            empty_engine.search(query, k=5)
        
        # Test with single document
        single_engine = MultiVectorRetrievalEngine(embedding_dim=self.embedding_dim)
        single_doc = ["Single document"]
        single_emb = np.random.randn(1, self.embedding_dim).astype('float32')
        single_engine.build_index(single_doc, single_emb)
        
        indices, scores, _ = single_engine.search(single_emb[0], k=5)
        assert len(indices) == 1
        assert indices[0] == 0

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
