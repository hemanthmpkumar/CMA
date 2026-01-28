"""
Complete CMA pipeline integrating all components
"""
import torch
import numpy as np
from typing import List, Tuple, Dict, Optional
import time
from dataclasses import dataclass

from models.thematic_substrate import ThematicSubstrate
from models.jepa_predictor import VL_JEPA
from models.scope_induction import ThematicScopeInduction
from models.retrieval_engine import MultiVectorRetrievalEngine
from utils.logger import ExperimentLogger

@dataclass
class QueryResult:
    """Container for query processing results"""
    query: str
    scope: str
    intent_embedding: torch.Tensor
    retrieved_docs: List[Tuple[int, float]]
    substrate_state: dict
    processing_time: float
    ips_score: float

class CMAPipeline:
    """
    Main pipeline for Continuum Memory Architecture
    Implements the complete flow from Figure 1
    """
    
    def __init__(self,
                 substrate_dim: int = 768,
                 query_dim: int = 768,
                 doc_dim: int = 768,
                 config: Optional[Dict] = None):
        """
        Args:
            substrate_dim: Dimension of substrate vector
            query_dim: Dimension of query embeddings
            doc_dim: Dimension of document embeddings
            config: Configuration dictionary
        """
        self.substrate_dim = substrate_dim
        self.query_dim = query_dim
        self.doc_dim = doc_dim
        
        # Initialize components
        self.substrate = ThematicSubstrate(
            embedding_dim=substrate_dim,
            retention_beta=config.get('retention_beta', 0.8) if config else 0.8,
            ips_threshold=config.get('ips_threshold', 0.6) if config else 0.6
        )
        
        self.jepa = VL_JEPA(
            substrate_dim=substrate_dim,
            query_dim=query_dim,
            doc_dim=doc_dim,
            hidden_dim=config.get('jepa_hidden_dim', 1024) if config else 1024,
            ema_decay=config.get('ema_decay', 0.999) if config else 0.999
        )
        
        self.scope_induction = ThematicScopeInduction(
            embedding_dim=query_dim,
            num_domains=config.get('num_domains', 10) if config else 10,
            scope_threshold=config.get('scope_threshold', 0.7) if config else 0.7
        )
        
        self.retrieval_engine = None
        
        self.logger = ExperimentLogger(
            log_file=config.get('log_file', 'cma_pipeline.log') if config else 'cma_pipeline.log'
        )
        
        # Statistics
        self.query_count = 0
        self.total_latency = 0.0
        self.scope_changes = 0
        
    def set_retrieval_engine(self, engine: MultiVectorRetrievalEngine):
        """Set the retrieval engine for the pipeline"""
        self.retrieval_engine = engine
        
    def encode_query(self, query: str) -> torch.Tensor:
        """
        Encode query text to embedding vector
        In practice, use a pre-trained encoder like BERT
        """
        # For simulation, create random embedding
        # Replace with actual encoder in production
        embedding = torch.randn(self.query_dim)
        return embedding
    
    def encode_document(self, document: str) -> torch.Tensor:
        """
        Encode document text to embedding vector
        """
        # For simulation, create random embedding
        embedding = torch.randn(self.doc_dim)
        return embedding
    
    def process_query(self,
                     query: str,
                     context: Optional[str] = None,
                     k: int = 10) -> QueryResult:
        """
        Process a single query through the CMA pipeline
        
        Args:
            query: User query text
            context: Optional context string
            k: Number of documents to retrieve
            
        Returns:
            QueryResult with processing details
        """
        start_time = time.time()
        
        # 1. Encode query
        query_embedding = self.encode_query(query)
        
        # 2. Thematic Scope Induction (State 2)
        scope_result = self.scope_induction.induce_scope(
            query_embedding, query, self.substrate.scope
        )
        
        # Track scope changes
        if self.substrate.scope and scope_result.domain != self.substrate.scope:
            self.scope_changes += 1
        
        # 3. Prepare context embedding
        if context:
            context_embedding = self.encode_query(context)
            # Combine query and context (simplified)
            context_combined = (query_embedding + context_embedding) / 2
        else:
            context_combined = query_embedding
        
        # 4. Update Thematic Substrate (State 3 & 4)
        substrate_state = self.substrate.update_substrate(
            query_embedding=query_embedding,
            context_embedding=context_combined,
            current_scope=scope_result.domain
        )
        
        # 5. Predict intent embedding with VL-JEPA (State 5)
        intent_embedding = self.jepa.predict_intent_embedding(
            substrate=substrate_state.vector,
            query=query_embedding
        )
        
        # 6. Retrieve documents (State 6)
        retrieved_docs = []
        if self.retrieval_engine:
            retrieved_docs = self.retrieval_engine.maximum_inner_product_search(
                intent_embedding=intent_embedding,
                k=k
            )
        
        # Calculate processing time
        processing_time = (time.time() - start_time) * 1000  # Convert to ms
        
        # Update statistics
        self.query_count += 1
        self.total_latency += processing_time
        
        # Create result
        result = QueryResult(
            query=query,
            scope=scope_result.scope,
            intent_embedding=intent_embedding,
            retrieved_docs=retrieved_docs,
            substrate_state={
                'vector': substrate_state.vector.cpu().numpy(),
                'timestamp': substrate_state.timestamp,
                'ips_score': substrate_state.ips_score,
                'alpha': substrate_state.alpha
            },
            processing_time=processing_time,
            ips_score=substrate_state.ips_score
        )
        
        # Log processing
        self.logger.log_query_processing(
            query=query,
            scope=scope_result.scope,
            ips_score=substrate_state.ips_score,
            latency=processing_time,
            retrieved_count=len(retrieved_docs)
        )
        
        return result
    
    def process_session(self,
                       queries: List[str],
                       contexts: Optional[List[str]] = None,
                       k: int = 10) -> List[QueryResult]:
        """
        Process a session of queries
        
        Args:
            queries: List of query texts
            contexts: Optional list of context strings
            k: Number of documents to retrieve per query
            
        Returns:
            List of QueryResults for each query
        """
        results = []
        
        for i, query in enumerate(queries):
            context = contexts[i] if contexts and i < len(contexts) else None
            
            result = self.process_query(query, context, k)
            results.append(result)
            
            # Print progress
            if (i + 1) % 10 == 0:
                avg_latency = self.total_latency / self.query_count
                print(f"Processed {i+1}/{len(queries)} queries. "
                      f"Avg latency: {avg_latency:.2f}ms")
        
        return results
    
    def train_jepa(self,
                  train_queries: List[str],
                  train_documents: List[str],
                  epochs: int = 100,
                  batch_size: int = 32):
        """
        Train the JEPA predictor on query-document pairs
        
        Args:
            train_queries: List of training queries
            train_documents: List of training documents
            epochs: Number of training epochs
            batch_size: Training batch size
        """
        print(f"Training JEPA on {len(train_queries)} examples...")
        
        # Convert to embeddings (simulated)
        query_embeddings = [self.encode_query(q) for q in train_queries]
        doc_embeddings = [self.encode_document(d) for d in train_documents]
        
        # Training loop (simplified)
        optimizer = torch.optim.AdamW(self.jepa.parameters(), lr=1e-4)
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            
            # Create batches
            for i in range(0, len(train_queries), batch_size):
                batch_queries = query_embeddings[i:i+batch_size]
                batch_docs = doc_embeddings[i:i+batch_size]
                
                # Simulate substrate states
                batch_substrates = [torch.randn(self.substrate_dim)
                                   for _ in range(len(batch_queries))]
                
                # Convert to tensors
                queries_tensor = torch.stack(batch_queries)
                docs_tensor = torch.stack(batch_docs)
                substrates_tensor = torch.stack(batch_substrates)
                
                # Forward pass
                loss, loss_dict = self.jepa(
                    substrate=substrates_tensor,
                    query=queries_tensor,
                    target_doc=docs_tensor,
                    lambda_reg=0.1
                )
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                # Update target encoder
                self.jepa.update_target_encoder()
                
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / (len(train_queries) / batch_size)
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
        
        print("JEPA training completed")
    
    def get_statistics(self) -> Dict:
        """Get pipeline statistics"""
        if self.query_count == 0:
            return {}
            
        return {
            'total_queries': self.query_count,
            'avg_latency_ms': self.total_latency / self.query_count,
            'scope_changes': self.scope_changes,
            'scope_change_rate': self.scope_changes / self.query_count if self.query_count > 0 else 0,
            'current_substrate_norm': torch.norm(self.substrate.substrate).item(),
            'current_scope': self.substrate.scope
        }
    
    def reset_pipeline(self):
        """Reset pipeline state"""
        self.substrate.reset_substrate()
        self.query_count = 0
        self.total_latency = 0.0
        self.scope_changes = 0
        print("Pipeline reset")
