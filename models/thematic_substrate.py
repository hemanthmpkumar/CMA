"""
Thematic Substrate implementation with interference-based forgetting
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass

@dataclass
class SubstrateState:
    """State container for thematic substrate"""
    vector: torch.Tensor  # Current substrate vector S_t
    timestamp: int        # Current time step
    scope: str           # Current thematic scope
    ips_score: float     # Current Intent Persistence Score
    alpha: float         # Current decay factor

class ThematicSubstrate:
    """
    Implements the thematic substrate S_t with interference-based forgetting
    as described in Equation (1) and (2) of the paper
    """
    
    def __init__(self,
                 embedding_dim: int = 768,
                 retention_beta: float = 0.8,
                 ips_threshold: float = 0.6):
        """
        Args:
            embedding_dim: Dimension of substrate vector
            retention_beta: Retention hyperparameter β
            ips_threshold: Sensitivity threshold τ for interference reset
        """
        self.embedding_dim = embedding_dim
        self.retention_beta = retention_beta
        self.ips_threshold = ips_threshold
        
        # Initialize substrate with zeros
        self.substrate = torch.zeros(embedding_dim)
        self.timestep = 0
        self.scope = None
        
    def calculate_ips(self,
                     query_embedding: torch.Tensor,
                     substrate: torch.Tensor) -> float:
        """
        Calculate Intent Persistence Score (IPS)
        Equation (2): IPS(q_t, S_{t-1}) = (Φ(q_t)·S_{t-1}) / (||Φ(q_t)|| * ||S_{t-1}||)
        """
        # Ensure tensors are flattened
        query_flat = query_embedding.flatten()
        substrate_flat = substrate.flatten()
        
        # Calculate cosine similarity
        similarity = F.cosine_similarity(
            query_flat.unsqueeze(0),
            substrate_flat.unsqueeze(0)
        )
        
        return similarity.item()
    
    def compute_decay_factor(self, ips_score: float) -> float:
        """
        Compute decay factor α_t based on IPS
        Equation (3): α_t = β if IPS ≥ τ else 0
        """
        if ips_score >= self.ips_threshold:
            return self.retention_beta  # Reinforce context
        else:
            return 0.0  # Interference reset
        
    def update_substrate(self,
                        query_embedding: torch.Tensor,
                        context_embedding: torch.Tensor,
                        current_scope: Optional[str] = None) -> SubstrateState:
        """
        Update substrate using Equation (1):
        S_t = α_t * S_{t-1} + (1 - α_t) * Φ(q_t, C_t)
        
        Args:
            query_embedding: Embedding of current query
            context_embedding: Combined embedding of query and context
            current_scope: Current thematic scope (optional)
            
        Returns:
            Updated SubstrateState
        """
        self.timestep += 1
        
        # Calculate IPS between current query and existing substrate
        ips_score = self.calculate_ips(query_embedding, self.substrate)
        
        # Compute decay factor α_t
        alpha_t = self.compute_decay_factor(ips_score)
        
        # Check for Goal-State Divergence
        goal_state_divergence = ips_score < self.ips_threshold
        
        # Update substrate using the recursive formula
        if goal_state_divergence:
            # Complete reset: α_t = 0
            self.substrate = context_embedding.clone()
        else:
            # Partial update with decay
            self.substrate = alpha_t * self.substrate + (1 - alpha_t) * context_embedding
            
        # Update scope if provided
        if current_scope:
            self.scope = current_scope
            
        # Create state snapshot
        state = SubstrateState(
            vector=self.substrate.clone(),
            timestamp=self.timestep,
            scope=self.scope,
            ips_score=ips_score,
            alpha=alpha_t
        )
        
        return state
    
    def reset_substrate(self):
        """Reset substrate to initial state"""
        self.substrate = torch.zeros(self.embedding_dim)
        self.timestep = 0
        self.scope = None
        
    def get_state(self) -> SubstrateState:
        """Get current substrate state"""
        return SubstrateState(
            vector=self.substrate.clone(),
            timestamp=self.timestep,
            scope=self.scope,
            ips_score=self.calculate_ips(self.substrate, self.substrate),
            alpha=1.0 if self.timestep == 0 else self.retention_beta
        )
    
    def save_state(self, path: str):
        """Save substrate state to file"""
        state_dict = {
            'substrate': self.substrate.cpu().numpy(),
            'timestep': self.timestep,
            'scope': self.scope,
            'config': {
                'embedding_dim': self.embedding_dim,
                'retention_beta': self.retention_beta,
                'ips_threshold': self.ips_threshold
            }
        }
        import pickle
        with open(path, 'wb') as f:
            pickle.dump(state_dict, f)
    
    def load_state(self, path: str):
        """Load substrate state from file"""
        import pickle
        with open(path, 'rb') as f:
            state_dict = pickle.load(f)
        
        self.substrate = torch.from_numpy(state_dict['substrate'])
        self.timestep = state_dict['timestep']
        self.scope = state_dict['scope']
