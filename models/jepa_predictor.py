"""
Joint Embedding Predictive Architecture (JEPA) implementation
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import numpy as np

class ContextEncoder(nn.Module):
    """
    Context Encoder f_θ that maps (S_t, q_t) to representation s_x
    Based on frozen Transformer backbone as described in paper
    """
    
    def __init__(self,
                 input_dim: int = 1536,  # substrate_dim + query_dim
                 hidden_dim: int = 1024,
                 output_dim: int = 768):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, output_dim)
        )
        
    def forward(self, substrate: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        """
        Args:
            substrate: Thematic substrate S_t ∈ R^d
            query: Query embedding q_t ∈ R^d
            
        Returns:
            Context representation s_x ∈ R^d
        """
        # Concatenate substrate and query
        combined = torch.cat([substrate, query], dim=-1)
        return self.encoder(combined)

class TargetEncoder(nn.Module):
    """
    Target Encoder f_ξ that maps document y to representation s_y
    Updated via exponential moving average of θ
    """
    
    def __init__(self,
                 input_dim: int = 768,
                 hidden_dim: int = 1024,
                 output_dim: int = 768):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, output_dim)
        )
        
    def forward(self, document: torch.Tensor) -> torch.Tensor:
        return self.encoder(document)

class PredictorNetwork(nn.Module):
    """
    Predictor Network p_φ that predicts target representation given context
    """
    
    def __init__(self,
                 input_dim: int = 768,
                 hidden_dim: int = 1024,
                 output_dim: int = 768):
        super().__init__()
        
        self.predictor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, output_dim)
        )
        
    def forward(self, context_rep: torch.Tensor) -> torch.Tensor:
        return self.predictor(context_rep)

class VL_JEPA(nn.Module):
    """
    Vision-Language Joint Embedding Predictive Architecture
    Implements the JEPA framework described in Section 3.3
    """
    
    def __init__(self,
                 substrate_dim: int = 768,
                 query_dim: int = 768,
                 doc_dim: int = 768,
                 hidden_dim: int = 1024,
                 ema_decay: float = 0.999):
        super().__init__()
        
        self.substrate_dim = substrate_dim
        self.query_dim = query_dim
        self.doc_dim = doc_dim
        self.ema_decay = ema_decay
        
        # Initialize networks
        self.context_encoder = ContextEncoder(
            input_dim=substrate_dim + query_dim,
            hidden_dim=hidden_dim,
            output_dim=doc_dim
        )
        
        self.target_encoder = TargetEncoder(
            input_dim=doc_dim,
            hidden_dim=hidden_dim,
            output_dim=doc_dim
        )
        
        self.predictor = PredictorNetwork(
            input_dim=doc_dim,
            hidden_dim=hidden_dim,
            output_dim=doc_dim
        )

        # Small learnable linear projection to align predicted intents to
        # the document embedding space. This helps correct scale/rotation
        # mismatches between predictor outputs and pretrained doc vectors.
        self.intent_projection = nn.Linear(doc_dim, doc_dim, bias=True)
        # Initialize projection to identity mapping (small tweak safe default)
        try:
            with torch.no_grad():
                eye = torch.eye(doc_dim)
                self.intent_projection.weight.copy_(eye)
                if self.intent_projection.bias is not None:
                    self.intent_projection.bias.zero_()
        except Exception:
            pass
        
        # Initialize target encoder with context encoder weights
        self._init_target_encoder()
        
        # Stop-gradient flag
        self.stop_gradient = True
        
    def _init_target_encoder(self):
        """Initialize target encoder with context encoder weights where shapes match.

        Some encoder architectures have different input dimensions (e.g., context
        encoder concatenates substrate+query). Copy only parameters that match
        in name and shape to avoid mismatches.
        """
        ctx_state = self.context_encoder.state_dict()
        tgt_state = self.target_encoder.state_dict()

        # Copy matching parameters by shape
        for name, param in ctx_state.items():
            if name in tgt_state and tgt_state[name].shape == param.shape:
                tgt_state[name].copy_(param)

        # Load the potentially-updated target state dict
        self.target_encoder.load_state_dict(tgt_state)
        
    def update_target_encoder(self):
        """
        Update target encoder via exponential moving average
        f_ξ ← τ f_ξ + (1 - τ) f_θ
        """
        with torch.no_grad():
            for param_q, param_k in zip(self.context_encoder.parameters(),
                                        self.target_encoder.parameters()):
                param_k.data = param_k.data * self.ema_decay + param_q.data * (1. - self.ema_decay)
                
    def variance_covariance_regularization(self,
                                          embeddings: torch.Tensor,
                                          epsilon: float = 1e-4) -> torch.Tensor:
        """
        Variance-Covariance regularization term R
        Prevents representation collapse by maintaining variance
        
        Args:
            embeddings: Batch of embeddings
            epsilon: Small constant for numerical stability
            
        Returns:
            Regularization loss term
        """
        # For very small batch sizes the covariance computation can divide by zero
        # (n-1 == 0) which results in NaNs. Return 0 regularization for
        # batch sizes < 2 to keep training numerically stable.
        if embeddings.size(0) < 2:
            return torch.tensor(0.0, device=embeddings.device)

        # Center the embeddings
        embeddings_centered = embeddings - embeddings.mean(dim=0)

        # Compute covariance matrix
        cov_matrix = torch.matmul(embeddings_centered.T, embeddings_centered) / (embeddings.size(0) - 1)
        
        # Variance term: encourage unit variance
        var_loss = torch.abs(cov_matrix.diag().mean() - 1.0)
        
        # Covariance term: encourage decorrelation
        cov_mask = torch.eye(cov_matrix.size(0), device=embeddings.device).bool()
        cov_loss = torch.abs(cov_matrix[~cov_mask]).mean()
        
        return var_loss + cov_loss
    
    def forward(self,
                substrate: torch.Tensor,
                query: torch.Tensor,
                target_doc: torch.Tensor,
                lambda_reg: float = 0.1) -> Tuple[torch.Tensor, dict]:
        """
        Forward pass with CMA loss calculation
        Equation (4): L_CMA = ||p_φ(f_θ(S_t, q_t)) - SG(f_ξ(D*))||² + λR(f_θ(S_t, q_t))
        
        Args:
            substrate: Thematic substrate S_t
            query: Current query q_t
            target_doc: Ground-truth document D*
            lambda_reg: Regularization weight λ
            
        Returns:
            Total loss and component losses
        """
        # Context encoding
        context_rep = self.context_encoder(substrate, query)
        
        # Target encoding (with stop-gradient if needed)
        if self.stop_gradient:
            with torch.no_grad():
                target_rep = self.target_encoder(target_doc)
        else:
            target_rep = self.target_encoder(target_doc)
            
        # Prediction
        predicted_rep = self.predictor(context_rep)
        
        # Prediction loss
        prediction_loss = F.mse_loss(predicted_rep, target_rep)
        
        # Regularization term
        reg_loss = self.variance_covariance_regularization(context_rep)
        
        # Total loss
        total_loss = prediction_loss + lambda_reg * reg_loss
        
        # Return losses and representations
        loss_dict = {
            'total_loss': total_loss,
            'prediction_loss': prediction_loss,
            'regularization_loss': reg_loss,
            'context_rep': context_rep.detach(),
            'predicted_rep': predicted_rep.detach(),
            'target_rep': target_rep.detach()
        }
        
        return total_loss, loss_dict
    
    def predict_intent_embedding(self,
                                substrate: torch.Tensor,
                                query: torch.Tensor) -> torch.Tensor:
        """
        Predict disambiguated intent embedding z_hat_t
        Equation in Section 3.4: z_t = p_φ(f_θ(S_t, q_t))
        """
        with torch.no_grad():
            context_rep = self.context_encoder(substrate, query)
            intent_embedding = self.predictor(context_rep)
            # Apply small learned projection to better align with document space
            projected = self.intent_projection(intent_embedding)
            # Normalize to unit length to match FAISS/embedding preprocessing
            normed = projected / (projected.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-6))
        return normed
    
    def save_checkpoint(self, path: str):
        """Save model checkpoint"""
        checkpoint = {
            'context_encoder_state_dict': self.context_encoder.state_dict(),
            'target_encoder_state_dict': self.target_encoder.state_dict(),
            'predictor_state_dict': self.predictor.state_dict(),
            'intent_projection_state_dict': self.intent_projection.state_dict(),
            'config': {
                'substrate_dim': self.substrate_dim,
                'query_dim': self.query_dim,
                'doc_dim': self.doc_dim,
                'ema_decay': self.ema_decay
            }
        }
        torch.save(checkpoint, path)
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location='cpu')
        self.context_encoder.load_state_dict(checkpoint['context_encoder_state_dict'])
        self.target_encoder.load_state_dict(checkpoint['target_encoder_state_dict'])
        self.predictor.load_state_dict(checkpoint['predictor_state_dict'])
        # Load projection if available
        if 'intent_projection_state_dict' in checkpoint:
            try:
                self.intent_projection.load_state_dict(checkpoint['intent_projection_state_dict'])
            except Exception:
                # Ignore shape mismatches or other issues
                pass
