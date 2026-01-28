"""
Unit tests for VL-JEPA implementation
"""
import pytest
import torch
import numpy as np
from models.jepa_predictor import VL_JEPA, ContextEncoder, TargetEncoder, PredictorNetwork

class TestVLJEPA:
    """Test cases for VL-JEPA implementation"""
    
    def setup_method(self):
        """Setup test fixture"""
        self.jepa = VL_JEPA(
            substrate_dim=16,
            query_dim=16,
            doc_dim=16,
            hidden_dim=32,
            ema_decay=0.999
        )
        
        # Test tensors
        self.batch_size = 4
        self.substrate = torch.randn(self.batch_size, 16)
        self.query = torch.randn(self.batch_size, 16)
        self.target_doc = torch.randn(self.batch_size, 16)
    
    def test_initialization(self):
        """Test JEPA initialization"""
        assert self.jepa.substrate_dim == 16
        assert self.jepa.query_dim == 16
        assert self.jepa.doc_dim == 16
        assert self.jepa.ema_decay == 0.999
        
        # Check network architectures
        assert isinstance(self.jepa.context_encoder, ContextEncoder)
        assert isinstance(self.jepa.target_encoder, TargetEncoder)
        assert isinstance(self.jepa.predictor, PredictorNetwork)
        
        # Check parameter counts
        context_params = sum(p.numel() for p in self.jepa.context_encoder.parameters())
        target_params = sum(p.numel() for p in self.jepa.target_encoder.parameters())
        predictor_params = sum(p.numel() for p in self.jepa.predictor.parameters())
        
        assert context_params > 0
        assert target_params > 0
        assert predictor_params > 0
        assert context_params == target_params  # Should be same architecture
    
    def test_forward_pass(self):
        """Test forward pass"""
        total_loss, loss_dict = self.jepa(
            substrate=self.substrate,
            query=self.query,
            target_doc=self.target_doc,
            lambda_reg=0.1
        )
        
        # Check loss values
        assert isinstance(total_loss, torch.Tensor)
        assert total_loss.dim() == 0  # Scalar
        
        # Check loss dictionary
        assert 'total_loss' in loss_dict
        assert 'prediction_loss' in loss_dict
        assert 'regularization_loss' in loss_dict
        assert 'context_rep' in loss_dict
        assert 'predicted_rep' in loss_dict
        assert 'target_rep' in loss_dict
        
        # Check representations
        assert loss_dict['context_rep'].shape == (self.batch_size, 16)
        assert loss_dict['predicted_rep'].shape == (self.batch_size, 16)
        assert loss_dict['target_rep'].shape == (self.batch_size, 16)
        
        # Loss should be positive
        assert total_loss.item() >= 0
    
    def test_variance_covariance_regularization(self):
        """Test variance-covariance regularization"""
        # Create test embeddings
        embeddings = torch.randn(10, 16)
        
        reg_loss = self.jepa.variance_covariance_regularization(embeddings)
        
        assert isinstance(reg_loss, torch.Tensor)
        assert reg_loss.dim() == 0  # Scalar
        assert reg_loss.item() >= 0
    
    def test_predict_intent_embedding(self):
        """Test intent embedding prediction"""
        # Single example
        substrate_single = torch.randn(16)
        query_single = torch.randn(16)
        
        intent_embedding = self.jepa.predict_intent_embedding(
            substrate=substrate_single,
            query=query_single
        )
        
        assert intent_embedding.shape == (16,)
        
        # Batch of examples
        intent_embedding_batch = self.jepa.predict_intent_embedding(
            substrate=self.substrate,
            query=self.query
        )
        
        assert intent_embedding_batch.shape == (self.batch_size, 16)
    
    def test_target_encoder_ema_update(self):
        """Test target encoder EMA update"""
        # Store original target encoder parameters
        original_params = {}
        for name, param in self.jepa.target_encoder.named_parameters():
            original_params[name] = param.data.clone()
        
        # Store original context encoder parameters
        context_params = {}
        for name, param in self.jepa.context_encoder.named_parameters():
            context_params[name] = param.data.clone()
        
        # Perform EMA update
        self.jepa.update_target_encoder()
        
        # Check that target encoder parameters were updated
        for name, param in self.jepa.target_encoder.named_parameters():
            updated_param = param.data
            original_param = original_params[name]
            context_param = context_params[name]
            
            # Should be: target = ema_decay * target + (1 - ema_decay) * context
            expected = self.jepa.ema_decay * original_param + (1 - self.jepa.ema_decay) * context_param
            
            assert torch.allclose(updated_param, expected, atol=1e-6)
    
    def test_stop_gradient(self):
        """Test stop-gradient operation"""
        # With stop_gradient=True (default), target encoder should not receive gradients
        self.jepa.stop_gradient = True
        
        total_loss, _ = self.jepa(
            substrate=self.substrate,
            query=self.query,
            target_doc=self.target_doc
        )
        
        # Backward pass
        total_loss.backward()
        
        # Check gradients
        for name, param in self.jepa.target_encoder.named_parameters():
            if param.grad is not None:
                # With stop_gradient, target encoder should have no gradients
                assert torch.all(param.grad == 0)
        
        # Context encoder and predictor should have gradients
        context_has_grad = False
        for param in self.jepa.context_encoder.parameters():
            if param.grad is not None and torch.any(param.grad != 0):
                context_has_grad = True
                break
        
        predictor_has_grad = False
        for param in self.jepa.predictor.parameters():
            if param.grad is not None and torch.any(param.grad != 0):
                predictor_has_grad = True
                break
        
        assert context_has_grad
        assert predictor_has_grad
    
    def test_without_stop_gradient(self):
        """Test without stop-gradient"""
        self.jepa.stop_gradient = False
        
        total_loss, _ = self.jepa(
            substrate=self.substrate,
            query=self.query,
            target_doc=self.target_doc
        )
        
        # Backward pass
        total_loss.backward()
        
        # All networks should have gradients
        target_has_grad = False
        for param in self.jepa.target_encoder.parameters():
            if param.grad is not None and torch.any(param.grad != 0):
                target_has_grad = True
                break
        
        assert target_has_grad
    
    def test_save_load_checkpoint(self, tmp_path):
        """Test saving and loading checkpoints"""
        # Save checkpoint
        checkpoint_path = tmp_path / "jepa_checkpoint.pth"
        self.jepa.save_checkpoint(str(checkpoint_path))
        
        # Create new JEPA model
        new_jepa = VL_JEPA(
            substrate_dim=16,
            query_dim=16,
            doc_dim=16,
            hidden_dim=32
        )
        
        # Load checkpoint
        new_jepa.load_checkpoint(str(checkpoint_path))
        
        # Check if parameters are the same
        for (name1, param1), (name2, param2) in zip(
            self.jepa.context_encoder.named_parameters(),
            new_jepa.context_encoder.named_parameters()
        ):
            assert name1 == name2
            assert torch.allclose(param1.data, param2.data, atol=1e-6)
        
        for (name1, param1), (name2, param2) in zip(
            self.jepa.target_encoder.named_parameters(),
            new_jepa.target_encoder.named_parameters()
        ):
            assert name1 == name2
            assert torch.allclose(param1.data, param2.data, atol=1e-6)
    
    def test_training_step(self):
        """Test complete training step"""
        optimizer = torch.optim.Adam(self.jepa.parameters(), lr=1e-3)
        
        # Initial loss
        initial_loss, _ = self.jepa(
            substrate=self.substrate,
            query=self.query,
            target_doc=self.target_doc
        )
        
        # Training step
        optimizer.zero_grad()
        initial_loss.backward()
        optimizer.step()
        self.jepa.update_target_encoder()
        
        # Loss after update should be different
        new_loss, _ = self.jepa(
            substrate=self.substrate,
            query=self.query,
            target_doc=self.target_doc
        )
        
        assert not torch.allclose(initial_loss, new_loss, atol=1e-6)
    
    def test_different_batch_sizes(self):
        """Test with different batch sizes"""
        # Test with batch size 1
        substrate_1 = torch.randn(1, 16)
        query_1 = torch.randn(1, 16)
        target_1 = torch.randn(1, 16)
        
        loss_1, _ = self.jepa(substrate_1, query_1, target_1)
        assert loss_1.dim() == 0
        
        # Test with batch size 8
        substrate_8 = torch.randn(8, 16)
        query_8 = torch.randn(8, 16)
        target_8 = torch.randn(8, 16)
        
        loss_8, _ = self.jepa(substrate_8, query_8, target_8)
        assert loss_8.dim() == 0
    
    def test_gradient_flow(self):
        """Test gradient flow through the network"""
        # Enable gradients for all parameters
        for param in self.jepa.parameters():
            param.requires_grad = True
        
        # Forward pass
        loss, loss_dict = self.jepa(
            substrate=self.substrate,
            query=self.query,
            target_doc=self.target_doc
        )
        
        # Backward pass
        loss.backward()
        
        # Check gradients exist for all parameters
        for name, param in self.jepa.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"
            assert param.grad.shape == param.shape, f"Gradient shape mismatch for {name}"

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
