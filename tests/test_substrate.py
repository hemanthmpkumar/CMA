"""
Unit tests for Thematic Substrate
"""
import pytest
import torch
import numpy as np
from models.thematic_substrate import ThematicSubstrate, SubstrateState

class TestThematicSubstrate:
    """Test cases for ThematicSubstrate class"""
    
    def setup_method(self):
        """Setup test fixture"""
        self.substrate = ThematicSubstrate(
            embedding_dim=10,
            retention_beta=0.8,
            ips_threshold=0.6
        )
    
    def test_initialization(self):
        """Test substrate initialization"""
        assert self.substrate.embedding_dim == 10
        assert self.substrate.retention_beta == 0.8
        assert self.substrate.ips_threshold == 0.6
        assert torch.all(self.substrate.substrate == torch.zeros(10))
        assert self.substrate.timestep == 0
        assert self.substrate.scope is None
    
    def test_calculate_ips_similar_vectors(self):
        """Test IPS calculation with similar vectors"""
        # Create similar vectors
        query = torch.ones(10)
        substrate = torch.ones(10)
        
        ips = self.substrate.calculate_ips(query, substrate)
        
        # Cosine similarity of identical vectors should be 1
        assert abs(ips - 1.0) < 1e-6
    
    def test_calculate_ips_orthogonal_vectors(self):
        """Test IPS calculation with orthogonal vectors"""
        # Create orthogonal vectors
        query = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        substrate = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        
        ips = self.substrate.calculate_ips(query, substrate)
        
        # Cosine similarity of orthogonal vectors should be 0
        assert abs(ips - 0.0) < 1e-6
    
    def test_calculate_ips_opposite_vectors(self):
        """Test IPS calculation with opposite vectors"""
        # Create opposite vectors
        query = torch.ones(10)
        substrate = -torch.ones(10)
        
        ips = self.substrate.calculate_ips(query, substrate)
        
        # Cosine similarity of opposite vectors should be -1
        assert abs(ips - (-1.0)) < 1e-6
    
    def test_compute_decay_factor_high_ips(self):
        """Test decay factor computation with high IPS"""
        # IPS above threshold should return retention_beta
        decay_factor = self.substrate.compute_decay_factor(0.8)  # Above threshold 0.6
        assert decay_factor == self.substrate.retention_beta
    
    def test_compute_decay_factor_low_ips(self):
        """Test decay factor computation with low IPS"""
        # IPS below threshold should return 0
        decay_factor = self.substrate.compute_decay_factor(0.5)  # Below threshold 0.6
        assert decay_factor == 0.0
    
    def test_update_substrate_context_reinforcement(self):
        """Test substrate update with context reinforcement"""
        # Initial substrate is zeros
        query_embedding = torch.ones(10)
        context_embedding = torch.ones(10) * 2
        
        # Mock high IPS (0.8) to trigger context reinforcement
        self.substrate.calculate_ips = lambda q, s: 0.8  # Mock IPS
        
        state = self.substrate.update_substrate(
            query_embedding=query_embedding,
            context_embedding=context_embedding,
            current_scope="test_scope"
        )
        
        # With α = 0.8 (retention_beta), S_t = 0.8 * 0 + 0.2 * 2 = 0.4
        expected_substrate = torch.ones(10) * 0.4
        
        assert torch.allclose(self.substrate.substrate, expected_substrate, atol=1e-6)
        assert state.scope == "test_scope"
        assert state.timestamp == 1
        assert state.alpha == self.substrate.retention_beta
        assert abs(state.ips_score - 0.8) < 1e-6
    
    def test_update_substrate_interference_reset(self):
        """Test substrate update with interference reset"""
        # Set initial substrate to non-zero
        self.substrate.substrate = torch.ones(10)
        
        query_embedding = torch.ones(10) * 3
        context_embedding = torch.ones(10) * 4
        
        # Mock low IPS (0.5) to trigger interference reset
        self.substrate.calculate_ips = lambda q, s: 0.5  # Mock IPS
        
        state = self.substrate.update_substrate(
            query_embedding=query_embedding,
            context_embedding=context_embedding,
            current_scope="test_scope"
        )
        
        # With α = 0 (interference reset), S_t = context_embedding = 4
        expected_substrate = torch.ones(10) * 4
        
        assert torch.allclose(self.substrate.substrate, expected_substrate, atol=1e-6)
        assert state.alpha == 0.0
    
    def test_reset_substrate(self):
        """Test substrate reset"""
        # Set substrate to non-zero state
        self.substrate.substrate = torch.ones(10) * 5
        self.substrate.timestep = 10
        self.substrate.scope = "test_scope"
        
        self.substrate.reset_substrate()
        
        assert torch.all(self.substrate.substrate == torch.zeros(10))
        assert self.substrate.timestep == 0
        assert self.substrate.scope is None
    
    def test_get_state(self):
        """Test getting substrate state"""
        self.substrate.substrate = torch.ones(10)
        self.substrate.timestep = 5
        self.substrate.scope = "test_scope"
        
        state = self.substrate.get_state()
        
        assert torch.allclose(state.vector, torch.ones(10))
        assert state.timestamp == 5
        assert state.scope == "test_scope"
    
    def test_save_load_state(self, tmp_path):
        """Test saving and loading substrate state"""
        # Set up substrate
        self.substrate.substrate = torch.ones(10) * 2
        self.substrate.timestep = 3
        self.substrate.scope = "test_scope"
        
        # Save state
        save_path = tmp_path / "substrate_state.pkl"
        self.substrate.save_state(str(save_path))
        
        # Create new substrate and load state
        new_substrate = ThematicSubstrate(
            embedding_dim=10,
            retention_beta=0.8,
            ips_threshold=0.6
        )
        
        new_substrate.load_state(str(save_path))
        
        # Check if state was loaded correctly
        assert torch.allclose(new_substrate.substrate, torch.ones(10) * 2)
        assert new_substrate.timestep == 3
        assert new_substrate.scope == "test_scope"
    
    def test_goal_state_divergence_detection(self):
        """Test Goal-State Divergence detection"""
        # Create divergent query
        self.substrate.substrate = torch.ones(10)  # Current substrate
        
        query_embedding = -torch.ones(10)  # Opposite direction
        context_embedding = -torch.ones(10) * 2
        
        # IPS will be -1 (cosine similarity of opposite vectors)
        state = self.substrate.update_substrate(
            query_embedding=query_embedding,
            context_embedding=context_embedding
        )
        
        # IPS should be -1, which is below threshold 0.6
        # So α should be 0 (interference reset)
        assert state.alpha == 0.0
        assert state.ips_score < self.substrate.ips_threshold
    
    def test_multiple_updates(self):
        """Test multiple sequential updates"""
        states = []
        
        # First update: high IPS, context reinforcement
        self.substrate.calculate_ips = lambda q, s: 0.8
        
        state1 = self.substrate.update_substrate(
            query_embedding=torch.ones(10),
            context_embedding=torch.ones(10) * 2
        )
        states.append(state1)
        
        # Second update: still high IPS
        state2 = self.substrate.update_substrate(
            query_embedding=torch.ones(10) * 1.5,
            context_embedding=torch.ones(10) * 2.5
        )
        states.append(state2)
        
        # Third update: low IPS, interference reset
        self.substrate.calculate_ips = lambda q, s: 0.4
        
        state3 = self.substrate.update_substrate(
            query_embedding=torch.ones(10) * 3,
            context_embedding=torch.ones(10) * 4
        )
        states.append(state3)
        
        # Check sequence
        assert len(states) == 3
        assert states[0].timestamp == 1
        assert states[1].timestamp == 2
        assert states[2].timestamp == 3
        
        # First two should have α = 0.8, third should have α = 0
        assert states[0].alpha == self.substrate.retention_beta
        assert states[1].alpha == self.substrate.retention_beta
        assert states[2].alpha == 0.0

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
