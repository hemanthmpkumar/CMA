"""
Configuration settings for CMA implementation
"""
import torch

class Config:
    # Model dimensions
    EMBEDDING_DIM = 768
    SUBSTRATE_DIM = 768
    BATCH_SIZE = 32
    MAX_SEQUENCE_LENGTH = 512
    
    # Training parameters
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-5
    EPOCHS = 100
    WARMUP_STEPS = 1000
    
    # Substrate parameters
    RETENTION_BETA = 0.8  # Retention hyperparameter β
    IPS_THRESHOLD = 0.6   # Sensitivity threshold τ
    DECAY_RATE = 0.01
    
    # JEPA parameters
    PREDICTOR_HIDDEN_DIM = 1024
    TARGET_EMA_DECAY = 0.999  # EMA decay for target encoder
    
    # Retrieval parameters
    TOP_K = 10
    ANN_INDEX_TYPE = "IVF"  # "IVF", "HNSW", or "Flat"
    ANN_N_PROBES = 64
    
    # Dataset paths
    TRAIN_DATA_PATH = "data/train.json"
    VAL_DATA_PATH = "data/val.json"
    TEST_DATA_PATH = "data/test.json"
    
    # Model save paths
    ENCODER_SAVE_PATH = "models/encoder.pth"
    PREDICTOR_SAVE_PATH = "models/predictor.pth"
    SUBSTRATE_SAVE_PATH = "models/substrate_state.pkl"
    
    # Device configuration
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Logging
    LOG_LEVEL = "INFO"
    LOG_FILE = "logs/cma_experiment.log"
    
config = Config()
