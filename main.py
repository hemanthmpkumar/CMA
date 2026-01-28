"""
Main script to run CMA experiments and evaluations
"""
import argparse
import json
import numpy as np
import torch
from typing import Dict, List

from experiments.cma_pipeline import CMAPipeline
from experiments.comparative_evaluation import ComparativeEvaluator
from metrics.evaluation import benchmark_latency
from utils.logger import setup_logging
from data.synthetic_data_generator import generate_synthetic_dataset

def run_cma_experiment(config: Dict):
    """Run complete CMA experiment"""
    
    print("=" * 60)
    print("Continuum Memory Architecture (CMA) Experiment")
    print("=" * 60)
    
    # Setup
    setup_logging(config.get('log_level', 'INFO'))
    
    # Generate synthetic dataset if needed
    if config.get('generate_data', True):
        print("\n1. Generating synthetic dataset...")
        dataset = generate_synthetic_dataset(
            num_queries=config.get('num_queries', 1000),
            num_documents=config.get('num_documents', 10000),
            embedding_dim=config.get('embedding_dim', 768)
        )
        
        # Save dataset
        with open('data/synthetic_dataset.json', 'w') as f:
            json.dump(dataset, f)
    else:
        # Load existing dataset
        with open('data/synthetic_dataset.json', 'r') as f:
            dataset = json.load(f)
    
    # Initialize CMA pipeline
    print("\n2. Initializing CMA pipeline...")
    pipeline = CMAPipeline(
        substrate_dim=config.get('substrate_dim', 768),
        query_dim=config.get('query_dim', 768),
        doc_dim=config.get('doc_dim', 768),
        config=config
    )
    
    # Build retrieval engine
    from models.retrieval_engine import MultiVectorRetrievalEngine
    
    retrieval_engine = MultiVectorRetrievalEngine(
        embedding_dim=config.get('embedding_dim', 768),
        index_type=config.get('index_type', 'IVF'),
        n_probes=config.get('n_probes', 64),
        use_gpu=config.get('use_gpu', False)
    )
    
    # Convert document embeddings
    doc_embeddings = np.array(dataset['document_embeddings'])
    
    retrieval_engine.build_index(
        documents=dataset['documents'],
        embeddings=doc_embeddings
    )
    
    pipeline.set_retrieval_engine(retrieval_engine)
    
    # Train JEPA if needed
    if config.get('train_jepa', True):
        print("\n3. Training JEPA predictor...")
        pipeline.train_jepa(
            train_queries=dataset['queries'][:500],
            train_documents=dataset['documents'][:500],
            epochs=config.get('training_epochs', 100),
            batch_size=config.get('batch_size', 32)
        )
    
    # Run queries through pipeline
    print("\n4. Processing queries through CMA pipeline...")
    test_queries = dataset['queries'][500:600]
    test_contexts = dataset.get('contexts', [None] * len(test_queries))
    
    results = pipeline.process_session(
        queries=test_queries,
        contexts=test_contexts,
        k=config.get('top_k', 10)
    )
    
    # Benchmark latency
    print("\n5. Benchmarking latency...")
    def process_single_query(query):
        return pipeline.process_query(query, k=config.get('top_k', 10))
    
    latency_stats = benchmark_latency(
        process_single_query,
        test_queries[:50],
        warmup_runs=5
    )
    
    print(f"\nLatency Statistics (ms):")
    for stat, value in latency_stats.items():
        print(f"  {stat}: {value:.2f}")
    
    # Get pipeline statistics
    stats = pipeline.get_statistics()
    print(f"\nPipeline Statistics:")
    for stat, value in stats.items():
        print(f"  {stat}: {value}")
    
    # Run comparative evaluation
    if config.get('run_comparison', True):
        print("\n6. Running comparative evaluation...")
        evaluator = ComparativeEvaluator(
            pipeline=pipeline,
            dataset=dataset,
            config=config
        )
        
        evaluation_results = evaluator.run_evaluation()
        
        print(f"\nEvaluation Results:")
        for metric, value in evaluation_results.items():
            if isinstance(value, dict):
                print(f"\n{metric}:")
                for sub_metric, sub_value in value.items():
                    print(f"  {sub_metric}: {sub_value:.4f}")
            else:
                print(f"  {metric}: {value:.4f}")
    
    print("\n" + "=" * 60)
    print("CMA Experiment Completed Successfully!")
    print("=" * 60)
    
    return {
        'pipeline': pipeline,
        'results': results,
        'latency_stats': latency_stats,
        'stats': stats
    }

def main():
    parser = argparse.ArgumentParser(description='CMA Experiment Runner')
    parser.add_argument('--config', type=str, default='config/experiment_config.json',
                       help='Path to configuration file')
    parser.add_argument('--mode', type=str, default='full',
                       choices=['full', 'train', 'eval', 'benchmark'],
                       help='Experiment mode')
    
    args = parser.parse_args()
    
    # Load configuration
    try:
        with open(args.config, 'r') as f:
            config = json.load(f)
    except FileNotFoundError:
        print(f"Config file {args.config} not found. Using defaults.")
        config = {}
    
    # Update config with command line args
    config['mode'] = args.mode
    
    # Run experiment
    results = run_cma_experiment(config)
    
    # Save results
    with open('results/experiment_results.json', 'w') as f:
        # Convert tensors to lists for JSON serialization
        serializable_results = {
            'latency_stats': results['latency_stats'],
            'stats': results['stats']
        }
        json.dump(serializable_results, f, indent=2)
    
    print("\nResults saved to 'results/experiment_results.json'")

if __name__ == "__main__":
    main()
