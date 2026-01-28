import os
import sys
import json
import argparse
import numpy as np
import torch
import random

# Ensure project root is on sys.path so package imports work when running
# this script from the `scripts/` directory.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from experiments.comparative_evaluation import ComparativeEvaluator
from experiments.cma_pipeline import CMAPipeline
from models.retrieval_engine import MultiVectorRetrievalEngine
from data import dataset_loader as dsloader


def build_ground_truth_from_dataset(dataset: dict):
    """Build ground_truth mapping expected by ComparativeEvaluator.run_evaluation.

    Returns dict: query_index -> list of relevant doc ids (strings).
    """
    ground_truth = {}

    # Case A: relevance_scores matrix aligned with dataset['documents'] order
    # Only use this if relevance_scores is non-empty; otherwise fall back to qrels.
    if dataset.get('relevance_scores') and dataset.get('queries'):
        for i, rels in enumerate(dataset['relevance_scores'][:len(dataset.get('queries', []))]):
            relevant = [str(j) for j, s in enumerate(rels) if s and s > 0]
            if relevant:
                ground_truth[i] = relevant
        return ground_truth

    # Case B: BEIR-style qrels mapping. Map qrels doc ids to document indices if doc_ids present
    if 'qrels' in dataset:
        # Try to map dataset query ids to indices
        queries = dataset.get('queries', [])
        query_ids = dataset.get('query_ids', [])
        # Build mapping: qid -> index
        qid_to_idx = {qid: idx for idx, qid in enumerate(query_ids)} if query_ids else {str(i): i for i in range(len(queries))}

        # Map doc ids to indices if available
        doc_ids = dataset.get('doc_ids', [])
        docid_to_idx = {doc_id: idx for idx, doc_id in enumerate(doc_ids)} if doc_ids else None

        for qid, items in dataset['qrels'].items():
            # items may be a dict {doc_id: score} or list of tuples (doc_id, score)
            rel_docs = []
            iterator = items.items() if isinstance(items, dict) else items
            for doc_id, score in iterator:
                if score <= 0:
                    continue
                if docid_to_idx is not None and doc_id in docid_to_idx:
                    rel_docs.append(str(docid_to_idx[doc_id]))
                else:
                    # Fall back to using raw doc_id string
                    rel_docs.append(str(doc_id))

            # Resolve query index
            qidx = None
            if qid in qid_to_idx:
                qidx = qid_to_idx[qid]
            else:
                try:
                    # Try numeric id
                    qidx = int(qid)
                except Exception:
                    qidx = None

            if qidx is not None:
                ground_truth[qidx] = rel_docs

        return ground_truth

    # If no suitable fields found, return empty mapping
    return ground_truth


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default=None,
                        help='Path to dataset (json/pkl) or TREC dataset directory')
    parser.add_argument('--no-subset', action='store_true',
                        help='Do not subset large corpora; attempt full-corpus indexing')
    parser.add_argument('--use-kmp-dup-ok', action='store_true',
                        help='Set KMP_DUPLICATE_LIB_OK=TRUE for noisy OpenMP environments')
    parser.add_argument('--index-type', type=str, default='Flat', choices=['Flat','IVF','HNSW'],
                        help='FAISS index type to build')
    parser.add_argument('--train-sample-size', type=int, default=20000,
                        help='Number of vectors to sample for IVF training (keeps memory low)')
    parser.add_argument('--index-batch-size', type=int, default=10000,
                        help='Batch size to add vectors into FAISS index')
    parser.add_argument('--seed', type=int, default=0,
                        help='Random seed for reproducibility')
    parser.add_argument('--n-probes', type=int, default=64,
                        help='Number of probes for IVF search')
    parser.add_argument('--result-path', type=str, default='results/comparative_evaluation.json',
                        help='Path to write per-run JSON results')
    parser.add_argument('--disable-jepa', action='store_true',
                        help='Disable JEPA intent prediction (use raw query embeddings)')
    parser.add_argument('--jepa-checkpoint', type=str, default=None,
                        help='Path to JEPA checkpoint to load into the pipeline')
    args = parser.parse_args()

    if args.use_kmp_dup_ok:
        os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

    os.makedirs('results', exist_ok=True)

    # Deterministic seeds for reproducibility
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    try:
        torch.cuda.manual_seed_all(args.seed)
    except Exception:
        pass
    # make some torch ops deterministic where possible
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass

    # Embedding dimension (default)
    emb_dim = 768

    # Prepare dataset early so we can build an index from its documents/embeddings
    if args.dataset:
        # Try TREC directory loader first
        if os.path.isdir(args.dataset):
            dataset = dsloader.load_trec_dataset(args.dataset)
        else:
            # Try JSON/Pickle through AmbiguityDataset
            if args.dataset.endswith('.json') or args.dataset.endswith('.pkl'):
                # Prefer any re-embedded subset in the same folder (pattern '*_reembedded_subset.pkl')
                reembedded_path = None
                dataset_dir = os.path.dirname(args.dataset) or 'data'
                for fname in os.listdir(dataset_dir):
                    if fname.endswith('_reembedded_subset.pkl'):
                        reembedded_path = os.path.join(dataset_dir, fname)
                        break
                if reembedded_path and os.path.exists(reembedded_path):
                    import pickle
                    with open(reembedded_path, 'rb') as f:
                        raw = pickle.load(f)
                    dataset = {
                        'queries': raw.get('queries', []),
                        'documents': raw.get('documents', []),
                        'relevance_scores': raw.get('relevance_scores', []),
                        'ambiguity_scores': raw.get('ambiguity_scores', []),
                        'query_embeddings': raw.get('query_embeddings', []),
                        'doc_embeddings': raw.get('doc_embeddings', []),
                        'doc_ids': raw.get('doc_ids', []),
                        'qrels': raw.get('qrels', {})
                    }
                else:
                    # Try direct pickle/json load if file contains embeddings/qrels (BEIR-style)
                    try:
                        import pickle
                        with open(args.dataset, 'rb') as f:
                            raw = pickle.load(f)

                        # If BEIR-style keys present, use them
                        if isinstance(raw, dict) and ('doc_embeddings' in raw or 'doc_ids' in raw or 'qrels' in raw):
                            dataset = {
                                'queries': raw.get('queries', []),
                                'documents': raw.get('documents', []),
                                'relevance_scores': raw.get('relevance_scores', []),
                                'ambiguity_scores': raw.get('ambiguity_scores', []),
                                'query_embeddings': raw.get('query_embeddings', []),
                                'doc_embeddings': raw.get('doc_embeddings', raw.get('document_embeddings', [])),
                                'doc_ids': raw.get('doc_ids', raw.get('document_ids', [])),
                                'qrels': raw.get('qrels', {})
                            }
                        else:
                            # Fall back to AmbiguityDataset normalizer
                            raise ValueError('Not a BEIR-style pickle')
                    except Exception:
                        # Use loader class to normalize formats
                        ad = dsloader.AmbiguityDataset(args.dataset)
                        dataset = {
                            'queries': ad.queries,
                            'documents': ad.documents,
                            'relevance_scores': ad.relevance_scores,
                            'ambiguity_scores': getattr(ad, 'ambiguity_scores', []),
                            'query_embeddings': getattr(ad, 'query_embeddings', []),
                            'doc_embeddings': getattr(ad, 'doc_embeddings', []),
                            'doc_ids': getattr(ad, 'doc_ids', [])
                        }
            else:
                raise ValueError('Unsupported dataset path format')
    else:
        # Synthetic queries
        num_queries = 100
        dataset = {
            'queries': [f"query example {i}" for i in range(num_queries)],
            'ambiguity_scores': [float((i % 5) / 4.0) for i in range(100)]
        }

    # If dataset provides documents and embeddings, use them to build the index
    if 'documents' in dataset and dataset.get('documents') and 'doc_embeddings' in dataset and dataset.get('doc_embeddings'):
        doc_texts = dataset['documents']
        doc_embeddings = np.array(dataset['doc_embeddings'], dtype='float32')
        num_docs = len(doc_texts)
        # Set embedding dim to match provided embeddings
        if hasattr(doc_embeddings, 'shape'):
            emb_dim = doc_embeddings.shape[1]
        # If corpus is large, optionally subset to keep evaluation lightweight
        max_docs = 5000
        if num_docs > max_docs and not args.no_subset:
            print(f"Large corpus ({num_docs} docs) detected — subsetting to {max_docs} documents for evaluation")
            # Collect all qrels-relevant doc_ids first
            qrels = dataset.get('qrels', {})
            relevant_doc_ids = set()
            for qid, items in qrels.items():
                try:
                    for doc_id, score in items.items() if isinstance(items, dict) else items:
                        if score > 0:
                            relevant_doc_ids.add(str(doc_id))
                except Exception:
                    pass

            # Map old doc_id -> index in original arrays
            old_doc_ids = dataset.get('doc_ids', [])
            old_docid_to_idx = {doc_id: idx for idx, doc_id in enumerate(old_doc_ids)}

            selected_ids = []
            # Add relevant docs first (if present in corpus)
            for did in relevant_doc_ids:
                if did in old_docid_to_idx:
                    selected_ids.append(did)

            # Fill up with random negatives
            selected_set = set(selected_ids)
            remaining = [d for d in old_doc_ids if d not in selected_set]
            random.seed(args.seed)
            to_add = max(0, max_docs - len(selected_ids))
            selected_ids.extend(random.sample(remaining, min(to_add, len(remaining))))

            # Cap to max_docs in case relevant set is larger than budget
            if len(selected_ids) > max_docs:
                selected_ids = selected_ids[:max_docs]

            # Build subset embeddings and texts
            subset_indices = [old_docid_to_idx[d] for d in selected_ids]
            doc_embeddings = doc_embeddings[subset_indices]
            doc_texts = [dataset['documents'][i] for i in subset_indices]
            # Update dataset doc_ids and embeddings so ground-truth mapping aligns
            dataset['doc_ids'] = selected_ids
            dataset['documents'] = doc_texts
            dataset['doc_embeddings'] = doc_embeddings.tolist()
            num_docs = len(doc_texts)
    elif 'documents' in dataset and dataset.get('documents'):
        doc_texts = dataset['documents']
        num_docs = len(doc_texts)
        np.random.seed(0)
        doc_embeddings = np.random.randn(num_docs, emb_dim).astype('float32')
    else:
        num_docs = 50
        np.random.seed(0)
        doc_embeddings = np.random.randn(num_docs, emb_dim).astype('float32')
        doc_texts = [f"Document {i}" for i in range(num_docs)]

    # Build retrieval engine using the chosen document set
    print(f"[run_synthetic_eval] Building index with {num_docs} documents, emb_dim={emb_dim}")
    engine = MultiVectorRetrievalEngine(embedding_dim=emb_dim,
                                        index_type=args.index_type,
                                        n_probes=args.n_probes,
                                        use_gpu=False)
    try:
        engine.build_index(doc_texts, doc_embeddings,
                           train_sample_size=args.train_sample_size,
                           batch_size=args.index_batch_size,
                           seed=args.seed)
    except Exception as e:
        # retrieval_engine will try to fallback; catch here for visibility
        print("Index build failed with exception:", str(e))
        raise
    print(f"[run_synthetic_eval] Index build complete.\n")

    

    # Create pipeline and set engine
    pipeline = CMAPipeline(substrate_dim=emb_dim, query_dim=emb_dim, doc_dim=emb_dim)
    pipeline.set_retrieval_engine(engine)

    # Load JEPA checkpoint if provided
    if args.jepa_checkpoint:
        try:
            pipeline.jepa.load_checkpoint(args.jepa_checkpoint)
            print(f'[run_synthetic_eval] Loaded JEPA checkpoint from {args.jepa_checkpoint}')
        except Exception as e:
            print(f'[run_synthetic_eval] Warning: failed to load JEPA checkpoint: {e}')

    # If dataset provides query embeddings, override pipeline.encode_query to use them
    if 'query_embeddings' in dataset and dataset.get('query_embeddings'):
        try:
            q_embs = np.array(dataset['query_embeddings'], dtype='float32')
            q_texts = dataset.get('queries', [])
            # Build mapping from query text to embedding (fallbacks handled)
            qmap = {q_texts[i]: torch.from_numpy(q_embs[i]) for i in range(min(len(q_texts), len(q_embs)))}

            def encode_query_from_dataset(q: str):
                if q in qmap:
                    return qmap[q]
                # fallback to random but same-dim tensor
                return torch.randn(pipeline.query_dim)

            pipeline.encode_query = encode_query_from_dataset
            print('[run_synthetic_eval] Using dataset-provided query embeddings for encoding')
            # Optionally disable JEPA so retrieval uses raw query embeddings directly
            if args.disable_jepa:
                def _identity_intent(*args, **kwargs):
                    # Accept either positional (substrate, query) or keyword args
                    query_tensor = None
                    if 'query' in kwargs:
                        query_tensor = kwargs['query']
                    elif len(args) >= 2:
                        query_tensor = args[1]
                    elif len(args) == 1:
                        # sometimes called with only query
                        query_tensor = args[0]

                    # Ensure tensor returned
                    if isinstance(query_tensor, torch.Tensor):
                        return query_tensor
                    if query_tensor is None:
                        raise ValueError('No query tensor provided to identity intent')
                    return torch.from_numpy(np.array(query_tensor)).float()

                pipeline.jepa.predict_intent_embedding = _identity_intent
                print('[run_synthetic_eval] JEPA disabled — using dataset query embeddings as intent')
            else:
                print('[run_synthetic_eval] Leaving JEPA predictor active for end-to-end evaluation')
        except Exception:
            pass

    # (dataset already prepared above)

    # Build ground truth mapping
    ground_truth = build_ground_truth_from_dataset(dataset)

    print('Starting comparative evaluation...')
    evaluator = ComparativeEvaluator(pipeline, dataset)

    # If we have ground_truth, call run_comparative_evaluation directly
    test_queries = dataset.get('queries', [])[:100]

    results = evaluator.run_comparative_evaluation(test_queries, ground_truth)

    # Save summary to requested path
    result_path = args.result_path
    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    with open(result_path, 'w') as f:
        json.dump(results, f, indent=2)

    print('\nEvaluation finished. Summary:')
    print(f"CMA nDCG@10: {results['CMA']['nDCG@10']:.4f}")
    print(f"CMA MRR: {results['CMA']['MRR']:.4f}")
    print(f"CMA avg latency (ms): {results['CMA']['avg_latency_ms']:.2f}")


if __name__ == '__main__':
    main()
