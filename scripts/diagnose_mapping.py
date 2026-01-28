import os
import pickle
import numpy as np
import torch
import sys


def build_ground_truth_from_dataset(dataset: dict):
    ground_truth = {}
    if 'relevance_scores' in dataset and 'queries' in dataset:
        for i, rels in enumerate(dataset['relevance_scores'][:len(dataset.get('queries', []))]):
            relevant = [str(j) for j, s in enumerate(rels) if s and s > 0]
            if relevant:
                ground_truth[i] = relevant
        return ground_truth

    if 'qrels' in dataset:
        queries = dataset.get('queries', [])
        query_ids = dataset.get('query_ids', [])
        qid_to_idx = {qid: idx for idx, qid in enumerate(query_ids)} if query_ids else {str(i): i for i in range(len(queries))}
        doc_ids = dataset.get('doc_ids', [])
        docid_to_idx = {doc_id: idx for idx, doc_id in enumerate(doc_ids)} if doc_ids else None

        for qid, items in dataset['qrels'].items():
            rel_docs = []
            iterator = items.items() if isinstance(items, dict) else items
            for doc_id, score in iterator:
                if score <= 0:
                    continue
                if docid_to_idx is not None and doc_id in docid_to_idx:
                    rel_docs.append(str(docid_to_idx[doc_id]))
                else:
                    rel_docs.append(str(doc_id))

            qidx = None
            if qid in qid_to_idx:
                qidx = qid_to_idx[qid]
            else:
                try:
                    qidx = int(qid)
                except Exception:
                    qidx = None

            if qidx is not None:
                ground_truth[qidx] = rel_docs
        return ground_truth

    return ground_truth


def main(dataset_path=None, top_k=10, num_queries=3):
    dataset_path = dataset_path or 'data/trec_covid_reembedded_subset.pkl'
    if not os.path.exists(dataset_path):
        print('Dataset not found:', dataset_path)
        return

    with open(dataset_path, 'rb') as f:
        raw = pickle.load(f)

    dataset = {
        'queries': raw.get('queries', []),
        'query_ids': raw.get('query_ids', []),
        'documents': raw.get('documents', []),
        'doc_ids': raw.get('doc_ids', []),
        'doc_embeddings': raw.get('doc_embeddings', []),
        'query_embeddings': raw.get('query_embeddings', []),
        'qrels': raw.get('qrels', {})
    }

    # Build ground truth
    ground_truth = build_ground_truth_from_dataset(dataset)

    # Prepare embeddings
    doc_texts = dataset['documents']
    doc_embeddings = np.array(dataset['doc_embeddings'], dtype='float32')
    if doc_embeddings.ndim == 1:
        doc_embeddings = doc_embeddings.reshape(-1, doc_embeddings.shape[0])
    emb_dim = doc_embeddings.shape[1]

    # Normalize document embeddings
    doc_norms = np.linalg.norm(doc_embeddings, axis=1, keepdims=True)
    doc_norms[doc_norms == 0] = 1.0
    doc_embeddings_norm = doc_embeddings / doc_norms

    # Use query embeddings when available
    q_embs = np.array(raw.get('query_embeddings', []), dtype='float32') if raw.get('query_embeddings') else None
    if q_embs is not None and q_embs.ndim == 1:
        q_embs = q_embs.reshape(-1, q_embs.shape[0])

    queries = dataset.get('queries', [])
    qids = raw.get('query_ids', [])

    print('Num docs:', len(doc_texts))
    print('Num queries:', len(queries))
    print('\nSample diagnostics for first', num_queries, 'queries (top_k=', top_k, ')')

    for i in range(min(num_queries, len(queries))):
        q = queries[i]
        qid = qids[i] if i < len(qids) else None
        gt = ground_truth.get(i, [])

        # Get query embedding (from stored embeddings if available)
        if q_embs is not None and i < q_embs.shape[0]:
            qvec = q_embs[i]
        else:
            # fallback random vector
            qvec = np.random.RandomState(seed=i).randn(emb_dim).astype('float32')

        # Normalize
        qvec = qvec.astype('float32')
        qnorm = np.linalg.norm(qvec)
        if qnorm == 0:
            qnorm = 1.0
        qvec_norm = qvec / qnorm

        # Compute dot products
        scores = doc_embeddings_norm.dot(qvec_norm)
        top_k_idx = np.argsort(scores)[-top_k:][::-1]
        top_k_scores = scores[top_k_idx]

        retrieved_indices = top_k_idx.tolist()
        retrieved_doc_ids = [str(dataset['doc_ids'][idx]) if 0 <= idx < len(dataset['doc_ids']) else 'NA' for idx in retrieved_indices]

        print('\n--- Query', i, 'qid=', qid, '---')
        print('Query text:', q)
        print('Ground-truth (mapped):', gt)
        print('Top retrieved indices:', retrieved_indices)
        print('Top retrieved doc_ids:', retrieved_doc_ids)
        print('Intersection (as strings):', set(gt) & set(retrieved_doc_ids), '->', 'match?', bool(set(gt) & set(retrieved_doc_ids)))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default=None)
    parser.add_argument('--k', type=int, default=10)
    parser.add_argument('--n', type=int, default=3)
    args = parser.parse_args()
    main(dataset_path=args.dataset, top_k=args.k, num_queries=args.n)
