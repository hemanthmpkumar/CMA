"""
Re-embed subset of BEIR dataset with sentence-transformers and compute retrieval metrics.
Usage: python scripts/reembed_and_eval.py --input data/trec_covid_embedded.pkl --max-docs 5000
"""
import argparse
import pickle
import sys, os
# Ensure project root on sys.path for package imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import random
import numpy as np
from sentence_transformers import SentenceTransformer
from metrics.evaluation import ndcg_at_k


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, default='data/trec_covid_embedded.pkl')
    parser.add_argument('--max-docs', type=int, default=5000)
    args = parser.parse_args()

    p = pickle.load(open(args.input, 'rb'))
    doc_ids = p['doc_ids']
    docs = p['documents']
    qrels = p.get('qrels', {})
    queries = p['queries']
    query_ids = p.get('query_ids', [str(i+1) for i in range(len(queries))])

    old_idx = {d: i for i, d in enumerate(doc_ids)}

    # select relevant docs, then random negatives up to max_docs
    selected = []
    for qk, items in qrels.items():
        # items may be dict
        try:
            if isinstance(items, dict):
                iterator = items.items()
            else:
                iterator = items
            for did, sc in iterator:
                if sc > 0 and did in old_idx:
                    selected.append(did)
        except Exception:
            continue
    # preserve order and uniq
    selected = list(dict.fromkeys(selected))

    remaining = [d for d in doc_ids if d not in set(selected)]
    random.seed(0)
    if len(selected) < args.max_docs:
        add_n = min(args.max_docs - len(selected), len(remaining))
        selected.extend(random.sample(remaining, add_n))
    if len(selected) > args.max_docs:
        selected = selected[: args.max_docs]

    subset_indices = [old_idx[d] for d in selected]
    subset_docs = [docs[i] for i in subset_indices]

    print(f"Subset size: {len(subset_docs)} docs; {len(queries)} queries")

    model = SentenceTransformer('all-MiniLM-L6-v2')
    print('Encoding documents...')
    doc_embs = model.encode(subset_docs, show_progress_bar=True, convert_to_numpy=True, batch_size=64)
    print('Encoding queries...')
    query_embs = model.encode(queries, show_progress_bar=True, convert_to_numpy=True, batch_size=32)

    # Normalize
    from numpy.linalg import norm
    doc_embs = doc_embs.astype('float32')
    doc_embs /= (norm(doc_embs, axis=1, keepdims=True) + 1e-12)
    query_embs = query_embs.astype('float32')
    query_embs /= (norm(query_embs, axis=1, keepdims=True) + 1e-12)

    # Build qrel map
    qrel_map = {}
    for qk, items in qrels.items():
        if isinstance(items, dict):
            rels = set([str(did) for did, sc in items.items() if sc > 0])
        else:
            rels = set([str(did) for did, sc in items if sc > 0])
        qrel_map[str(qk)] = rels

    # Compute retrieval metrics
    ndcgs = []
    rrs = []
    recalls = []
    hit_count = 0
    for i in range(len(query_embs)):
        sims = doc_embs @ query_embs[i]
        topk_idx = np.argsort(sims)[-10:][::-1]
        retrieved_ids = [selected[j] for j in topk_idx]
        qid = str(query_ids[i])
        relevant = qrel_map.get(qid, set())
        rel_list = [1 if d in relevant else 0 for d in retrieved_ids]
        ndcgs.append(ndcg_at_k(rel_list, k=10))
        rr = 0.0
        for rank, r in enumerate(rel_list, start=1):
            if r:
                rr = 1.0 / rank
                break
        rrs.append(rr)
        if len(relevant) > 0:
            recalls.append(sum(rel_list) / len(relevant))
        if any(rel_list):
            hit_count += 1

    import numpy as _np
    print('num_queries:', len(query_embs))
    print('queries with any hit:', hit_count)
    print('avg nDCG@10:', float(_np.mean(ndcgs)))
    print('avg MRR:', float(_np.mean(rrs)))
    print('avg Recall@100 (approx):', float(_np.mean(recalls)) if recalls else 0.0)

    out = {
        'documents': subset_docs,
        'doc_ids': selected,
        'doc_embeddings': doc_embs.tolist(),
        'queries': queries,
        'query_ids': query_ids,
        'query_embeddings': query_embs.tolist(),
        'qrels': qrels,
    }
    with open('data/trec_covid_reembedded_subset.pkl', 'wb') as f:
        pickle.dump(out, f)
    print('Saved re-embedded subset to data/trec_covid_reembedded_subset.pkl')


if __name__ == '__main__':
    main()
