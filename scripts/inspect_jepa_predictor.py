#!/usr/bin/env python3
"""Inspect JEPA predictor outputs and compute statistics.

Outputs a CSV with per-query: query_id, intent_norm, cos_with_orig_q, top10_min_sim, gt_rank
"""
import argparse
import os
import pickle
import csv
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import torch

from models.jepa_predictor import VL_JEPA


def l2_norm_rows(m: np.ndarray) -> np.ndarray:
    nm = np.linalg.norm(m, axis=1, keepdims=True)
    nm[nm == 0] = 1.0
    return m / nm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', default='results/inspect_jepa_predictor.csv')
    args = parser.parse_args()

    with open(args.dataset, 'rb') as f:
        data = pickle.load(f)

    q_embs = np.array(data.get('query_embeddings', []), dtype='float32')
    doc_embs = np.array(data.get('doc_embeddings', []), dtype='float32')
    qids = data.get('query_ids', None)
    doc_ids = data.get('doc_ids', None)
    qrels = data.get('qrels', {})

    if q_embs.size == 0:
        raise RuntimeError('Dataset must contain query_embeddings')
    if doc_embs.size == 0:
        raise RuntimeError('Dataset must contain doc_embeddings')

    emb_dim = q_embs.shape[1]
    # Instantiate JEPA with matching dims
    jepa = VL_JEPA(substrate_dim=emb_dim, query_dim=emb_dim, doc_dim=emb_dim)
    jepa.load_checkpoint(args.checkpoint)

    # Use zero substrate as earlier generation did
    substrate = torch.zeros(emb_dim)

    intents = []
    for i in range(len(q_embs)):
        q_tensor = torch.from_numpy(q_embs[i]).float()
        with torch.no_grad():
            intent = jepa.predict_intent_embedding(substrate=substrate, query=q_tensor)
        intents.append(intent.cpu().numpy())

    intents = np.vstack(intents)

    # Compute norms and cosine vs original queries
    intent_norms = np.linalg.norm(intents, axis=1)
    q_norms = np.linalg.norm(q_embs, axis=1)
    I = l2_norm_rows(intents)
    Q = l2_norm_rows(q_embs)
    cos_q = (I * Q).sum(axis=1)

    # Normalize doc embeddings for cosine sim
    D = l2_norm_rows(doc_embs)

    rows = []
    for i in range(len(q_embs)):
        sims = (I[i:i+1] @ D.T).ravel()  # cosine sims
        # top10 min similarity
        top10_idx = np.argpartition(-sims, 10)[:10]
        top10_min = sims[top10_idx].min() if top10_idx.size>0 else float('nan')

        # compute GT rank: for any relevant doc id, find its rank among all docs
        qid = qids[i] if qids is not None else str(i)
        relevant = qrels.get(qid, {})
        gt_rank = -1
        if relevant:
            # qrels may be dict of docid->score
            rel_doc_ids = list(relevant.keys())
            # map rel_doc_ids to indices in doc_ids
            rel_indices = [doc_ids.index(d) for d in rel_doc_ids if d in doc_ids]
            if rel_indices:
                # rank is 1-based position of best relevant doc
                # higher sim => better rank
                # compute rank of best relevant
                best_rel_sim = sims[rel_indices].max()
                # rank = 1 + number of docs with sim > best_rel_sim
                gt_rank = int(1 + np.sum(sims > best_rel_sim))
        rows.append({
            'query_idx': i,
            'query_id': qid,
            'intent_norm': float(intent_norms[i]),
            'orig_q_norm': float(q_norms[i]),
            'cos_with_orig_q': float(cos_q[i]),
            'top10_min_sim': float(top10_min),
            'gt_rank': gt_rank
        })

    # Summary
    import statistics
    print('Intent norms: mean={:.4f}, median={:.4f}'.format(np.mean(intent_norms), np.median(intent_norms)))
    print('Cos(intent,orig_q): mean={:.4f}, median={:.4f}'.format(np.mean(cos_q), np.median(cos_q)))
    gt_ranks = [r['gt_rank'] for r in rows if r['gt_rank'] and r['gt_rank']>0]
    if gt_ranks:
        print('GT rank percentiles: 25%={}, 50%={}, 75%={}, mean={:.1f}'.format(
            int(np.percentile(gt_ranks,25)),
            int(np.percentile(gt_ranks,50)),
            int(np.percentile(gt_ranks,75)),
            float(np.mean(gt_ranks))
        ))
    else:
        print('No GT ranks computed (no qrels mapping found)')

    # Save CSV
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w', newline='') as csvfile:
        fieldnames = ['query_idx','query_id','intent_norm','orig_q_norm','cos_with_orig_q','top10_min_sim','gt_rank']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print('Saved', args.out)


if __name__ == '__main__':
    main()
