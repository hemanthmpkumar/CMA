#!/usr/bin/env python3
"""Train JEPA on re-embedded dataset and save a checkpoint.

Usage:
  python scripts/train_jepa.py --dataset data/trec_covid_reembedded_full.pkl --out models/jepa_checkpoint.pth
"""
import argparse
import os
import pickle
import sys

# Ensure project root is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
from experiments.cma_pipeline import CMAPipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--out', type=str, default='models/jepa_checkpoint.pth')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()

    with open(args.dataset, 'rb') as f:
        data = pickle.load(f)

    q_embs = np.array(data.get('query_embeddings', []), dtype='float32')
    d_embs = np.array(data.get('doc_embeddings', []), dtype='float32')
    qids = data.get('query_ids', [])
    doc_ids = data.get('doc_ids', [])
    qrels = data.get('qrels', {})

    if q_embs.size == 0 or d_embs.size == 0:
        raise RuntimeError('Dataset must contain query_embeddings and doc_embeddings')

    emb_dim = q_embs.shape[1]

    pipeline = CMAPipeline(substrate_dim=emb_dim, query_dim=emb_dim, doc_dim=emb_dim)
    jepa = pipeline.jepa

    # Build training pairs from qrels (query_idx, doc_idx)
    docid_to_idx = {doc_id: idx for idx, doc_id in enumerate(doc_ids)}
    qid_to_idx = {qid: idx for idx, qid in enumerate(qids)}

    pairs = []
    for qid, rels in qrels.items():
        qidx = qid_to_idx.get(qid)
        if qidx is None:
            continue
        # rels may be dict or list
        if isinstance(rels, dict):
            for did, score in rels.items():
                if score > 0 and did in docid_to_idx:
                    pairs.append((qidx, docid_to_idx[did]))
        else:
            for entry in rels:
                try:
                    did = entry[0]
                    score = entry[1]
                except Exception:
                    continue
                if score > 0 and did in docid_to_idx:
                    pairs.append((qidx, docid_to_idx[did]))

    if not pairs:
        # Fall back: pair each query with a random doc
        rng = np.random.RandomState(0)
        for qi in range(len(q_embs)):
            pairs.append((qi, int(rng.randint(0, len(d_embs)))))

    print(f'Found {len(pairs)} training pairs; using {args.epochs} epochs, batch_size={args.batch_size}')

    # Use GPU if available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    jepa.to(device)

    # Optimizer and training stabilizers
    optimizer = torch.optim.AdamW(jepa.parameters(), lr=5e-5, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    grad_clip = 1.0

    for epoch in range(args.epochs):
        np.random.shuffle(pairs)
        epoch_loss = 0.0
        for i in range(0, len(pairs), args.batch_size):
            batch = pairs[i:i+args.batch_size]
            q_idx = [p[0] for p in batch]
            d_idx = [p[1] for p in batch]

            queries_tensor = torch.from_numpy(q_embs[q_idx]).to(device)
            docs_tensor = torch.from_numpy(d_embs[d_idx]).to(device)
            substrates = torch.stack([pipeline.substrate.substrate.to(device) for _ in range(len(batch))]).to(device)

            loss, loss_dict = jepa(substrates, queries_tensor, docs_tensor, lambda_reg=0.1)
            optimizer.zero_grad()
            loss.backward()
            # gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(jepa.parameters(), grad_clip)
            optimizer.step()
            # Update target encoder via EMA when shapes match; skip on mismatch
            try:
                jepa.update_target_encoder()
            except Exception:
                pass

            epoch_loss += float(loss.item())

        avg_loss = epoch_loss / max(1, int(len(pairs) / args.batch_size))
        scheduler.step()
        print(f'Epoch {epoch+1}/{args.epochs} - avg loss: {avg_loss:.4f} - lr: {scheduler.get_last_lr()[0]:.6e}')

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    jepa.save_checkpoint(args.out)
    print('Saved JEPA checkpoint to', args.out)


if __name__ == '__main__':
    main()
