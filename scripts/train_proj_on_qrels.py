#!/usr/bin/env python3
"""Train JEPA projection to map predictor outputs to the (average) embedding
of ground-truth documents for each query (when qrels available).
"""
import argparse
import os
import pickle
import sys
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.jepa_predictor import VL_JEPA


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out-checkpoint', required=True)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()

    with open(args.dataset, 'rb') as f:
        data = pickle.load(f)

    q_embs = np.array(data.get('query_embeddings', []), dtype='float32')
    doc_embs = np.array(data.get('doc_embeddings', []), dtype='float32')
    doc_ids = data.get('doc_ids', [])
    qrels = data.get('qrels', {})

    emb_dim = q_embs.shape[1]
    model = VL_JEPA(substrate_dim=emb_dim, query_dim=emb_dim, doc_dim=emb_dim)
    model.load_checkpoint(args.checkpoint)

    X_list = []
    Y_list = []
    substrate = torch.zeros(emb_dim)

    for qi, q in enumerate(data.get('query_ids', [])):
        items = qrels.get(q, {})
        if not items:
            continue
        # items may be dict docid->score
        rel_doc_ids = list(items.keys())
        rel_indices = [doc_ids.index(d) for d in rel_doc_ids if d in doc_ids]
        if not rel_indices:
            continue
        # average doc embeddings
        target = doc_embs[rel_indices].mean(axis=0)

        q_tensor = torch.from_numpy(q_embs[qi]).float()
        with torch.no_grad():
            ctx = model.context_encoder(substrate, q_tensor)
            pred = model.predictor(ctx)
        X_list.append(pred.cpu().numpy())
        Y_list.append(target.astype('float32'))

    if not X_list:
        raise RuntimeError('No qrels-mapped queries found to train on')

    X = torch.from_numpy(np.vstack(X_list)).float()
    Y = torch.from_numpy(np.vstack(Y_list)).float()

    proj = model.intent_projection
    proj.train()
    opt = torch.optim.AdamW(proj.parameters(), lr=args.lr, weight_decay=1e-5)
    loss_fn = nn.MSELoss()

    n = X.size(0)
    batch_size = min(args.batch_size, n)
    for epoch in range(args.epochs):
        perm = torch.randperm(n)
        total_loss = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i+batch_size]
            xb = X[idx]
            yb = Y[idx]
            out = proj(xb)
            loss = loss_fn(out, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item() * xb.size(0)
        avg = total_loss / n
        if (epoch+1) % 50 == 0 or epoch == 0:
            print(f'Epoch {epoch+1}/{args.epochs}, MSE: {avg:.6f}')

    ckpt = torch.load(args.checkpoint, map_location='cpu')
    ckpt['intent_projection_state_dict'] = proj.state_dict()
    torch.save(ckpt, args.out_checkpoint)
    print('Saved trained checkpoint to', args.out_checkpoint)


if __name__ == '__main__':
    main()
