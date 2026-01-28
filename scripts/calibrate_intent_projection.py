#!/usr/bin/env python3
"""Calibrate JEPA intent projection by solving a ridge regression that maps
predicted intents to original query embeddings. Saves a new checkpoint with
the calibrated projection weights.
"""
import argparse
import os
import pickle
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.jepa_predictor import VL_JEPA


def fit_ridge(X, Y, lam=1e-3):
    # X: (n, d), Y: (n, d). Solve W that minimizes ||WX - Y||^2 + lam||W||^2
    # Using row-wise formulation: W = Y^T X (X^T X + lam I)^{-1}
    Xt = X.T
    A = X.T @ X
    d = A.shape[0]
    A_reg = A + lam * np.eye(d)
    Wt = Y.T @ X @ np.linalg.inv(A_reg)
    W = Wt.T
    return W


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out-checkpoint', required=True)
    parser.add_argument('--lam', type=float, default=1e-3)
    args = parser.parse_args()

    with open(args.dataset, 'rb') as f:
        data = pickle.load(f)

    q_embs = np.array(data.get('query_embeddings', []), dtype='float32')
    if q_embs.size == 0:
        raise RuntimeError('Dataset must contain query_embeddings')

    emb_dim = q_embs.shape[1]
    model = VL_JEPA(substrate_dim=emb_dim, query_dim=emb_dim, doc_dim=emb_dim)
    model.load_checkpoint(args.checkpoint)

    # compute raw predictor outputs (before projection)
    intents = []
    substrate = torch.zeros(emb_dim)
    for i in range(len(q_embs)):
        q_tensor = torch.from_numpy(q_embs[i]).float()
        with torch.no_grad():
            ctx = model.context_encoder(substrate, q_tensor)
            pred = model.predictor(ctx)
        intents.append(pred.cpu().numpy())
    X = np.vstack(intents)  # (n, d)
    Y = q_embs.astype('float32')

    # normalize rows of X to avoid numerical overflow during regression
    row_norms = np.linalg.norm(X, axis=1, keepdims=True)
    row_norms[row_norms == 0] = 1.0
    Xn = X / row_norms

    print('Fitting ridge regression on', X.shape[0], 'samples, dim', X.shape[1])
    W = fit_ridge(Xn, Y, lam=args.lam)

    # Update checkpoint projection weights and bias
    ckpt = torch.load(args.checkpoint, map_location='cpu')
    # create state dict for linear layer: weight shape (out, in)
    state = {}
    state['weight'] = torch.from_numpy(W.T.copy())
    state['bias'] = torch.zeros(emb_dim)

    ckpt['intent_projection_state_dict'] = state
    torch.save(ckpt, args.out_checkpoint)
    print('Saved calibrated checkpoint to', args.out_checkpoint)


if __name__ == '__main__':
    main()
