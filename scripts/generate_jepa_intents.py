#!/usr/bin/env python3
"""Generate JEPA intent embeddings for queries using a trained JEPA checkpoint.

Usage:
  python scripts/generate_jepa_intents.py --dataset data/trec_covid_reembedded_full.pkl --checkpoint models/jepa_checkpoint.pth --out data/trec_covid_reembedded_full_with_intents.pkl
"""
import argparse
import os
import pickle
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
from experiments.cma_pipeline import CMAPipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--out', type=str, required=True)
    args = parser.parse_args()

    with open(args.dataset, 'rb') as f:
        data = pickle.load(f)

    q_embs = np.array(data.get('query_embeddings', []), dtype='float32')
    if q_embs.size == 0:
        raise RuntimeError('Dataset must contain query_embeddings')

    emb_dim = q_embs.shape[1]
    pipeline = CMAPipeline(substrate_dim=emb_dim, query_dim=emb_dim, doc_dim=emb_dim)

    # Load checkpoint
    pipeline.jepa.load_checkpoint(args.checkpoint)

    intents = []
    for i in range(len(q_embs)):
        q_tensor = torch.from_numpy(q_embs[i]).float()
        substrate = pipeline.substrate.substrate
        intent = pipeline.jepa.predict_intent_embedding(substrate=substrate, query=q_tensor)
        intents.append(intent.cpu().numpy())

    data_out = dict(data)
    data_out['query_embeddings'] = np.vstack(intents).tolist()

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'wb') as f:
        pickle.dump(data_out, f)

    print('Saved dataset with JEPA intent embeddings to', args.out)


if __name__ == '__main__':
    main()
