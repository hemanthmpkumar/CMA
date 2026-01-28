#!/usr/bin/env python3
import pickle
import numpy as np
import os

IN = 'data/trec_covid_with_large_intents.pkl'
OUT = 'data/trec_covid_with_large_intents_normalized.pkl'

def l2_normalize_rows(a: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return a / norms

def main():
    with open(IN, 'rb') as f:
        data = pickle.load(f)

    q = np.array(data.get('query_embeddings', []), dtype='float32')
    if q.size == 0:
        raise RuntimeError('No query embeddings found in ' + IN)

    qn = l2_normalize_rows(q)
    data_out = dict(data)
    data_out['query_embeddings'] = qn.tolist()

    os.makedirs(os.path.dirname(OUT) or '.', exist_ok=True)
    with open(OUT, 'wb') as f:
        pickle.dump(data_out, f)

    print('Saved normalized intents to', OUT)

if __name__ == '__main__':
    main()
