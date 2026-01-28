#!/usr/bin/env python3
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import pickle, numpy as np, torch
from models.jepa_predictor import VL_JEPA

data = pickle.load(open('data/trec_covid_with_large_intents.pkl','rb'))
q_embs = np.array(data['query_embeddings'], dtype='float32')
d_embs = np.array(data['doc_embeddings'], dtype='float32')
qids = data.get('query_ids', [])
doc_ids = data.get('doc_ids', [])
qrels = data.get('qrels', {})

model = VL_JEPA(substrate_dim=q_embs.shape[1], query_dim=q_embs.shape[1], doc_dim=q_embs.shape[1])
model.load_checkpoint('models/jepa_checkpoint_large.pth')
dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
print('device', dev)
model.to(dev)

# pick a few qrels examples
pairs = []
for qid, rels in qrels.items():
    if isinstance(rels, dict):
        for did,score in rels.items():
            if score>0 and did in doc_ids:
                pairs.append((qids.index(qid), doc_ids.index(did)))
    if len(pairs) >= 4:
        break

q_idx = [p[0] for p in pairs]
d_idx = [p[1] for p in pairs]
queries = torch.from_numpy(q_embs[q_idx]).to(dev)
docs = torch.from_numpy(d_embs[d_idx]).to(dev)
substrate = torch.zeros(q_embs.shape[1]).to(dev)
substrates = torch.stack([substrate for _ in range(len(pairs))])

with torch.no_grad():
    loss, loss_dict = model(substrates, queries, docs, lambda_reg=0.0)

print('loss', loss.item())
for k in ['context_rep','predicted_rep','target_rep']:
    v = loss_dict[k]
    print(k, 'shape', v.shape, 'nan?', torch.isnan(v).any().item(), 'inf?', torch.isinf(v).any().item(), 'min', float(v.min()), 'max', float(v.max()))
