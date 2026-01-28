"""
Download a BEIR dataset (e.g., trec-covid) and compute embeddings for corpus and queries.
Usage:
  pip install beir sentence-transformers
  python scripts/fetch_beir_and_embed.py --dataset trec-covid --out data/trec_covid_embedded.pkl
"""
import argparse
import os
import pickle
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True, help='BEIR dataset name (e.g., trec-covid)')
    parser.add_argument('--out', type=str, default='data/beir_embedded.pkl')
    parser.add_argument('--model', type=str, default='all-MiniLM-L6-v2')
    parser.add_argument('--batch-size', type=int, default=256, help='Batch size for encoding')
    parser.add_argument('--use-jepa-intent', action='store_true', help='Produce query intent embeddings via pipeline.jepa.predict_intent_embedding')
    args = parser.parse_args()

    try:
        from beir import util
        from beir.datasets.data_loader import GenericDataLoader
        from sentence_transformers import SentenceTransformer
    except Exception as e:
        print('Missing required packages. Run: pip install beir sentence-transformers')
        raise

    dataset_name = args.dataset
    out_dir = os.path.join('data', dataset_name)
    os.makedirs(out_dir, exist_ok=True)

    # Download BEIR dataset zip and extract
    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset_name}.zip"
    print('Downloading BEIR dataset from', url)
    util.download_and_unzip(url, out_dir)

    # Load dataset
    print('Loading dataset with GenericDataLoader...')
    data_path = os.path.join(out_dir, dataset_name)
    data_loader = GenericDataLoader(data_path)
    corpus, queries, qrels = data_loader.load(split="train") if os.path.exists(os.path.join(data_path, 'train')) else data_loader.load(split='test')

    # Prepare lists
    doc_ids = list(corpus.keys())
    docs = [corpus[d] for d in doc_ids]
    query_ids = list(queries.keys())
    qtexts = [queries[q] for q in query_ids]

    print(f'Loaded {len(docs)} documents and {len(qtexts)} queries')

    # Encode with batching to reduce peak memory
    model = SentenceTransformer(args.model)
    print('Encoding documents (batched)...')
    doc_embeddings = []
    for i in range(0, len(docs), args.batch_size):
        batch = docs[i:i+args.batch_size]
        emb = model.encode(batch, show_progress_bar=False, convert_to_numpy=True)
        doc_embeddings.append(emb)
    if doc_embeddings:
        doc_embeddings = np.vstack(doc_embeddings)
    else:
        doc_embeddings = np.zeros((len(docs), model.get_sentence_embedding_dimension()))

    print('Encoding queries (batched)...')
    query_embeddings = []
    for i in range(0, len(qtexts), args.batch_size):
        batch = qtexts[i:i+args.batch_size]
        emb = model.encode(batch, show_progress_bar=False, convert_to_numpy=True)
        query_embeddings.append(emb)
    if query_embeddings:
        query_embeddings = np.vstack(query_embeddings)
    else:
        query_embeddings = np.zeros((len(qtexts), model.get_sentence_embedding_dimension()))

    # Optionally run JEPA predictor to produce intent embeddings for queries
    if args.use_jepa_intent:
        try:
            from experiments.cma_pipeline import CMAPipeline
            print('Initializing CMAPipeline to compute JEPA intent embeddings (uses random substrate)...')
            pipeline = CMAPipeline(substrate_dim=query_embeddings.shape[1], query_dim=query_embeddings.shape[1], doc_dim=query_embeddings.shape[1])

            # Override pipeline encoders to use the same SentenceTransformer
            def encode_query_text(q_text):
                arr = model.encode([q_text], convert_to_numpy=True)
                return __import__('torch').from_numpy(arr[0]).float()

            pipeline.encode_query = encode_query_text

            intent_embs = []
            for i, q in enumerate(qtexts):
                q_tensor = pipeline.encode_query(q)
                substrate = pipeline.substrate.substrate
                intent = pipeline.jepa.predict_intent_embedding(substrate=substrate, query=q_tensor)
                intent_embs.append(intent.cpu().numpy())

            if intent_embs:
                query_embeddings = np.vstack(intent_embs)
                print('Replaced query embeddings with JEPA intent embeddings')
        except Exception as e:
            print('Could not compute JEPA intent embeddings:', e)

    out_data = {
        'name': dataset_name,
        'documents': docs,
        'doc_ids': doc_ids,
        'doc_embeddings': doc_embeddings.tolist(),
        'queries': qtexts,
        'query_ids': query_ids,
        'query_embeddings': query_embeddings.tolist(),
        'qrels': qrels
    }

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'wb') as f:
        pickle.dump(out_data, f)

    print('Saved embedded dataset to', args.out)


if __name__ == '__main__':
    main()
