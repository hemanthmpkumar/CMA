"""
Download a standard IR dataset and compute embeddings using sentence-transformers.

Usage examples:
  python scripts/download_and_embed.py --name trec_covid --split train --model all-MiniLM-L6-v2 --out data/trec_covid_embedded.pkl

Supported datasets: trec_covid (via HuggingFace `trec_covid`), ms_marco (subset), or provide a custom HF dataset name.

This script requires internet and may need `pip install datasets sentence-transformers`.
"""
import argparse
import os
import pickle


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', type=str, required=True, help='HuggingFace dataset name (e.g., trec_covid)')
    parser.add_argument('--split', type=str, default='train', help='Dataset split to use')
    parser.add_argument('--model', type=str, default='all-MiniLM-L6-v2', help='Sentence-Transformers model')
    parser.add_argument('--out', type=str, default='data/embedded_dataset.pkl', help='Output pickle path')
    args = parser.parse_args()

    try:
        from datasets import load_dataset
        from sentence_transformers import SentenceTransformer
    except Exception as e:
        print('Missing required packages. Please run:')
        print('  pip install datasets sentence-transformers')
        raise

    print(f"Loading dataset {args.name} split={args.split}...")
    ds = load_dataset(args.name, split=args.split)

    # Heuristics to extract queries and documents
    queries = []
    docs = []
    if 'query' in ds.column_names and 'context' in ds.column_names:
        for item in ds:
            queries.append(item['query'])
            docs.append(item['context'])
    elif 'query' in ds.column_names and 'passage' in ds.column_names:
        for item in ds:
            queries.append(item['query'])
            docs.append(item['passage'])
    elif 'text' in ds.column_names:
        # treat as document collection
        for item in ds:
            docs.append(item['text'])
    else:
        # Fallback: convert each example to text
        for item in ds:
            docs.append(str(item))

    # Use model to encode documents and optionally queries
    print('Loading encoder model:', args.model)
    model = SentenceTransformer(args.model)

    print('Encoding documents...')
    doc_embeddings = model.encode(docs, show_progress_bar=True, convert_to_numpy=True)

    q_embeddings = None
    if queries:
        print('Encoding queries...')
        q_embeddings = model.encode(queries, show_progress_bar=True, convert_to_numpy=True)

    out_data = {
        'name': args.name,
        'queries': queries,
        'documents': docs,
        'doc_embeddings': doc_embeddings.tolist(),
        'query_embeddings': q_embeddings.tolist() if q_embeddings is not None else []
    }

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'wb') as f:
        pickle.dump(out_data, f)

    print('Saved embedded dataset to', args.out)


if __name__ == '__main__':
    main()
