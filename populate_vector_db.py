import gc
import json
import torch
import os

from sentence_transformers import SentenceTransformer
from nltk.tokenize import sent_tokenize

from connect_db_embed import get_psql_session, insert_embeddings


def make_chunks(sentences, chunk_size=8, overlap=2):
    chunks = []
    for i in range(0, len(sentences), chunk_size - overlap):
        chunk = " ".join(sentences[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks

def populate_vector_database(folder_path='articles'):

    # Check if the directory exists, if not create it
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

    session = get_psql_session()
    model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="cuda")

    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)

        print("Trying: {}".format(file_path))

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                doc = json.load(f)

            sentences = []
            for item in doc["content"]["texts"]:
                if item.get("text"):
                    sentences.extend(sent_tokenize(item["text"]))

            chunks = make_chunks(sentences)
            passages = [f"passage: {chunk}" for chunk in chunks]
            embeddings = model.encode(passages, show_progress_bar=True, batch_size=1)

            insert_embeddings(embeddings, filename, chunks, session)

            del embeddings
            torch.cuda.empty_cache()
            print(f"Successfully embedded: {filename}")

        except Exception as e:
            print(f"Error processing {filename}: {str(e)}")
            torch.cuda.empty_cache()
            gc.collect()
            continue

    return

if __name__=='__main__':
    populate_vector_database()
