import sys
import gc
from sentence_transformers import SentenceTransformer
from connect_db_embed import get_psql_session
from pull_db_content import search_embeddings, get_surrounding_sentences, flatten_and_deduplicate

def is_unique_to_window(existing_matches, current_match, group_window_size=5):
    for match in existing_matches:
        if match[3] != current_match[3]:
            continue
        if match[1] > current_match[1] + group_window_size or match[1] < current_match[1] - group_window_size:
            continue
        else:
            return False
    return True

def get_filtered_matches(search_results):
    unique_count = 0
    matches = []
    for result in search_results:
        if unique_count >= 5:
            break
        if is_unique_to_window(matches, result):
            unique_count += 1
        matches.append(result)
    return matches

def search_by_query(query, num_matches=5, group_window_size=5):
    session = get_psql_session()
    model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="cuda")
    query_embedding = model.encode("query: " + query)
    del model
    gc.collect()

    search_results = search_embeddings(query_embedding, session=session, limit=num_matches * (2*group_window_size + 1))
    filtered_matches = get_filtered_matches(search_results)

    file_names = [i[3] for i in filtered_matches]
    sentence_numbers = [i[1] for i in filtered_matches]

    return get_surrounding_sentences(
        file_names=file_names,
        sentence_numbers=sentence_numbers,
        group_window_size=group_window_size,
        session=session
    )

if __name__ == "__main__":
    query = "Tell me a treatment plan for a dog with acute vomiting."
    if len(sys.argv) > 1:
        query = sys.argv[1]

    context = search_by_query(query)
    flat_context = flatten_and_deduplicate(context)
    for chunk in flat_context:
        print(chunk, "\n")
