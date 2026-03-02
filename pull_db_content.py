from sqlalchemy import asc

from connect_db_embed import TextEmbedding


# Finding the content from our database which is most similar to the query
def search_embeddings(query_embedding, session, limit=5):
    distance = TextEmbedding.embedding.cosine_distance(query_embedding).label("distance")
    return session.query(
        TextEmbedding.id,
        TextEmbedding.sentence_number,
        TextEmbedding.content,
        TextEmbedding.file_name,
        distance
    ).order_by(asc(distance)).limit(limit).all()

def get_surrounding_sentences(file_names, sentence_numbers, group_window_size, session):
    surrounding_sentences = []
    for sentence_number, file_name in zip(sentence_numbers, file_names):
        surrounding = session.query(
            TextEmbedding.id,
            TextEmbedding.sentence_number,
            TextEmbedding.content,
            TextEmbedding.file_name
        ).filter(
            TextEmbedding.sentence_number >= sentence_number - group_window_size,
            TextEmbedding.sentence_number <= sentence_number + group_window_size,
            TextEmbedding.file_name == file_name
        ).order_by(TextEmbedding.sentence_number).all()
        surrounding_sentences.append(surrounding)

    return surrounding_sentences

def flatten_and_deduplicate(surrounding_sentences):
    seen = set()
    chunks = []
    for group in surrounding_sentences:
        for row in group:
            if row.id not in seen:
                seen.add(row.id)
                chunks.append(row.content)
    return chunks
