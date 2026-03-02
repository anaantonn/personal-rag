from sqlalchemy import create_engine, Column, Integer, String
from sqlalchemy.orm import sessionmaker, declarative_base
from pgvector.sqlalchemy import Vector

Base = declarative_base()

# Connect to PostgreSQL
def get_psql_session():
    engine = create_engine(
        'postgresql://postgres:postgres@localhost/mv_books_embeddings'
        )
    Base.metadata.create_all(engine)

    # Create a session
    Session = sessionmaker(bind=engine)
    return Session()

class TextEmbedding(Base):
    __tablename__ = 'mv_books_embeddings'
    id = Column(Integer, primary_key=True, autoincrement=True)
    embedding = Column(Vector)
    content = Column(String)
    file_name = Column(String)
    sentence_number = Column(Integer)

    def __str__(self):
        return self.content + " " + str(self.id)

def insert_embeddings(embeddings, filenames, chunks, session):
    for i, (embedding, content) in enumerate(zip(embeddings, chunks)):
        new_embedding = TextEmbedding(
            embedding=embedding,
            content=content,
            file_name=filenames,
            sentence_number=i+1
            )
        session.add(new_embedding)
    session.commit()
