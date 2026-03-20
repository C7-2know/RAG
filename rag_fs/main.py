from pypdf import PdfReader

def load_pdf(file_path):
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text()+"\n"
    return text

text = load_pdf("ai.pdf")

def chunk_text(text, chunk_size=500, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks
chunks = chunk_text(text)


from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(chunks)

# #  Qdrant  vector DB
from qdrant_client import QdrantClient

client = QdrantClient("localhost", port=6333)


# # Create a collection
from qdrant_client.models import Distance, VectorParams

client.create_collection(
    collection_name="book_collection",
    vectors_config=VectorParams(size=384, distance=Distance.COSINE)
)
# Insert data into the collection
from qdrant_client.models import PointStruct

points = []
for i, (chunk, vector) in enumerate(zip(chunks, embeddings)):
    points.append(PointStruct(
        id=i,
        vector=vector.tolist(),
        payload={"text": chunk}
    ))

client.upsert(
    collection_name="book_collection",
    points=points
)

def search(query):
    query_vec = model.encode(query)
    results = client.query_points(
        collection_name="book_collection",
        query=query_vec.tolist(),
        limit=5
    ).points
    return results

results = search("What is the main idea of the book?")

