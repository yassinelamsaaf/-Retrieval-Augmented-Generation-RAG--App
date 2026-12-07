from embeddings import get_embeddings

embeddings = get_embeddings()

vector = embeddings.embed_query(
    "Why does the Transformer use attention?"
)

print("Embedding successful!")
print("Vector dimensions:", len(vector))
print("First 5 values:", vector[:5])