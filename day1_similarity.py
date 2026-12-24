import numpy as np
from sentence_transformers import SentenceTransformer

sentences = [
    "Customers can request a refund within 30 days of purchase.",
    "Our office is closed on public holidays.",
    "To reset your password, click 'Forgot password' on the login page.",
    "Employees get 20 days of paid annual leave.",
    "Shipping usually takes 3 to 5 business days.",
]


question = "How do I get my money back?"

model = SentenceTransformer("all-MiniLM-L6-v2")

sent_vecs = model.encode(sentences, normalize_embeddings=True)
q_vec = model.encode(question, normalize_embeddings=True)


# vectors are normalized, so dot product = cosine similarity
scores = sent_vecs @ q_vec

print("Scores:", scores)

print(f"Question: {question}\n")
for i in np.argsort(-scores):
    print(f"{scores[i]:.3f}  {sentences[i]}")


# --- keyword baseline for comparison ---
q_words = set(question.lower().replace("?", "").split())
print("\nKeyword overlap:")
for s in sentences:
    overlap = q_words & set(s.lower().replace(".", "").split())
    print(f"{len(overlap)} shared words -> {s}")