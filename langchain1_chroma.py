#!pip3 install langchain-text-splitters chromadb langchain-chroma langchain-openai matplotlib scikit-learn




from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma # this is vector db 
from langchain_openai import OpenAIEmbeddings
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.decomposition import PCA
import numpy as np
from dotenv import load_dotenv
load_dotenv(override=True)
import os
print("loading the pdf.....")
loader = PyPDFLoader("AI_TrainingPLan.pdf")
docs = loader.load()
# till here we are only reading the document and creating document objects
print(f"  Pages loaded     : {len(docs)}")
print(f"  First page meta  : {docs[0].metadata}")
print(f"  Sample content   : {docs[0].page_content[:200]}...") # extract 1st 200 characters only
print("----Chunking Documents------")

text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap = 40)

chunks = text_splitter.split_documents(docs)

print("Total chunks created...", {len(chunks)})
print("Sample of page content: ", {chunks[0].page_content[:300]})

print("Printing Sample chunks")

print(chunks[0])
print("===================")
print(chunks[1])
print("===================")
print(chunks[2])
print("===================")
print("-------Embedding Model----------")

embedding_model = OpenAIEmbeddings(model ="text-embedding-3-large")




print(f"Embedding {len(chunks)} ....")

vectorstore = Chroma.from_documents(
    documents = chunks,
    embedding=embedding_model,
    persist_directory="./chroma_db",
    collection_name = "ai_training_plan"
)

print("Total chunks stored in vectorstore.....\n")
total_stored = vectorstore._collection.count()
print(f"total vectors stored in Chroma DB : {total_stored}")


# fetch everything from chroma collection
collection_data = vectorstore._collection.get(include=["embeddings", "documents", "metadatas"])

ids        = collection_data["ids"]
embeddings = collection_data["embeddings"]
documents  = collection_data["documents"]
metadatas  = collection_data["metadatas"]

print(f"  Total IDs retrieved : {len(ids)}\n")
# show first 5 in detail
for i in range(min(5, len(ids))):
    print(f"  ── Chunk {i} ──────────────────────────────────")
    print(f"  ID         : {ids[i]}")
    print(f"  Metadata   : {metadatas[i]}")
    print(f"  Content    : {documents[i][:120]}...")
    print(f"  Vector     : [{embeddings[i][0]:.6f}, {embeddings[i][1]:.6f}, "
          f"{embeddings[i][2]:.6f}, ... ] ")
    print()

    # ── 6. RETRIEVER ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 6 : QUERYING THE VECTORSTORE")
print("="*60)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
query = "What is the AI training plan?"
print(f"  Query : '{query}'")
print(f"  What happens : query → embed → cosine similarity → top 5 chunks\n")

relevant_chunks = retriever.invoke(query)

for i, chunk in enumerate(relevant_chunks):
    print(f"  ── Retrieved Chunk {i+1} ──")
    print(f"  page_content : {chunk.page_content[:200]}")
    print(f"  metadata     : {chunk.metadata}")
    print()


# ── 7. VISUALIZE VECTORS ─────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 7 : VISUALIZING VECTORS (PCA → 2D)")
print("="*60)

print("  PCA reduces them to 2D while preserving relative distances\n")

vectors_np = np.array(embeddings)
pages      = [m.get("page", 0) for m in metadatas]
unique_pages = sorted(set(pages))

# PCA reduction
pca        = PCA(n_components=2, random_state=42)
vectors_2d = pca.fit_transform(vectors_np)

print(f"  Original shape  : {vectors_np.shape}")
print(f"  Reduced shape   : {vectors_2d.shape}")
print(f"  Variance kept   : {sum(pca.explained_variance_ratio_)*100:.2f}%")
# Plot
fig, axes = plt.subplots(1, 2, figsize=(18, 7))
fig.patch.set_facecolor('#0f0f0f')

for ax in axes:
    ax.set_facecolor('#1a1a2e')
    ax.tick_params(colors='white')
    ax.xaxis.label.set_color('white')
    ax.yaxis.label.set_color('white')
    ax.title.set_color('white')
    for spine in ax.spines.values():
        spine.set_edgecolor('#444')

# ── Plot 1 : all chunks colored by page ──
colors     = cm.plasma(np.linspace(0, 1, len(unique_pages)))
page_color = {p: colors[i] for i, p in enumerate(unique_pages)}
chunk_colors = [page_color[p] for p in pages]

scatter = axes[0].scatter(
    vectors_2d[:, 0], vectors_2d[:, 1],
    c=chunk_colors, alpha=0.75, s=40, edgecolors='none'
)
axes[0].set_title("All Chunk Vectors (colored by PDF page)", fontsize=13, pad=12)
axes[0].set_xlabel("PCA Component 1")
axes[0].set_ylabel("PCA Component 2")

# legend for pages
for p in unique_pages[:10]:  # cap legend at 10 pages
    axes[0].scatter([], [], color=page_color[p], label=f"Page {p+1}", s=30)
axes[0].legend(fontsize=7, facecolor='#1a1a2e', labelcolor='white',
               loc='upper right', framealpha=0.6)

# ── Plot 2 : highlight retrieved chunks ──
query_embedding = embedding_model.embed_query(query)
query_2d        = pca.transform([query_embedding])
retrieved_content = set(c.page_content for c in relevant_chunks)
retrieved_mask    = np.array([doc in retrieved_content for doc in documents])

axes[1].scatter(vectors_2d[~retrieved_mask, 0], vectors_2d[~retrieved_mask, 1],
                color='#4a4a6a', alpha=0.4, s=30, label='All chunks')
axes[1].scatter(vectors_2d[retrieved_mask, 0], vectors_2d[retrieved_mask, 1],
                color='#ff6b6b', alpha=1.0, s=80, edgecolors='white',
                linewidths=0.5, label='Retrieved chunks (top 5)', zorder=5)
axes[1].scatter(query_2d[0, 0], query_2d[0, 1],
                color='#ffd700', s=200, marker='*',
                edgecolors='white', linewidths=0.8,
                label='Query vector', zorder=6)
axes[1].set_title("Query vs Retrieved Chunks in Vector Space", fontsize=13, pad=12)
axes[1].set_xlabel("PCA Component 1")
axes[1].set_ylabel("PCA Component 2")
axes[1].legend(fontsize=9, facecolor='#1a1a2e', labelcolor='white', framealpha=0.6)

plt.suptitle("ChromaDB Vector Space — text-embedding-3-small (1536 dims → PCA 2D)",
             fontsize=14, color='white', y=1.01)
plt.tight_layout()
plt.savefig("vector_visualization.png", dpi=150, bbox_inches='tight',
            facecolor='#0f0f0f')
plt.show()
print("\n  Plot saved → vector_visualization.png")