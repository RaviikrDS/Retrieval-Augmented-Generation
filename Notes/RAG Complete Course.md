# 📘 Technical Notes

**Source:** https://www.youtube.com/watch?v=o126p1QN_RI&t=667s  
**Language:** English  
**Generated On:** 2026-01-19

---

### Video Summary
This crash course provides a comprehensive, hands-on introduction to Retrieval Augmented Generation (RAG). It covers the entire RAG pipeline from data ingestion, parsing, chunking, and embedding generation to vector store implementation and query retrieval. The course progresses from basic conceptual understanding and simple implementations to advanced modular coding, demonstrating how to build robust RAG applications for real-world use cases, leveraging tools like LangChain, Groq, and open-source embedding models.

### Key Concepts
*   **Retrieval Augmented Generation (RAG):** An optimization process for Large Language Models (LLMs) that references an authoritative knowledge base outside its training data before generating a response.
*   **Large Language Models (LLMs):** Models trained on vast datasets, prone to hallucination and lacking up-to-date or proprietary domain-specific knowledge.
*   **Hallucination:** LLMs generating plausible but incorrect or fabricated information when they lack specific knowledge.
*   **Fine-tuning:** An expensive and tedious process of retraining an LLM on custom data to adapt its behavior. RAG provides a cost-effective alternative.
*   **Data Injection Pipeline:** The process of preparing external data for RAG, involving data parsing, chunking, embedding, and storage in a vector database.
*   **Retrieval Pipeline:** The process of using a user query to retrieve relevant context from a vector database, augment it with a prompt, and feed it to an LLM for generation.
*   **Document Structure (LangChain `Document`):** A data structure with `page_content` (actual text) and `metadata` (additional file information like source, page numbers, author).
*   **Document Loaders:** LangChain utilities (`TextLoader`, `PyPDFLoader`, `PyMuPDFLoader`, `DirectoryLoader`) to read various file formats and convert them into `Document` objects.
*   **Chunking:** Dividing large documents into smaller, manageable pieces (chunks) to fit within LLM context windows and improve retrieval accuracy.
*   **`RecursiveCharacterTextSplitter`:** A LangChain `TextSplitter` that recursively splits text based on various delimiters to create chunks.
*   **Embeddings:** Numerical representations (vectors) of text, enabling semantic similarity search.
*   **Embedding Models:** Models (e.g., `all-MiniLM-L6-v2` from Hugging Face, Google Gemini, OpenAI embeddings) that convert text into vector embeddings.
*   **Vector Database/Store (ChromaDB, FAISS):** Databases designed to store and efficiently query vector embeddings using similarity search algorithms (e.g., cosine similarity).
*   **`SentenceTransformer`:** A Python library for state-of-the-art sentence, text, and image embeddings.
*   **`ChromaDB`:** An open-source vector database used for local persistence.
*   **`FAISS` (Facebook AI Similarity Search):** A library for efficient similarity search and clustering of dense vectors.
*   **`RagRetriever`:** A component that takes a user query, converts it to an embedding, performs a similarity search in the vector store, and returns relevant context.
*   **Augmentation:** Combining the retrieved context with a user query and a system prompt to guide the LLM's response.
*   **Generation:** The LLM producing a coherent and relevant output based on the augmented prompt.
*   **Groq LLM:** A fast, high-performance LLM (e.g., `llama2-70b-4096`, `mixtral-8x7b-32768`) used for generation via its API.
*   **`langchain-grok`:** LangChain integration for Groq LLMs.
*   **Modular Coding:** Structuring the RAG pipeline into separate, reusable components (e.g., data loader, embedding, vector store, search) for better organization and maintainability.

---

### Topic by Topic Analysis

#### 1. Introduction to Retrieval Augmented Generation (RAG)

The video introduces RAG as a technique to optimize the output of Large Language Models (LLMs).
RAG works by allowing an LLM to reference an authoritative knowledge base *outside* its original training data before generating a response. This addresses several limitations of traditional LLM usage.

**Drawbacks of Traditional LLM Usage:**
*   **Hallucination:** LLMs, when asked questions about events or data beyond their training cutoff date or unknown domains, tend to "hallucinate" – generating made-up, yet seemingly plausible, answers to avoid appearing uninformed.
    *   *Example:* An LLM trained until August 1st won't know about events between August 1st and August 31st and might hallucinate if asked about them.
*   **Lack of Domain-Specific/Proprietary Knowledge:** LLMs are trained on public data. They lack access to internal company policies (HR, finance), private documents, or real-time information.
*   **Costly Fine-tuning:** While fine-tuning an LLM on custom data is a solution, it's a very expensive and tedious process due to the billions of parameters in LLMs and the frequent updates in proprietary data. RAG offers a cost-effective alternative.

**How RAG Addresses These Issues:**
RAG enables LLMs to access and utilize external, up-to-date, or proprietary knowledge bases without retraining the model. This leads to more relevant, accurate, and useful outputs.

#### 2. RAG Pipeline Overview

The RAG process involves two primary pipelines:

##### a. Data Injection Pipeline (Offline Process)
This pipeline prepares the external knowledge base.

```mermaid
graph TD
    A[Data (PDF, HTML, Excel, DB, Unstructured)] --> B{Data Parsing}
    B --> C{Chunking}
    C --> D[Embedding Models (Text to Vectors)]
    D --> E[Vector Store / Vector DB] --> Knowledge Base
```

**Steps:**
1.  **Data:** Gather raw data from various sources (PDFs, HTML, Excel, SQL databases, unstructured text).
2.  **Data Parsing:** Read and extract content from diverse data formats. This is a critical step for accuracy.
3.  **Chunking:** Divide the parsed data into smaller, meaningful segments called "chunks." This is essential because LLMs and embedding models have context window limitations.
4.  **Embeddings:** Convert each text chunk into a high-dimensional numerical vector using an embedding model (e.g., Google Gemini, OpenAI, Hugging Face models). These vectors capture the semantic meaning of the text.
5.  **Vector Store/DB:** Store these generated embeddings along with their original text and metadata in a specialized database optimized for vector similarity search.

##### b. Retrieval Pipeline (Online Process)
This pipeline handles user queries and generates responses.

```mermaid
graph TD
    User[User] -- Query --> F[User Query]
    F --> G[Embedding Models (Query to Vectors)]
    G --> H{Vector Store / Vector DB}
    H -- Similarity Search --> I[Context / Retrieved Information]
    I --> J[Prompt Engineering (Context + Prompt)]
    J --> K[LLM]
    K -- Output --> User
```

**Steps:**
1.  **User Query:** A user submits a question or request.
2.  **Query Embedding:** The user's query is converted into a vector embedding using the *same* embedding model used in the data injection pipeline.
3.  **Vector Store Lookup (Similarity Search):** The query embedding is used to perform a similarity search in the vector store. The vector store retrieves the `top-k` most semantically similar chunks/documents.
4.  **Context Formation:** The retrieved chunks form the "context" for the LLM.
5.  **Augmentation:** The context is combined with the original user query and a carefully crafted "prompt" (instruction) for the LLM. This step is called "augmentation."
6.  **LLM Generation:** The augmented prompt (context + query + instruction) is fed to the LLM. The LLM then generates a response based on this specific context. This step is called "generation."
7.  **Output:** The LLM's generated response is returned to the user.

**RAG Components Breakdown:**
*   **Retrieval:** The process of fetching relevant information from the vector store.
*   **Augmentation:** Enhancing the LLM's prompt with the retrieved context.
*   **Generation:** The LLM producing a final answer.

#### 3. Practical Implementation - Document Structure & Loaders (Jupyter Notebook)

The initial implementation starts with understanding the `Document` structure in LangChain and how to load various file types.

**a. Document Structure:**
*   LangChain's `Document` is a core data structure for storing text and its associated metadata.
*   **`page_content`:** The actual text content of a document or chunk.
*   **`metadata`:** A dictionary containing additional information about the document, such as `source` (file path), `page` number, `author`, `creation_date`, `file_type`, etc. Metadata is crucial for filtering and improving retrieval.

**Example of `Document` Creation:**

```python
from langchain_core.documents import Document

# Manually creating a Document
doc = Document(
    page_content="This is the main text content I'm using to create rag.",
    metadata={
        "source": "example.txt",
        "total_pages": 1,
        "author": "krish nayak",
        "date_created": "24-01-2025"
    }
)
print(doc)
```

**b. Preparing Sample Text Files:**
A utility to create dummy `.txt` files in a `data/text_files` directory.

```python
import os

# Create directory if it doesn't exist
os.makedirs("data/text_files", exist_ok=True)

# Sample text content for two files
sample_texts = {
    "python_intro.txt": "Python is an interpreted, high-level, general-purpose programming language.",
    "machine_learning.txt": "Machine learning is a field of artificial intelligence that uses statistical techniques."
}

# Write content to files
for file_name, content in sample_texts.items():
    file_path = os.path.join("data/text_files", file_name)
    with open(file_path, "w") as f:
        f.write(content)

print("Sample text files created.")
```

**c. Using `TextLoader`:**
Loads `.txt` files.

```python
from langchain_community.document_loaders import TextLoader

# Load a single text file
loader = TextLoader("data/text_files/python_intro.txt", encoding="utf-8")
documents = loader.load()
print(documents[0].page_content)
print(documents[0].metadata)
```

**d. Using `DirectoryLoader` with `TextLoader`:**
Loads multiple files from a directory, converting them into `Document` objects.

```python
from langchain_community.document_loaders import DirectoryLoader, TextLoader

# Load all .txt files from a directory
loader = DirectoryLoader(
    "data/text_files/",
    glob="*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"},
    show_progress=True # Setting to False to avoid TDK installation prompt
)
text_documents = loader.load()
print(f"Loaded {len(text_documents)} text documents.")
for doc in text_documents:
    print(f"Source: {doc.metadata['source']}, Content snippet: {doc.page_content[:100]}...")
```

**e. Using `DirectoryLoader` with `PyMuPDFLoader` for PDFs:**
Demonstrates loading multiple PDF files from a `data/pdf` directory. The `PyMuPDFLoader` is generally preferred over `PyPDFLoader`.

```python
from langchain_community.document_loaders import DirectoryLoader, PyMuPDFLoader
import os

# Ensure PDF files are present in 'data/pdf'
# (User is expected to manually copy PDF files to this directory as shown in video)
os.makedirs("data/pdf", exist_ok=True) # Assuming PDFs are here

loader = DirectoryLoader(
    "data/pdf/",
    glob="*.pdf",
    loader_cls=PyMuPDFLoader,
    show_progress=True
)
pdf_documents = loader.load()
print(f"Loaded {len(pdf_documents)} PDF documents.")
for doc in pdf_documents:
    print(f"Source: {doc.metadata.get('source', 'N/A')}, Total Pages: {doc.metadata.get('total_pages', 'N/A')}")
    print(f"Content snippet: {doc.page_content[:100]}...")
```
*Note: `PyMuPDFLoader` enriches metadata with fields like `total_pages`, `creationDate`, `source`, etc.*

#### 4. Chunking Documents

**a. Purpose of Chunking:**
*   LLMs and embedding models have a limited context window (input token limit). Large documents must be split to fit.
*   Smaller, semantically coherent chunks improve the accuracy of similarity search, as more relevant information is likely contained within a single chunk.

**b. `RecursiveCharacterTextSplitter`:**
This splitter attempts to split text using a list of characters, trying them in order until the chunks are small enough.

*   `chunk_size`: Maximum number of characters in a chunk (e.g., 1000).
*   `chunk_overlap`: Number of characters to overlap between consecutive chunks. This helps maintain context across splits (e.g., 200).
*   `separators`: A list of characters used to split the text, tried in order (e.g., `["\n\n", "\n", " ", ""]`).

**c. Function to Split Documents:**

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

def split_documents(documents: list, chunk_size: int = 1000, chunk_overlap: int = 200):
    """Splits a list of LangChain Documents into smaller chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""] # Common separators
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(chunks)} chunks.")
    return chunks

# Example usage (assuming 'pdf_documents' from previous step)
all_pdf_documents = [] # Assume this contains all loaded PDFs
# Add example metadata enrichment during loading (as shown in video)
for doc in pdf_documents:
    doc.metadata["file_type"] = "pdf"
    doc.metadata["source_file"] = doc.metadata.get("source") # Example of standardizing metadata
    all_pdf_documents.append(doc)

# Get all chunks
document_chunks = split_documents(all_pdf_documents, chunk_size=1000, chunk_overlap=200)
# print(document_chunks[0].page_content[:300]) # Example of a chunk's content
# print(document_chunks[0].metadata) # Example of a chunk's metadata
```

#### 5. Embedding Generation and Vector Store (ChromaDB)

This section details how to convert text chunks into vector embeddings and store them in a vector database.

**a. Embedding Model (`all-MiniLM-L6-v2`):**
*   An open-source `SentenceTransformer` model from Hugging Face.
*   Converts text into 384-dimensional vector embeddings.

**b. `EmbeddingManager` Class:**
A class to encapsulate the embedding model loading and embedding generation logic.
 
```python
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List

class EmbeddingManager:
    """Handles document embedding generation using a SentenceTransformer model."""
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model: SentenceTransformer = None
        self._load_model()

    def _load_model(self):
        """Loads the SentenceTransformer model."""
        print(f"Loading embedding model: {self.model_name}...")
        self.model = SentenceTransformer(self.model_name)
        print(f"Model {self.model_name} loaded successfully.")
        print(f"Embedding dimension: {self.model.get_sentence_embedding_dimension()}")

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generates embeddings for a list of texts."""
        if self.model is None:
            raise ValueError("Embedding model not loaded. Call _load_model() first.")
        embeddings = self.model.encode(texts, show_progress_bar=True)
        return embeddings

# Initialize and test
# embedding_manager = EmbeddingManager()
# sample_texts = [chunk.page_content for chunk in document_chunks]
# chunk_embeddings = embedding_manager.generate_embeddings(sample_texts)
# print(f"Generated embeddings shape: {chunk_embeddings.shape}")
```

**c. `VectorStore` Class (using ChromaDB):**
A class to manage interactions with a ChromaDB instance, including creation, adding documents, and persistence.

```python
import os
import uuid
import chromadb
from chromadb.utils import embedding_functions
from typing import List, Dict, Any, Tuple
from numpy import ndarray
from langchain_core.documents import Document # Assuming Document is imported

class VectorStoreManager:
    """Manages a ChromaDB vector store for storing and retrieving document embeddings."""
    def __init__(self, collection_name: str = "pdf_documents", persist_directory: str = "data/chroma_db"):
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.client = None
        self.collection = None
        self._initialize_store()

    def _initialize_store(self):
        """Initializes the ChromaDB client and collection."""
        os.makedirs(self.persist_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(path=self.persist_directory)

        # Placeholder for embedding function, actual embeddings are passed directly
        # embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=self.model_name)

        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"} # Use cosine similarity
            # embedding_function=embedding_function # Not used when passing pre-computed embeddings
        )
        print(f"ChromaDB collection '{self.collection_name}' initialized.")
        print(f"Existing documents in collection: {self.collection.count()}")

    def add_documents(self, documents: List[Document], embeddings: ndarray):
        """Adds documents and their embeddings to the vector store."""
        if len(documents) != embeddings.shape[0]:
            raise ValueError("Number of documents and embeddings must match.")

        ids = []
        metadatas = []
        documents_text = []
        embedding_list = embeddings.tolist() # Convert numpy array to list for ChromaDB

        for i, doc in enumerate(documents):
            doc_id = str(uuid.uuid4())
            ids.append(doc_id)
            documents_text.append(doc.page_content)

            # Prepare metadata, adding some useful fields
            meta = doc.metadata.copy()
            meta["doc_index"] = i
            meta["content_length"] = len(doc.page_content)
            metadatas.append(meta)

        self.collection.add(
            embeddings=embedding_list,
            documents=documents_text,
            metadatas=metadatas,
            ids=ids
        )
        print(f"Added {len(documents)} documents to collection '{self.collection_name}'.")
        print(f"Total documents in collection: {self.collection.count()}")

    def query(self, query_embedding: List[float], n_results: int = 5) -> Dict[str, List[Any]]:
        """Queries the vector store for similar documents."""
        results = self.collection.query(
            query_embeddings=[query_embedding], # Needs to be a list of query embeddings
            n_results=n_results,
            include=['documents', 'metadatas', 'distances', 'ids']
        )
        return results

# Initialize and add documents
# vector_store_manager = VectorStoreManager()
# vector_store_manager.add_documents(document_chunks, chunk_embeddings)
```

#### 6. Rag Retriever Pipeline

This pipeline integrates the embedding manager and vector store to retrieve relevant context for a given query.

**a. `RagRetriever` Class:**

```python
from typing import List, Dict, Any
from numpy import ndarray
from sklearn.metrics.pairwise import cosine_similarity # For calculating similarity score
import numpy as np

# Assuming EmbeddingManager and VectorStoreManager are defined earlier or imported

class RagRetriever:
    """Handles query-based retrieval from a vector store."""
    def __init__(self, vector_store: VectorStoreManager, embedding_manager: EmbeddingManager):
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager

    def retrieve(self, query: str, top_k_results: int = 5, score_threshold: float = 0.0) -> List[Dict[str, Any]]:
        """
        Retrieves relevant documents for a query.
        Args:
            query: The search query string.
            top_k_results: The number of top relevant documents to retrieve.
            score_threshold: Minimum similarity score to include a document.
        Returns:
            A list of dictionaries, each containing retrieved document info (content, metadata, score).
        """
        # 1. Convert query to embedding
        query_embedding_np = self.embedding_manager.generate_embeddings([query])
        query_embedding = query_embedding_np[0].tolist() # ChromaDB expects a list of floats

        # 2. Query the vector store
        results = self.vector_store.query(query_embedding, n_results=top_k_results)

        retrieved_docs = []
        if results and results['documents']:
            # results['distances'] are typically L2 distances, convert to cosine similarity (1 - L2_normalized)
            # Or if ChromaDB returns actual cosine distances (where higher is better), no conversion
            # Assuming ChromaDB 'distances' are L2, so lower is better. We want higher score for similarity.
            # A common conversion for L2 to similarity is 1 - distance/max_possible_distance.
            # Here, using 1 - distance for simplicity, implying smaller distance -> higher similarity
            # If ChromaDB uses cosine similarity, distances will be in [-1, 1], where 1 is perfect match.

            for i in range(len(results['ids'][0])):
                doc_id = results['ids'][0][i]
                doc_content = results['documents'][0][i]
                doc_metadata = results['metadatas'][0][i]
                doc_distance = results['distances'][0][i]

                # Convert distance to similarity score (higher is better)
                # For cosine distance, it's 1 - distance if distance is in [0, 2] where 0 is identical
                # If ChromaDB's 'distances' are actually L2 distances, a simple 1 - dist might not be a true cosine similarity.
                # However, for demonstration, we use this to rank.
                similarity_score = 1 - doc_distance if self.vector_store.collection._metadata.get('hnsw:space') == 'cosine' else doc_distance # Adjust logic if actual cosine distance is returned

                if similarity_score >= score_threshold:
                    retrieved_docs.append({
                        "id": doc_id,
                        "page_content": doc_content,
                        "metadata": doc_metadata,
                        "similarity_score": similarity_score
                    })
            # Sort by similarity score (descending)
            retrieved_docs.sort(key=lambda x: x['similarity_score'], reverse=True)
        return retrieved_docs

# Example usage (assuming vector_store_manager and embedding_manager are initialized)
# rag_retriever = RagRetriever(vector_store_manager, embedding_manager)
# query = "What is attention is all you need?"
# retrieved_contexts = rag_retriever.retrieve(query, top_k_results=3, score_threshold=0.5)
# for doc in retrieved_contexts:
#     print(f"Score: {doc['similarity_score']:.4f}, Source: {doc['metadata'].get('source_file')}, Content: {doc['page_content'][:150]}...")
```
*Note: The conversion of `doc_distance` to `similarity_score` (1 - `doc_distance`) is based on common practice for L2 distance (where lower is better) to get a score where higher is better. ChromaDB's `hnsw:space` 'cosine' uses cosine distance, where smaller distances mean more similar in range [0, 2]. So 1 - distance works as intended for a similarity score in range [-1, 1] if distance is mapped to L2 space.*

#### 7. LLM Integration and Output Generation (Groq)

This section demonstrates integrating an LLM (Groq) to generate final responses based on retrieved context.

**a. Groq API Setup:**
*   Requires `langchain-grok` and `python-dotenv` for API key management.
*   The Groq API key should be set as an environment variable (`GROQ_API_KEY`).

```python
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv() # Load environment variables from .env file

# Initialize Groq LLM
groq_api_key = os.getenv("GROQ_API_KEY") # Or directly paste for testing
llm = ChatGroq(
    groq_api_key=groq_api_key,
    model_name="llama2-70b-4096", # Example model, can be mixtral-8x7b-32768
    temperature=0.1,
    max_tokens=1024
)
```

**b. `rag_simple` Function:**
A basic RAG function that retrieves context and passes it to the LLM.

```python
from typing import Optional

# Assuming RagRetriever and llm (ChatGroq) are initialized

def rag_simple(query: str, retriever: RagRetriever, llm: ChatGroq, top_k: int = 3) -> str:
    """
    A simple RAG function to retrieve context and generate a response.
    """
    results = retriever.retrieve(query, top_k_results=top_k)

    context = ""
    if results:
        context = "\n\n".join([doc["page_content"] for doc in results])

    if not context:
        return "No relevant context found to answer the question."

    # Define a simple prompt template
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", "Use the following context to answer the question concisely:\n\n{context}"),
        ("user", "{query}")
    ])
    prompt = prompt_template.format(context=context, query=query)

    response = llm.invoke(prompt)
    return response.content

# Example usage
# answer = rag_simple("What is attention mechanism?", rag_retriever, llm)
# print(answer)
```

**c. `rag_advanced` Function:**
An enhanced RAG function that provides more details in the output, including sources, confidence scores, and full context.

```python
from typing import List, Dict, Any, Optional

# Assuming RagRetriever and llm (ChatGroq) are initialized

def rag_advanced(
    query: str,
    retriever: RagRetriever,
    llm: ChatGroq,
    top_k: int = 3,
    min_score: float = 0.0,
    return_context: bool = False
) -> Dict[str, Any]:
    """
    An advanced RAG function that provides answers, sources, confidence scores, and optionally full context.
    """
    results = retriever.retrieve(query, top_k_results=top_k, score_threshold=min_score)

    context = ""
    sources = []
    confidence_score = 0.0

    if not results:
        return {
            "answer": "No relevant context found to answer the question.",
            "sources": [],
            "confidence_score": 0.0,
            "full_context": ""
        }

    # Prepare context and sources
    combined_context_parts = []
    for doc in results:
        combined_context_parts.append(doc["page_content"])
        sources.append({
            "source_file": doc["metadata"].get("source_file", "N/A"),
            "page_number": doc["metadata"].get("page", "N/A"),
            "similarity_score": doc["similarity_score"],
            "preview": doc["page_content"][:300] + "..." # First 300 chars as preview
        })
        confidence_score += doc["similarity_score"]

    context = "\n\n".join(combined_context_parts)
    confidence_score /= len(results) # Average similarity score

    # Define prompt for LLM
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", "Use the following context to answer the question. Also, mention if the answer is based on the provided context or general knowledge.\n\nContext:\n{context}"),
        ("user", "{query}")
    ])
    prompt = prompt_template.format(context=context, query=query)

    response = llm.invoke(prompt)

    output = {
        "answer": response.content,
        "sources": sources,
        "confidence_score": confidence_score,
        "full_context": context if return_context else None
    }
    return output

# Example usage
# advanced_answer = rag_advanced("What are hard negative mining techniques?", rag_retriever, llm, return_context=True)
# print(advanced_answer["answer"])
# for source in advanced_answer["sources"]:
#     print(f"- Source: {source['source_file']}, Page: {source['page_number']}, Score: {source['similarity_score']:.4f}")
# print(f"Overall Confidence: {advanced_answer['confidence_score']:.4f}")
```
*Note: A `rag_advanced_stream` function (not detailed in transcript) was briefly mentioned, implying capabilities like streaming responses, citation, history, and summarization, often built by extending the `rag_advanced` logic.*

#### 8. Modular Coding Structure

The video transitions from Jupyter notebooks to a structured project with modular Python files.

**Project Structure:**

```
.
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── embedding.py
│   ├── vector_store.py
│   └── search.py
├── data/
│   ├── pdf/
│   │   ├── attention.pdf
│   │   └── ... (other PDFs)
│   ├── text_files/
│   │   ├── python_intro.txt
│   │   └── machine_learning.txt
│   └── faiss_store/
│       ├── faiss_index.bin  (FAISS index)
│       └── metadata.pkl     (Metadata pickle file)
├── .env
├── app.py
├── requirements.txt
└── notebooks/
    └── pdf_loader.ipynb
```

**a. `src/data_loader.py`:**
Handles loading documents from various file types.

```python
# src/data_loader.py
import os
from typing import List
from langchain_community.document_loaders import PyMuPDFLoader, TextLoader, DirectoryLoader
from langchain_core.documents import Document

def load_all_documents(data_directory: str) -> List[Document]:
    """
    Loads all supported files (PDF, TXT) from the data directory
    and converts them into LangChain Document data structures.
    Assignments: Extend to support CSV, SQL, etc.
    """
    documents = []
    data_path = os.path.abspath(data_directory)

    # Load PDF files
    pdf_files = [os.path.join(data_path, 'pdf', f) for f in os.listdir(os.path.join(data_path, 'pdf')) if f.endswith('.pdf')]
    if pdf_files:
        print(f"Found {len(pdf_files)} PDF files. Processing...")
        for pdf_file_path in pdf_files:
            try:
                loader = PyMuPDFLoader(pdf_file_path)
                docs = loader.load()
                for doc in docs:
                    doc.metadata["file_type"] = "pdf"
                    doc.metadata["source_file"] = os.path.basename(pdf_file_path)
                    documents.append(doc)
            except Exception as e:
                print(f"Error loading PDF {pdf_file_path}: {e}")

    # Load Text files
    text_files = [os.path.join(data_path, 'text_files', f) for f in os.listdir(os.path.join(data_path, 'text_files')) if f.endswith('.txt')]
    if text_files:
        print(f"Found {len(text_files)} TXT files. Processing...")
        for text_file_path in text_files:
            try:
                loader = TextLoader(text_file_path, encoding="utf-8")
                docs = loader.load()
                for doc in docs:
                    doc.metadata["file_type"] = "txt"
                    doc.metadata["source_file"] = os.path.basename(text_file_path)
                    documents.append(doc)
            except Exception as e:
                print(f"Error loading TXT {text_file_path}: {e}")

    print(f"Total documents loaded: {len(documents)}")
    return documents

```

**b. `src/embedding.py`:**
Manages document chunking and embedding generation.

```python
# src/embedding.py
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

class EmbeddingPipeline:
    """
    Manages the chunking of documents and generation of embeddings.
    Uses SentenceTransformer for embeddings and RecursiveCharacterTextSplitter for chunking.
    """
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ):
        self.model_name = model_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.model: SentenceTransformer = None
        self._load_model()

    def _load_model(self):
        """Loads the SentenceTransformer embedding model."""
        print(f"Loading embedding model: {self.model_name}...")
        self.model = SentenceTransformer(self.model_name)
        print(f"Model {self.model_name} loaded successfully.")
        print(f"Embedding dimension: {self.model.get_sentence_embedding_dimension()}")

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """Splits a list of LangChain Documents into smaller chunks."""
        print(f"Splitting {len(documents)} documents into chunks...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = text_splitter.split_documents(documents)
        print(f"Split into {len(chunks)} chunks.")
        return chunks

    def embed_chunks(self, chunks: List[Document]) -> np.ndarray:
        """Generates embeddings for a list of document chunks."""
        if self.model is None:
            raise ValueError("Embedding model not loaded. Initialize EmbeddingPipeline first.")
        print(f"Generating embeddings for {len(chunks)} chunks...")
        texts = [chunk.page_content for chunk in chunks]
        embeddings = self.model.encode(texts, show_progress_bar=True)
        print(f"Embeddings generated with shape: {embeddings.shape}")
        return embeddings

```

**c. `src/vector_store.py` (FAISS implementation):**
Handles persistent storage and retrieval using FAISS.

```python
# src/vector_store.py
import os
import faiss
import numpy as np
import pickle
from typing import List, Dict, Any, Tuple
from langchain_core.documents import Document

class FiessVectorStore:
    """Manages a FAISS vector store for storing and retrieving document embeddings."""
    def __init__(self, embedding_dimension: int = 384, persist_directory: str = "data/faiss_store"):
        self.embedding_dimension = embedding_dimension
        self.persist_directory = persist_directory
        self.index = None
        self.metadatas: List[Dict[str, Any]] = []
        self.doc_texts: List[str] = []
        os.makedirs(self.persist_directory, exist_ok=True)
        self._index_file = os.path.join(self.persist_directory, "faiss_index.bin")
        self._metadata_file = os.path.join(self.persist_directory, "metadata.pkl")

    def _initialize_faiss_index(self):
        """Initializes an empty FAISS index."""
        self.index = faiss.IndexFlatL2(self.embedding_dimension) # Using L2 distance

    def add_embeddings(self, embeddings: np.ndarray, documents: List[Document]):
        """Adds embeddings and their corresponding metadata and text to the FAISS index."""
        if self.index is None:
            self._initialize_faiss_index()

        # Ensure embeddings are float32
        embeddings = embeddings.astype('float32')
        self.index.add(embeddings)

        for doc in documents:
            self.metadatas.append(doc.metadata)
            self.doc_texts.append(doc.page_content)

        print(f"Added {len(embeddings)} embeddings to FAISS index.")

    def build_from_documents(self, documents: List[Document], embedding_pipeline: Any): # Any to avoid circular dependency
        """Builds the FAISS index from a list of LangChain Documents."""
        print("Building FAISS vector store from documents...")
        chunks = embedding_pipeline.chunk_documents(documents)
        embeddings = embedding_pipeline.embed_chunks(chunks)
        self.add_embeddings(embeddings, chunks)
        self.save()
        print("FAISS vector store built and saved.")

    def save(self):
        """Saves the FAISS index and metadata to disk."""
        if self.index is not None:
            faiss.write_index(self.index, self._index_file)
            with open(self._metadata_file, 'wb') as f:
                pickle.dump({'metadatas': self.metadatas, 'doc_texts': self.doc_texts}, f)
            print(f"FAISS index and metadata saved to '{self.persist_directory}'.")
        else:
            print("No FAISS index to save.")

    def load(self):
        """Loads the FAISS index and metadata from disk."""
        if os.path.exists(self._index_file) and os.path.exists(self._metadata_file):
            self.index = faiss.read_index(self._index_file)
            with open(self._metadata_file, 'rb') as f:
                data = pickle.load(f)
                self.metadatas = data['metadatas']
                self.doc_texts = data['doc_texts']
            print(f"FAISS index and metadata loaded from '{self.persist_directory}'.")
            return True
        else:
            print(f"No existing FAISS store found at '{self.persist_directory}'.")
            return False

    def query(self, query_embedding: np.ndarray, top_k_results: int = 5) -> List[Dict[str, Any]]:
        """Queries the FAISS index for similar documents."""
        if self.index is None:
            raise ValueError("FAISS index not loaded. Call load() first or build_from_documents().")

        query_embedding = query_embedding.astype('float32')
        distances, indices = self.index.search(query_embedding, top_k_results)

        results = []
        for i in range(len(indices[0])):
            idx = indices[0][i]
            if idx == -1: # No result found
                continue
            distance = distances[0][i]
            # Convert L2 distance to a similarity score: 1 / (1 + distance) or max_dist - dist for ranking
            # For simplicity, using 1 - normalized_distance or just using distance for ranking
            similarity_score = 1 - (distance / (np.max(distances[0]) + 1e-6)) if np.max(distances[0]) > 0 else 1.0 # Crude normalization

            results.append({
                "page_content": self.doc_texts[idx],
                "metadata": self.metadatas[idx],
                "similarity_score": similarity_score,
                "distance": distance
            })
        results.sort(key=lambda x: x['similarity_score'], reverse=True) # Sort by similarity
        return results

```
*Note: The `query` method in `FiessVectorStore` returns L2 distances. A simple similarity score calculation (`1 - (distance / max_distance)`) is used for ranking purposes, where higher is better. The `embedding_pipeline` parameter in `build_from_documents` is typed as `Any` to resolve potential circular import issues.*

**d. `src/search.py`:**
Integrates the vector store and LLM for the final RAG search and summarization.

```python
# src/search.py
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from typing import List, Dict, Any

# Assuming EmbeddingPipeline and FiessVectorStore are imported
# from .embedding import EmbeddingPipeline
# from .vector_store import FiessVectorStore

class RagSearch:
    """
    Orchestrates the RAG process: query embedding, vector store retrieval,
    and LLM-based answer generation.
    """
    def __init__(
        self,
        vector_store: Any, # Use Any to avoid circular dependency
        embedding_pipeline: Any, # Use Any to avoid circular dependency
        llm_model_name: str = "llama2-70b-4096",
        llm_temperature: float = 0.1,
        llm_max_tokens: int = 1024
    ):
        load_dotenv() # Ensure environment variables are loaded
        self.vector_store = vector_store
        self.embedding_pipeline = embedding_pipeline
        self.llm = ChatGroq(
            groq_api_key=os.getenv("GROQ_API_KEY"),
            model_name=llm_model_name,
            temperature=llm_temperature,
            max_tokens=llm_max_tokens
        )
        print(f"Groq LLM '{llm_model_name}' initialized.")

    def search_and_summarize(self, query: str, top_k: int = 3, min_score: float = 0.0) -> Dict[str, Any]:
        """
        Performs a RAG search, retrieves context, and generates a summarized answer using the LLM.
        Returns:
            A dictionary containing the answer, sources, and confidence score.
        """
        # 1. Generate embedding for the query
        query_embedding = self.embedding_pipeline.embed_chunks([Document(page_content=query)])
        
        # 2. Retrieve relevant documents from the vector store
        retrieved_docs = self.vector_store.query(query_embedding, top_k_results=top_k)

        context = ""
        sources = []
        confidence_score = 0.0

        if not retrieved_docs:
            return {
                "answer": "No relevant context found to answer the question.",
                "sources": [],
                "confidence_score": 0.0,
                "full_context": ""
            }

        combined_context_parts = []
        for doc in retrieved_docs:
            # Note: For FAISS, similarity_score might need adjustment depending on how it's calculated in vector_store.py
            if doc["similarity_score"] >= min_score:
                combined_context_parts.append(doc["page_content"])
                sources.append({
                    "source_file": doc["metadata"].get("source_file", "N/A"),
                    "page_number": doc["metadata"].get("page", "N/A"),
                    "similarity_score": doc["similarity_score"],
                    "preview": doc["page_content"][:300] + "..."
                })
                confidence_score += doc["similarity_score"]

        context = "\n\n".join(combined_context_parts)
        confidence_score = confidence_score / len(combined_context_parts) if combined_context_parts else 0.0

        if not context:
            return {
                "answer": "No relevant context found to answer the question after score filtering.",
                "sources": [],
                "confidence_score": 0.0,
                "full_context": ""
            }

        # 3. Augment prompt with context and query
        prompt_template = ChatPromptTemplate.from_messages([
            ("system", "Use the following context to answer the question concisely and accurately. If the context does not contain enough information, state that you cannot answer based on the provided context.\n\nContext:\n{context}"),
            ("user", "{query}")
        ])
        prompt = prompt_template.format(context=context, query=query)

        # 4. Generate response using LLM
        response = self.llm.invoke(prompt)

        return {
            "answer": response.content,
            "sources": sources,
            "confidence_score": confidence_score,
            "full_context": context # Can be optionally included/excluded
        }
```

**e. `app.py` (Orchestrator):**
The main application file that ties all modular components together.

```python
# app.py
from src.data_loader import load_all_documents
from src.embedding import EmbeddingPipeline
from src.vector_store import FiessVectorStore
from src.search import RagSearch
import os

if __name__ == "__main__":
    DATA_DIR = "data"
    FAISS_STORE_DIR = "data/faiss_store"
    EMBEDDING_DIM = 384 # Matches all-MiniLM-L6-v2 output dimension

    # Step 1: Initialize Embedding Pipeline (for chunking and query embedding)
    embedding_pipeline = EmbeddingPipeline(model_name="all-MiniLM-L6-v2", chunk_size=1000, chunk_overlap=200)

    # Step 2: Initialize FAISS Vector Store
    vector_store = FiessVectorStore(embedding_dimension=EMBEDDING_DIM, persist_directory=FAISS_STORE_DIR)

    # Check if FAISS index exists, otherwise build it
    if not vector_store.load():
        print("FAISS index not found. Building from documents...")
        # Load documents
        all_documents = load_all_documents(DATA_DIR)
        vector_store.build_from_documents(all_documents, embedding_pipeline)
    else:
        print("FAISS index loaded successfully.")

    # Step 3: Initialize RAG Search with LLM
    rag_search = RagSearch(
        vector_store=vector_store,
        embedding_pipeline=embedding_pipeline,
        llm_model_name="llama2-70b-4096", # Or "mixtral-8x7b-32768"
        llm_temperature=0.1
    )

    # Example queries
    queries = [
        "What is attention mechanism?",
        "What are hard negative mining techniques?",
        "Tell me about the unified multitask learning framework."
    ]

    for query_text in queries:
        print(f"\n--- Query: {query_text} ---")
        response = rag_search.search_and_summarize(query_text, top_k=3, min_score=0.5)
        print(f"Answer: {response['answer']}")
        print(f"Confidence Score: {response['confidence_score']:.4f}")
        print("Sources:")
        for source in response["sources"]:
            print(f"  - File: {source['source_file']}, Page: {source['page_number']}, Score: {source['similarity_score']:.4f}")
            # print(f"    Preview: {source['preview']}") # Uncomment to see previews
```

The `app.py` script first loads existing FAISS data. If not found, it triggers the data loading, chunking, embedding, and FAISS index building process. Then, it uses the `RagSearch` class to answer queries, demonstrating the complete, end-to-end RAG pipeline.

---

### Conclusion
This crash course successfully demystified Retrieval Augmented Generation (RAG) by walking through its theoretical foundations and practical implementation. Starting from the basic definitions and critical shortcomings of bare LLMs, the course progressively built a robust RAG pipeline. It covered essential components like document loading, intelligent chunking, semantic embedding generation using open-source models, and persistent storage in vector databases (ChromaDB and FAISS). Finally, it demonstrated how to integrate these components with powerful LLMs like Groq to retrieve relevant context and generate accurate, informed responses, showcasing the power of modular coding for building scalable RAG applications.

---

*Generated using TubeNotes AI*
