"""docs folder → load_documents → split_documents → build_store (vector index)
                                                        ↓
question → ask() → retrieve (dense / keyword / hybrid) → format_docs
                 → prompt → model_call → answer → citation check → result dict"""

"""Shared LangChain building blocks. The original provider adapter stays offline-compatible."""
# Use portable paths to locate the trusted document folder and evaluation dataset.
from pathlib import Path
# Import regular expressions for citations and tokenization, timers for latency, and JSON parsing for evaluation.
import re, time, json
# Read PDF pages and extract their text for ingestion.
from pypdf import PdfReader
# Use the library implementation of BM25 rather than calculating term weights manually.
from rank_bm25 import BM25Okapi
# Use the LangChain object that combines text and source metadata.
from langchain_core.documents import Document
# Implement the LangChain embedding interface with the existing provider adapter.
from langchain_core.embeddings import Embeddings
# Store vectors in memory and search them using cosine similarity.
from langchain_core.vectorstores import InMemoryVectorStore
# Build role-based prompts with reusable context and question placeholders.
from langchain_core.prompts import ChatPromptTemplate
# Wrap a regular Python function as a LangChain pipeline stage.
from langchain_core.runnables import RunnableLambda
# Convert the model response to plain text for downstream use.
from langchain_core.output_parsers import StrOutputParser
# Split long text into overlapping chunks using natural separators where possible.
from langchain_text_splitters import RecursiveCharacterTextSplitter
# Reuse the original provider adapter, system prompt and abstention phrase.
import rag_lab

# Resolve the directory containing this Python file regardless of the working directory.
ROOT = Path(__file__).resolve().parent
# Keep the abstention message consistent across notebooks and the API.
NO_ANSWER = rag_lab.NO_ANSWER

# Read only the trusted document folder and preserve provenance for citations.
def load_documents(folder=ROOT / 'data' / 'docs'):
    # Load trusted Markdown, text and PDF pages as LangChain Documents.
    # Create an empty collection for the loaded documents.
    docs = []
    # Visit the files in a reproducible alphabetical order.
    for path in sorted(folder.iterdir()):
        # Check the extension to choose the PDF ingestion path.
        if path.suffix.lower() == '.pdf':
            # Read every PDF page and number pages starting at one.
            for i, page in enumerate(PdfReader(path).pages, 1):
                # Extract the page text and keep its filename and page number in metadata.
                docs.append(Document(page_content=page.extract_text() or '', metadata={'source':path.name, 'page':i}))
        # Handle plain-text and Markdown files without a PDF parser.
        elif path.suffix.lower() in ('.md', '.txt'):
            # Read the UTF-8 text and attach its filename; these files do not have a PDF page number.
            docs.append(Document(page_content=path.read_text(encoding='utf-8'), metadata={'source':path.name, 'page':None}))
    # Return the loaded LangChain Documents to the caller.
    return docs

# Split Documents into chunks while preserving their source metadata.
def split_documents(docs, size=600, overlap=100):
    # LangChain handles boundaries and repeated context automatically.
    # Configure the target character length and repeated context between chunks.
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    # Apply the configured splitter to the complete document list.
    chunks = splitter.split_documents(docs)
    # Assign each chunk a unique identifier for ranking and citation tracking.
    for i, doc in enumerate(chunks):
        # Combine the source filename and chunk index to identify this chunk.
        doc.metadata['chunk_id'] = f"{doc.metadata['source']}#{i}"
    # Return the chunk list ready for indexing.
    return chunks

# Define an adapter that supports the same embedding interface for local and cloud providers.
class LabEmbeddings(Embeddings):
    # Adapt the existing local/OpenAI/Azure provider to LangChain's interface.
    # Convert a batch of text strings into a list of numeric embedding vectors.
    def embed_documents(self, texts):
        # Call the configured provider and convert its NumPy array into ordinary Python lists.
        return rag_lab.embed_texts(texts).tolist()
    # Expose the single-query method required by LangChain retrievers.
    def embed_query(self, text):
        # Embed a one-item batch and return its first vector.
        return self.embed_documents([text])[0]

# Create the in-memory vector index used by all retrieval demonstrations.
def build_store(chunks):
    # Embed and store all chunks together with their metadata.
    return InMemoryVectorStore.from_documents(chunks, LabEmbeddings())

# Retrieve relevant chunks using term-based BM25 ranking.
def keyword_search(chunks, question, k=4):
    # Library BM25 
    # Define a small tokenizer that lowercases text and extracts word characters.
    tokenize = lambda text: re.findall(r'\w+', text.lower())
    #def tokenize(text):
    #return re.findall(r'\w+', text.lower())
    # Build a BM25 index over the tokenized chunk texts.
    bm25 = BM25Okapi([tokenize(d.page_content) for d in chunks])
    # Rank the chunks against the tokenized question and return up to k results.
    return bm25.get_top_n(tokenize(question), chunks, n=k)

# Combine vector and keyword rankings with reciprocal rank fusion.
def hybrid_search(store, chunks, question, k=4):
    # Combine dense and keyword ranks with reciprocal rank fusion.
    # Retrieve a larger candidate pool from each search method.
    rankings = [store.similarity_search(question, k=k*2), keyword_search(chunks, question, k*2)]
    # Keep a fused score and original Document for every distinct chunk ID.
    scores, docs = {}, {}
    # Process each retrieval method’s ranked results.
    for ranking in rankings:
        # Count ranks from one because higher-ranked chunks should receive more weight.
        for rank, doc in enumerate(ranking, 1):
            # Use the unique chunk ID to merge duplicates across retrieval methods.
            key = doc.metadata['chunk_id']
            # Keep the Document so it can be returned after sorting.
            docs[key] = doc
            # Add the reciprocal-rank contribution to this chunk’s existing score.
            scores[key] = scores.get(key, 0) + 1/(60+rank)
    # Sort by fused score from highest to lowest and return at most k Documents.
    return [docs[key] for key in sorted(scores, key=scores.get, reverse=True)[:k]]

# Define the system instructions and the human message containing the evidence and question.
prompt = ChatPromptTemplate.from_messages([('system', rag_lab.SYSTEM_PROMPT), ('human', 'Context:\n{context}\n\nQuestion: {question}')])

# Translate LangChain messages into the format expected by the provider adapter.
def model_call(value):
    # Reuse local extractor or real cloud model through a LangChain Runnable.
    # Convert role-tagged LangChain messages into dictionaries for the local or cloud chat function.
    messages = [{'role': 'system' if m.type == 'system' else 'user', 'content':m.content} for m in value.to_messages()]
    # Send the prepared messages to the configured provider and return its text.
    return rag_lab.chat(messages)

# Connect prompt formatting, model execution and output parsing into one runnable chain.
chain = prompt | RunnableLambda(model_call) | StrOutputParser()

# Prepare the retrieved chunks as source-labelled context for the model.
def format_docs(docs):
    # Create an empty list to store formatted chunks.
    formatted_docs = []
    # Visit each retrieved chunk and assign a number starting from 1.
    for i, d in enumerate(docs, 1):
        # Create a citation label for the current chunk.
        label = f"[S{i}]"
        # Extract the original filename from the metadata.
        source = d.metadata['source']
        # Extract the actual text of the document chunk.
        content = d.page_content
        # Combine the citation label, filename and chunk text.
        formatted = f"{label} (source: {source})\n{content}"
        # Add the formatted chunk to the list.
        formatted_docs.append(formatted)
    # Combine all formatted chunks with blank lines between them.
    context = '\n\n'.join(formatted_docs)
    # Return the complete context as a single string.
    return context

# Run the end-to-end question-answering pipeline with retrieval, grounding checks and timing.
def ask(question, store, chunks, k=4, mode='hybrid',
        min_score=.30, source=None):
    # Record the starting time to calculate response latency.
    start = time.perf_counter()
    # Select chunks belonging to the requested source, if provided.
    eligible = [
        d for d in chunks
        if source is None or d.metadata['source'] == source
    ]
    # Build a filtered vector store or reuse the existing store.
    active = build_store(eligible) if source and eligible else store
    # Retrieve matching chunks along with their similarity scores.
    hits = active.similarity_search_with_score(question, k=k) if eligible else []
    # Initialize an empty list for retrieved documents.
    docs = []
    # Continue retrieval only if the highest similarity score is sufficient.
    if hits and hits[0][1] >= min_score:
        # Retrieve documents using the selected search method.
        if mode == 'dense':
            docs = [d for d, score in hits]
        elif mode == 'keyword':
            docs = keyword_search(eligible, question, k)
        else:
            docs = hybrid_search(active, eligible, question, k)
    # Prepare the labelled context and generate an answer if evidence exists.
    answer = chain.invoke({
        'context': format_docs(docs),
        'question': question
    }) if docs else NO_ANSWER

    # Extract numeric citation labels such as 1 from [S1].
    labels = {int(x) for x in re.findall(r'\[S(\d+)\]', answer)}
    # Create the set of valid citation numbers.
    valid_labels = set(range(1, len(docs) + 1))
    # Reject unanswered questions, missing citations or invalid citations.
    abstained = (
        NO_ANSWER.lower() in answer.lower()
        or not labels
        or not labels.issubset(valid_labels)
    )
    # Initialize an empty list for supporting citations.
    citations = []
    # Prepare citations only when the answer passes validation.
    if not abstained:
        # Retrieve similarity scores and map them to chunk IDs.
        scores = {
            d.metadata['chunk_id']: float(s)
            for d, s in active.similarity_search_with_score(
                question, k=len(eligible)
            )
        }
        # Visit each retrieved document with its assigned source number.
        for i, doc in enumerate(docs, 1):
            # Include only the chunks cited in the generated answer.
            if i in labels:
                citations.append({
                    'label': f'S{i}',
                    'source': doc.metadata['source'],
                    'page': doc.metadata.get('page'),
                    'section': '',
                    'score': scores.get(doc.metadata['chunk_id'], 0.0),
                    'snippet': doc.page_content[:200]
                })
    # Return the answer and supporting information in the original schema.
    return {
        'answer': NO_ANSWER if abstained else answer,
        'abstained': abstained,
        'citations': citations,
        'latency_ms': round((time.perf_counter() - start) * 1000, 1),
        'provider': rag_lab.PROVIDER
    }
# Read the golden dataset that contains questions and expected answers or sources.
def evaluation_set():
    # Read the JSON file and parse it into Python objects.
    return json.loads((ROOT/'data/eval_set.json').read_text(encoding='utf-8'))
