# app.py — RAG Document Assistant
# Run with: streamlit run app.py
# it allows uploading any PDF, processes it, and answers questions about it

import streamlit as st
from sentence_transformers import SentenceTransformer
import chromadb
from groq import Groq
import sys
import os

# add project root to path so we can import from src/
sys.path.append(os.path.dirname(__file__))
# this functions are  written in src/parser.py path 
from src.parser import extract_text_from_pdf, clean_text, chunk_document

# ── Page config ──
# must be the first Streamlit call in the script
st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="📄",
    layout="centered"
)

# ── Load heavy resources once using cache ──
# st.cache_resource ensures these are initialised only on first run
# and reused across all subsequent user interactions without reloading

@st.cache_resource
def load_embedding_model():
    # load the sentence transformer model that converts text to 384-dim vectors
    # cached so it is not reloaded on every user interaction
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource
def load_chroma_client():
    # create a persistent ChromaDB client
    # each uploaded document will get its own collection inside this client
    return chromadb.PersistentClient(path="data/chroma_db")

@st.cache_resource
def load_groq_client():
    # initialise the Groq LLM client for query rewriting and answer generation
    # hardcoded key for local development — do not push to GitHub
    GROQ_API_KEY = "api_key"   # ← replace with actual key
    return Groq(api_key=GROQ_API_KEY)

# load all resources at startup
embedding_model = load_embedding_model()
chroma_client   = load_chroma_client()
groq_client     = load_groq_client()

# ── Pipeline functions ──

def process_uploaded_pdf(uploaded_file) -> tuple[list[dict], list[str], list[set]]:
    """
    Takes a Streamlit uploaded file object, saves it temporarily to disk,
    runs the full Day 2 parsing pipeline, and returns:
    - chunks: list of chunk dicts with title, section, content, full_chunk
    - corpus_texts: list of full_chunk strings for keyword search
    - tokenized_corpus: list of word sets for keyword overlap scoring
    """

    # save the uploaded file to a temporary path on disk
    # pdfplumber needs a file path — it cannot read from memory directly
    temp_path = "data/uploaded_temp.pdf"
    with open(temp_path, "wb") as f:
        # write the raw bytes of the uploaded file to disk
        f.write(uploaded_file.read())

    # run the full Day 2 pipeline on the saved file
    raw_text     = extract_text_from_pdf(temp_path)
    cleaned_text = clean_text(raw_text)
    chunks       = chunk_document(cleaned_text)

    # extract full_chunk strings for keyword search
    corpus_texts = [chunk["full_chunk"] for chunk in chunks]

    # tokenize each chunk into a set of lowercase words for keyword overlap scoring
    # using a set means duplicate words in a chunk are counted only once
    tokenized_corpus = [set(text.lower().split()) for text in corpus_texts]

    return chunks, corpus_texts, tokenized_corpus


def index_chunks_in_chromadb(chunks: list[dict]) -> object:
    """
    Embeds all chunks and stores them in a fresh ChromaDB collection.
    Deletes any previous collection so old documents do not pollute results.
    Returns the new collection object ready for querying.
    """

    # delete old collection if it exists — ensures clean slate for new document
    try:
        chroma_client.delete_collection(name="uploaded_doc")
    except Exception:
        # collection did not exist yet — nothing to delete, continue
        pass

    # create a fresh empty collection with cosine similarity as the distance metric
    # cosine similarity is better than euclidean distance for text embeddings
    collection = chroma_client.get_or_create_collection(
        name="uploaded_doc",
        metadata={"hnsw:space": "cosine"}
    )

    # extract the text strings to embed
    texts_to_embed = [chunk["full_chunk"] for chunk in chunks]

    # embed all chunks in one batch call — more efficient than one by one
    # show_progress_bar=False keeps the Streamlit UI clean
    embeddings = embedding_model.encode(texts_to_embed, show_progress_bar=False)

    # store vectors, original texts, and metadata in the collection
    collection.add(
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        embeddings=embeddings.tolist(),     # convert numpy array to plain list
        documents=texts_to_embed,           # original text for retrieval
        metadatas=[
            {"section": chunk["section"], "title": chunk["title"]}
            for chunk in chunks
        ]
    )

    return collection


def rewrite_query(query: str) -> str:
    """
    Uses the LLM to expand the user's query into richer search terms.
    The rewritten query is what gets passed to both vector and keyword search.
    Returns only the rewritten query string — no explanation.
    """

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                # instruct LLM to act as a query optimizer, not an answerer
                "content": (
                    "You are a search query optimizer. "
                    "Rewrite the user's question into a better search query. "
                    "Expand with related terms and specific keywords. "
                    "Return ONLY the rewritten query — no explanation, no extra text."
                )
            },
            {
                "role": "user",
                "content": f"Rewrite this search query: {query}"
            }
        ],
        max_tokens=100,    # rewritten query should be short
        temperature=0.3    # low temperature for focused, consistent rewrites
    )

    return response.choices[0].message.content.strip()


def vector_search(query: str, collection, n_results: int = 5) -> list[dict]:
    """
    Embeds the query and retrieves the top n_results chunks from ChromaDB
    by cosine similarity. Returns a list of dicts with text, metadata, and rank.
    """

    # embed the query — must use the same model used to embed the chunks
    query_vector = embedding_model.encode(query).tolist()

    # query ChromaDB for the most similar chunks
    results = collection.query(
        query_embeddings=[query_vector],  
        n_results=n_results
    )

    # package results with rank for use in RRF fusion
    return [
        {
            "text": doc,
            "metadata": meta,
            "rank": rank + 1       # 1-indexed — rank 1 is most similar
        }
        for rank, (doc, meta) in enumerate(
            zip(results["documents"][0], results["metadatas"][0])
        )
    ]


def keyword_search(query: str, corpus_texts: list, tokenized_corpus: list, n_results: int = 5) -> list[dict]:
    """
    Scores each chunk by counting how many query words appear in it.
    No external library needed — uses simple set intersection.
    Good at finding exact term matches that semantic search misses.
    """

    # tokenize the query the same way the corpus was tokenized
    query_tokens = set(query.lower().split())

    # score each chunk by word overlap with the query
    scores = [
        (i, len(query_tokens & chunk_tokens))
        for i, chunk_tokens in enumerate(tokenized_corpus)
    ]

    # sort by overlap count descending — highest overlap = most relevant
    scores.sort(key=lambda x: x[1], reverse=True)

    # return top n results with rank assigned
    return [
        {
            "text": corpus_texts[idx],
            "rank": rank + 1        # 1-indexed rank
        }
        for rank, (idx, _) in enumerate(scores[:n_results])
    ]


def rrf_fusion(vector_results: list, keyword_results: list, k: int = 60, top_n: int = 3) -> list[str]:
    """
    Combines vector and keyword results using Reciprocal Rank Fusion.
    Score for each chunk = 1/(k+rank_vector) + 1/(k+rank_keyword).
    Chunks appearing in both lists get contributions from both — natural boost.
    Returns the top_n chunk texts after re-ranking.
    """

    rrf_scores = {}

    # accumulate scores from vector search results
    for result in vector_results:
        text = result["text"]
        rrf_scores[text] = rrf_scores.get(text, 0) + 1 / (k + result["rank"])

    # accumulate scores from keyword search results
    # chunks found by both methods get scores from both added together
    for result in keyword_results:
        text = result["text"]
        rrf_scores[text] = rrf_scores.get(text, 0) + 1 / (k + result["rank"])

    # sort by combined RRF score descending and return top_n texts
    ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return [text for text, _ in ranked[:top_n]]


def hybrid_retrieve(query: str, collection, corpus_texts: list, tokenized_corpus: list) -> tuple[list[str], str]:
    """
    Full hybrid retrieval pipeline:
    1. Rewrite the query using the LLM
    2. Run vector search on the rewritten query
    3. Run keyword search on the rewritten query
    4. Fuse both result lists with RRF
    Returns the top chunks and the rewritten query string.
    """

    rewritten = rewrite_query(query)
    v_results  = vector_search(rewritten, collection, n_results=5)
    k_results  = keyword_search(rewritten, corpus_texts, tokenized_corpus, n_results=5)
    top_chunks = rrf_fusion(v_results, k_results, top_n=3)

    return top_chunks, rewritten


def generate_answer(query: str, retrieved_chunks: list[str]) -> str:
    """
    Joins retrieved chunks as context and passes them to the LLM
    with the user's question. Returns the grounded answer string.
    """

    # join all retrieved chunks into one context block
    # visible separator helps the LLM distinguish between chunks
    context = "\n\n---\n\n".join(retrieved_chunks)

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                # constrain the LLM to answer only from the provided context
                "content": (
                    "You are a helpful assistant. "
                    "Answer the question using only the context provided. "
                    "If the answer is not in the context, say I don't have that information. "
                    "Do not make up anything beyond what is given."
                )
            },
            {
                "role": "user",
                # context injected alongside the question — this is what makes it RAG
                "content": f"Context:\n{context}\n\nQuestion: {query}"
            }
        ],
        max_tokens=400,
        temperature=0.3
    )

    return response.choices[0].message.content


# UI

st.title("📄 RAG Document Assistant")
st.caption("Upload any PDF document, then ask questions about it.")

st.divider()

# ── Step 1: PDF Upload ──
st.subheader("Step 1 — Upload a Document")

uploaded_file = st.file_uploader(
    "Choose a PDF file",
    type="pdf",
    # help text shown below the uploader
    help="Upload any PDF — manual, policy document, report, textbook."
)

# process the uploaded file only when a new file is uploaded
# st.session_state tracks whether this file has already been processed
if uploaded_file is not None:

    # check if this is a new file or the same one already processed
    # file name is used as a simple change detector
    if st.session_state.get("processed_file") != uploaded_file.name:

        with st.spinner(f"Processing {uploaded_file.name} — parsing, chunking, embedding..."):

            # run the full parsing pipeline
            chunks, corpus_texts, tokenized_corpus = process_uploaded_pdf(uploaded_file)

            # embed and store chunks in ChromaDB
            collection = index_chunks_in_chromadb(chunks)

            # save everything to session state so it persists across reruns
            st.session_state.processed_file    = uploaded_file.name
            st.session_state.collection        = collection
            st.session_state.corpus_texts      = corpus_texts
            st.session_state.tokenized_corpus  = tokenized_corpus
            st.session_state.chunk_count       = len(chunks)

            # clear previous chat history when a new document is loaded
            st.session_state.chat_history = []

        st.success(f"✅ {uploaded_file.name} processed — {len(chunks)} chunks indexed and ready.")

    else:
        # same file already processed — just confirm it is ready
        st.success(f"✅ {uploaded_file.name} — {st.session_state.chunk_count} chunks ready.")

# ── Step 2: Q&A ──
# only show the chat interface after a document has been successfully processed
if "collection" in st.session_state:

    st.divider()
    st.subheader("Step 2 — Ask a Question")

    # initialise chat history list if not already present
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # display all previous Q&A from this session
    for entry in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(entry["question"])
        with st.chat_message("assistant"):
            st.write(entry["answer"])
            # show retrieved source chunks in a collapsible section
            with st.expander("Sources retrieved"):
                st.caption(f"Rewritten query: {entry['rewritten_query']}")
                st.divider()
                for i, chunk in enumerate(entry["chunks"]):
                    st.markdown(f"**Chunk {i+1}**")
                    # show first 300 chars — keeps UI clean
                    st.caption(chunk[:300] + "...")
                    st.divider()

    # response mode toggle — LLM answer or raw source chunks
    mode = st.radio(
        "Response mode",
        ["Generated answer (LLM)", "Show exact source chunks only"],
        horizontal=True
    )

    # chat input box — fixed at bottom of screen
    query = st.chat_input("Ask a question about the document...")

    if query:

        # show the user's question immediately
        with st.chat_message("user"):
            st.write(query)

        with st.spinner("Retrieving relevant sections..."):
            # run the full hybrid retrieval pipeline
            retrieved_chunks, rewritten_query = hybrid_retrieve(
                query,
                st.session_state.collection,
                st.session_state.corpus_texts,
                st.session_state.tokenized_corpus
            )

        with st.chat_message("assistant"):

            if mode == "Generated answer (LLM)":
                with st.spinner("Generating answer..."):
                    # pass retrieved chunks to LLM and display generated answer
                    answer = generate_answer(query, retrieved_chunks)
                st.write(answer)

            else:
                # retrieval-only mode — show raw chunks with no LLM generation
                # useful for safety-critical documents where exact text matters
                answer = "[Source chunks shown directly — no LLM generation]"
                st.info("Showing exact source sections from the document:")
                for i, chunk in enumerate(retrieved_chunks):
                    st.markdown(f"**Section {i+1}**")
                    # display the full chunk text as-is from the document
                    st.info(chunk)

            # show retrieved source chunks in expander regardless of mode
            with st.expander("Sources retrieved"):
                st.caption(f"Rewritten query: {rewritten_query}")
                st.divider()
                for i, chunk in enumerate(retrieved_chunks):
                    st.markdown(f"**Chunk {i+1}**")
                    st.caption(chunk[:300] + "...")
                    st.divider()

        # save this Q&A to session history so it persists across reruns
        st.session_state.chat_history.append({
            "question":       query,
            "answer":         answer,
            "chunks":         retrieved_chunks,
            "rewritten_query": rewritten_query
        })

else:
    # no document uploaded yet — prompt the user to upload one
    st.info("Upload a PDF above to get started.")