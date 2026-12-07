import re
import streamlit as st

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama

from ddgs import DDGS


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Document and Web Search Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI Document and Web Search Chatbot")

st.write(
    "Upload your resume or PDF documents, ask questions about them, "
    "check grammar, or ask general questions using AI."
)


# ============================================================
# CONFIGURATION
# ============================================================

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

OLLAMA_MODEL_NAME = "gemma:2b"

CHUNK_SIZE = 800

CHUNK_OVERLAP = 150


# ============================================================
# SESSION STATE
# ============================================================

if "vector_db" not in st.session_state:
    st.session_state.vector_db = None

if "document_text" not in st.session_state:
    st.session_state.document_text = ""

if "document_names" not in st.session_state:
    st.session_state.document_names = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "processed_files" not in st.session_state:
    st.session_state.processed_files = []


# ============================================================
# SENTENCE TRANSFORMER EMBEDDINGS
# ============================================================

@st.cache_resource
def load_embedding_model():

    return SentenceTransformer(EMBEDDING_MODEL_NAME)


class SentenceTransformerEmbeddings(Embeddings):

    def __init__(self, model):

        self.model = model

    def embed_documents(self, texts):

        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        return embeddings.tolist()

    def embed_query(self, text):

        embedding = self.model.encode(
            text,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        return embedding.tolist()


@st.cache_resource
def load_embeddings():

    model = load_embedding_model()

    return SentenceTransformerEmbeddings(model)


# ============================================================
# LOAD OLLAMA MODEL
# ============================================================

@st.cache_resource
def load_llm():

    return ChatOllama(
        model=OLLAMA_MODEL_NAME,
        temperature=0.1,
        num_predict=800
    )


# ============================================================
# PDF TEXT EXTRACTION
# ============================================================

def extract_pdf_text(uploaded_file):

    reader = PdfReader(uploaded_file)

    extracted_text = []

    for page_number, page in enumerate(reader.pages, start=1):

        try:

            page_text = page.extract_text()

            if page_text:

                extracted_text.append(
                    f"\n--- Page {page_number} ---\n{page_text}"
                )

        except Exception as error:

            st.warning(
                f"Could not extract text from page {page_number}: {error}"
            )

    return "\n".join(extracted_text)


# ============================================================
# PROCESS UPLOADED PDF DOCUMENTS
# ============================================================

def process_documents(uploaded_files):

    if not uploaded_files:

        st.warning("Please upload at least one PDF document.")

        return

    all_documents = []

    all_text = []

    document_names = []

    progress = st.progress(0)

    status = st.empty()

    try:

        total_files = len(uploaded_files)

        for index, uploaded_file in enumerate(uploaded_files):

            status.write(
                f"Reading document: {uploaded_file.name}"
            )

            text = extract_pdf_text(uploaded_file)

            if not text.strip():

                st.warning(
                    f"No readable text found in {uploaded_file.name}. "
                    "It may be a scanned PDF."
                )

                continue

            all_text.append(
                f"\nDOCUMENT: {uploaded_file.name}\n{text}"
            )

            document_names.append(uploaded_file.name)

            all_documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": uploaded_file.name
                    }
                )
            )

            progress.progress(
                int(((index + 1) / total_files) * 40)
            )

        if not all_documents:

            st.error(
                "No readable text was found in the uploaded PDFs."
            )

            return

        # Split documents into smaller chunks.

        status.write("Splitting documents into chunks...")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP
        )

        chunks = splitter.split_documents(all_documents)

        if not chunks:

            st.error("Could not create document chunks.")

            return

        progress.progress(55)

        # Create embeddings.

        status.write("Creating embeddings...")

        embeddings = load_embeddings()

        progress.progress(75)

        # Build FAISS vector database.

        status.write("Building FAISS vector database...")

        vector_db = FAISS.from_documents(
            documents=chunks,
            embedding=embeddings
        )

        progress.progress(100)

        # Save everything in Streamlit session state.

        st.session_state.vector_db = vector_db

        st.session_state.document_text = "\n".join(all_text)

        st.session_state.document_names = document_names

        st.session_state.processed_files = document_names

        status.success("Documents processed successfully!")

        st.success(
            f"Processed {len(document_names)} PDF document(s) "
            f"and created {len(chunks)} searchable chunks."
        )

    except Exception as error:

        status.empty()

        st.error(
            f"Error processing documents: {error}"
        )


# ============================================================
# DOCUMENT QUESTION DETECTION
# ============================================================

def is_document_question(question):

    q = question.lower().strip()

    document_keywords = [

        "my resume",
        "my cv",
        "my projects",
        "my project",
        "my technical skills",
        "my skills",
        "my education",
        "my experience",
        "my qualification",
        "my qualifications",
        "my internship",
        "my certifications",
        "my certificate",
        "my achievements",
        "my strengths",
        "my weaknesses",
        "my contact details",
        "my personal details",
        "my technical knowledge",
        "my academic details",
        "in my resume",
        "in my cv",
        "according to my resume",
        "according to my cv",
        "uploaded document",
        "uploaded pdf",
        "uploaded file",
        "this document",
        "this resume",
        "this cv",
        "from my resume",
        "from my document",
        "from the pdf",
        "from the resume",
        "from the document",
        "what projects",
        "which projects",
        "what are my technical",
        "what skills",
        "what technologies",
        "which technologies",
        "what is mentioned in my",
        "explain my project",
        "explain my projects",
        "explain my resume",
        "summarize my resume",
        "summarize this document",
        "summarize the pdf",
        "how many projects",
        "list my projects",
        "list my skills",
        "tell me about my project",
        "tell me about my projects",
        "tell me about my resume",
        "check my resume",
        "correct my resume"

    ]

    return any(
        keyword in q
        for keyword in document_keywords
    )


# ============================================================
# TECHNICAL SKILLS QUESTIONS
# ============================================================

def is_skills_question(question):

    q = question.lower().strip()

    patterns = [

        r"\bwhat are my technical skills\b",
        r"\bwhat are my skills\b",
        r"\blist my skills\b",
        r"\blist my technical skills\b",
        r"\bwhich technologies do i know\b",
        r"\bwhat technologies do i know\b",
        r"\bwhat programming languages do i know\b",
        r"\bwhat tools do i know\b",
        r"\bwhat skills are mentioned\b",
        r"\bmy technical skills\b"

    ]

    return any(
        re.search(pattern, q)
        for pattern in patterns
    )


def answer_skills_question(question, document_text, llm):

    prompt = f"""
You are a resume analysis assistant.

Answer the user's question using ONLY the uploaded resume text.

RESUME TEXT:
{document_text}

USER QUESTION:
{question}

INSTRUCTIONS:

1. Extract all technical skills explicitly mentioned in the resume.
2. Include programming languages, frameworks, databases,
   tools, libraries, and technologies where available.
3. Include every relevant skill, not just the first few.
4. Do not invent skills that are not mentioned.
5. Use clear headings and bullet points.
6. If a category is not present, do not invent it.
7. If the information is missing, say it is not mentioned.
8. Answer directly.

ANSWER:
"""

    response = llm.invoke(prompt)

    return response.content


# ============================================================
# PROJECT QUESTIONS
# ============================================================

def is_project_question(question):

    q = question.lower()

    keywords = [

        "project",
        "projects",
        "developed",
        "implemented",
        "built",
        "created",
        "application",
        "system",
        "architecture",
        "technologies used",
        "tech stack"

    ]

    return any(
        keyword in q
        for keyword in keywords
    )


def answer_project_question(question, document_text, llm):

    prompt = f"""
You are an assistant that explains projects mentioned in a resume.

RESUME TEXT:
{document_text}

USER QUESTION:
{question}

INSTRUCTIONS:

1. Identify all projects relevant to the question.
2. If the user asks for all projects, list EVERY project mentioned.
3. Do not stop after explaining only the first project.
4. For each project, explain:
   - Project name
   - Purpose
   - Technologies used
   - Main features
   - How it works
5. Include only information supported by the resume.
6. Do not invent project names, features, or results.
7. If a specific detail is missing, say it is not mentioned.
8. Use simple English suitable for a fresher's interview.
9. If the user asks about only one specific project,
   focus on that project.
10. Answer the exact question.

ANSWER:
"""

    response = llm.invoke(prompt)

    return response.content


# ============================================================
# RETRIEVE RELEVANT DOCUMENT CHUNKS
# ============================================================

def retrieve_documents(question, vector_db, k=5):

    if vector_db is None:

        return []

    try:

        results = vector_db.similarity_search(
            question,
            k=k
        )

        return results

    except Exception as error:

        st.error(
            f"Document retrieval error: {error}"
        )

        return []


# ============================================================
# GENERAL DOCUMENT QUESTION ANSWERING
# ============================================================

def answer_document_question(question, vector_db, document_text, llm):

    if not document_text.strip():

        return "Please upload and process a PDF document first."

    # Use the entire extracted text for resume-level questions.
    # This helps the chatbot identify multiple projects and skills.

    if is_skills_question(question):

        return answer_skills_question(
            question,
            document_text,
            llm
        )

    if is_project_question(question):

        return answer_project_question(
            question,
            document_text,
            llm
        )

    # Retrieve relevant chunks for other document questions.

    retrieved_docs = retrieve_documents(
        question,
        vector_db,
        k=6
    )

    if not retrieved_docs:

        context = document_text[:20000]

    else:

        context = "\n\n".join(
            doc.page_content
            for doc in retrieved_docs
        )

    prompt = f"""
You are an intelligent document question-answering assistant.

Answer the user's question using the supplied document context.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

INSTRUCTIONS:

1. Understand the question carefully.
2. Answer directly and clearly.
3. Use the document context for questions about the document.
4. Do not invent facts, dates, qualifications, or achievements.
5. If the requested information is not present,
   clearly say it was not found in the uploaded document.
6. If the user asks for a list, include all relevant items
   found in the provided context.
7. If the user asks for a correction, provide the corrected text.
8. Do not return unrelated grammar advice instead of the answer.
9. Use simple English.

ANSWER:
"""

    response = llm.invoke(prompt)

    return response.content


# ============================================================
# GRAMMAR AND SPELLING CHECK
# ============================================================

def is_grammar_question(question):

    q = question.lower().strip()

    keywords = [

        "grammar",
        "grammatical error",
        "spelling mistake",
        "spelling error",
        "correct this sentence",
        "correct my sentence",
        "correct this text",
        "check grammar",
        "check spelling",
        "proofread",
        "rewrite correctly",
        "is this sentence correct",
        "is there any mistake",
        "improve this sentence"

    ]

    return any(
        keyword in q
        for keyword in keywords
    )


def check_document_grammar(question, document_text, llm):

    prompt = f"""
You are an English grammar and spelling correction assistant.

DOCUMENT TEXT:
{document_text}

USER QUESTION:
{question}

INSTRUCTIONS:

1. Understand exactly what the user is asking.
2. If the user asks whether there are grammar or spelling errors,
   identify the actual errors in the document.
3. Provide the corrected sentence or text.
4. Explain the corrections briefly when useful.
5. If the user asks to correct the resume, correct the relevant
   wording while preserving the original meaning.
6. Do not replace the answer with unrelated grammar advice.
7. Do not correct text that is already correct just to make changes.
8. Never invent information about the user's education, projects,
   experience, or achievements.
9. If the user provides a specific sentence in the question,
   correct that sentence.
10. If the question concerns the uploaded resume, inspect its text.

ANSWER FORMAT:

If errors are found:
Original:
Corrected:
Explanation:

If no errors are found:
State that no clear spelling or grammar errors were found.

ANSWER:
"""

    response = llm.invoke(prompt)

    return response.content


# ============================================================
# INTERNET SEARCH
# ============================================================

def search_web(query, max_results=5):

    search_results = []

    try:

        with DDGS() as ddgs:

            results = ddgs.text(
                query,
                max_results=max_results
            )

            for result in results:

                search_results.append({

                    "title": result.get(
                        "title",
                        "Untitled result"
                    ),

                    "body": result.get(
                        "body",
                        ""
                    ),

                    "href": result.get(
                        "href",
                        ""
                    )

                })

    except Exception as error:

        st.warning(
            f"Internet search failed: {error}"
        )

    return search_results


def answer_web_question(question, llm):

    with st.spinner("Searching the internet..."):

        results = search_web(
            question,
            max_results=5
        )

    if not results:

        return (
            "I could not retrieve web search results right now. "
            "Please check your internet connection and try again."
        )

    search_context = ""

    for index, result in enumerate(results, start=1):

        search_context += f"""
SOURCE {index}
Title: {result['title']}
Information: {result['body']}
URL: {result['href']}

"""

    prompt = f"""
You are an AI assistant that answers questions using internet search results.

USER QUESTION:
{question}

WEB SEARCH RESULTS:
{search_context}

INSTRUCTIONS:

1. Answer the user's actual question.
2. Use relevant information from the search results.
3. Do not simply copy the search snippets.
4. Combine related information into a clear answer.
5. Do not invent facts that are unsupported by the results.
6. If the search results do not contain enough information,
   explain that the available information is limited.
7. Use simple English.
8. Include useful source links in your response.
9. Do not answer with unrelated definitions.
10. Answer directly.

ANSWER:
"""

    response = llm.invoke(prompt)

    answer = response.content

    # Add source links explicitly.

    answer += "\n\n### Sources\n"

    for index, result in enumerate(results, start=1):

        if result["href"]:

            answer += (
                f"\n{index}. [{result['title']}]"
                f"({result['href']})"
            )

    return answer


# ============================================================
# GENERAL AI QUESTION ANSWERING
# ============================================================

def answer_general_question(question, llm):

    q = question.lower().strip()

    # Special handling for RAG to prevent the wrong definition.

    rag_question = (
        re.search(r"\brag\b", q)
        and any(
            word in q
            for word in [
                "what",
                "mean",
                "meaning",
                "stands for",
                "define",
                "explain",
                "full form"
            ]
        )
    )

    if rag_question:

        return """
## What is RAG?

**RAG stands for Retrieval-Augmented Generation.**

RAG is an AI technique that helps a language model answer
questions using relevant information retrieved from documents
or other knowledge sources.

### How does RAG work?

1. **Upload documents:** The user uploads a PDF or another supported document.
2. **Extract text:** The application extracts text from the document.
3. **Create embeddings:** Sentence Transformers converts text into numerical representations.
4. **Store information:** FAISS stores the embeddings for similarity searching.
5. **Retrieve information:** When the user asks a question, the application retrieves relevant document sections.
6. **Generate an answer:** The retrieved information is provided to the Gemma language model, which generates the answer.

### Example from this chatbot

Suppose you upload your resume and ask:

"What are my technical skills?"

The chatbot searches your resume, retrieves the relevant sections,
and uses Gemma to generate an answer based on your actual skills.

**Technologies used in this project:**
- Python
- Streamlit
- PyPDF
- Sentence Transformers
- FAISS
- LangChain
- Ollama
- Gemma 2B

In this context, RAG means Retrieval-Augmented Generation,
not Red-Amber-Green project status reporting.
"""

    prompt = f"""
You are an intelligent AI assistant.

You help users with:
- Artificial intelligence
- Machine learning
- Programming
- Software development
- Python
- Java
- SQL
- Web development
- Technical interview preparation
- General knowledge

USER QUESTION:
{question}

INSTRUCTIONS:

1. Understand the question before answering.
2. Answer the actual question directly.
3. Use the most relevant meaning of technical terms.
4. For programming and AI questions, prioritize the
   software development context.
5. For technical concepts, explain what they mean,
   how they work, and give a simple example when useful.
6. Use beginner-friendly English.
7. Avoid unrelated definitions.
8. Do not claim to have searched the internet unless
   actual web search results were provided.
9. If the question is ambiguous, explain the likely meaning
   in the current technical context.
10. Do not begin your answer with phrases like
    "Sure, here's the answer to the user's question."
11. Answer naturally, as if speaking directly to the user.

ANSWER:
"""

    response = llm.invoke(prompt)

    return response.content


# ============================================================
# DECIDE WHETHER TO SEARCH THE WEB
# ============================================================

def should_search_web(question, web_search_enabled):

    if not web_search_enabled:

        return False

    q = question.lower().strip()

    # Questions about the uploaded resume should be answered
    # from the document, not from internet search.

    if is_document_question(question):

        return False

    # Current-information queries should use the web.

    web_keywords = [

        "latest",
        "current",
        "today",
        "yesterday",
        "this week",
        "this month",
        "2026",
        "2027",
        "recent news",
        "latest news",
        "latest version",
        "job openings",
        "software jobs",
        "jobs available",
        "company information",
        "search the web",
        "search internet",
        "on the internet",
        "online search",
        "who is the current",
        "current price",
        "current CEO",
        "current president",
        "weather today",
        "live updates"

    ]

    if any(
        keyword in q
        for keyword in web_keywords
    ):

        return True

    # Explicit web-search instructions.

    explicit_search_phrases = [

        "search for",
        "search online",
        "search the internet",
        "look up online",
        "find online",
        "google search",
        "find on google",
        "from the internet",
        "from google"

    ]

    if any(
        phrase in q
        for phrase in explicit_search_phrases
    ):

        return True

    return False


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("📄 Document Settings")

    uploaded_files = st.file_uploader(
        "Upload PDF document(s)",
        type=["pdf"],
        accept_multiple_files=True
    )

    process_button = st.button(
        "Process Documents",
        use_container_width=True
    )

    if process_button:

        if uploaded_files:

            process_documents(uploaded_files)

        else:

            st.warning(
                "Please upload at least one PDF first."
            )

    st.divider()

    st.header("🌐 Web Search")

    web_search_enabled = st.checkbox(
        "Enable internet search",
        value=True,
        help=(
            "Allows the chatbot to search the internet "
            "for current information and online queries."
        )
    )

    st.divider()

    st.header("📚 Processed Documents")

    if st.session_state.document_names:

        for filename in st.session_state.document_names:

            st.write(f"📄 {filename}")

    else:

        st.info("No documents processed yet.")

    st.divider()

    if st.button(
        "Clear Chat",
        use_container_width=True
    ):

        st.session_state.chat_history = []

        st.rerun()

    if st.button(
        "Clear Documents",
        use_container_width=True
    ):

        st.session_state.vector_db = None

        st.session_state.document_text = ""

        st.session_state.document_names = []

        st.session_state.processed_files = []

        st.rerun()


# ============================================================
# CHAT HISTORY DISPLAY
# ============================================================

for message in st.session_state.chat_history:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# ============================================================
# CHAT INPUT
# ============================================================

question = st.chat_input(
    "Ask about your resume, projects, AI, programming, or anything else..."
)


# ============================================================
# PROCESS USER QUESTION
# ============================================================

if question:

    # Display the user message.

    st.session_state.chat_history.append({

        "role": "user",

        "content": question

    })

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        answer_placeholder = st.empty()

        try:

            with st.spinner("Thinking..."):

                llm = load_llm()

                # --------------------------------------------
                # ROUTE 1: GRAMMAR AND SPELLING
                # --------------------------------------------

                if (
                    st.session_state.document_text
                    and is_grammar_question(question)
                    and is_document_question(question)
                ):

                    answer = check_document_grammar(
                        question,
                        st.session_state.document_text,
                        llm
                    )

                # --------------------------------------------
                # ROUTE 2: QUESTIONS ABOUT THE DOCUMENT
                # --------------------------------------------

                elif (
                    st.session_state.document_text
                    and is_document_question(question)
                ):

                    answer = answer_document_question(
                        question,
                        st.session_state.vector_db,
                        st.session_state.document_text,
                        llm
                    )

                # --------------------------------------------
                # ROUTE 3: INTERNET SEARCH
                # --------------------------------------------

                elif should_search_web(
                    question,
                    web_search_enabled
                ):

                    answer = answer_web_question(
                        question,
                        llm
                    )

                # --------------------------------------------
                # ROUTE 4: GENERAL AI QUESTIONS
                # --------------------------------------------

                else:

                    answer = answer_general_question(
                        question,
                        llm
                    )

            answer_placeholder.markdown(answer)

            # Save assistant response to chat history.

            st.session_state.chat_history.append({

                "role": "assistant",

                "content": answer

            })

        except Exception as error:

            error_message = (
                f"An error occurred: {error}\n\n"
                "Please check that Ollama is running and "
                "the Gemma model is installed."
            )

            answer_placeholder.error(error_message)

            st.session_state.chat_history.append({

                "role": "assistant",

                "content": error_message

            })


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "AI Document and Web Search Chatbot | "
    "Python • Streamlit • FAISS • Sentence Transformers • "
    "LangChain • Ollama • Gemma 2B"
)