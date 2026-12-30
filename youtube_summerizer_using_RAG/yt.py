"""
YouTube → RAG Pipeline
======================
Fetches a YouTube transcript, chunks it, embeds into FAISS,
and answers questions via a local Ollama LLM.

Flow:
  1. Fetch transcript from YouTube
  2. Split into overlapping chunks
  3. Embed chunks → build FAISS vector store
  4. Build a LangChain LCEL chain (retrieve → format → prompt → LLM → parse)
  5. Invoke the chain with user questions
"""

from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os 
import sys

load_dotenv()

EMB_MODEL = os.getenv("EMB_MODEL")
AI_MODEL  = os.getenv("AI_MODEL")
BASE_URL =  os.getenv("BASE_URL")

video_id = "Gfr50f6ZBvo" # only the ID, not full URL

# ─── Step 1: Fetch Transcript
def fetch_transcript(video_id: str) -> str:
    """Fetch and flatten the YouTube transcript to plain text."""
    try:
        transcript = YouTubeTranscriptApi().fetch(video_id, languages=["en"])
        return " ".join(snippet.text for snippet in transcript)
    except TranscriptsDisabled:
        print("No captions available for this video.")
        sys.exit(1)  # failure / error

transcript = fetch_transcript(video_id)
print(f"Transcript length: {len(transcript)} chars")


# ─── Step 2: Chunk
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.create_documents([transcript])
print(f"Created {len(chunks)} chunks")

# ─── Step 3: Embed & Build Vector Store
embeddings = OllamaEmbeddings(model=EMB_MODEL, base_url=BASE_URL)
vector_store = FAISS.from_documents(chunks, embeddings)

retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})


# ── Step 4: Build the LCEL Chain
llm = ChatOllama(model=AI_MODEL, base_url=BASE_URL, temperature=0.2)

prompt = PromptTemplate(
    template="""
      You are a helpful assistant.
      Answer ONLY from the provided transcript context.
      If the context is insufficient, just say you don't know.

      {context}
      Question: {question}
    """,
    input_variables = ['context', 'question']
)

def format_docs(retrieved_docs):  
  """Join retrieved Document objects into a single context string."""
  context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
  return context_text
  
parallel_chain = RunnableParallel({
    'context': retriever | RunnableLambda(format_docs),
    'question': RunnablePassthrough()
})

main_chain = parallel_chain | prompt | llm | StrOutputParser()

print (main_chain.invoke('Can you summarize the video') )

# # ── Step 5: Ask Questions ──
# for q in ["is nuclear fusion discussed?", "who is Demis", "summarize the video"]:
#     print(f"\nQ: {q}\nA: {main_chain.invoke(q)}") 