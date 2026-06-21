import os
import re
from typing import List, Optional

import streamlit as st
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter


def get_video_id(url: str) -> Optional[str]:
    patterns = [
        r"v=([a-zA-Z0-9_-]{11})",
        r"youtu\.be/([a-zA-Z0-9_-]{11})",
        r"shorts/([a-zA-Z0-9_-]{11})",
        r"(?:v=|\/)([0-9A-Za-z_-]{11}).*",
        r"youtu\.be\/([0-9A-Za-z_-]{11})"
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None



def get_transcript(url):
    video_id = get_video_id(url)
    if not video_id:
        return None

    ytt_api = YouTubeTranscriptApi()

    try:
        transcript_list = ytt_api.list(video_id)

        # Try common English variants first
        try:
            transcript = transcript_list.find_manually_created_transcript(
                ["en", "en-IN", "en-US"]
            )
        except Exception:
            try:
                transcript = transcript_list.find_generated_transcript(
                    ["en", "en-IN", "en-US"]
                )
            except Exception:
                # Fallback: take any available transcript and translate if possible
                transcript = None
                for t in transcript_list:
                    transcript = t
                    break

        if transcript is None:
            return None

        # If the transcript is not English, try translating it to English
        if getattr(transcript, "language_code", None) != "en":
            try:
                transcript = transcript.translate("en")
            except Exception:
                pass

        return transcript.fetch()

    except Exception as e:
        print("Transcript error:", e)
        return None


def process_transcript(transcript) -> str:
    lines = []
    for item in transcript or []:
        if isinstance(item, dict):
            text = item.get("text", "").strip()
            start = item.get("start", "")
        else:
            text = getattr(item, "text", "").strip()
            start = getattr(item, "start", "")

        if text:
            lines.append(f"Text: {text} Start: {start}")

    return "\n".join(lines)


def chunk_transcript(processed_text: str, chunk_size: int = 1000, chunk_overlap: int = 80) -> List[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_text(processed_text)


@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


def create_faiss_index(chunks: List[str]):
    embeddings = get_embeddings()
    return FAISS.from_texts(chunks, embeddings)


def retrieve_context(question: str, faiss_index, k: int = 4) -> str:
    docs = faiss_index.similarity_search(question, k=k)
    return "\n\n".join(doc.page_content for doc in docs)


def get_llm():
    import os

    api_key = os.environ["GROQ_API_KEY"]

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing. Add it to your .env file or environment variables.")

    return ChatGroq(
        groq_api_key=api_key,
        model="llama-3.3-70b-versatile",
        temperature=0,
    )


def get_summary_chain():
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You summarize YouTube transcripts clearly and concisely."),
        ("user", "Summarize the following transcript in one well-structured paragraph.\n\n{transcript}")
    ])
    return prompt | llm | StrOutputParser()


def get_qa_chain():
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You answer questions only from the provided transcript context. If the answer is not in the context, say you cannot find it."),
        ("user", "Context:\n{context}\n\nQuestion:\n{question}")
    ])
    return prompt | llm | StrOutputParser()


def summarize_video(processed_text):

    chunks = chunk_transcript(
        processed_text,
        chunk_size=1000,
        chunk_overlap=100
    )

    summaries = []

    summary_chain = get_summary_chain()

    # Limit number of chunks to avoid Groq TPM errors
    for chunk in chunks[:10]:

        response = summary_chain.invoke({
            "transcript": chunk
        })

        summaries.append(response)

    combined_summary = "\n".join(summaries)

    final_response = summary_chain.invoke({
        "transcript": combined_summary
    })

    return final_response


def answer_question(processed_text: str, question: str) -> str:
    if not processed_text.strip():
        return "No transcript text available."

    if not question.strip():
        return "Please enter a question."

    chunks = chunk_transcript(processed_text)
    faiss_index = create_faiss_index(chunks)
    context = retrieve_context(question, faiss_index, k=4)

    qa_chain = get_qa_chain()
    return qa_chain.invoke({"context": context, "question": question})


def main():
    st.set_page_config(page_title="YouTube Summarizer + Q&A", layout="wide")
    st.title("YouTube Video Summarizer and Q&A")
    st.write("Enter a YouTube URL, fetch the transcript, summarize it, or ask questions grounded in the transcript.")

    if "processed_text" not in st.session_state:
        st.session_state.processed_text = ""
    if "raw_transcript" not in st.session_state:
        st.session_state.raw_transcript = None

    video_url = st.text_input("YouTube Video URL", placeholder="https://www.youtube.com/watch?v=VIDEO_ID")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Fetch Transcript"):
            if not (video_url and get_video_id(video_url)):
                st.error("Please enter a valid YouTube URL.")
            else:
                transcript = get_transcript(video_url)
                if transcript:
                    st.session_state.raw_transcript = transcript
                    st.session_state.processed_text = process_transcript(transcript)
                    st.success("Transcript fetched successfully.")
                else:
                    st.error("No transcript found for this video.")

    with col2:
        if st.button("Clear Transcript"):
            st.session_state.raw_transcript = None
            st.session_state.processed_text = ""
            st.success("Transcript cleared.")

    st.subheader("Transcript Preview")
    st.text_area(
        "Processed Transcript",
        value=st.session_state.processed_text,
        height=250,
        label_visibility="collapsed",
    )

    st.divider()

    if st.button("Summarize Video"):
        if not st.session_state.processed_text:
            st.warning("Fetch the transcript first.")
        else:
            with st.spinner("Generating summary..."):
                summary = summarize_video(st.session_state.processed_text)
                st.subheader("Video Summary")
                st.write(summary)

    question = st.text_input("Ask a Question About the Video", placeholder="What is the main idea?")
    if st.button("Ask Question"):
        if not st.session_state.processed_text:
            st.warning("Fetch the transcript first.")
        elif not question.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Finding the answer..."):
                answer = answer_question(st.session_state.processed_text, question)
                st.subheader("Answer")
                st.write(answer)


if __name__ == "__main__":
    main()
