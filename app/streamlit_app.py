"""Interactive Streamlit web UI for Abstractive Text Summarization."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import requests
import streamlit as st

# Ensure project root is importable when launched via `streamlit run app/streamlit_app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import TextPreprocessor
from src.summarizer import AbstractiveSummarizer, load_config

SAMPLE_ARTICLE = (
    "Artificial intelligence has rapidly transformed how organizations process "
    "unstructured text data. Modern encoder-decoder Transformer architectures, "
    "such as BART, PEGASUS, and Longformer Encoder-Decoder (LED), can generate "
    "fluent, concise summaries that paraphrase key ideas rather than merely "
    "copying sentences verbatim. However, standard Transformer models impose "
    "strict input token limits, typically 512 or 1,024 tokens, which makes "
    "summarizing lengthy reports, research papers, or legal contracts challenging. "
    "To overcome this limitation, hierarchical map-reduce summarization splits "
    "long documents along sentence boundaries with overlapping context windows, "
    "summarizes each segment independently, and then synthesizes those intermediate "
    "summaries into a coherent final abstract. Combined with configurable beam-search "
    "decoding parameters such as beam width, n-gram repetition penalties, and "
    "length penalties, teams can tune summary style and conciseness to match "
    "their exact domain requirements."
)


@st.cache_resource(show_spinner="Loading Hugging Face model...")
def get_local_summarizer(model_name: str) -> AbstractiveSummarizer:
    """Cache loaded AbstractiveSummarizer instances across Streamlit reruns."""
    return AbstractiveSummarizer(model_name=model_name)


def summarize_via_api(
    api_url: str,
    payload: dict[str, Any],
    uploaded_file: Any = None,
) -> dict[str, Any]:
    """Send a summarization request to the FastAPI backend."""
    base = api_url.rstrip("/")
    if uploaded_file is not None:
        files = {
            "file": (
                uploaded_file.name,
                uploaded_file.getvalue(),
                uploaded_file.type or "application/octet-stream",
            )
        }
        form_data = {k: str(v) for k, v in payload.items() if v is not None}
        response = requests.post(
            f"{base}/summarize/file",
            files=files,
            data=form_data,
            timeout=300,
        )
    else:
        response = requests.post(
            f"{base}/summarize",
            json=payload,
            timeout=300,
        )

    if not response.ok:
        detail = response.text
        try:
            detail = response.json().get("detail", detail)
        except ValueError:
            pass
        raise RuntimeError(f"API error ({response.status_code}): {detail}")
    return response.json()


def render_results(result: dict[str, Any]) -> None:
    """Display summary, metrics, download button, and intermediate chunks."""
    st.subheader("Generated Summary")
    st.success(result["summary"])

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Input Words", f"{result['input_words']:,}")
    col2.metric("Summary Words", f"{result['summary_words']:,}")
    col3.metric("Compression Ratio", f"{result['compression_ratio']:.2f}")
    col4.metric("Chunks", str(result["num_chunks"]))
    col5.metric("Latency", f"{result['latency_seconds']:.2f}s")

    st.download_button(
        label="Download Summary (.txt)",
        data=result["summary"],
        file_name="summary.txt",
        mime="text/plain",
    )

    chunk_summaries = result.get("chunk_summaries") or []
    if chunk_summaries:
        with st.expander(
            f"Intermediate Chunk Summaries ({len(chunk_summaries)} chunks)"
        ):
            for idx, chunk_sum in enumerate(chunk_summaries, start=1):
                st.markdown(f"**Chunk {idx}**")
                st.write(chunk_sum)


def main() -> None:
    st.set_page_config(
        page_title="Abstractive Text Summarizer",
        page_icon="📝",
        layout="wide",
    )

    cfg = load_config()
    models_cfg = cfg.get("models", {})
    registry = models_cfg.get("registry", {})
    model_options = list(registry.keys()) or [
        "sshleifer/distilbart-cnn-12-6",
        "facebook/bart-large-cnn",
        "google/pegasus-xsum",
        "allenai/led-base-16384",
    ]
    gen_defaults = cfg.get("generation", {})
    chunk_defaults = cfg.get("chunking", {})

    st.title("Abstractive Text Summarization")
    st.caption(
        "Powered by Hugging Face Transformers with sentence-aware overlapping "
        "chunking and hierarchical map-reduce."
    )

    with st.sidebar:
        st.header("Configuration")

        execution_mode = st.radio(
            "Execution Mode",
            options=["Local Pipeline", "FastAPI Backend"],
            index=0,
        )
        api_url = "http://localhost:8000"
        if execution_mode == "FastAPI Backend":
            api_url = st.text_input("FastAPI Base URL", value=api_url)

        selected_model = st.selectbox(
            "Model",
            options=model_options,
            index=0,
        )
        if selected_model in registry:
            st.info(registry[selected_model].get("description", ""))

        st.divider()
        st.subheader("Beam Search Decoding")
        num_beams = st.slider(
            "num_beams",
            min_value=1,
            max_value=8,
            value=int(gen_defaults.get("num_beams", 4)),
        )
        no_repeat_ngram_size = st.slider(
            "no_repeat_ngram_size",
            min_value=0,
            max_value=6,
            value=int(gen_defaults.get("no_repeat_ngram_size", 3)),
        )
        length_penalty = st.slider(
            "length_penalty",
            min_value=0.5,
            max_value=4.0,
            value=float(gen_defaults.get("length_penalty", 2.0)),
            step=0.1,
        )

        model_meta = registry.get(selected_model, {})
        default_min = int(
            model_meta.get("default_min_length", gen_defaults.get("min_length", 40))
        )
        default_max = int(
            model_meta.get("default_max_length", gen_defaults.get("max_length", 160))
        )

        min_length = st.number_input(
            "min_length",
            min_value=5,
            max_value=512,
            value=default_min,
            step=5,
        )
        max_length = st.number_input(
            "max_length",
            min_value=10,
            max_value=1024,
            value=default_max,
            step=10,
        )
        early_stopping = st.checkbox(
            "early_stopping",
            value=bool(gen_defaults.get("early_stopping", True)),
        )

        st.divider()
        st.subheader("Long-Document Chunking")
        overlap_sentences = st.slider(
            "overlap_sentences",
            min_value=0,
            max_value=5,
            value=int(chunk_defaults.get("overlap_sentences", 2)),
        )

    tab_text, tab_file = st.tabs(["Paste Text", "Upload Document (.txt / .pdf)"])

    with tab_text:
        if st.button("Load Sample Article"):
            st.session_state["input_text"] = SAMPLE_ARTICLE

        input_text = st.text_area(
            "Enter or paste text to summarize",
            key="input_text",
            height=280,
            placeholder="Paste an article, report, or paper abstract here...",
        )

        if input_text.strip():
            stats = TextPreprocessor().compute_text_stats(input_text)
            st.caption(
                f"Words: {stats['word_count']:,} | "
                f"Sentences: {stats['sentence_count']:,} | "
                f"Characters: {stats['char_count']:,}"
            )

        if st.button("Summarize Text", type="primary", disabled=not input_text.strip()):
            with st.spinner("Generating abstractive summary..."):
                try:
                    if execution_mode == "Local Pipeline":
                        summarizer = get_local_summarizer(selected_model)
                        res = summarizer.summarize(
                            input_text,
                            overlap_sentences=overlap_sentences,
                            num_beams=num_beams,
                            no_repeat_ngram_size=no_repeat_ngram_size,
                            length_penalty=length_penalty,
                            min_length=int(min_length),
                            max_length=int(max_length),
                            early_stopping=early_stopping,
                        )
                        result_dict = res.to_dict()
                    else:
                        result_dict = summarize_via_api(
                            api_url,
                            payload={
                                "text": input_text,
                                "model_name": selected_model,
                                "num_beams": num_beams,
                                "no_repeat_ngram_size": no_repeat_ngram_size,
                                "length_penalty": length_penalty,
                                "min_length": int(min_length),
                                "max_length": int(max_length),
                                "early_stopping": early_stopping,
                                "overlap_sentences": overlap_sentences,
                            },
                        )
                    render_results(result_dict)
                except Exception as exc:
                    st.error(f"Summarization failed: {exc}")

    with tab_file:
        uploaded_file = st.file_uploader(
            "Choose a .txt, .md, or .pdf file",
            type=["txt", "md", "pdf"],
        )

        if st.button(
            "Summarize Document",
            type="primary",
            disabled=uploaded_file is None,
        ):
            with st.spinner("Extracting text and generating summary..."):
                try:
                    if execution_mode == "Local Pipeline":
                        prep = TextPreprocessor()
                        extracted = prep.extract_text_from_file(
                            uploaded_file.getvalue(),
                            filename=uploaded_file.name,
                        )
                        summarizer = get_local_summarizer(selected_model)
                        res = summarizer.summarize(
                            extracted,
                            overlap_sentences=overlap_sentences,
                            num_beams=num_beams,
                            no_repeat_ngram_size=no_repeat_ngram_size,
                            length_penalty=length_penalty,
                            min_length=int(min_length),
                            max_length=int(max_length),
                            early_stopping=early_stopping,
                        )
                        result_dict = res.to_dict()
                    else:
                        result_dict = summarize_via_api(
                            api_url,
                            payload={
                                "model_name": selected_model,
                                "num_beams": num_beams,
                                "no_repeat_ngram_size": no_repeat_ngram_size,
                                "length_penalty": length_penalty,
                                "min_length": int(min_length),
                                "max_length": int(max_length),
                                "early_stopping": early_stopping,
                                "overlap_sentences": overlap_sentences,
                            },
                            uploaded_file=uploaded_file,
                        )
                    render_results(result_dict)
                except Exception as exc:
                    st.error(f"Document summarization failed: {exc}")


if __name__ == "__main__":
    main()
