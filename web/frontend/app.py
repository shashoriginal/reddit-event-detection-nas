"""
Streamlit Frontend for Reddit Event Detection and Summarization

Author: Shashank Raj
Department of Computer Science Engineering
Michigan State University

This module provides a web interface for event detection and summarization.
"""

import streamlit as st
import requests
import json
from typing import List, Optional

# Page configuration
st.set_page_config(
    page_title="Reddit Event Detection & Summarization",
    layout="wide"
)

# API endpoint (configurable)
API_URL = "http://localhost:8000"
if "API_URL" not in st.session_state:
    st.session_state.API_URL = API_URL


def check_api_health() -> bool:
    """Check if API is available."""
    try:
        response = requests.get(f"{st.session_state.API_URL}/health", timeout=2)
        return response.status_code == 200
    except:
        return False


def detect_event(text: str) -> Optional[dict]:
    """Detect event in text."""
    try:
        response = requests.post(
            f"{st.session_state.API_URL}/detect",
            json={"text": text},
            timeout=30
        )
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"API Error: {response.status_code} - {response.text}")
            return None
    except requests.exceptions.RequestException as e:
        st.error(f"Connection error: {e}")
        return None


def summarize_texts(texts: List[str]) -> Optional[List[str]]:
    """Summarize texts."""
    try:
        response = requests.post(
            f"{st.session_state.API_URL}/summarize",
            json={"texts": texts},
            timeout=60
        )
        if response.status_code == 200:
            result = response.json()
            return result.get("summaries", [])
        else:
            st.error(f"API Error: {response.status_code} - {response.text}")
            return None
    except requests.exceptions.RequestException as e:
        st.error(f"Connection error: {e}")
        return None


def detect_and_summarize(texts: List[str], group_by_event: bool = False) -> Optional[dict]:
    """Detect events and summarize texts."""
    try:
        response = requests.post(
            f"{st.session_state.API_URL}/detect-and-summarize",
            json={"texts": texts, "group_by_event": group_by_event},
            timeout=90
        )
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"API Error: {response.status_code} - {response.text}")
            return None
    except requests.exceptions.RequestException as e:
        st.error(f"Connection error: {e}")
        return None


# Main app
st.title("Reddit Event Detection & Summarization")
st.markdown("---")

# Sidebar for API configuration
with st.sidebar:
    st.header("Configuration")
    api_url = st.text_input(
        "API URL",
        value=st.session_state.API_URL,
        help="Backend API URL"
    )
    st.session_state.API_URL = api_url
    
    # Check API health
    if st.button("Check API Status"):
        if check_api_health():
            st.success("API is online")
        else:
            st.error("API is offline")
    
    st.markdown("---")
    st.markdown("### About")
    st.markdown("""
    This tool detects events and generates summaries from Reddit posts using:
    - **Event Detection**: Neural network-based event classification
    - **Summarization**: T5 transformer-based abstractive summarization
    
    Made by Shashank Raj
    """)

# Main content area
if not check_api_health():
    st.warning("API is not available. Please start the FastAPI server first.")
    st.code("python web/api/main.py", language="bash")
    st.stop()

# Tabs for different functionalities
tab1, tab2, tab3 = st.tabs(["Event Detection", "Summarization", "Full Pipeline"])

# Tab 1: Event Detection
with tab1:
    st.header("Detect Events in Text")
    st.markdown("Enter text to detect the type of event.")
    
    text_input = st.text_area(
        "Enter text:",
        height=150,
        placeholder="Paste your Reddit post text here..."
    )
    
    col1, col2 = st.columns([1, 4])
    with col1:
        detect_button = st.button("Detect Event", type="primary")
    
    if detect_button and text_input:
        with st.spinner("Detecting event..."):
            result = detect_event(text_input)
        
        if result:
            st.success("Event detected!")
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Predicted Event Class", result["prediction"])
            with col2:
                st.metric("Confidence", f"{result['confidence']:.2%}")
            
            # Show probabilities
            if "probabilities" in result:
                with st.expander("View all class probabilities"):
                    probs = result["probabilities"]
                    # Sort by probability
                    sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)
                    for class_name, prob in sorted_probs[:10]:  # Top 10
                        st.progress(prob, text=f"{class_name}: {prob:.2%}")

# Tab 2: Summarization
with tab2:
    st.header("Summarize Texts")
    st.markdown("Enter one or more texts to generate summaries.")
    
    input_mode = st.radio(
        "Input mode:",
        ["Single Text", "Multiple Texts"],
        horizontal=True
    )
    
    if input_mode == "Single Text":
        text_input = st.text_area(
            "Enter text to summarize:",
            height=200,
            placeholder="Paste text here..."
        )
        texts = [text_input] if text_input else []
    else:
        text_input = st.text_area(
            "Enter texts (one per line):",
            height=200,
            placeholder="Text 1\nText 2\nText 3..."
        )
        texts = [t.strip() for t in text_input.split("\n") if t.strip()] if text_input else []
    
    summarize_button = st.button("Generate Summaries", type="primary")
    
    if summarize_button and texts:
        with st.spinner("Generating summaries..."):
            summaries = summarize_texts(texts)
        
        if summaries:
            st.success(f"Generated {len(summaries)} summary(ies)!")
            for i, (text, summary) in enumerate(zip(texts, summaries), 1):
                with st.expander(f"Text {i} Summary", expanded=(len(texts) == 1)):
                    st.markdown(f"**Original:** {text[:200]}{'...' if len(text) > 200 else ''}")
                    st.markdown(f"**Summary:** {summary}")

# Tab 3: Full Pipeline
with tab3:
    st.header("Full Pipeline: Detect & Summarize")
    st.markdown("Detect events and generate summaries in one go.")
    
    text_input = st.text_area(
        "Enter texts (one per line):",
        height=200,
        placeholder="Text 1\nText 2\nText 3..."
    )
    
    group_by_event = st.checkbox(
        "Group summaries by event label",
        help="If enabled, texts with the same event label will be grouped and summarized together"
    )
    
    pipeline_button = st.button("Run Pipeline", type="primary")
    
    if pipeline_button and text_input:
        texts = [t.strip() for t in text_input.split("\n") if t.strip()]
        
        with st.spinner("Processing..."):
            result = detect_and_summarize(texts, group_by_event=group_by_event)
        
        if result:
            st.success("Processing complete!")
            
            # Display results
            st.subheader("Results")
            
            # Individual results
            for i, (text, pred, conf, summary) in enumerate(
                zip(texts, result["predictions"], result["confidences"], result["summaries"]), 1
            ):
                with st.expander(f"Text {i} - Event {pred} (Confidence: {conf:.2%})"):
                    st.markdown(f"**Text:** {text}")
                    st.markdown(f"**Event:** {pred}")
                    st.markdown(f"**Confidence:** {conf:.2%}")
                    st.markdown(f"**Summary:** {summary}")
            
            # Grouped summaries if available
            if group_by_event and result.get("event_summaries"):
                st.subheader("Event Summaries (Grouped)")
                for event_label, summary in result["event_summaries"].items():
                    st.markdown(f"**Event {event_label}:** {summary}")

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "Big Data Analytics on Reddit: NSGA-II Neural Architecture Search for Event Detection and Summarization<br>"
    "Author: Shashank Raj | Michigan State University"
    "</div>",
    unsafe_allow_html=True
)

