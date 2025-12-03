"""
Model Performance Dashboard
Shows real-time performance of saved models on the dataset with summarization

Author: Shashank Raj
Department of Computer Science Engineering
Michigan State University
"""

import streamlit as st
import sys
import os
from pathlib import Path
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import time

# Add project root to path
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from data.load_dataset import load_mteb_reddit, prepare_data_for_training
from data.preprocess import get_tokenizer
from models.event_detection import create_event_detector
from models.summarization import create_event_summarizer
from utils.dataset import TextClassificationDataset
from torch.utils.data import DataLoader

# Page configuration
st.set_page_config(
    page_title="Model Performance Dashboard",
    layout="wide"
)

st.title("Model Performance Dashboard")
st.markdown("Evaluate saved models on the MTEB Reddit dataset in real-time with event detection and summarization")
st.markdown("---")

# Sidebar for configuration
with st.sidebar:
    st.header("Configuration")
    
    # Model selection - default to best model (regular)
    model_dir = project_root / "models" / "trained" / "research_paper"
    best_model_path = model_dir / "regular_event_detector.pt"
    
    available_models = []
    if model_dir.exists():
        for model_file in model_dir.glob("*.pt"):
            available_models.append(str(model_file))
    
    if not available_models:
        st.error("No trained models found!")
        st.stop()
    
    selected_model = st.selectbox(
        "Select Model",
        options=available_models,
        index=available_models.index(str(best_model_path)) if str(best_model_path) in available_models else 0,
        format_func=lambda x: Path(x).name.replace("_", " ").replace(".pt", "").title()
    )
    
    # Device selection
    device = st.selectbox(
        "Device",
        options=["cuda", "cpu"],
        index=0 if torch.cuda.is_available() else 1
    )
    
    # Evaluation options
    st.markdown("---")
    st.subheader("Display Options")
    show_confusion_matrix = st.checkbox("Show Confusion Matrix", value=True)
    show_per_sample = st.checkbox("Show Per-Sample Predictions", value=False)
    show_class_report = st.checkbox("Show Classification Report", value=True)
    show_summaries = st.checkbox("Show Summaries", value=True)
    
    # Summarization options
    st.markdown("---")
    st.subheader("Summarization Options")
    max_summary_length = st.slider("Max Summary Length", 20, 200, 100)
    num_beams = st.slider("Beam Search Size", 1, 8, 4)

# Main content
@st.cache_data
def load_dataset():
    """Load and prepare dataset."""
    with st.spinner("Loading dataset..."):
        dataset = load_mteb_reddit()
        texts, labels, label_mapping = prepare_data_for_training(dataset)
        return texts, labels, label_mapping

@st.cache_resource
def load_model(model_path, num_classes, device):
    """Load event detection model."""
    with st.spinner(f"Loading model from {Path(model_path).name}..."):
        detector = create_event_detector(
            num_classes=num_classes,
            device=device,
            checkpoint_path=model_path
        )
        return detector

@st.cache_resource
def load_summarizer(device):
    """Load summarization model."""
    with st.spinner("Loading summarizer..."):
        summarizer = create_event_summarizer(
            model_name='t5-small',
            device=device
        )
        return summarizer

# Load dataset
texts, labels, label_mapping = load_dataset()
num_classes = label_mapping['num_classes']

# Load models
detector = load_model(selected_model, num_classes, device)
summarizer = load_summarizer(device)

# Create data loader for evaluation
tokenizer = get_tokenizer('bert-base-uncased')
eval_dataset = TextClassificationDataset(texts, labels, tokenizer, max_length=512)
eval_loader = DataLoader(eval_dataset, batch_size=4, shuffle=False, num_workers=0)

# Evaluation section
st.header("Model Evaluation")
st.markdown(f"**Model:** {Path(selected_model).name}")
st.markdown(f"**Dataset:** {len(texts)} samples, {num_classes} classes")
st.markdown(f"**Device:** {device}")

# Run evaluation
if st.button("Run Evaluation", type="primary"):
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Evaluate model
    status_text.text("Evaluating model on dataset...")
    metrics = detector.evaluate(eval_loader)
    progress_bar.progress(50)
    
    # Get predictions for all samples
    status_text.text("Getting predictions...")
    all_predictions = []
    all_probabilities = []
    all_texts = []
    all_labels = []
    
    detector.model.eval()
    with torch.no_grad():
        for batch_idx, batch in enumerate(eval_loader):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            batch_labels = batch['labels'].to(device)
            
            # Get original texts from dataset
            batch_start = batch_idx * eval_loader.batch_size
            batch_end = min(batch_start + len(batch_labels), len(texts))
            batch_texts = texts[batch_start:batch_end]
            
            outputs = detector.model(input_ids, attention_mask)
            probabilities = torch.softmax(outputs, dim=1)
            predictions = torch.argmax(probabilities, dim=1)
            
            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
            all_labels.extend(batch_labels.cpu().numpy())
            all_texts.extend(batch_texts)
    
    progress_bar.progress(75)
    
    # Generate summaries if enabled
    summaries = []
    if show_summaries:
        status_text.text("Generating summaries...")
        summaries = summarizer.summarize(
            all_texts,
            max_length=max_summary_length,
            num_beams=num_beams,
            batch_size=4
        )
        if isinstance(summaries, str):
            summaries = [summaries]
    
    progress_bar.progress(100)
    status_text.text("Evaluation complete!")
    time.sleep(0.5)
    progress_bar.empty()
    status_text.empty()
    
    # Display metrics
    st.subheader("Performance Metrics")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Accuracy", f"{metrics['accuracy']:.2%}")
    with col2:
        st.metric("Precision", f"{metrics['precision']:.2%}")
    with col3:
        st.metric("Recall", f"{metrics['recall']:.2%}")
    with col4:
        st.metric("F1-Score", f"{metrics['f1']:.2%}")
    
    # Confusion Matrix
    if show_confusion_matrix:
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(all_labels, all_predictions)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=range(num_classes),
                    yticklabels=range(num_classes))
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')
        ax.set_title('Confusion Matrix')
        st.pyplot(fig)
        plt.close(fig)
    
    # Classification Report
    if show_class_report:
        st.subheader("Classification Report")
        report = classification_report(
            all_labels, 
            all_predictions,
            target_names=[f"Class {i}" for i in range(num_classes)],
            output_dict=True
        )
        
        # Convert to DataFrame for better display
        report_df = pd.DataFrame(report).transpose()
        st.dataframe(report_df, use_container_width=True)
    
    # Per-sample predictions
    if show_per_sample:
        st.subheader("Per-Sample Predictions")
        
        # Create results DataFrame
        results_data = {
            'Text': [text[:100] + '...' if len(text) > 100 else text for text in all_texts],
            'True Label': all_labels,
            'Predicted Label': all_predictions,
            'Confidence': [float(probs[pred]) for probs, pred in zip(all_probabilities, all_predictions)],
            'Correct': [true == pred for true, pred in zip(all_labels, all_predictions)]
        }
        
        if show_summaries and summaries:
            results_data['Summary'] = summaries
        
        results_df = pd.DataFrame(results_data)
        
        # Add color coding
        def highlight_correct(row):
            if row['Correct']:
                return ['background-color: #90EE90'] * len(row)
            else:
                return ['background-color: #FFB6C1'] * len(row)
        
        st.dataframe(
            results_df.style.apply(highlight_correct, axis=1),
            use_container_width=True,
            height=400
        )
        
        # Download button
        csv = results_df.to_csv(index=False)
        st.download_button(
            label="Download Results as CSV",
            data=csv,
            file_name="model_evaluation_results.csv",
            mime="text/csv"
        )
    
    # Summaries section
    if show_summaries and summaries:
        st.subheader("Generated Summaries")
        
        # Group by event class
        event_summaries = {}
        for i, (text, pred_label, summary) in enumerate(zip(all_texts, all_predictions, summaries)):
            if pred_label not in event_summaries:
                event_summaries[pred_label] = []
            event_summaries[pred_label].append({
                'text': text,
                'summary': summary,
                'index': i
            })
        
        # Display summaries grouped by event
        for event_class in sorted(event_summaries.keys()):
            with st.expander(f"Event Class {event_class} ({len(event_summaries[event_class])} samples)"):
                for item in event_summaries[event_class]:
                    st.markdown(f"**Original Text:**")
                    st.text_area(
                        "Original Text",
                        item['text'],
                        height=100,
                        key=f"text_{item['index']}",
                        disabled=True,
                        label_visibility="collapsed"
                    )
                    st.markdown(f"**Summary:**")
                    st.text_area(
                        "Summary",
                        item['summary'],
                        height=60,
                        key=f"summary_{item['index']}",
                        disabled=True,
                        label_visibility="collapsed"
                    )
                    st.markdown("---")

# Model Information
with st.expander("Model Information"):
    model_info = detector.get_model_info()
    st.json(model_info)
    
    st.markdown("**Summarizer:** T5-Small")
    st.markdown("**Tokenizer:** BERT-base-uncased")

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "Big Data Analytics on Reddit: NSGA-II Neural Architecture Search for Event Detection and Summarization<br>"
    "Author: Shashank Raj | Michigan State University"
    "</div>",
    unsafe_allow_html=True
)

