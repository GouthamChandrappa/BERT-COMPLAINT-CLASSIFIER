import streamlit as st
import pandas as pd
import torch
import os
import sys
import tempfile
import time
from io import BytesIO
from pathlib import Path
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from azure_config import AzureModelLoader

# Import your BERT classifier
sys.path.append(os.path.dirname(__file__))
from BERT_ccdataset import BERTComplaintClassifier

# Authentication Configuration
def get_auth_credentials():
    """Get authentication credentials from environment variables."""
    username = os.getenv("APP_USERNAME", "admin")
    password = os.getenv("APP_PASSWORD", "changeme")
    return {username: password}

def check_password():
    """Returns `True` if the user had the correct password."""
    
    def password_entered():
        """Checks whether a password entered by the user is correct."""
        username = st.session_state["username"]
        password = st.session_state["password"]
        valid_users = get_auth_credentials()
        
        if username in valid_users and valid_users[username] == password:
            st.session_state["password_correct"] = True
            st.session_state["current_user"] = username
            # Clear password from session state for security
            if "password" in st.session_state:
                del st.session_state["password"]
        else:
            st.session_state["password_correct"] = False

    # Return True if password is validated
    if st.session_state.get("password_correct", False):
        return True

    # Show login form
    st.markdown("### 🔐 BERT Complaint Classifier - Login Required")
    st.markdown("Please enter your credentials to access the application:")
    
    # Create a centered login form
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.text_input("Username", key="username", placeholder="Enter your username")
        st.text_input("Password", type="password", key="password", placeholder="Enter your password")
        
        login_button = st.button("🚀 Login", type="primary", use_container_width=True)
        
        if login_button:
            password_entered()

        if "password_correct" in st.session_state and not st.session_state["password_correct"]:
            st.error("😞 Invalid username or password. Please try again.")
    
    # Add some styling and info
    st.markdown("---")
    st.info("🔒 This application is secured. Contact your administrator for access credentials.")
    
    return False

# Initialize session state
if 'analysis_complete' not in st.session_state:
    st.session_state.analysis_complete = False
if 'result_df' not in st.session_state:
    st.session_state.result_df = None
if 'processing_time' not in st.session_state:
    st.session_state.processing_time = 0

# Page configuration
st.set_page_config(
    page_title="Customer Complaint AI Classifier",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .info-box {
        background-color: #d1ecf1;
        border: 1px solid #bee5eb;
        color: #0c5460;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .auth-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        color: #856404;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    """Load the trained BERT model from Azure Blob Storage."""
    
    # Try to load from Azure first (for production)
    if os.getenv('AZURE_STORAGE_ACCOUNT_NAME'):
        try:
            with st.spinner("🔄 Downloading model from Azure... (First time may take 2-3 minutes)"):
                azure_loader = AzureModelLoader()
                temp_base = "/app/temp"
                os.makedirs(temp_base, exist_ok=True)
                local_model_dir = os.path.join(temp_base, 'bert_model')
                
                # Check if model is already downloaded
                if not azure_loader.check_local_model(local_model_dir):
                    st.info("📥 Downloading model files from Azure Storage...")
                    if not azure_loader.download_model_files(local_model_dir):
                        st.error("❌ Failed to download model from Azure")
                        return None
                else:
                    st.info("✅ Using cached model files")
                
                classifier = BERTComplaintClassifier()
                classifier.load_model(local_model_dir)
                st.success("✅ Model loaded successfully from Azure")
                return classifier
                
        except Exception as e:
            st.error(f"❌ Could not load from Azure: {str(e)}")
            return None
    else:
        st.error("❌ Azure Storage configuration not found")
        st.info("Please ensure AZURE_STORAGE_ACCOUNT_NAME is configured")
        return None

def create_visualizations(df):
    """Create visualizations for the analysis results."""
    
    # Summary statistics
    total_records = len(df)
    complaints = df['is_complaint'].sum()
    non_complaints = total_records - complaints
    avg_confidence = df['complaint_confidence'].mean()
    
    # Key metrics row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("📊 Total Records", total_records)
    with col2:
        st.metric("🚨 Complaints", complaints, f"{(complaints/total_records)*100:.1f}%")
    with col3:
        st.metric("✅ Non-Complaints", non_complaints)
    with col4:
        st.metric("🎯 Avg Confidence", f"{avg_confidence:.3f}")
    
    # Create two columns for charts
    chart_col1, chart_col2 = st.columns(2)
    
    with chart_col1:
        # Complaint distribution pie chart
        fig_pie = go.Figure(data=[go.Pie(
            labels=['Non-Complaints', 'Complaints'],
            values=[non_complaints, complaints],
            hole=0.4,
            marker_colors=['#2ecc71', '#e74c3c']
        )])
        fig_pie.update_layout(
            title="Complaint Distribution",
            height=400,
            showlegend=True
        )
        st.plotly_chart(fig_pie, use_container_width=True)
    
    with chart_col2:
        # Confidence distribution histogram
        fig_hist = px.histogram(
            df, 
            x='complaint_confidence', 
            nbins=20,
            title="Confidence Score Distribution",
            labels={'complaint_confidence': 'Confidence Score', 'count': 'Number of Records'}
        )
        fig_hist.update_layout(height=400)
        st.plotly_chart(fig_hist, use_container_width=True)
    
    # Confidence by complaint status box plot
    if len(df) > 0:
        fig_box = px.box(
            df, 
            x='complaint_status', 
            y='complaint_confidence',
            title="Confidence Scores by Classification",
            labels={'complaint_status': 'Classification', 'complaint_confidence': 'Confidence Score'}
        )
        fig_box.update_layout(height=400)
        st.plotly_chart(fig_box, use_container_width=True)

def process_complaints(df, classifier, text_column):
    """Process the dataframe and make predictions with progress tracking."""
    
    start_time = time.time()
    
    # Create progress indicators
    progress_container = st.container()
    with progress_container:
        progress_bar = st.progress(0)
        status_text = st.empty()
        time_text = st.empty()
    
    # Clean and prepare text data
    texts = df[text_column].fillna("").astype(str).tolist()
    total_texts = len(texts)
    
    status_text.text(f"🤖 Preparing to analyze {total_texts} records...")
    
    # Process in smaller batches for better performance
    batch_size = 8  # Reduced batch size for better performance
    all_results = []
    
    try:
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            batch_num = (i // batch_size) + 1
            total_batches = (total_texts + batch_size - 1) // batch_size
            
            # Update status
            elapsed_time = time.time() - start_time
            if batch_num > 1:
                estimated_total_time = elapsed_time * total_batches / (batch_num - 1)
                remaining_time = estimated_total_time - elapsed_time
                time_text.text(f"⏱️ Estimated time remaining: {remaining_time:.0f} seconds")
            
            status_text.text(f"🔄 Processing batch {batch_num}/{total_batches} ({len(batch)} records)...")
            
            # Get predictions for this batch
            batch_results = classifier.predict_batch(batch)
            all_results.extend(batch_results)
            
            # Update progress bar
            progress = min(1.0, (i + batch_size) / len(texts))
            progress_bar.progress(progress)
            
            # Small delay to show progress
            time.sleep(0.1)
        
        # Add results to dataframe
        df['is_complaint'] = [result['is_complaint'] for result in all_results]
        df['complaint_confidence'] = [result['confidence'] for result in all_results]
        df['complaint_status'] = df['is_complaint'].apply(lambda x: "Complaint" if x else "Non-Complaint")
        df['complaint_confidence'] = df['complaint_confidence'].round(4)
        df['processing_timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        # Final status update
        processing_time = time.time() - start_time
        progress_bar.progress(1.0)
        status_text.text(f"✅ Analysis complete! Processed {total_texts} records in {processing_time:.1f} seconds")
        time_text.text(f"⚡ Average: {processing_time/total_texts:.2f} seconds per record")
        
        return df, processing_time
        
    except Exception as e:
        st.error(f"❌ Error during processing: {str(e)}")
        st.info("**Debug information:**")
        st.write(f"- Batch size: {batch_size}")
        st.write(f"- Total texts: {total_texts}")
        st.write(f"- Error type: {type(e).__name__}")
        return None, 0

def create_excel_download(df, processing_time):
    """Create an enhanced Excel file with multiple sheets."""
    
    excel_buffer = BytesIO()
    
    with pd.ExcelWriter(excel_buffer, engine="xlsxwriter") as writer:
        
        # Main results sheet
        df.to_excel(writer, index=False, sheet_name="AI_Predictions")
        
        # Summary statistics sheet
        total_records = len(df)
        complaints = df['is_complaint'].sum()
        non_complaints = total_records - complaints
        
        summary_data = {
            'Metric': [
                'Total Records Analyzed',
                'Complaints Detected', 
                'Non-Complaints',
                'Complaint Rate (%)',
                'Average Confidence Score',
                'High Confidence Complaints (>80%)',
                'Medium Confidence Complaints (60-80%)',
                'Low Confidence Complaints (<60%)',
                'Processing Time (seconds)',
                'Analysis Date',
                'Model Version',
                'Analyzed By'
            ],
            'Value': [
                total_records,
                complaints,
                non_complaints,
                f"{(complaints/total_records)*100:.2f}%",
                f"{df['complaint_confidence'].mean():.4f}",
                len(df[(df['is_complaint']) & (df['complaint_confidence'] >= 0.8)]),
                len(df[(df['is_complaint']) & (df['complaint_confidence'].between(0.6, 0.8))]),
                len(df[(df['is_complaint']) & (df['complaint_confidence'] < 0.6)]),
                f"{processing_time:.2f}",
                datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'BERT-base-uncased v1.0',
                st.session_state.get('current_user', 'Unknown')
            ]
        }
        
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_excel(writer, index=False, sheet_name="Summary")
        
        # High confidence complaints only
        high_confidence_complaints = df[
            (df['is_complaint']) & (df['complaint_confidence'] >= 0.8)
        ].copy()
        
        if len(high_confidence_complaints) > 0:
            high_confidence_complaints.to_excel(writer, index=False, sheet_name="High_Confidence_Complaints")
        
        # Low confidence predictions (may need manual review)
        low_confidence = df[df['complaint_confidence'] < 0.6].copy()
        if len(low_confidence) > 0:
            low_confidence.to_excel(writer, index=False, sheet_name="Review_Required")
    
    return excel_buffer.getvalue()

def main():
    """Main application function."""
    
    # Authentication check - must be first thing in main()
    if not check_password():
        st.stop()
    
    # Header
    st.markdown('<div class="main-header">🤖 Customer Complaint AI Classifier</div>', unsafe_allow_html=True)
    
    # Sidebar with system information
    with st.sidebar:
        # User info
        st.markdown('<div class="auth-box">👤 <strong>Logged in as:</strong><br>' + 
                   f'{st.session_state.get("current_user", "Unknown")}</div>', 
                   unsafe_allow_html=True)
        
        if st.button("🚪 Logout", type="secondary", use_container_width=True):
            # Clear all authentication session state
            for key in ["password_correct", "current_user", "analysis_complete", "result_df", "processing_time"]:
                if key in st.session_state:
                    del st.session_state[key]
            st.rerun()
        
        st.divider()
        
        st.header("🔧 System Information")
        
        # Model status
        classifier = load_model()
        if classifier:
            st.success("✅ AI Model Ready")
        else:
            st.error("❌ Model Not Available")
            st.stop()
        
        # System specs
        st.info(f"""
        **System Specs:**
        - Device: {'GPU (CUDA)' if torch.cuda.is_available() else 'CPU'}
        - Python: {sys.version.split()[0]}
        - PyTorch: {torch.__version__}
        - Working Directory: {os.getcwd()}
        """)
        
        # Model information
        st.header("🧠 Model Information")
        st.success("""
        **BERT Complaint Classifier:**
        - Architecture: BERT-base-uncased
        - Fine-tuned for complaints
        - Confidence scores provided
        """)
        
        # Usage tips
        st.header("💡 Usage Tips")
        st.info("""
        **Best Practices:**
        1. Use Excel/CSV files from Power BI
        2. Select text column with customer notes
        3. Review low-confidence predictions
        4. Download results for record-keeping
        """)
        
        # Reset button
        if st.button("🔄 Reset Analysis", help="Clear current results and start over"):
            st.session_state.analysis_complete = False
            st.session_state.result_df = None
            st.session_state.processing_time = 0
            st.rerun()
    
    # Main content area
    st.markdown('<div class="info-box">📋 <strong>Workflow:</strong> Upload your Power BI exported Excel file → Select text column → Get AI predictions → Download enhanced results</div>', unsafe_allow_html=True)
    
    # Show results if analysis is complete
    if st.session_state.analysis_complete and st.session_state.result_df is not None:
        st.header("📊 AI Analysis Results")
        
        # Create visualizations
        create_visualizations(st.session_state.result_df)
        
        # Detailed results table
        st.subheader("📋 Detailed Results")
        
        # Filters for the results
        filter_col1, filter_col2, filter_col3 = st.columns(3)
        
        with filter_col1:
            show_filter = st.selectbox(
                "Filter by Classification:",
                ["All Records", "Complaints Only", "Non-Complaints Only"]
            )
        
        with filter_col2:
            confidence_threshold = st.slider(
                "Minimum Confidence:",
                min_value=0.0,
                max_value=1.0,
                value=0.0,
                step=0.1
            )
        
        with filter_col3:
            sort_by = st.selectbox(
                "Sort by:",
                ["Confidence (High to Low)", "Confidence (Low to High)", "Original Order"]
            )
        
        # Apply filters
        filtered_df = st.session_state.result_df.copy()
        
        if show_filter == "Complaints Only":
            filtered_df = filtered_df[filtered_df['is_complaint']]
        elif show_filter == "Non-Complaints Only":
            filtered_df = filtered_df[~filtered_df['is_complaint']]
        
        filtered_df = filtered_df[filtered_df['complaint_confidence'] >= confidence_threshold]
        
        # Apply sorting
        if sort_by == "Confidence (High to Low)":
            filtered_df = filtered_df.sort_values('complaint_confidence', ascending=False)
        elif sort_by == "Confidence (Low to High)":
            filtered_df = filtered_df.sort_values('complaint_confidence', ascending=True)
        
        # Display filtered results
        st.dataframe(
            filtered_df,
            use_container_width=True,
            column_config={
                "complaint_confidence": st.column_config.ProgressColumn(
                    "Confidence",
                    help="AI confidence score",
                    min_value=0,
                    max_value=1,
                ),
                "complaint_status": st.column_config.TextColumn(
                    "Classification",
                    help="AI prediction: Complaint or Non-Complaint"
                )
            }
        )
        
        # Download section
        st.header("💾 Download Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Create enhanced Excel file
            excel_data = create_excel_download(st.session_state.result_df, st.session_state.processing_time)
            
            st.download_button(
                label="📥 Download Enhanced Excel Report",
                data=excel_data,
                file_name=f"ai_complaint_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary",
                use_container_width=True,
                help="Download Excel file with predictions, summary, and analysis sheets"
            )
        
        with col2:
            # Simple CSV download
            csv_data = st.session_state.result_df.to_csv(index=False)
            st.download_button(
                label="📄 Download Simple CSV",
                data=csv_data,
                file_name=f"complaint_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True,
                help="Download simple CSV file with predictions"
            )
        
        # Success message with next steps
        st.markdown(f'''
        <div class="success-box">
        ✅ <strong>Analysis Complete!</strong><br>
        • Processed {len(st.session_state.result_df)} records in {st.session_state.processing_time:.1f} seconds<br>
        • Found {st.session_state.result_df['is_complaint'].sum()} complaints ({(st.session_state.result_df['is_complaint'].sum()/len(st.session_state.result_df)*100):.1f}% complaint rate)<br>
        • Average confidence: {st.session_state.result_df['complaint_confidence'].mean():.3f}<br>
        • Download the Excel file to get your enhanced data with AI predictions<br>
        • Analysis performed by: <strong>{st.session_state.get("current_user", "Unknown")}</strong>
        </div>
        ''', unsafe_allow_html=True)
        
        return  # Exit early to show only results
    
    # File upload section (only show if analysis not complete)
    st.header("📁 Upload Customer Service Data")
    
    uploaded_file = st.file_uploader(
        "Choose your Excel or CSV file",
        type=["xlsx", "xls", "csv"],
        help="Upload the Excel file exported from your Power BI report"
    )
    
    if uploaded_file is not None:
        
        # File information
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("📄 File Name", uploaded_file.name.split('.')[0])
        with col2:
            st.metric("💾 File Size", f"{uploaded_file.size / 1024:.1f} KB")
        with col3:
            st.metric("📅 Upload Time", datetime.now().strftime("%H:%M:%S"))
        
        try:
            # Load the data
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)
            
            st.markdown(f'<div class="success-box">✅ Successfully loaded <strong>{len(df)}</strong> rows and <strong>{len(df.columns)}</strong> columns</div>', unsafe_allow_html=True)
            
            # Data preview
            with st.expander("👀 Data Preview (First 10 rows)", expanded=True):
                st.dataframe(df.head(10), use_container_width=True)
            
            # Column selection
            st.header("🎯 Select Text Column for Analysis")
            
            # Help user identify the right column
            text_columns = df.columns.tolist()
            
            # Try to auto-detect likely text columns
            likely_columns = [col for col in text_columns if any(keyword in col.lower() 
                            for keyword in ['notes', 'transcript', 'description', 'text', 'comment', 'issue'])]
            
            if likely_columns:
                default_index = text_columns.index(likely_columns[0])
                st.info(f"💡 Detected likely text column: **{likely_columns[0]}**")
            else:
                default_index = 0
            
            text_column = st.selectbox(
                "Choose the column containing customer service transcripts/notes:",
                options=text_columns,
                index=default_index,
                help="Select the column with customer service conversation text, notes, or issue descriptions"
            )
            
            # Show sample from selected column
            if text_column:
                sample_texts = df[text_column].dropna().head(3)
                if not sample_texts.empty:
                    st.subheader("📝 Sample Text from Selected Column:")
                    for i, text in enumerate(sample_texts):
                        with st.expander(f"Sample {i+1}: {str(text)[:100]}..."):
                            st.write(str(text))
                
                # Analysis button
                st.header("🚀 AI Analysis")
                
                col1, col2 = st.columns([2, 1])
                with col1:
                    analyze_button = st.button(
                        "🤖 Analyze with AI", 
                        type="primary", 
                        use_container_width=True,
                        help="Start AI analysis of your customer service data"
                    )
                
                with col2:
                    st.metric("Records to Process", len(df))
                
                if analyze_button:
                    # Process the data
                    result_df, processing_time = process_complaints(df, classifier, text_column)
                    
                    if result_df is not None:
                        # Store results in session state
                        st.session_state.result_df = result_df
                        st.session_state.processing_time = processing_time
                        st.session_state.analysis_complete = True
                        
                        # Force a rerun to show results
                        st.rerun()
        
        except Exception as e:
            st.error(f"❌ Error processing file: {str(e)}")
            st.info("Please ensure your file is a valid Excel or CSV file with proper formatting.")
            st.write("**Debug info:**")
            st.write(f"- File type: {type(uploaded_file)}")
            st.write(f"- File name: {uploaded_file.name}")
            st.write(f"- Error type: {type(e).__name__}")

  # Footer with model information
    with st.expander("ℹ️ About the AI Model", expanded=False):
        st.markdown(""" 
        ### 🧠 BERT-based Complaint Classifier
        
        **Model Details:**
        - **Architecture**: BERT-base-uncased fine-tuned for complaint classification
        - **Training Data**: Customer service transcripts and complaint records
        - **Accuracy**: 90%+ on validation data
        - **Confidence Scores**: Reliable indicators of prediction certainty
        
        **Interpretation Guide:**
        - **High Confidence (>80%)**: Very reliable predictions
        - **Medium Confidence (60-80%)**: Generally reliable, minor review recommended
        - **Low Confidence (<60%)**: May require manual review
        
        **Best Practices:**
        - Review low-confidence predictions manually
        - Use confidence scores to prioritize follow-up actions
        - Consider patterns in misclassifications for model improvement
        
        **Privacy & Security:**
        - All processing happens Microsoft Azure cloud
        - No data is sent to external servers
        """)

    with st.expander("Disclaimer", expanded=False):
        st.markdown("""
                    **Disclaimer: BERT Model Predictions**
                    The Machine Learning Model used in this application is intended to assist with 
                    Classifying customer call logs as Complaints and Non Complaints. While it is trained
                    on a diverse dataset, it may not always provide accurate predictions. Users should 
                    exercise their own judgment and discretion when interpreting the model's outputs. 
                    The developers disclaim any liability for damages resulting from the use of the model's predictions.
                    We are committed to continously improve and evaluate the model and welcome user feedback. 
                    For inquiries, please contact goutham.chandrappa@permobil.com.
                    """)

if __name__ == "__main__":
    main()