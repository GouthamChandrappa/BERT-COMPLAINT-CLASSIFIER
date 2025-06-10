import os
import tempfile
import logging
from pathlib import Path
from azure.storage.blob import BlobServiceClient
from azure.identity import DefaultAzureCredential
import streamlit as st

logger = logging.getLogger(__name__)

class AzureModelLoader:
    def __init__(self):
        self.storage_account_name = os.getenv('AZURE_STORAGE_ACCOUNT_NAME')
        self.container_name = os.getenv('AZURE_STORAGE_CONTAINER_NAME', 'bert-models')
        self.model_blob_prefix = 'bert_model/'
        
    def get_connection_string(self):
        """Get connection string from environment or use managed identity."""
        connection_string = os.getenv('AZURE_STORAGE_CONNECTION_STRING')
        if connection_string:
            return connection_string
        
        # For local development, you might want to use account key
        account_key = os.getenv('AZURE_STORAGE_ACCOUNT_KEY')
        if account_key and self.storage_account_name:
            return f"DefaultEndpointsProtocol=https;AccountName={self.storage_account_name};AccountKey={account_key};EndpointSuffix=core.windows.net"
        
        return None
    
    def check_local_model(self, local_model_dir):
        """Check if model files exist locally and are complete."""
        required_files = ['config.json', 'model.safetensors', 'tokenizer_config.json', 'vocab.txt']
        
        if not os.path.exists(local_model_dir):
            logger.info(f"Model directory {local_model_dir} does not exist")
            return False
            
        missing_files = []
        for req_file in required_files:
            file_path = os.path.join(local_model_dir, req_file)
            if not os.path.exists(file_path):
                missing_files.append(req_file)
            elif os.path.getsize(file_path) == 0:
                logger.warning(f"File {req_file} exists but is empty")
                missing_files.append(req_file)
        
        if missing_files:
            logger.info(f"Missing or empty model files: {missing_files}")
            return False
        
        logger.info(f"All required model files found in {local_model_dir}")
        return True
        
    def download_model_files(self, local_model_dir):
        """Download model files from Azure Blob Storage."""
        try:
            # Create the directory if it doesn't exist
            os.makedirs(local_model_dir, exist_ok=True)
            
            # Try connection string first, then managed identity
            connection_string = self.get_connection_string()
            
            if connection_string:
                blob_service_client = BlobServiceClient.from_connection_string(connection_string)
                logger.info("Using connection string authentication")
            elif self.storage_account_name:
                credential = DefaultAzureCredential()
                blob_service_client = BlobServiceClient(
                    account_url=f"https://{self.storage_account_name}.blob.core.windows.net",
                    credential=credential
                )
                logger.info("Using managed identity authentication")
            else:
                logger.error("No Azure storage configuration found")
                return False
            
            container_client = blob_service_client.get_container_client(self.container_name)
            
            # List and download all model files
            blobs = list(container_client.list_blobs(name_starts_with=self.model_blob_prefix))
            
            if not blobs:
                logger.error(f"No model files found with prefix {self.model_blob_prefix}")
                return False
            
            logger.info(f"Found {len(blobs)} model files to download")
            
            # Show progress in Streamlit if available
            if 'streamlit' in globals() or 'st' in globals():
                progress_placeholder = st.empty()
                progress_bar = st.progress(0)
            
            for i, blob in enumerate(blobs):
                file_name = blob.name.replace(self.model_blob_prefix, '')
                if file_name:  # Skip empty names
                    local_file_path = os.path.join(local_model_dir, file_name)
                    
                    # Create subdirectories if needed
                    os.makedirs(os.path.dirname(local_file_path), exist_ok=True)
                    
                    # Update progress
                    if 'streamlit' in globals() or 'st' in globals():
                        progress_placeholder.text(f"Downloading {file_name} ({i+1}/{len(blobs)})...")
                        progress_bar.progress((i + 1) / len(blobs))
                    
                    with open(local_file_path, 'wb') as download_file:
                        blob_client = container_client.get_blob_client(blob.name)
                        download_data = blob_client.download_blob().readall()
                        download_file.write(download_data)
                    
                    # Log file size for verification
                    file_size = os.path.getsize(local_file_path)
                    logger.info(f"Downloaded {file_name} ({file_size:,} bytes)")
            
            # Clear progress indicators
            if 'streamlit' in globals() or 'st' in globals():
                progress_placeholder.empty()
                progress_bar.empty()
            
            # Verify all required files are present and not empty
            if self.check_local_model(local_model_dir):
                logger.info("All model files downloaded and verified successfully")
                return True
            else:
                logger.error("Model file verification failed after download")
                return False
            
        except Exception as e:
            logger.error(f"Error downloading model files: {str(e)}")
            # Clean up partial downloads
            try:
                import shutil
                if os.path.exists(local_model_dir):
                    shutil.rmtree(local_model_dir)
            except:
                pass
            return False
    
    def get_model_info(self):
        """Get information about available model files in Azure storage."""
        try:
            connection_string = self.get_connection_string()
            
            if connection_string:
                blob_service_client = BlobServiceClient.from_connection_string(connection_string)
            elif self.storage_account_name:
                credential = DefaultAzureCredential()
                blob_service_client = BlobServiceClient(
                    account_url=f"https://{self.storage_account_name}.blob.core.windows.net",
                    credential=credential
                )
            else:
                return None
            
            container_client = blob_service_client.get_container_client(self.container_name)
            blobs = list(container_client.list_blobs(name_starts_with=self.model_blob_prefix))
            
            model_info = {}
            for blob in blobs:
                file_name = blob.name.replace(self.model_blob_prefix, '')
                if file_name:
                    model_info[file_name] = {
                        'size': blob.size,
                        'last_modified': blob.last_modified
                    }
            
            return model_info
            
        except Exception as e:
            logger.error(f"Error getting model info: {str(e)}")
            return None