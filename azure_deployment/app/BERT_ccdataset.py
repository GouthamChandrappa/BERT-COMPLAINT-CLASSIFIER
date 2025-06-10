import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import BertTokenizer, BertForSequenceClassification
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import os
import logging
from tqdm import tqdm

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Check for GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Using device: {device}")

class CustomerComplaintDataset(Dataset):
    """Dataset for customer complaints classification using BERT."""
    
    def __init__(self, texts, labels, tokenizer, max_length=64):
        """
        Initialize the dataset.
        
        Args:
            texts (list): List of customer transcripts
            labels (list): List of corresponding labels (1 for complaint, 0 for non-complaint)
            tokenizer: BERT tokenizer
            max_length (int): Maximum sequence length
        """
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        # Tokenize text
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # Return as tensors
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

class BERTComplaintClassifier:
    """BERT-based classifier for customer complaint classification."""
    
    def __init__(self, model_name='bert-base-uncased', num_labels=2, max_length=256):
        """
        Initialize the BERT classifier.
        
        Args:
            model_name (str): Name of the pre-trained BERT model
            num_labels (int): Number of target classes
            max_length (int): Maximum sequence length
        """
        self.model_name = model_name
        self.num_labels = num_labels
        self.max_length = max_length
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertForSequenceClassification.from_pretrained(
            model_name, 
            num_labels=num_labels
        )
        self.model.to(device)
    
    def prepare_data(self, df, text_column, label_column, test_size=0.2, random_state=42):
        """
        Prepare data for training and evaluation.
        
        Args:
            df (DataFrame): Input DataFrame
            text_column (str): Name of column containing text data
            label_column (str): Name of column containing labels
            test_size (float): Proportion of data to use for testing
            random_state (int): Random seed for reproducibility
            
        Returns:
            tuple: Train and test data loaders
        """
        # Clean data and convert labels
        df = df.copy()
        df[text_column] = df[text_column].fillna("").astype(str)
        
        # Convert labels to binary format (1 for complaint, 0 for non-complaint)
        df['binary_label'] = df[label_column].apply(
            lambda x: 1 if str(x) in ['1', 'Yes', 'Y', 'yes', 'y', 'TRUE', 'true', 'True'] 
            else 0
        )
        
        # Split data
        train_df, test_df = train_test_split(
            df, 
            test_size=test_size, 
            random_state=random_state,
            stratify=df['binary_label']
        )
        
        logger.info(f"Training data size: {len(train_df)}")
        logger.info(f"Testing data size: {len(test_df)}")
        
        # Create datasets
        train_dataset = CustomerComplaintDataset(
            texts=train_df[text_column].tolist(),
            labels=train_df['binary_label'].tolist(),
            tokenizer=self.tokenizer,
            max_length=self.max_length
        )
        
        test_dataset = CustomerComplaintDataset(
            texts=test_df[text_column].tolist(),
            labels=test_df['binary_label'].tolist(),
            tokenizer=self.tokenizer,
            max_length=self.max_length
        )
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=8,  # Small batch size to avoid memory issues
            shuffle=True
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=16,
            shuffle=False
        )
        
        return train_loader, test_loader, test_df
    
    def train(self, train_loader, epochs=3, learning_rate=2e-5):
        """
        Train the BERT model.
        
        Args:
            train_loader (DataLoader): Training data loader
            epochs (int): Number of training epochs
            learning_rate (float): Learning rate for optimizer
            
        Returns:
            self: The trained model
        """
        # Prepare optimizer
        optimizer = AdamW(self.model.parameters(), lr=learning_rate)
        
        # Training loop
        self.model.train()
        for epoch in range(epochs):
            logger.info(f"Starting epoch {epoch + 1}/{epochs}")
            
            running_loss = 0.0
            progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}")
            
            for batch in progress_bar:
                # Get batch data
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                
                # Forward pass
                self.model.zero_grad()
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs.loss
                running_loss += loss.item()
                
                # Backward pass and optimization
                loss.backward()
                optimizer.step()
                
                # Update progress bar
                progress_bar.set_postfix({'loss': running_loss / (progress_bar.n + 1)})
            
            avg_loss = running_loss / len(train_loader)
            logger.info(f"Epoch {epoch + 1} completed. Average loss: {avg_loss:.4f}")
        
        logger.info("Training completed!")
        return self
    
    def evaluate(self, test_loader, test_df, text_column):
        """
        Evaluate the model on test data.
        
        Args:
            test_loader (DataLoader): Test data loader
            test_df (DataFrame): Test DataFrame
            text_column (str): Name of column containing text data
            
        Returns:
            dict: Evaluation metrics
        """
        # Set model to evaluation mode
        self.model.eval()
        
        # Collect predictions
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Evaluating"):
                # Get batch data
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                
                # Forward pass
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                
                # Get predictions
                logits = outputs.logits
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                
                # Collect predictions and labels
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_preds)
        report = classification_report(all_labels, all_preds)
        conf_matrix = confusion_matrix(all_labels, all_preds)
        
        logger.info(f"Accuracy: {accuracy:.4f}")
        logger.info(f"Classification Report:\n{report}")
        logger.info(f"Confusion Matrix:\n{conf_matrix}")
        
        # Get examples of misclassifications
        test_df = test_df.copy()
        test_df['predicted'] = all_preds
        test_df['true_label'] = all_labels
        
        misclassified = test_df[test_df['predicted'] != test_df['true_label']]
        if len(misclassified) > 0:
            logger.info("\nMisclassified Examples:")
            for i, row in misclassified.head(5).iterrows():
                logger.info(f"Text: {row[text_column]}")
                logger.info(f"True: {'Complaint' if row['true_label'] == 1 else 'Non-Complaint'}")
                logger.info(f"Predicted: {'Complaint' if row['predicted'] == 1 else 'Non-Complaint'}")
                logger.info("-" * 50)
        
        return {
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': conf_matrix,
            'misclassified': misclassified
        }
    
    def predict(self, text):
        """
        Predict the class of a single text input.
        
        Args:
            text (str): Input text to classify
            
        Returns:
            dict: Prediction results including class and confidence
        """
        # Prepare input
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(device)
        attention_mask = encoding['attention_mask'].to(device)
        
        # Make prediction
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=1)
            prediction = torch.argmax(logits, dim=1).item()
            confidence = probabilities[0][prediction].item()
        
        return {
            'is_complaint': bool(prediction),
            'confidence': confidence,
            'probabilities': probabilities[0].cpu().numpy()
        }
    
    def predict_batch(self, texts):
        """
        Predict classes for a batch of text inputs with improved error handling.
        
        Args:
            texts (list): List of text inputs
            
        Returns:
            list: List of prediction results
        """
        # Make sure the model is on the right device
        self.model.to(device)
        
        # Ensure all inputs are valid strings
        cleaned_texts = []
        for i, text in enumerate(texts):
            if isinstance(text, float) and np.isnan(text):
                # Handle NaN values
                cleaned_texts.append("")
            elif not isinstance(text, str):
                # Handle other non-string types
                cleaned_texts.append(str(text))
            else:
                cleaned_texts.append(text)
        
        # Process in smaller batches to avoid memory issues
        batch_size = 16
        all_results = []
        
        for i in range(0, len(cleaned_texts), batch_size):
            batch = cleaned_texts[i:i+batch_size]
            
            # Prepare inputs
            encodings = self.tokenizer(
                batch,
                add_special_tokens=True,
                max_length=self.max_length,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            
            input_ids = encodings['input_ids'].to(device)
            attention_mask = encodings['attention_mask'].to(device)
            
            # Make predictions
            self.model.eval()
            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                
                logits = outputs.logits
                probabilities = torch.softmax(logits, dim=1)
                predictions = torch.argmax(logits, dim=1).cpu().numpy()
                
                for j, pred in enumerate(predictions):
                    confidence = probabilities[j][pred].item()
                    all_results.append({
                        'is_complaint': bool(pred),
                        'confidence': confidence,
                        'probabilities': probabilities[j].cpu().numpy()
                    })
        
        return all_results
    
    def save_model(self, output_dir):
        """
        Save the model, tokenizer, and configuration.
        
        Args:
            output_dir (str): Directory to save model
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Save model
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        
        logger.info(f"Model saved to {output_dir}")
    
    def load_model(self, model_dir):
        """
        Load a saved model, tokenizer, and configuration.
        
        Args:
            model_dir (str): Directory containing saved model
            
        Returns:
            self: The loaded model
        """
        # Load model and tokenizer
        self.model = BertForSequenceClassification.from_pretrained(model_dir)
        self.tokenizer = BertTokenizer.from_pretrained(model_dir)
        
        # Move model to device
        self.model.to(device)
        
        logger.info(f"Model loaded from {model_dir}")
        return self


# Main script to train and use the BERT classifier
def main():
    # File path
    data_path = r"C:\Users\u-gou-0001\projects\customer_complaint_classification\master_clean.csv"
    
    # Output directory for saving the model
    output_dir = r"C:\Users\u-gou-0001\projects\customer_complaint_classification\bert_model"
    
    # Load the data
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    
    # Print basic info
    print(f"Loaded {len(df)} records")
    print("\nData columns:")
    print(df.columns.tolist())
    
    # Check target variable distribution
    complaint_counts = df["Complaint (Y/N)"].value_counts()
    print("\nTarget distribution:")
    print(complaint_counts)
    
    # Initialize BERT classifier
    classifier = BERTComplaintClassifier(
        model_name='bert-base-uncased',
        num_labels=2,
        max_length=256
    )
    
    # Prepare data
    train_loader, test_loader, test_df = classifier.prepare_data(
        df=df,
        text_column="Notes (Issue Description)",
        label_column="Complaint (Y/N)",
        test_size=0.2
    )
    
    # Train the model
    classifier.train(
        train_loader=train_loader,
        epochs=3,
        learning_rate=2e-5
    )
    
    # Evaluate the model
    evaluation = classifier.evaluate(
        test_loader=test_loader,
        test_df=test_df,
        text_column="Notes (Issue Description)"
    )
    
    # Save the model
    classifier.save_model(output_dir)
    
    # Example predictions
    print("\nExample predictions:")
    
    example_texts = [
        "Customer called about battery information",
        "The joystick is broken and does not respond to input",
        "Sent quote for replacement parts",
        "Wheelchair motors failed after 2 months of use",
        "Updated customer on order status"
    ]
    
    for text in example_texts:
        result = classifier.predict(text)
        status = "COMPLAINT" if result['is_complaint'] else "NON-COMPLAINT"
        print(f"Text: '{text}'")
        print(f"Prediction: {status} (Confidence: {result['confidence']:.2f})")
        print("-" * 50)

if __name__ == "__main__":
    main()