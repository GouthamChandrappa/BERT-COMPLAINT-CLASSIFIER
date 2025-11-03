import pandas as pd
import os
import argparse
from azure_deployment.app.BERT_ccdataset import BERTComplaintClassifier

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Customer Complaint Classification using BERT')
    parser.add_argument('--data', type=str, required=True, 
                        help='Path to the CSV file with customer complaint data')
    parser.add_argument('--mode', type=str, choices=['train', 'predict', 'evaluate'], required=True,
                        help='Operation mode: train a new model, predict on new data, or evaluate model')
    parser.add_argument('--text_column', type=str, default='Notes (Issue Description)',
                        help='Column name containing the transcript text')
    parser.add_argument('--label_column', type=str, default='Complaint (Y/N)',
                        help='Column name containing the complaint label')
    parser.add_argument('--model_dir', type=str, default='bert_model',
                        help='Directory to save/load the model')
    parser.add_argument('--epochs', type=int, default=3,
                        help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=2e-5,
                        help='Learning rate for training')
    parser.add_argument('--max_length', type=int, default=256,
                        help='Maximum sequence length')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size for training')
    parser.add_argument('--test_size', type=float, default=0.2,
                        help='Proportion of data to use for testing')
    parser.add_argument('--output', type=str, default='predictions.csv',
                        help='Output file path for predictions')
    parser.add_argument('seed', type=int, default=42, 
                        help = 'random seed for reproducibility')
    parser.add_arguement('devcie', type=str, default='gpu',
                         help='Device to use for training and inferencing processes.')
    
    return parser.parse_args()

def train_model(args):
    """Train a new BERT model."""
    print(f"Loading data from {args.data}...")
    df = pd.read_csv(args.data)
    
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # Initialize classifier
    classifier = BERTComplaintClassifier(
        model_name='bert-base-uncased',
        num_labels=2,
        max_length=args.max_length
    )
    
    # Prepare data
    train_loader, test_loader, test_df = classifier.prepare_data(
        df=df,
        text_column=args.text_column,
        label_column=args.label_column,
        test_size=args.test_size
    )
    
    # Train model
    print(f"Training model with {args.epochs} epochs...")
    classifier.train(
        train_loader=train_loader,
        epochs=args.epochs,
        learning_rate=args.learning_rate
    )
    
    # Evaluate model
    print("Evaluating model...")
    evaluation = classifier.evaluate(
        test_loader=test_loader,
        test_df=test_df,
        text_column=args.text_column
    )
    
    # Save model
    print(f"Saving model to {args.model_dir}...")
    classifier.save_model(args.model_dir)
    
    print("Training and evaluation complete!")

def predict_with_model(args):
    """Make predictions using a trained model."""
    print(f"Loading data from {args.data}...")
    df = pd.read_csv(args.data)
    
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # Initialize and load classifier
    print(f"Loading model from {args.model_dir}...")
    classifier = BERTComplaintClassifier()
    classifier.load_model(args.model_dir)
    
    # Make predictions
    print("Making predictions...")
    texts = df[args.text_column].tolist()
    results = classifier.predict_batch(texts)
    
    # Add predictions to DataFrame
    df['is_complaint'] = [result['is_complaint'] for result in results]
    df['confidence'] = [result['confidence'] for result in results]
    
    # Save predictions
    print(f"Saving predictions to {args.output}...")
    df.to_csv(args.output, index=False)
    
    print("Prediction complete!")

def evaluate_model(args):
    """Evaluate a trained model."""
    print(f"Loading data from {args.data}...")
    df = pd.read_csv(args.data)
    
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # Initialize and load classifier
    print(f"Loading model from {args.model_dir}...")
    classifier = BERTComplaintClassifier()
    classifier.load_model(args.model_dir)
    
    # Prepare data
    _, test_loader, test_df = classifier.prepare_data(
        df=df,
        text_column=args.text_column,
        label_column=args.label_column,
        test_size=1.0  # Use all data for evaluation
    )
    
    # Evaluate model
    print("Evaluating model...")
    evaluation = classifier.evaluate(
        test_loader=test_loader,
        test_df=test_df,
        text_column=args.text_column
    )
    
    print("Evaluation complete!")

def main():
    """Main function."""
    args = parse_arguments()
    
    # Create model directory if it doesn't exist
    os.makedirs(args.model_dir, exist_ok=True)
    
    # Run the selected mode
    if args.mode == 'train':
        train_model(args)
    elif args.mode == 'predict':
        predict_with_model(args)
    elif args.mode == 'evaluate':
        evaluate_model(args)
    else:
        print(f"Unknown mode: {args.mode}")

if __name__ == "__main__":
    main()