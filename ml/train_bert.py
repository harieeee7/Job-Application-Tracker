import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback
)
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder
import logging
import json
import pickle
from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import seaborn as sns

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EmailDataset(Dataset):
    """Custom dataset for email classification"""
    
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int = 512):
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
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

class EmailClassifierTrainer:
    """BERT fine-tuning trainer for email classification"""
    
    def __init__(self, model_name: str = "bert-base-uncased", max_length: int = 512):
        self.model_name = model_name
        self.max_length = max_length
        self.tokenizer = None
        self.model = None
        self.label_encoder = None
        self.trainer = None
        
    def load_data(self, data_dir: str = "ml/data") -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Load prepared datasets"""
        data_path = Path(data_dir)
        
        if not data_path.exists():
            raise FileNotFoundError(f"Data directory {data_path} not found. Run data_prep.py first.")
        
        # Load datasets
        train_df = pd.read_csv(data_path / "train.csv")
        val_df = pd.read_csv(data_path / "val.csv") 
        test_df = pd.read_csv(data_path / "test.csv")
        
        # Load label encoder
        with open(data_path / "label_encoder.pkl", 'rb') as f:
            self.label_encoder = pickle.load(f)
        
        logger.info(f"Loaded datasets - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
        
        return train_df, val_df, test_df
    
    def prepare_model_and_tokenizer(self, num_labels: int):
        """Initialize model and tokenizer"""
        logger.info(f"Loading {self.model_name} model and tokenizer...")
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        # Add special tokens if needed
        special_tokens = {'pad_token': '[PAD]'}
        self.tokenizer.add_special_tokens(special_tokens)
        
        # Load model for sequence classification
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=num_labels,
            problem_type="single_label_classification"
        )
        
        # Resize embeddings if we added special tokens
        self.model.resize_token_embeddings(len(self.tokenizer))
        
        logger.info(f"Model initialized with {num_labels} labels")
    
    def create_datasets(self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame):
        """Create PyTorch datasets"""
        # Encode labels
        train_labels = self.label_encoder.transform(train_df['label'])
        val_labels = self.label_encoder.transform(val_df['label'])
        test_labels = self.label_encoder.transform(test_df['label'])
        
        # Create datasets
        train_dataset = EmailDataset(
            train_df['text'].tolist(),
            train_labels.tolist(),
            self.tokenizer,
            self.max_length
        )
        
        val_dataset = EmailDataset(
            val_df['text'].tolist(),
            val_labels.tolist(),
            self.tokenizer,
            self.max_length
        )
        
        test_dataset = EmailDataset(
            test_df['text'].tolist(),
            test_labels.tolist(),
            self.tokenizer,
            self.max_length
        )
        
        return train_dataset, val_dataset, test_dataset
    
    def compute_metrics(self, eval_pred):
        """Compute metrics for evaluation"""
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
        
        accuracy = accuracy_score(labels, predictions)
        
        return {
            'accuracy': accuracy,
        }
    
    def train(self, train_dataset, val_dataset, output_dir: str = "inference/model"):
        """Fine-tune the BERT model"""
        logger.info("Starting model training...")
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=3,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=16,
            warmup_steps=500,
            weight_decay=0.01,
            logging_dir=f'{output_dir}/logs',
            logging_steps=100,
            evaluation_strategy="steps",
            eval_steps=500,
            save_strategy="steps",
            save_steps=500,
            load_best_model_at_end=True,
            metric_for_best_model="accuracy",
            greater_is_better=True,
            save_total_limit=2,
            seed=42,
            dataloader_num_workers=0,  # Windows compatibility
            report_to=None  # Disable wandb
        )
        
        # Initialize trainer
        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            compute_metrics=self.compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
        )
        
        # Train the model
        train_result = self.trainer.train()
        
        # Save the model and tokenizer
        self.trainer.save_model(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        
        # Save label encoder
        with open(Path(output_dir) / "label_encoder.pkl", 'wb') as f:
            pickle.dump(self.label_encoder, f)
        
        # Save training metadata
        metadata = {
            "model_name": self.model_name,
            "max_length": self.max_length,
            "num_labels": len(self.label_encoder.classes_),
            "labels": self.label_encoder.classes_.tolist(),
            "train_runtime": train_result.metrics.get("train_runtime", 0),
            "train_samples_per_second": train_result.metrics.get("train_samples_per_second", 0),
            "train_loss": train_result.metrics.get("train_loss", 0)
        }
        
        with open(Path(output_dir) / "training_metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Training completed. Model saved to {output_dir}")
        return train_result
    
    def evaluate(self, test_dataset, output_dir: str = "inference/model"):
        """Evaluate the trained model"""
        if self.trainer is None:
            raise ValueError("Model not trained yet. Call train() first.")
        
        logger.info("Evaluating model on test set...")
        
        # Get predictions
        predictions = self.trainer.predict(test_dataset)
        pred_labels = np.argmax(predictions.predictions, axis=1)
        true_labels = predictions.label_ids
        
        # Calculate metrics
        accuracy = accuracy_score(true_labels, pred_labels)
        
        # Get label names
        label_names = self.label_encoder.classes_
        
        # Classification report
        class_report = classification_report(
            true_labels, 
            pred_labels, 
            target_names=label_names,
            output_dict=True
        )
        
        # Confusion matrix
        conf_matrix = confusion_matrix(true_labels, pred_labels)
        
        # Save evaluation results
        eval_results = {
            "accuracy": accuracy,
            "classification_report": class_report,
            "confusion_matrix": conf_matrix.tolist(),
            "label_names": label_names.tolist()
        }
        
        with open(Path(output_dir) / "evaluation_results.json", 'w') as f:
            json.dump(eval_results, f, indent=2, default=str)
        
        # Plot and save confusion matrix
        self.plot_confusion_matrix(conf_matrix, label_names, output_dir)
        
        logger.info(f"Evaluation completed. Accuracy: {accuracy:.4f}")
        logger.info(f"Results saved to {output_dir}")
        
        return eval_results
    
    def plot_confusion_matrix(self, conf_matrix, label_names, output_dir):
        """Plot and save confusion matrix"""
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            conf_matrix, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            xticklabels=label_names,
            yticklabels=label_names
        )
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.tight_layout()
        plt.savefig(Path(output_dir) / "confusion_matrix.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("Confusion matrix plot saved")

def main():
    """Main training function"""
    logger.info("Starting BERT training pipeline...")
    
    # Initialize trainer
    trainer = EmailClassifierTrainer()
    
    try:
        # Load data
        train_df, val_df, test_df = trainer.load_data()
        
        # Prepare model and tokenizer
        num_labels = len(trainer.label_encoder.classes_)
        trainer.prepare_model_and_tokenizer(num_labels)
        
        # Create datasets
        train_dataset, val_dataset, test_dataset = trainer.create_datasets(train_df, val_df, test_df)
        
        # Train model
        train_result = trainer.train(train_dataset, val_dataset)
        
        # Evaluate model
        eval_results = trainer.evaluate(test_dataset)
        
        logger.info("Training pipeline completed successfully!")
        logger.info(f"Final accuracy: {eval_results['accuracy']:.4f}")
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise

if __name__ == "__main__":
    main()