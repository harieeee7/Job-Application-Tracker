# Email Classification Model Evaluation Script
# Evaluates a trained BERT model and generates detailed performance reports

import torch
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score
)
import pickle
import json
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelEvaluator:
    """Comprehensive model evaluation with detailed metrics and visualizations"""
    
    def __init__(self, model_dir: str = "inference/model"):
        self.model_dir = Path(model_dir)
        self.tokenizer = None
        self.model = None
        self.label_encoder = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    def load_model(self):
        """Load trained model, tokenizer, and label encoder"""
        logger.info(f"Loading model from {self.model_dir}...")
        
        if not self.model_dir.exists():
            raise FileNotFoundError(f"Model directory {self.model_dir} not found")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        
        # Load model
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
        self.model.to(self.device)
        self.model.eval()
        
        # Load label encoder
        with open(self.model_dir / "label_encoder.pkl", 'rb') as f:
            self.label_encoder = pickle.load(f)
        
        logger.info("Model loaded successfully")
    
    def load_test_data(self, data_dir: str = "ml/data") -> pd.DataFrame:
        """Load test dataset"""
        data_path = Path(data_dir)
        test_df = pd.read_csv(data_path / "test.csv")
        logger.info(f"Loaded test dataset with {len(test_df)} samples")
        return test_df
    
    def predict_batch(self, texts: List[str], batch_size: int = 32) -> Tuple[np.ndarray, np.ndarray]:
        """Make predictions on a batch of texts"""
        all_predictions = []
        all_probabilities = []
        
        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            
            # Tokenize batch
            inputs = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt"
            )
            
            # Move to device
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            
            # Get predictions
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                probabilities = torch.softmax(logits, dim=-1)
                predictions = torch.argmax(logits, dim=-1)
            
            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
        
        return np.array(all_predictions), np.array(all_probabilities)
    
    def evaluate_model(self, test_df: pd.DataFrame) -> Dict:
        """Comprehensive model evaluation"""
        logger.info("Starting model evaluation...")
        
        # Get true labels
        true_labels = self.label_encoder.transform(test_df['label'])
        
        # Get predictions
        predictions, probabilities = self.predict_batch(test_df['text'].tolist())
        
        # Calculate metrics
        accuracy = accuracy_score(true_labels, predictions)
        precision, recall, f1, support = precision_recall_fscore_support(
            true_labels, predictions, average=None
        )
        
        # Macro averages
        macro_precision = np.mean(precision)
        macro_recall = np.mean(recall)
        macro_f1 = np.mean(f1)
        
        # Weighted averages
        weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
            true_labels, predictions, average='weighted'
        )
        
        # Classification report
        class_names = self.label_encoder.classes_
        class_report = classification_report(
            true_labels, predictions, 
            target_names=class_names,
            output_dict=True
        )
        
        # Confusion matrix
        conf_matrix = confusion_matrix(true_labels, predictions)
        
        # Per-class metrics
        per_class_metrics = {}
        for i, class_name in enumerate(class_names):
            per_class_metrics[class_name] = {
                'precision': float(precision[i]),
                'recall': float(recall[i]),
                'f1': float(f1[i]),
                'support': int(support[i])
            }
        
        # Compile results
        results = {
            'overall_metrics': {
                'accuracy': float(accuracy),
                'macro_precision': float(macro_precision),
                'macro_recall': float(macro_recall),
                'macro_f1': float(macro_f1),
                'weighted_precision': float(weighted_precision),
                'weighted_recall': float(weighted_recall),
                'weighted_f1': float(weighted_f1)
            },
            'per_class_metrics': per_class_metrics,
            'classification_report': class_report,
            'confusion_matrix': conf_matrix.tolist(),
            'class_names': class_names.tolist(),
            'total_samples': len(test_df)
        }
        
        return results, predictions, probabilities, true_labels
    
    def generate_visualizations(self, results: Dict, output_dir: str = "ml/evaluation"):
        """Generate evaluation visualizations"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 1. Confusion Matrix Heatmap
        plt.figure(figsize=(12, 10))
        conf_matrix = np.array(results['confusion_matrix'])
        class_names = results['class_names']
        
        sns.heatmap(
            conf_matrix, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names,
            cbar_kws={'label': 'Count'}
        )
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=14)
        plt.ylabel('True Label', fontsize=14)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(output_path / "confusion_matrix.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Per-Class Performance Bar Chart
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        classes = list(results['per_class_metrics'].keys())
        metrics_data = {
            'precision': [results['per_class_metrics'][c]['precision'] for c in classes],
            'recall': [results['per_class_metrics'][c]['recall'] for c in classes],
            'f1': [results['per_class_metrics'][c]['f1'] for c in classes],
            'support': [results['per_class_metrics'][c]['support'] for c in classes]
        }
        
        # Precision
        axes[0, 0].bar(classes, metrics_data['precision'], color='skyblue')
        axes[0, 0].set_title('Precision by Class', fontweight='bold')
        axes[0, 0].set_ylabel('Precision')
        axes[0, 0].tick_params(axis='x', rotation=45)
        axes[0, 0].grid(axis='y', alpha=0.3)
        
        # Recall
        axes[0, 1].bar(classes, metrics_data['recall'], color='lightcoral')
        axes[0, 1].set_title('Recall by Class', fontweight='bold')
        axes[0, 1].set_ylabel('Recall')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].grid(axis='y', alpha=0.3)
        
        # F1-Score
        axes[1, 0].bar(classes, metrics_data['f1'], color='lightgreen')
        axes[1, 0].set_title('F1-Score by Class', fontweight='bold')
        axes[1, 0].set_ylabel('F1-Score')
        axes[1, 0].tick_params(axis='x', rotation=45)
        axes[1, 0].grid(axis='y', alpha=0.3)
        
        # Support (sample counts)
        axes[1, 1].bar(classes, metrics_data['support'], color='gold')
        axes[1, 1].set_title('Support (Sample Count) by Class', fontweight='bold')
        axes[1, 1].set_ylabel('Sample Count')
        axes[1, 1].tick_params(axis='x', rotation=45)
        axes[1, 1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path / "per_class_metrics.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Overall Metrics Summary
        fig, ax = plt.subplots(figsize=(10, 6))
        
        overall_metrics = results['overall_metrics']
        metric_names = ['Accuracy', 'Macro Precision', 'Macro Recall', 'Macro F1', 
                       'Weighted Precision', 'Weighted Recall', 'Weighted F1']
        metric_values = [
            overall_metrics['accuracy'],
            overall_metrics['macro_precision'],
            overall_metrics['macro_recall'],
            overall_metrics['macro_f1'],
            overall_metrics['weighted_precision'],
            overall_metrics['weighted_recall'],
            overall_metrics['weighted_f1']
        ]
        
        bars = ax.bar(metric_names, metric_values, color='mediumpurple')
        ax.set_title('Overall Model Performance Metrics', fontsize=16, fontweight='bold')
        ax.set_ylabel('Score', fontsize=14)
        ax.set_ylim(0, 1)
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars, metric_values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(output_path / "overall_metrics.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Visualizations saved to {output_path}")
    
    def generate_report(self, results: Dict, output_dir: str = "ml/evaluation"):
        """Generate detailed evaluation report"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save detailed results as JSON
        with open(output_path / "detailed_results.json", 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        # Generate markdown report
        report_lines = []
        report_lines.append("# Email Classification Model Evaluation Report\n")
        
        # Overall metrics
        report_lines.append("## Overall Performance Metrics\n")
        overall = results['overall_metrics']
        report_lines.append(f"- **Accuracy**: {overall['accuracy']:.4f}")
        report_lines.append(f"- **Macro Precision**: {overall['macro_precision']:.4f}")
        report_lines.append(f"- **Macro Recall**: {overall['macro_recall']:.4f}")
        report_lines.append(f"- **Macro F1-Score**: {overall['macro_f1']:.4f}")
        report_lines.append(f"- **Weighted Precision**: {overall['weighted_precision']:.4f}")
        report_lines.append(f"- **Weighted Recall**: {overall['weighted_recall']:.4f}")
        report_lines.append(f"- **Weighted F1-Score**: {overall['weighted_f1']:.4f}")
        report_lines.append(f"- **Total Test Samples**: {results['total_samples']}\n")
        
        # Per-class metrics
        report_lines.append("## Per-Class Performance\n")
        report_lines.append("| Class | Precision | Recall | F1-Score | Support |")
        report_lines.append("|-------|-----------|--------|----------|---------|")
        
        for class_name, metrics in results['per_class_metrics'].items():
            report_lines.append(
                f"| {class_name} | {metrics['precision']:.4f} | "
                f"{metrics['recall']:.4f} | {metrics['f1']:.4f} | "
                f"{metrics['support']} |"
            )
        
        report_lines.append("\n## Analysis Summary\n")
        
        # Find best and worst performing classes
        f1_scores = {k: v['f1'] for k, v in results['per_class_metrics'].items()}
        best_class = max(f1_scores, key=f1_scores.get)
        worst_class = min(f1_scores, key=f1_scores.get)
        
        report_lines.append(f"- **Best performing class**: {best_class} (F1: {f1_scores[best_class]:.4f})")
        report_lines.append(f"- **Worst performing class**: {worst_class} (F1: {f1_scores[worst_class]:.4f})")
        
        # Class imbalance analysis
        support_values = [v['support'] for v in results['per_class_metrics'].values()]
        max_support = max(support_values)
        min_support = min(support_values)
        imbalance_ratio = max_support / min_support if min_support > 0 else float('inf')
        
        report_lines.append(f"- **Class imbalance ratio**: {imbalance_ratio:.2f}:1")
        report_lines.append(f"- **Most frequent class samples**: {max_support}")
        report_lines.append(f"- **Least frequent class samples**: {min_support}")
        
        report_lines.append("\n## Recommendations\n")
        
        if overall['accuracy'] > 0.9:
            report_lines.append("✅ **Excellent Performance**: Model shows high accuracy across all metrics.")
        elif overall['accuracy'] > 0.8:
            report_lines.append("✅ **Good Performance**: Model performs well with room for minor improvements.")
        elif overall['accuracy'] > 0.7:
            report_lines.append("⚠️ **Moderate Performance**: Consider additional training or data augmentation.")
        else:
            report_lines.append("❌ **Poor Performance**: Model needs significant improvement or more training data.")
        
        if imbalance_ratio > 5:
            report_lines.append("⚠️ **Class Imbalance**: Consider data balancing techniques or class weighting.")
        
        if any(v['f1'] < 0.5 for v in results['per_class_metrics'].values()):
            report_lines.append("⚠️ **Poor Class Performance**: Some classes have very low F1 scores. Consider more training data for these classes.")
        
        # Write report
        with open(output_path / "evaluation_report.md", 'w') as f:
            f.write('\n'.join(report_lines))
        
        logger.info(f"Evaluation report saved to {output_path}")

def main():
    """Main evaluation function"""
    logger.info("Starting model evaluation...")
    
    evaluator = ModelEvaluator()
    
    try:
        # Load model
        evaluator.load_model()
        
        # Load test data
        test_df = evaluator.load_test_data()
        
        # Evaluate model
        results, predictions, probabilities, true_labels = evaluator.evaluate_model(test_df)
        
        # Generate visualizations
        evaluator.generate_visualizations(results)
        
        # Generate report
        evaluator.generate_report(results)
        
        # Print summary
        logger.info("=" * 60)
        logger.info("EVALUATION SUMMARY")
        logger.info("=" * 60)
        logger.info(f"Overall Accuracy: {results['overall_metrics']['accuracy']:.4f}")
        logger.info(f"Macro F1-Score: {results['overall_metrics']['macro_f1']:.4f}")
        logger.info(f"Weighted F1-Score: {results['overall_metrics']['weighted_f1']:.4f}")
        logger.info(f"Total Test Samples: {results['total_samples']}")
        logger.info("=" * 60)
        
        logger.info("Model evaluation completed successfully!")
        
    except Exception as e:
        logger.error(f"Evaluation failed: {str(e)}")
        raise

if __name__ == "__main__":
    main()