import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
import re
import json
from pathlib import Path
import logging
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EmailDataPreparator:
    """Prepare and label email data for training"""
    
    def __init__(self):
        self.label_encoder = LabelEncoder()
        self.labels = [
            'applied', 'under_review', 'interview', 'next_round', 
            'offer', 'rejected', 'invitation', 'unknown'
        ]
        self.label_encoder.fit(self.labels)
        
        # Heuristic patterns for bootstrapping labels
        self.patterns = {
            'rejected': [
                r'we regret to inform',
                r'not moving forward',
                r'not selected',
                r'unfortunately',
                r'could not proceed',
                r'not the right fit',
                r'decided to go with',
                r'pursue other candidates',
                r'will not be progressing',
                r'thank you for your interest.*?unfortunately',
                r'we have decided not to',
                r'position has been filled'
            ],
            
            'interview': [
                r'invite you to interview',
                r'schedule.*interview',
                r'we would like to invite',
                r'interview on',
                r'zoom meeting',
                r'panel interview',
                r'phone interview',
                r'video interview',
                r'final interview',
                r'interview invitation',
                r'interview confirmation',
                r'available for.*interview'
            ],
            
            'offer': [
                r'offer of employment',
                r'we are pleased to offer',
                r'congratulations.*offer',
                r'job offer',
                r'extend an offer',
                r'pleased to extend',
                r'offer letter',
                r'compensation package',
                r'offer details',
                r'accept.*offer'
            ],
            
            'applied': [
                r'application received',
                r'we have received your application',
                r'thank you for applying',
                r'application confirmation',
                r'submitted successfully',
                r'acknowledge receipt',
                r'application.*submitted',
                r'received your resume'
            ],
            
            'under_review': [
                r'under review',
                r'being reviewed',
                r'we are reviewing your application',
                r'your application is under consideration',
                r'reviewing your.*application',
                r'currently reviewing',
                r'in review',
                r'application.*review'
            ],
            
            'next_round': [
                r'next round',
                r'final round',
                r'second interview',
                r'third interview',
                r'advance.*next',
                r'move.*forward',
                r'next step',
                r'final interview',
                r'proceed.*next',
                r'advance you to'
            ],
            
            'invitation': [
                r'job opportunity',
                r'career opportunity',
                r'position.*might interest',
                r'recruiting',
                r'talent acquisition',
                r'we found your profile',
                r'opportunity.*you',
                r'reach out.*opportunity'
            ]
        }
    
    def label_text_heuristic(self, text: str) -> Tuple[str, float]:
        """Label text using heuristic patterns"""
        if not text:
            return 'unknown', 0.1
        
        text_lower = text.lower()
        
        # Check each category with scoring
        category_scores = {}
        
        for category, patterns in self.patterns.items():
            score = 0
            matches = 0
            
            for pattern in patterns:
                if re.search(pattern, text_lower):
                    matches += 1
                    # Weight by pattern strength
                    if category in ['rejected', 'offer', 'interview']:
                        score += 0.3  # High confidence patterns
                    else:
                        score += 0.2  # Medium confidence patterns
            
            if matches > 0:
                # Boost score for multiple matches
                score += (matches - 1) * 0.1
                category_scores[category] = min(score, 0.95)  # Cap at 95%
        
        if not category_scores:
            return 'unknown', 0.1
        
        # Return category with highest score
        best_category = max(category_scores, key=category_scores.get)
        confidence = category_scores[best_category]
        
        return best_category, confidence
    
    def prepare_email_text(self, email_data: Dict) -> str:
        """Combine email fields into training text"""
        parts = []
        
        # Add subject (high importance)
        if email_data.get('subject'):
            parts.append(f"Subject: {email_data['subject']}")
        
        # Add sender (medium importance)
        if email_data.get('from_email'):
            parts.append(f"From: {email_data['from_email']}")
        
        # Add snippet (medium importance)
        if email_data.get('snippet'):
            parts.append(f"Preview: {email_data['snippet']}")
        
        # Add body text (lower importance, truncated)
        if email_data.get('body_text'):
            body = email_data['body_text'][:1500]  # Limit body text
            parts.append(f"Content: {body}")
        
        return "\n".join(parts)
    
    def create_training_data_from_heuristics(self, email_data: List[Dict]) -> pd.DataFrame:
        """Create training dataset using heuristic labeling"""
        training_data = []
        
        logger.info(f"Processing {len(email_data)} emails for heuristic labeling...")
        
        for email in email_data:
            try:
                # Prepare combined text
                combined_text = self.prepare_email_text(email)
                
                if not combined_text.strip():
                    continue
                
                # Get heuristic label
                label, confidence = self.label_text_heuristic(combined_text)
                
                # Only keep high-confidence labels for training
                if confidence >= 0.6:
                    training_data.append({
                        'text': combined_text,
                        'label': label,
                        'confidence': confidence,
                        'source': 'heuristic',
                        'email_id': email.get('message_id', ''),
                        'subject': email.get('subject', ''),
                        'from_email': email.get('from_email', '')
                    })
                    
            except Exception as e:
                logger.warning(f"Error processing email: {str(e)}")
                continue
        
        df = pd.DataFrame(training_data)
        logger.info(f"Created {len(df)} training samples from heuristics")
        
        # Show label distribution
        if not df.empty:
            label_counts = df['label'].value_counts()
            logger.info(f"Label distribution:\n{label_counts}")
        
        return df
    
    def augment_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Augment training data with variations"""
        augmented_data = []
        
        for _, row in df.iterrows():
            # Original sample
            augmented_data.append(row.to_dict())
            
            # Create variations for high-confidence samples
            if row['confidence'] >= 0.8:
                text = row['text']
                
                # Variation 1: Remove "Subject:" prefix
                if text.startswith('Subject:'):
                    var1 = text.replace('Subject:', '', 1).strip()
                    if var1:
                        augmented_data.append({
                            **row.to_dict(),
                            'text': var1,
                            'confidence': row['confidence'] * 0.9,
                            'source': 'augmented'
                        })
                
                # Variation 2: Extract just subject + body
                lines = text.split('\n')
                subject_line = next((line for line in lines if line.startswith('Subject:')), '')
                content_line = next((line for line in lines if line.startswith('Content:')), '')
                
                if subject_line and content_line:
                    var2 = f"{subject_line}\n{content_line}"
                    augmented_data.append({
                        **row.to_dict(),
                        'text': var2,
                        'confidence': row['confidence'] * 0.85,
                        'source': 'augmented'
                    })
        
        augmented_df = pd.DataFrame(augmented_data)
        logger.info(f"Augmented data from {len(df)} to {len(augmented_df)} samples")
        
        return augmented_df
    
    def create_balanced_dataset(self, df: pd.DataFrame, min_samples_per_class: int = 50) -> pd.DataFrame:
        """Create a balanced dataset by sampling or duplicating"""
        balanced_data = []
        
        for label in self.labels:
            label_data = df[df['label'] == label].copy()
            
            if len(label_data) == 0:
                # Create synthetic samples for missing labels
                logger.warning(f"No samples found for label '{label}', creating synthetic samples")
                continue
            
            elif len(label_data) < min_samples_per_class:
                # Duplicate samples to reach minimum
                needed = min_samples_per_class - len(label_data)
                duplicates = label_data.sample(n=needed, replace=True, random_state=42)
                duplicates['source'] = 'duplicated'
                label_data = pd.concat([label_data, duplicates], ignore_index=True)
                logger.info(f"Duplicated {needed} samples for label '{label}'")
            
            else:
                # Sample down to a reasonable maximum
                max_samples = min_samples_per_class * 3
                if len(label_data) > max_samples:
                    label_data = label_data.sample(n=max_samples, random_state=42)
                    logger.info(f"Sampled down to {max_samples} samples for label '{label}'")
            
            balanced_data.append(label_data)
        
        if balanced_data:
            balanced_df = pd.concat(balanced_data, ignore_index=True)
            logger.info(f"Created balanced dataset with {len(balanced_df)} samples")
            
            # Show final distribution
            label_counts = balanced_df['label'].value_counts()
            logger.info(f"Final label distribution:\n{label_counts}")
            
            return balanced_df
        else:
            logger.error("No training data available!")
            return pd.DataFrame()
    
    def prepare_training_splits(self, df: pd.DataFrame, test_size: float = 0.2, val_size: float = 0.1) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split data into train/validation/test sets"""
        if df.empty:
            return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
        
        # First split: train+val vs test
        train_val, test = train_test_split(
            df, 
            test_size=test_size, 
            stratify=df['label'], 
            random_state=42
        )
        
        # Second split: train vs val
        val_size_adjusted = val_size / (1 - test_size)
        train, val = train_test_split(
            train_val,
            test_size=val_size_adjusted,
            stratify=train_val['label'],
            random_state=42
        )
        
        logger.info(f"Data splits - Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
        
        return train, val, test
    
    def save_datasets(self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, output_dir: str = "ml/data"):
        """Save prepared datasets"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save datasets
        train_df.to_csv(output_path / "train.csv", index=False)
        val_df.to_csv(output_path / "val.csv", index=False)
        test_df.to_csv(output_path / "test.csv", index=False)
        
        # Save label encoder
        with open(output_path / "label_encoder.pkl", 'wb') as f:
            pickle.dump(self.label_encoder, f)
        
        # Save metadata
        metadata = {
            "labels": self.labels,
            "train_size": len(train_df),
            "val_size": len(val_df),
            "test_size": len(test_df),
            "total_size": len(train_df) + len(val_df) + len(test_df)
        }
        
        with open(output_path / "metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Datasets saved to {output_path}")
        return output_path

def main():
    """Main function to prepare training data"""
    # This would typically load data from your database
    # For now, we'll create a sample dataset
    
    logger.info("Starting data preparation...")
    
    preparator = EmailDataPreparator()
    
    # Example: Load email data from database or files
    # email_data = load_email_data_from_db()
    
    # For demo purposes, create sample data
    sample_emails = [
        {
            "subject": "Thank you for your application",
            "from_email": "hr@company.com",
            "snippet": "We have received your application and will review it shortly.",
            "body_text": "Dear Candidate, Thank you for applying to our Software Engineer position. We have received your application and will review it shortly. We will contact you within the next few days."
        },
        {
            "subject": "Interview Invitation - Software Engineer",
            "from_email": "recruiter@tech.com",
            "snippet": "We would like to invite you for an interview",
            "body_text": "Hi, We were impressed with your background and would like to invite you for an interview for the Software Engineer position. Please let us know your availability for next week."
        },
        {
            "subject": "Application Status Update",
            "from_email": "jobs@startup.com",
            "snippet": "Unfortunately, we will not be moving forward",
            "body_text": "Dear Applicant, Thank you for your interest in our company. After careful consideration, we regret to inform you that we will not be moving forward with your application at this time."
        }
    ]
    
    # Create training data from heuristics
    heuristic_df = preparator.create_training_data_from_heuristics(sample_emails)
    
    if heuristic_df.empty:
        logger.error("No training data generated!")
        return
    
    # Augment data
    augmented_df = preparator.augment_data(heuristic_df)
    
    # Balance dataset
    balanced_df = preparator.create_balanced_dataset(augmented_df, min_samples_per_class=10)
    
    if balanced_df.empty:
        logger.error("No balanced dataset created!")
        return
    
    # Create train/val/test splits
    train_df, val_df, test_df = preparator.prepare_training_splits(balanced_df)
    
    # Save datasets
    output_path = preparator.save_datasets(train_df, val_df, test_df)
    
    logger.info("Data preparation completed successfully!")
    logger.info(f"Datasets saved to: {output_path}")

if __name__ == "__main__":
    main()