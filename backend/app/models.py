from mongoengine import Document, StringField, DateTimeField, IntField, DictField, ListField, FloatField, BooleanField, ObjectIdField
from datetime import datetime
from typing import Dict, List, Optional
import json

class User(Document):
    """User model for storing user information and Gmail credentials"""
    email = StringField(required=True, unique=True)
    name = StringField(required=True)
    google_id = StringField(required=True, unique=True)
    refresh_token_encrypted = StringField(required=True)
    settings = DictField(default={
        'polling_interval_minutes': 60,
        'lookback_days': 30,
        'auto_mark_rejected_days': 30
    })
    created_at = DateTimeField(default=datetime.utcnow)
    last_sync = DateTimeField()
    is_active = BooleanField(default=True)
    
    meta = {
        'collection': 'users',
        'indexes': ['email', 'google_id']
    }
    
    def to_dict(self) -> Dict:
        return {
            'id': str(self.id),
            'email': self.email,
            'name': self.name,
            'settings': self.settings,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'last_sync': self.last_sync.isoformat() if self.last_sync else None,
            'is_active': self.is_active
        }

class EmailJob(Document):
    """Email job model for storing job-related emails and their classifications"""
    user_id = ObjectIdField(required=True)
    message_id = StringField(required=True)  # Gmail message ID
    thread_id = StringField(required=True)   # Gmail thread ID
    
    # Email metadata
    from_email = StringField(required=True)
    to_emails = ListField(StringField())
    subject = StringField(required=True)
    snippet = StringField()  # Gmail snippet
    body_text = StringField()  # Full email body as text
    received_at = DateTimeField(required=True)
    
    # Classification results
    classification = DictField(default={
        'label': 'unknown',
        'score': 0.0,
        'method': 'pending'  # 'heuristic', 'model', 'manual'
    })
    
    # Additional extracted information
    company_name = StringField()  # Extracted from email domain or content
    job_title = StringField()     # Extracted from subject/content
    location = StringField()      # Extracted from content
    
    # Processing metadata
    processed_at = DateTimeField(default=datetime.utcnow)
    updated_at = DateTimeField(default=datetime.utcnow)
    is_archived = BooleanField(default=False)
    
    # Manual overrides
    manual_label = StringField()  # User-corrected label
    user_notes = StringField()    # User notes
    
    meta = {
        'collection': 'email_jobs',
        'indexes': [
            'user_id',
            'message_id',
            ('user_id', 'received_at'),
            ('user_id', 'classification.label'),
            'received_at'
        ]
    }
    
    @property
    def final_label(self) -> str:
        """Returns the final label (manual override takes precedence)"""
        return self.manual_label or self.classification.get('label', 'unknown')
    
    @property
    def confidence_score(self) -> float:
        """Returns the confidence score"""
        return self.classification.get('score', 0.0)
    
    def save(self, *args, **kwargs):
        """Override save to update the updated_at timestamp"""
        self.updated_at = datetime.utcnow()
        return super().save(*args, **kwargs)
    
    def to_dict(self) -> Dict:
        return {
            'id': str(self.id),
            'user_id': str(self.user_id),
            'message_id': self.message_id,
            'thread_id': self.thread_id,
            'from_email': self.from_email,
            'to_emails': self.to_emails,
            'subject': self.subject,
            'snippet': self.snippet,
            'received_at': self.received_at.isoformat() if self.received_at else None,
            'classification': self.classification,
            'company_name': self.company_name,
            'job_title': self.job_title,
            'location': self.location,
            'final_label': self.final_label,
            'confidence_score': self.confidence_score,
            'processed_at': self.processed_at.isoformat() if self.processed_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None,
            'manual_label': self.manual_label,
            'user_notes': self.user_notes,
            'is_archived': self.is_archived
        }

class StatusAggregation(Document):
    """Cached status counts for dashboard performance"""
    user_id = ObjectIdField(required=True, unique=True)
    counts = DictField(default={
        'applied': 0,
        'under_review': 0,
        'interview': 0,
        'next_round': 0,
        'offer': 0,
        'rejected': 0,
        'invitation': 0,
        'unknown': 0
    })
    last_updated = DateTimeField(default=datetime.utcnow)
    
    meta = {
        'collection': 'status_aggregations',
        'indexes': ['user_id']
    }
    
    def update_counts(self, user_id: str):
        """Recalculate status counts for a user"""
        from mongoengine import Q
        
        pipeline = [
            {'$match': {'user_id': user_id, 'is_archived': False}},
            {'$group': {
                '_id': {
                    '$cond': {
                        'if': {'$ne': ['$manual_label', None]},
                        'then': '$manual_label',
                        'else': '$classification.label'
                    }
                },
                'count': {'$sum': 1}
            }}
        ]
        
        # Reset counts
        self.counts = {
            'applied': 0,
            'under_review': 0,
            'interview': 0,
            'next_round': 0,
            'offer': 0,
            'rejected': 0,
            'invitation': 0,
            'unknown': 0
        }
        
        # Update with actual counts
        results = EmailJob.objects.aggregate(pipeline)
        for result in results:
            label = result['_id'] or 'unknown'
            if label in self.counts:
                self.counts[label] = result['count']
        
        self.last_updated = datetime.utcnow()
        self.save()
    
    def to_dict(self) -> Dict:
        return {
            'user_id': str(self.user_id),
            'counts': self.counts,
            'last_updated': self.last_updated.isoformat() if self.last_updated else None,
            'total': sum(self.counts.values())
        }

class TrainingData(Document):
    """Store labeled data for model training"""
    email_text = StringField(required=True)  # Combined email content
    label = StringField(required=True)
    confidence = FloatField(default=1.0)
    source = StringField(default='manual')  # 'manual', 'heuristic', 'model'
    user_id = ObjectIdField()  # Optional: track which user contributed
    created_at = DateTimeField(default=datetime.utcnow)
    is_validated = BooleanField(default=False)
    
    meta = {
        'collection': 'training_data',
        'indexes': ['label', 'source', 'created_at']
    }