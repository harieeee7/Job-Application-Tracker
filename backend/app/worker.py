from celery import Celery
from flask import current_app
import os
import logging
from datetime import datetime, timedelta
from typing import List

# Create Celery instance
celery = Celery(
    'careersync_worker',
    broker=os.getenv('REDIS_URL', 'redis://localhost:6379/0'),
    backend=os.getenv('REDIS_URL', 'redis://localhost:6379/0')
)

# Configure Celery
celery.conf.update(
    task_serializer='json',
    accept_content=['json'],
    result_serializer='json',
    timezone='UTC',
    enable_utc=True,
    task_routes={
        'app.worker.sync_user_emails': {'queue': 'email_sync'},
        'app.worker.process_stale_applications': {'queue': 'maintenance'}
    }
)

logger = logging.getLogger(__name__)

def init_celery(app):
    """Initialize Celery with Flask app context"""
    celery.conf.update(app.config)
    
    class ContextTask(celery.Task):
        """Make celery tasks work with Flask app context."""
        def __call__(self, *args, **kwargs):
            with app.app_context():
                return self.run(*args, **kwargs)
    
    celery.Task = ContextTask
    return celery

@celery.task(bind=True)
def sync_user_emails(self, user_id: str, force_full_sync: bool = False):
    """Background task to sync user's emails"""
    try:
        from app import create_app
        from app.models import User, EmailJob
        from app.gmail_client import GmailClient, EmailClassifier
        from cryptography.fernet import Fernet
        
        # Create app context
        app = create_app()
        
        with app.app_context():
            logger.info(f"Starting email sync for user {user_id}")
            
            # Get user
            user = User.objects(id=user_id).first()
            if not user:
                logger.error(f"User {user_id} not found")
                return {'error': 'User not found'}
            
            # Decrypt refresh token
            fernet = Fernet(app.config['FERNET_KEY'].encode())
            refresh_token = fernet.decrypt(user.refresh_token_encrypted.encode()).decode()
            
            # Initialize clients
            gmail_client = GmailClient(
                app.config['GOOGLE_CLIENT_ID'],
                app.config['GOOGLE_CLIENT_SECRET']
            )
            classifier = EmailClassifier()
            
            # Determine sync period
            if force_full_sync or not user.last_sync:
                days_back = user.settings.get('lookback_days', 30)
            else:
                # Sync emails from last sync time
                time_diff = datetime.utcnow() - user.last_sync
                days_back = max(1, time_diff.days + 1)
            
            logger.info(f"Syncing {days_back} days back for user {user_id}")
            
            # Get messages from Gmail
            try:
                messages = gmail_client.list_messages(
                    refresh_token, 
                    days_back=days_back,
                    max_results=app.config.get('MAX_EMAILS_PER_BATCH', 100)
                )
            except Exception as e:
                logger.error(f"Failed to fetch messages for user {user_id}: {e}")
                return {'error': f'Failed to fetch messages: {str(e)}'}
            
            # Build Gmail service once
            service = gmail_client.build_service(refresh_token)
            
            # Process messages
            processed_count = 0
            skipped_count = 0
            error_count = 0
            
            for message in messages:
                try:
                    message_id = message['id']
                    
                    # Check if we already processed this message
                    existing = EmailJob.objects(
                        user_id=user_id, 
                        message_id=message_id
                    ).first()
                    
                    if existing:
                        skipped_count += 1
                        continue
                    
                    # Get message details
                    email_data = gmail_client.get_message_details(service, message_id)
                    if not email_data:
                        error_count += 1
                        continue
                    
                    # Classify email
                    label, confidence, method = classifier.classify_email_data(email_data)
                    
                    # Create EmailJob record
                    email_job = EmailJob(
                        user_id=user_id,
                        message_id=email_data['message_id'],
                        thread_id=email_data['thread_id'],
                        from_email=email_data['from_email'],
                        to_emails=email_data['to_emails'],
                        subject=email_data['subject'],
                        snippet=email_data['snippet'],
                        body_text=email_data['body_text'],
                        received_at=email_data['received_at'] or datetime.utcnow(),
                        classification={
                            'label': label,
                            'score': confidence,
                            'method': method
                        },
                        company_name=email_data['company_name'],
                        job_title=email_data['job_title']
                    )
                    
                    email_job.save()
                    processed_count += 1
                    
                    # If confidence is low, try ML model
                    if confidence < app.config.get('MODEL_CONFIDENCE_THRESHOLD', 0.7):
                        classify_with_model.delay(str(email_job.id))
                
                except Exception as e:
                    logger.error(f"Error processing message {message.get('id', 'unknown')}: {e}")
                    error_count += 1
                    continue
            
            # Update user's last sync time
            user.last_sync = datetime.utcnow()
            user.save()
            
            # Update status aggregation
            from app.models import StatusAggregation
            aggregation = StatusAggregation.objects(user_id=user_id).first()
            if not aggregation:
                aggregation = StatusAggregation(user_id=user_id)
            aggregation.update_counts(user_id)
            
            result = {
                'user_id': user_id,
                'processed': processed_count,
                'skipped': skipped_count,
                'errors': error_count,
                'total_messages': len(messages),
                'sync_completed_at': datetime.utcnow().isoformat()
            }
            
            logger.info(f"Email sync completed for user {user_id}: {result}")
            return result
    
    except Exception as e:
        logger.error(f"Email sync failed for user {user_id}: {e}")
        return {'error': str(e)}

@celery.task(bind=True)
def classify_with_model(self, email_job_id: str):
    """Classify email using ML model"""
    try:
        from app import create_app
        from app.models import EmailJob
        import requests
        
        app = create_app()
        
        with app.app_context():
            # Get email job
            email_job = EmailJob.objects(id=email_job_id).first()
            if not email_job:
                logger.error(f"EmailJob {email_job_id} not found")
                return {'error': 'EmailJob not found'}
            
            # Prepare text for model
            email_text = f"{email_job.subject}\n{email_job.from_email}\n{email_job.snippet}\n{email_job.body_text or ''}"
            
            # Call inference service
            inference_url = app.config['INFERENCE_SERVICE_URL']
            try:
                response = requests.post(
                    f"{inference_url}/predict",
                    json={'texts': [email_text]},
                    timeout=30
                )
                response.raise_for_status()
                
                predictions = response.json()['predictions']
                if predictions:
                    prediction = predictions[0]
                    
                    # Update classification if model confidence is higher
                    model_confidence = prediction['confidence']
                    if model_confidence > email_job.classification['score']:
                        email_job.classification = {
                            'label': prediction['label'],
                            'score': model_confidence,
                            'method': 'model'
                        }
                        email_job.save()
                        
                        logger.info(f"Updated EmailJob {email_job_id} with model prediction: {prediction['label']} ({model_confidence})")
                
            except requests.RequestException as e:
                logger.warning(f"Model inference failed for EmailJob {email_job_id}: {e}")
                # Fall back to heuristic classification (already done)
    
    except Exception as e:
        logger.error(f"Model classification failed for EmailJob {email_job_id}: {e}")
        return {'error': str(e)}

@celery.task(bind=True)
def process_stale_applications(self):
    """Process applications that are stale (under review > 30 days)"""
    try:
        from app import create_app
        from app.models import User, EmailJob, StatusAggregation
        
        app = create_app()
        
        with app.app_context():
            logger.info("Processing stale applications")
            
            # Find applications under review for > 30 days
            cutoff_date = datetime.utcnow() - timedelta(days=30)
            
            stale_jobs = EmailJob.objects(
                classification__label='under_review',
                received_at__lt=cutoff_date,
                manual_label__exists=False  # Don't override manual labels
            )
            
            updated_count = 0
            
            for job in stale_jobs:
                # Check user's settings for auto-reject threshold
                user = User.objects(id=job.user_id).first()
                if not user:
                    continue
                
                auto_reject_days = user.settings.get('auto_mark_rejected_days', 30)
                if (datetime.utcnow() - job.received_at).days >= auto_reject_days:
                    # Mark as rejected with note
                    job.classification = {
                        'label': 'rejected',
                        'score': 0.8,
                        'method': 'auto_stale'
                    }
                    job.user_notes = f"Auto-marked as rejected after {auto_reject_days} days under review"
                    job.save()
                    updated_count += 1
            
            # Update status aggregations for affected users
            if updated_count > 0:
                affected_user_ids = set(str(job.user_id) for job in stale_jobs)
                for user_id in affected_user_ids:
                    aggregation = StatusAggregation.objects(user_id=user_id).first()
                    if aggregation:
                        aggregation.update_counts(user_id)
            
            logger.info(f"Processed {updated_count} stale applications")
            return {'updated_count': updated_count}
    
    except Exception as e:
        logger.error(f"Failed to process stale applications: {e}")
        return {'error': str(e)}

# Periodic tasks
from celery.schedules import crontab

celery.conf.beat_schedule = {
    'sync-all-users': {
        'task': 'app.worker.sync_all_users',
        'schedule': crontab(minute=0, hour='*/2'),  # Every 2 hours
    },
    'process-stale-applications': {
        'task': 'app.worker.process_stale_applications',
        'schedule': crontab(minute=0, hour=2),  # Daily at 2 AM
    },
}

@celery.task(bind=True)
def sync_all_users(self):
    """Sync emails for all active users"""
    try:
        from app import create_app
        from app.models import User
        
        app = create_app()
        
        with app.app_context():
            # Get all active users
            users = User.objects(is_active=True)
            
            logger.info(f"Starting sync for {len(users)} users")
            
            for user in users:
                # Check if user needs sync based on their polling interval
                if user.last_sync:
                    interval_minutes = user.settings.get('polling_interval_minutes', 60)
                    time_since_sync = datetime.utcnow() - user.last_sync
                    
                    if time_since_sync.total_seconds() < (interval_minutes * 60):
                        continue  # Skip, too soon
                
                # Trigger sync for this user
                sync_user_emails.delay(str(user.id))
            
            return {'message': f'Triggered sync for active users'}
    
    except Exception as e:
        logger.error(f"Failed to sync all users: {e}")
        return {'error': str(e)}