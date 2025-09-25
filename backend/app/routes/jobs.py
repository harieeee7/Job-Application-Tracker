from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity
from app.models import User, EmailJob, StatusAggregation
from datetime import datetime, timedelta
import logging

jobs_bp = Blueprint('jobs', __name__)
logger = logging.getLogger(__name__)

@jobs_bp.route('/jobs')
@jwt_required()
def get_jobs():
    """Get paginated job emails with filtering"""
    try:
        user_id = get_jwt_identity()
        
        # Get query parameters
        page = int(request.args.get('page', 1))
        per_page = min(int(request.args.get('per_page', 20)), 100)  # Max 100 per page
        status = request.args.get('status')
        search = request.args.get('search', '').strip()
        days = request.args.get('days', type=int)
        company = request.args.get('company', '').strip()
        
        # Build query
        query = {'user_id': user_id, 'is_archived': False}
        
        # Filter by status
        if status and status != 'all':
            # Use $or to check both manual_label and classification.label
            query['$or'] = [
                {'manual_label': status},
                {'manual_label': {'$exists': False}, 'classification.label': status}
            ]
        
        # Filter by date range
        if days:
            cutoff_date = datetime.utcnow() - timedelta(days=days)
            query['received_at'] = {'$gte': cutoff_date}
        
        # Search in subject, company, or job title
        if search:
            search_regex = {'$regex': search, '$options': 'i'}
            query['$or'] = [
                {'subject': search_regex},
                {'company_name': search_regex},
                {'job_title': search_regex},
                {'from_email': search_regex}
            ]
        
        # Filter by company
        if company:
            query['company_name'] = {'$regex': company, '$options': 'i'}
        
        # Execute query with pagination
        total = EmailJob.objects(**query).count()
        jobs = EmailJob.objects(**query).order_by('-received_at').skip(
            (page - 1) * per_page
        ).limit(per_page)
        
        # Convert to dict
        jobs_data = [job.to_dict() for job in jobs]
        
        # Calculate pagination info
        total_pages = (total + per_page - 1) // per_page
        
        return jsonify({
            'jobs': jobs_data,
            'pagination': {
                'page': page,
                'per_page': per_page,
                'total': total,
                'total_pages': total_pages,
                'has_next': page < total_pages,
                'has_prev': page > 1
            }
        })
    
    except Exception as e:
        logger.error(f"Error getting jobs: {str(e)}")
        return jsonify({'error': 'Failed to get jobs'}), 500

@jobs_bp.route('/jobs/summary')
@jwt_required()
def get_jobs_summary():
    """Get job status counts and summary statistics"""
    try:
        user_id = get_jwt_identity()
        
        # Get or create status aggregation
        aggregation = StatusAggregation.objects(user_id=user_id).first()
        if not aggregation:
            aggregation = StatusAggregation(user_id=user_id)
            aggregation.update_counts(user_id)
        
        # Check if we need to refresh counts (older than 1 hour)
        if not aggregation.last_updated or \
           datetime.utcnow() - aggregation.last_updated > timedelta(hours=1):
            aggregation.update_counts(user_id)
        
        # Get user's last sync time
        user = User.objects(id=user_id).first()
        
        return jsonify({
            'counts': aggregation.counts,
            'total': sum(aggregation.counts.values()),
            'last_updated': aggregation.last_updated.isoformat() if aggregation.last_updated else None,
            'last_sync': user.last_sync.isoformat() if user and user.last_sync else None
        })
    
    except Exception as e:
        logger.error(f"Error getting jobs summary: {str(e)}")
        return jsonify({'error': 'Failed to get jobs summary'}), 500

@jobs_bp.route('/jobs/<job_id>', methods=['GET'])
@jwt_required()
def get_job_detail(job_id):
    """Get detailed information for a specific job"""
    try:
        user_id = get_jwt_identity()
        
        job = EmailJob.objects(id=job_id, user_id=user_id).first()
        if not job:
            return jsonify({'error': 'Job not found'}), 404
        
        return jsonify(job.to_dict())
    
    except Exception as e:
        logger.error(f"Error getting job detail: {str(e)}")
        return jsonify({'error': 'Failed to get job detail'}), 500

@jobs_bp.route('/jobs/<job_id>/label', methods=['PUT'])
@jwt_required()
def update_job_label(job_id):
    """Update job label manually"""
    try:
        user_id = get_jwt_identity()
        data = request.get_json()
        
        if not data or 'label' not in data:
            return jsonify({'error': 'Label is required'}), 400
        
        new_label = data['label']
        valid_labels = ['applied', 'under_review', 'interview', 'next_round', 'offer', 'rejected', 'invitation', 'unknown']
        
        if new_label not in valid_labels:
            return jsonify({'error': 'Invalid label'}), 400
        
        job = EmailJob.objects(id=job_id, user_id=user_id).first()
        if not job:
            return jsonify({'error': 'Job not found'}), 404
        
        # Update manual label and notes
        job.manual_label = new_label
        if 'notes' in data:
            job.user_notes = data['notes']
        job.save()
        
        # Update status aggregation
        aggregation = StatusAggregation.objects(user_id=user_id).first()
        if aggregation:
            aggregation.update_counts(user_id)
        
        # Store as training data for model improvement
        from app.models import TrainingData
        training_data = TrainingData(
            email_text=f"{job.subject}\n{job.from_email}\n{job.snippet or ''}\n{job.body_text or ''}",
            label=new_label,
            source='manual',
            user_id=user_id,
            is_validated=True
        )
        training_data.save()
        
        return jsonify({
            'message': 'Label updated successfully',
            'job': job.to_dict()
        })
    
    except Exception as e:
        logger.error(f"Error updating job label: {str(e)}")
        return jsonify({'error': 'Failed to update job label'}), 500

@jobs_bp.route('/jobs/<job_id>/archive', methods=['PUT'])
@jwt_required()
def archive_job(job_id):
    """Archive a job (hide from main view)"""
    try:
        user_id = get_jwt_identity()
        
        job = EmailJob.objects(id=job_id, user_id=user_id).first()
        if not job:
            return jsonify({'error': 'Job not found'}), 404
        
        job.is_archived = True
        job.save()
        
        # Update status aggregation
        aggregation = StatusAggregation.objects(user_id=user_id).first()
        if aggregation:
            aggregation.update_counts(user_id)
        
        return jsonify({'message': 'Job archived successfully'})
    
    except Exception as e:
        logger.error(f"Error archiving job: {str(e)}")
        return jsonify({'error': 'Failed to archive job'}), 500

@jobs_bp.route('/jobs/sync', methods=['POST'])
@jwt_required()
def trigger_sync():
    """Manually trigger email sync"""
    try:
        user_id = get_jwt_identity()
        
        # Trigger background sync
        from app.worker import sync_user_emails
        task = sync_user_emails.delay(user_id)
        
        return jsonify({
            'message': 'Sync triggered successfully',
            'task_id': task.id
        })
    
    except Exception as e:
        logger.error(f"Error triggering sync: {str(e)}")
        return jsonify({'error': 'Failed to trigger sync'}), 500

@jobs_bp.route('/jobs/companies')
@jwt_required()
def get_companies():
    """Get list of companies from user's emails"""
    try:
        user_id = get_jwt_identity()
        
        # Aggregate unique companies
        pipeline = [
            {'$match': {'user_id': user_id, 'company_name': {'$ne': None, '$ne': ''}}},
            {'$group': {'_id': '$company_name', 'count': {'$sum': 1}}},
            {'$sort': {'count': -1}},
            {'$limit': 50}
        ]
        
        results = EmailJob.objects.aggregate(pipeline)
        companies = [{'name': result['_id'], 'count': result['count']} for result in results]
        
        return jsonify({'companies': companies})
    
    except Exception as e:
        logger.error(f"Error getting companies: {str(e)}")
        return jsonify({'error': 'Failed to get companies'}), 500

@jobs_bp.route('/jobs/stats')
@jwt_required()
def get_job_stats():
    """Get advanced statistics for dashboard"""
    try:
        user_id = get_jwt_identity()
        
        # Get date ranges
        now = datetime.utcnow()
        week_ago = now - timedelta(days=7)
        month_ago = now - timedelta(days=30)
        
        # Weekly stats
        weekly_pipeline = [
            {'$match': {'user_id': user_id, 'received_at': {'$gte': week_ago}}},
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
        
        weekly_results = EmailJob.objects.aggregate(weekly_pipeline)
        weekly_counts = {result['_id'] or 'unknown': result['count'] for result in weekly_results}
        
        # Monthly stats
        monthly_pipeline = [
            {'$match': {'user_id': user_id, 'received_at': {'$gte': month_ago}}},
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
        
        monthly_results = EmailJob.objects.aggregate(monthly_pipeline)
        monthly_counts = {result['_id'] or 'unknown': result['count'] for result in monthly_results}
        
        # Response rate (rough estimate)
        total_applied = monthly_counts.get('applied', 0)
        total_responses = sum([
            monthly_counts.get('interview', 0),
            monthly_counts.get('next_round', 0),
            monthly_counts.get('offer', 0),
            monthly_counts.get('rejected', 0)
        ])
        
        response_rate = (total_responses / total_applied * 100) if total_applied > 0 else 0
        
        return jsonify({
            'weekly_counts': weekly_counts,
            'monthly_counts': monthly_counts,
            'response_rate': round(response_rate, 1),
            'total_applied_month': total_applied,
            'total_responses_month': total_responses
        })
    
    except Exception as e:
        logger.error(f"Error getting job stats: {str(e)}")
        return jsonify({'error': 'Failed to get job stats'}), 500