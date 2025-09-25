from flask import Blueprint, request, jsonify, current_app, redirect, session
from flask_jwt_extended import create_access_token, create_refresh_token, jwt_required, get_jwt_identity
from google.oauth2 import id_token
from google.auth.transport import requests as google_requests
from google_auth_httplib2 import Request
from google.oauth2.credentials import Credentials
import google.auth.transport.requests
import secrets
import hashlib
import base64
import requests
from cryptography.fernet import Fernet
from app.models import User
from app.gmail_client import GmailClient
import logging

auth_bp = Blueprint('auth', __name__)
logger = logging.getLogger(__name__)

def get_fernet_cipher():
    """Get Fernet cipher for encrypting/decrypting tokens"""
    key = current_app.config['FERNET_KEY']
    if not key:
        raise ValueError("FERNET_KEY not configured")
    return Fernet(key.encode() if isinstance(key, str) else key)

def encrypt_token(token: str) -> str:
    """Encrypt a token for storage"""
    cipher = get_fernet_cipher()
    return cipher.encrypt(token.encode()).decode()

def decrypt_token(encrypted_token: str) -> str:
    """Decrypt a stored token"""
    cipher = get_fernet_cipher()
    return cipher.decrypt(encrypted_token.encode()).decode()

@auth_bp.route('/google')
def google_auth():
    """Initiate Google OAuth flow"""
    try:
        # Generate state parameter for CSRF protection
        state = secrets.token_urlsafe(32)
        session['oauth_state'] = state
        
        # Build OAuth URL
        base_url = "https://accounts.google.com/o/oauth2/v2/auth"
        params = {
            'client_id': current_app.config['GOOGLE_CLIENT_ID'],
            'redirect_uri': current_app.config['GOOGLE_REDIRECT_URI'],
            'scope': 'https://www.googleapis.com/auth/gmail.readonly https://www.googleapis.com/auth/gmail.modify',
            'response_type': 'code',
            'access_type': 'offline',
            'prompt': 'consent',
            'state': state
        }
        
        auth_url = f"{base_url}?" + "&".join([f"{k}={v}" for k, v in params.items()])
        
        return jsonify({
            'auth_url': auth_url,
            'state': state
        })
    
    except Exception as e:
        logger.error(f"Error initiating Google auth: {str(e)}")
        return jsonify({'error': 'Failed to initiate authentication'}), 500

@auth_bp.route('/google/callback')
def google_callback():
    """Handle Google OAuth callback"""
    try:
        # Verify state parameter
        state = request.args.get('state')
        if not state or state != session.get('oauth_state'):
            return jsonify({'error': 'Invalid state parameter'}), 400
        
        # Get authorization code
        code = request.args.get('code')
        if not code:
            error = request.args.get('error')
            return jsonify({'error': f'Authorization failed: {error}'}), 400
        
        # Exchange code for tokens
        token_url = "https://oauth2.googleapis.com/token"
        token_data = {
            'client_id': current_app.config['GOOGLE_CLIENT_ID'],
            'client_secret': current_app.config['GOOGLE_CLIENT_SECRET'],
            'code': code,
            'grant_type': 'authorization_code',
            'redirect_uri': current_app.config['GOOGLE_REDIRECT_URI']
        }
        
        token_response = requests.post(token_url, data=token_data)
        token_response.raise_for_status()
        tokens = token_response.json()
        
        # Verify ID token and get user info
        id_info = id_token.verify_oauth2_token(
            tokens['id_token'],
            google_requests.Request(),
            current_app.config['GOOGLE_CLIENT_ID']
        )
        
        # Create or update user
        user = User.objects(google_id=id_info['sub']).first()
        if not user:
            user = User(
                email=id_info['email'],
                name=id_info['name'],
                google_id=id_info['sub'],
                refresh_token_encrypted=encrypt_token(tokens['refresh_token'])
            )
        else:
            # Update refresh token
            user.refresh_token_encrypted = encrypt_token(tokens['refresh_token'])
        
        user.save()
        
        # Create JWT tokens
        access_token = create_access_token(identity=str(user.id))
        refresh_token = create_refresh_token(identity=str(user.id))
        
        # Start initial email sync (async)
        from app.worker import sync_user_emails
        sync_user_emails.delay(str(user.id))
        
        # Redirect to frontend with tokens
        frontend_url = current_app.config.get('FRONTEND_URL', 'http://localhost:3000')
        return redirect(f"{frontend_url}/auth/callback?token={access_token}&refresh={refresh_token}")
    
    except Exception as e:
        logger.error(f"Error in Google callback: {str(e)}")
        return jsonify({'error': 'Authentication failed'}), 500

@auth_bp.route('/profile')
@jwt_required()
def get_profile():
    """Get current user profile"""
    try:
        user_id = get_jwt_identity()
        user = User.objects(id=user_id).first()
        
        if not user:
            return jsonify({'error': 'User not found'}), 404
        
        return jsonify(user.to_dict())
    
    except Exception as e:
        logger.error(f"Error getting profile: {str(e)}")
        return jsonify({'error': 'Failed to get profile'}), 500

@auth_bp.route('/settings', methods=['PUT'])
@jwt_required()
def update_settings():
    """Update user settings"""
    try:
        user_id = get_jwt_identity()
        user = User.objects(id=user_id).first()
        
        if not user:
            return jsonify({'error': 'User not found'}), 404
        
        data = request.get_json()
        
        # Validate settings
        valid_settings = ['polling_interval_minutes', 'lookback_days', 'auto_mark_rejected_days']
        for key, value in data.items():
            if key in valid_settings and isinstance(value, int) and value > 0:
                user.settings[key] = value
        
        user.save()
        
        return jsonify({
            'message': 'Settings updated successfully',
            'settings': user.settings
        })
    
    except Exception as e:
        logger.error(f"Error updating settings: {str(e)}")
        return jsonify({'error': 'Failed to update settings'}), 500

@auth_bp.route('/revoke', methods=['POST'])
@jwt_required()
def revoke_access():
    """Revoke Gmail access and delete user data"""
    try:
        user_id = get_jwt_identity()
        user = User.objects(id=user_id).first()
        
        if not user:
            return jsonify({'error': 'User not found'}), 404
        
        # Revoke Google tokens
        try:
            refresh_token = decrypt_token(user.refresh_token_encrypted)
            revoke_url = f"https://oauth2.googleapis.com/revoke?token={refresh_token}"
            
            requests.post(revoke_url)
        except Exception as e:
            logger.warning(f"Failed to revoke Google token: {str(e)}")
        
        # Delete user data
        from app.models import EmailJob, StatusAggregation
        EmailJob.objects(user_id=user.id).delete()
        StatusAggregation.objects(user_id=user.id).delete()
        user.delete()
        
        return jsonify({'message': 'Access revoked and data deleted successfully'})
    
    except Exception as e:
        logger.error(f"Error revoking access: {str(e)}")
        return jsonify({'error': 'Failed to revoke access'}), 500

@auth_bp.route('/refresh', methods=['POST'])
@jwt_required(refresh=True)
def refresh():
    """Refresh access token"""
    try:
        user_id = get_jwt_identity()
        new_token = create_access_token(identity=user_id)
        return jsonify({'access_token': new_token})
    
    except Exception as e:
        logger.error(f"Error refreshing token: {str(e)}")
        return jsonify({'error': 'Failed to refresh token'}), 500