from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
import base64
import html2text
import re
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
import logging
from email.utils import parsedate_to_datetime
import json

logger = logging.getLogger(__name__)

class GmailClient:
    """Gmail API client for fetching and processing emails"""
    
    def __init__(self, client_id: str, client_secret: str):
        self.client_id = client_id
        self.client_secret = client_secret
        self.h = html2text.HTML2Text()
        self.h.ignore_links = True
        self.h.ignore_images = True
    
    def get_credentials(self, refresh_token: str) -> Credentials:
        """Create credentials from refresh token"""
        creds = Credentials(
            None,
            refresh_token=refresh_token,
            token_uri='https://oauth2.googleapis.com/token',
            client_id=self.client_id,
            client_secret=self.client_secret
        )
        
        # Refresh the token
        request = Request()
        creds.refresh(request)
        
        return creds
    
    def build_service(self, refresh_token: str):
        """Build Gmail API service"""
        creds = self.get_credentials(refresh_token)
        return build('gmail', 'v1', credentials=creds)
    
    def list_messages(self, refresh_token: str, days_back: int = 30, max_results: int = 500) -> List[Dict]:
        """List messages from the last N days"""
        try:
            service = self.build_service(refresh_token)
            
            # Build query for job-related emails
            query_parts = [
                f'newer_than:{days_back}d',
                '(job OR application OR interview OR offer OR hiring OR recruiter OR talent OR career)'
            ]
            query = ' '.join(query_parts)
            
            logger.info(f"Searching Gmail with query: {query}")
            
            # Get message list
            result = service.users().messages().list(
                userId='me',
                q=query,
                maxResults=max_results
            ).execute()
            
            messages = result.get('messages', [])
            logger.info(f"Found {len(messages)} messages")
            
            return messages
        
        except HttpError as e:
            logger.error(f"Gmail API error: {e}")
            raise
        except Exception as e:
            logger.error(f"Error listing messages: {e}")
            raise
    
    def get_message_details(self, service, message_id: str) -> Optional[Dict]:
        """Get full message details"""
        try:
            message = service.users().messages().get(
                userId='me',
                id=message_id,
                format='full'
            ).execute()
            
            return self._parse_message(message)
        
        except HttpError as e:
            if e.resp.status == 404:
                logger.warning(f"Message {message_id} not found")
                return None
            logger.error(f"Error getting message {message_id}: {e}")
            raise
        except Exception as e:
            logger.error(f"Error parsing message {message_id}: {e}")
            return None
    
    def _parse_message(self, message: Dict) -> Dict:
        """Parse Gmail message into our format"""
        headers = {h['name'].lower(): h['value'] for h in message['payload'].get('headers', [])}
        
        # Extract basic info
        parsed = {
            'message_id': message['id'],
            'thread_id': message['threadId'],
            'snippet': message.get('snippet', ''),
            'from_email': headers.get('from', ''),
            'to_emails': self._parse_email_list(headers.get('to', '')),
            'subject': headers.get('subject', ''),
            'received_at': self._parse_date(headers.get('date')),
            'body_text': '',
            'company_name': '',
            'job_title': ''
        }
        
        # Extract body text
        body_text = self._extract_body_text(message['payload'])
        parsed['body_text'] = body_text[:10000]  # Limit body text size
        
        # Extract company name from email domain
        parsed['company_name'] = self._extract_company_name(parsed['from_email'])
        
        # Extract job title from subject
        parsed['job_title'] = self._extract_job_title(parsed['subject'])
        
        return parsed
    
    def _extract_body_text(self, payload: Dict) -> str:
        """Extract plain text from email payload"""
        body_text = ""
        
        def extract_from_part(part):
            nonlocal body_text
            
            mime_type = part.get('mimeType', '')
            
            if mime_type == 'text/plain':
                data = part.get('body', {}).get('data')
                if data:
                    try:
                        decoded = base64.urlsafe_b64decode(data).decode('utf-8')
                        body_text += decoded + "\n"
                    except Exception as e:
                        logger.warning(f"Failed to decode text/plain part: {e}")
            
            elif mime_type == 'text/html':
                data = part.get('body', {}).get('data')
                if data:
                    try:
                        decoded = base64.urlsafe_b64decode(data).decode('utf-8')
                        # Convert HTML to text
                        text = self.h.handle(decoded)
                        body_text += text + "\n"
                    except Exception as e:
                        logger.warning(f"Failed to decode text/html part: {e}")
            
            # Recursively process multipart
            if 'parts' in part:
                for subpart in part['parts']:
                    extract_from_part(subpart)
        
        extract_from_part(payload)
        
        # Clean up text
        body_text = re.sub(r'\n\s*\n', '\n\n', body_text)  # Remove excessive newlines
        body_text = body_text.strip()
        
        return body_text
    
    def _parse_email_list(self, email_str: str) -> List[str]:
        """Parse comma-separated email list"""
        if not email_str:
            return []
        
        # Simple email extraction - can be improved
        emails = []
        for part in email_str.split(','):
            # Extract email from "Name <email@domain.com>" format
            match = re.search(r'<([^>]+)>', part.strip())
            if match:
                emails.append(match.group(1))
            else:
                # Just the email address
                email = part.strip()
                if '@' in email:
                    emails.append(email)
        
        return emails
    
    def _parse_date(self, date_str: str) -> Optional[datetime]:
        """Parse email date string to datetime"""
        if not date_str:
            return None
        
        try:
            return parsedate_to_datetime(date_str)
        except Exception as e:
            logger.warning(f"Failed to parse date '{date_str}': {e}")
            return None
    
    def _extract_company_name(self, from_email: str) -> str:
        """Extract company name from email address"""
        if not from_email:
            return ""
        
        # Extract email from "Name <email@domain.com>" format
        email_match = re.search(r'<([^>]+)>', from_email)
        if email_match:
            email = email_match.group(1)
        else:
            email = from_email
        
        # Get domain
        if '@' in email:
            domain = email.split('@')[1].lower()
            
            # Remove common subdomains
            domain = re.sub(r'^(www|mail|noreply|no-reply)\.', '', domain)
            
            # Remove TLD
            company = domain.split('.')[0]
            
            # Capitalize first letter
            return company.capitalize()
        
        return ""
    
    def _extract_job_title(self, subject: str) -> str:
        """Extract job title from email subject"""
        if not subject:
            return ""
        
        # Common patterns for job titles in subjects
        patterns = [
            r'(?:position|role|opportunity):\s*(.+?)(?:\s*-|\s*at|\s*with|$)',
            r'(?:application for|applying for)\s+(.+?)(?:\s*-|\s*at|\s*with|$)',
            r'(.+?)\s+(?:position|role|job|opening)(?:\s*-|\s*at|\s*with|$)',
            r'interview for\s+(.+?)(?:\s*-|\s*at|\s*with|$)',
        ]
        
        subject_lower = subject.lower()
        
        for pattern in patterns:
            match = re.search(pattern, subject_lower)
            if match:
                title = match.group(1).strip()
                # Clean up and capitalize
                title = re.sub(r'\s+', ' ', title)
                return title.title()
        
        # Fallback: just return cleaned subject
        cleaned = re.sub(r'(re:|fwd?:|application|interview)', '', subject_lower).strip()
        return cleaned.title()[:100] if cleaned else ""

class EmailClassifier:
    """Heuristic-based email classifier for bootstrapping"""
    
    # Classification patterns
    PATTERNS = {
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
            r'thank you for your interest.*?unfortunately'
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
            r'interview confirmation'
        ],
        
        'offer': [
            r'offer of employment',
            r'we are pleased to offer',
            r'congratulations.*offer',
            r'job offer',
            r'extend an offer',
            r'pleased to extend',
            r'offer letter',
            r'compensation package'
        ],
        
        'applied': [
            r'application received',
            r'we have received your application',
            r'thank you for applying',
            r'application confirmation',
            r'submitted successfully',
            r'acknowledge receipt'
        ],
        
        'under_review': [
            r'under review',
            r'being reviewed',
            r'we are reviewing your application',
            r'your application is under consideration',
            r'reviewing your.*application',
            r'currently reviewing',
            r'in review'
        ],
        
        'next_round': [
            r'next round',
            r'final round',
            r'second interview',
            r'third interview',
            r'advance.*next',
            r'move.*forward',
            r'next step',
            r'final interview'
        ],
        
        'invitation': [
            r'job opportunity',
            r'career opportunity',
            r'position.*might interest',
            r'recruiting',
            r'talent acquisition',
            r'we found your profile'
        ]
    }
    
    def classify_email(self, email_text: str) -> Tuple[str, float]:
        """Classify email using heuristic patterns"""
        email_lower = email_text.lower()
        
        # Check each category
        for category, patterns in self.PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, email_lower):
                    # Calculate confidence based on pattern strength
                    confidence = 0.9 if category in ['rejected', 'offer', 'interview'] else 0.8
                    return category, confidence
        
        # Default to unknown with low confidence
        return 'unknown', 0.1
    
    def get_combined_text(self, email_data: Dict) -> str:
        """Combine relevant email fields for classification"""
        parts = [
            email_data.get('subject', ''),
            email_data.get('from_email', ''),
            email_data.get('snippet', ''),
            email_data.get('body_text', '')[:1000]  # First 1000 chars of body
        ]
        
        return '\n'.join([p for p in parts if p])
    
    def classify_email_data(self, email_data: Dict) -> Tuple[str, float, str]:
        """Classify email data and return label, confidence, method"""
        combined_text = self.get_combined_text(email_data)
        label, confidence = self.classify_email(combined_text)
        
        return label, confidence, 'heuristic'