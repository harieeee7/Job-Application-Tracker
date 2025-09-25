# CareerSync

🚀 **AI-powered job application tracker with Gmail integration and intelligent email classification**

CareerSync automatically monitors your Gmail for job-related emails, classifies them using machine learning, and provides a beautiful dashboard to track your job applications from start to finish.

## ✨ Features

### 🤖 AI-Powered Email Classification
- **Automatic Email Processing**: Monitors Gmail for job-related emails
- **Smart Classification**: 6-category ML model (Application Sent, Interview Scheduled, Offer Received, etc.)
- **Real-time Processing**: Background workers automatically categorize incoming emails
- **83.3% Accuracy**: TF-IDF + Logistic Regression model trained on job application scenarios

### 📊 Modern Dashboard
- **React TypeScript Frontend**: Modern, responsive interface built with Material-UI v5
- **Real-time Updates**: Live dashboard showing application status and trends
- **Interactive Job Cards**: Visual job application management with status tracking
- **Analytics & Insights**: Charts and metrics for application tracking

### 🔐 Secure Gmail Integration
- **OAuth2 Authentication**: Secure Google account integration
- **Encrypted Token Storage**: User tokens encrypted with Fernet encryption
- **Selective Permissions**: Read-only Gmail access for job-related emails only
- **Privacy First**: No email content stored permanently

### ⚡ Production-Ready Architecture
- **Microservices Design**: Separate services for API, ML inference, and background processing
- **Docker Containerization**: Full Docker Compose setup for easy deployment
- **Scalable Queue System**: Redis + Celery for background email processing
- **Database Integration**: MongoDB for flexible job application data storage

## 📋 Email Classifications

1. **application_sent** - Initial application submitted
2. **application_viewed** - Application acknowledged/viewed  
3. **interview_scheduled** - Interview invitation received
4. **interview_completed** - Interview completed, awaiting decision
5. **application_rejected** - Application rejected
6. **offer_received** - Job offer received

## 🏗️ Architecture Overview

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   React Frontend│    │   Flask Backend │    │  ML Inference   │
│  (Port 3000)    │◄──►│   (Port 5000)   │◄──►│   (Port 8001)   │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                │                        │
                                ▼                        ▼
                       ┌─────────────────┐    ┌─────────────────┐
                       │    MongoDB      │    │  Trained Model  │
                       │   (Port 27017)  │    │  (TF-IDF + LR)  │
                       └─────────────────┘    └─────────────────┘
                                │
                                ▼
                       ┌─────────────────┐
                       │  Redis + Celery │
                       │   (Port 6379)   │
                       └─────────────────┘
```

## 🚀 Quick Start

### Prerequisites
- Docker & Docker Compose
- Node.js 18+ (for local development)
- Python 3.11+ (for local development)

### 1. Clone the Repository
```bash
git clone <repository-url>
cd careersync
```

### 2. Environment Setup
```bash
# Copy environment template
cp .env.example .env

# Edit .env with your configuration
nano .env
```

### 3. Google OAuth Setup
1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a new project or select existing
3. Enable Gmail API
4. Create OAuth 2.0 credentials
5. Add your credentials to `.env`:
   ```
   GOOGLE_CLIENT_ID=your_google_client_id
   GOOGLE_CLIENT_SECRET=your_google_client_secret
   ```

### 4. Run with Docker
```bash
# Start all services
docker-compose up -d

# Check status
docker-compose ps

# View logs
docker-compose logs -f
```

### 5. Access the Application
- **Frontend**: http://localhost:3000
- **Backend API**: http://localhost:5000
- **ML Service**: http://localhost:8001
- **API Documentation**: http://localhost:8001/docs

## 🛠️ Development Setup

### Backend Development
```bash
cd backend
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
python app.py
```

### Frontend Development
```bash
cd frontend
npm install
npm start
```

### ML Service Development
```bash
cd inference
python -m venv venv_inference
source venv_inference/bin/activate
pip install -r requirements.txt
python serve.py
```

## 📋 Environment Variables

### Required Configuration
```bash
# Google OAuth (Required)
GOOGLE_CLIENT_ID=your_google_oauth_client_id
GOOGLE_CLIENT_SECRET=your_google_oauth_client_secret

# Database (Required)
MONGODB_URI=mongodb://admin:password123@localhost:27017/careersync?authSource=admin
REDIS_URL=redis://:password123@localhost:6379/0

# Security (Required)
SECRET_KEY=your-secret-key-change-in-production
ENCRYPTION_KEY=your-32-character-encryption-key-here

# Services (Required)
ML_INFERENCE_URL=http://localhost:8001

# Optional Configuration
FLASK_ENV=production
LOG_LEVEL=INFO
LOG_FILE=logs/careersync.log
```

## 🔧 API Documentation

### Authentication Endpoints
```http
POST /api/auth/google     # Google OAuth login
GET  /api/auth/status     # Check authentication status
POST /api/auth/logout     # Logout user
```

### Job Management
```http
GET    /api/jobs          # List all jobs
POST   /api/jobs          # Create new job
GET    /api/jobs/{id}     # Get specific job
PUT    /api/jobs/{id}     # Update job
DELETE /api/jobs/{id}     # Delete job
```

### Gmail Integration
```http
POST /api/gmail/sync      # Trigger email sync
GET  /api/gmail/status    # Check sync status
GET  /api/gmail/emails    # List processed emails
```

### ML Inference Service
```http
GET  /health              # Service health check
GET  /model/info          # Model information
POST /predict/single      # Classify single email
POST /predict             # Batch email classification
```

## 🧠 Machine Learning Model

### Model Architecture
- **Algorithm**: TF-IDF Vectorization + Logistic Regression
- **Training Data**: 30 labeled job application emails
- **Accuracy**: 83.3% on test set
- **Categories**: 6 job application status categories

### Model Training
```bash
cd ml
python train_simple.py  # Train new model
```

## 🐳 Docker Deployment

### Production Deployment
```bash
# Build and start all services
docker-compose up -d

# Scale services (if needed)
docker-compose up -d --scale celery-worker=3

# Update services
docker-compose pull
docker-compose up -d
```

### Service Health Checks
```bash
# Check all services
curl http://localhost:5000/api/health   # Backend
curl http://localhost:8001/health       # ML Service
curl http://localhost:3000              # Frontend

# Run integration tests
python test_integration.py
```

## 🧪 Testing

### Run Integration Tests
```bash
# Test entire system
python test_integration.py

# Expected output:
# 🚀 Starting CareerSync Integration Tests...
# ✅ PASS ML Health Check: Status: healthy, Model loaded: True
# ✅ PASS Email Classification 1: 'Thank you for applying...' → application_sent (0.339)
# Tests Passed: 20/20
```

### Manual Testing Endpoints
```bash
# Test ML service
curl -X POST "http://localhost:8001/predict/single" \
  -H "Content-Type: application/json" \
  -d '{"text": "Thank you for your application. We will review it and get back to you."}'

# Test backend (requires authentication)
curl http://localhost:5000/api/auth/status
```

## 📊 Monitoring & Logs

### View Logs
```bash
# All services
docker-compose logs -f

# Specific services
docker-compose logs -f backend
docker-compose logs -f ml-inference
docker-compose logs -f celery-worker
```

### Performance Monitoring
- **Backend Logs**: `logs/careersync.log`
- **ML Service**: FastAPI automatic logging
- **Celery Workers**: Redis-based task monitoring

## 🔍 Troubleshooting

### Common Issues

**1. ML Service Not Loading Model**
```bash
# Check if model files exist
ls -la inference/model/
# Should contain: classifier.pkl, vectorizer.pkl, label_encoder.pkl

# Retrain model if missing
cd ml && python train_simple.py
```

**2. Backend Cannot Connect to ML Service**
```bash
# Check ML service is running
curl http://localhost:8001/health

# Check Docker network connectivity
docker-compose exec backend ping ml-inference
```

**3. Google OAuth Issues**
- Verify OAuth credentials in Google Cloud Console
- Check redirect URIs are correctly configured
- Ensure Gmail API is enabled

**4. Database Connection Issues**
```bash
# Check MongoDB is running
docker-compose logs mongodb

# Test connection
docker-compose exec backend python -c "from pymongo import MongoClient; print(MongoClient('mongodb://admin:password123@mongodb:27017/').admin.command('ping'))"
```

## 🚢 Production Deployment Checklist

- [ ] Update all passwords in `.env`
- [ ] Configure proper OAuth redirect URIs
- [ ] Set up SSL/TLS certificates
- [ ] Configure backup for MongoDB
- [ ] Set up log rotation
- [ ] Configure monitoring (health checks)
- [ ] Test disaster recovery procedures

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Gmail API for email integration
- scikit-learn for machine learning capabilities
- Material-UI for beautiful React components
- FastAPI for high-performance ML inference service