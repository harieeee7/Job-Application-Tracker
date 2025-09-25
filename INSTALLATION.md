# 🚀 CareerSync - Complete Installation Guide

## 📋 Prerequisites

Before installing, ensure you have:
- **Python 3.9+** ✅
- **Node.js 16+** (for React frontend)  
- **MongoDB** (local installation or MongoDB Atlas)
- **Redis** (for background job processing)
- **Google Cloud Project** with Gmail API enabled

## 🔧 Step-by-Step Installation

### 1. ✅ Backend Setup (COMPLETED)
```powershell
# Navigate to backend directory
cd "C:\Users\harih\Downloads\newAT\backend"

# Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install dependencies ✅ DONE
pip install -r requirements.txt
```

### 2. ✅ ML Inference Service (COMPLETED) 
```powershell
# Navigate to inference directory
cd "C:\Users\harih\Downloads\newAT\inference"

# Create and activate virtual environment
python -m venv venv_inference
.\venv_inference\Scripts\Activate.ps1

# Install ML dependencies ✅ DONE
pip install -r requirements.txt
```

### 3. 🌐 Frontend Setup (React)
```powershell
# Navigate to frontend directory
cd "C:\Users\harih\Downloads\newAT\frontend"

# Initialize React project
npx create-react-app . --template typescript
# OR if you prefer JavaScript:
# npx create-react-app .

# Install additional dependencies
npm install @mui/material @emotion/react @emotion/styled @mui/icons-material
npm install axios react-router-dom @types/react-router-dom
npm install recharts date-fns
npm install @mui/x-data-grid @mui/x-date-pickers
```

### 4. 🗄️ Database Setup

#### MongoDB Setup:
```powershell
# Option A: Install MongoDB locally
# Download from: https://www.mongodb.com/try/download/community

# Option B: Use MongoDB Atlas (Cloud)
# Sign up at: https://www.mongodb.com/atlas
# Create a free cluster and get connection string
```

#### Redis Setup:
```powershell
# Option A: Install Redis on Windows
# Download from: https://github.com/microsoftarchive/redis/releases

# Option B: Use Docker
docker run -d -p 6379:6379 redis:alpine

# Option C: Use Redis Cloud
# Sign up at: https://redis.com/redis-enterprise-cloud/
```

### 5. 🔑 Google OAuth Setup

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a new project or select existing
3. Enable **Gmail API**:
   - Go to "APIs & Services" > "Library"
   - Search for "Gmail API" and enable it
4. Create **OAuth 2.0 Credentials**:
   - Go to "APIs & Services" > "Credentials"
   - Click "Create Credentials" > "OAuth 2.0 Client IDs"
   - Application type: "Web application"
   - Add authorized redirect URIs:
     - `http://localhost:5000/auth/google/callback` (development)
     - `https://your-domain.com/auth/google/callback` (production)

### 6. ⚙️ Environment Configuration

Copy the environment template and fill in your values:

```powershell
# Copy the template
cp .env.example .env

# Edit .env file with your actual values:
# - Google OAuth credentials
# - MongoDB connection string
# - Redis URL
# - JWT secrets
# - Fernet encryption key
```

### 7. 🔐 Generate Security Keys

```powershell
# Generate Fernet key for token encryption
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"

# Generate JWT secret
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

## 🎯 Running the Application

### Start All Services:

#### Terminal 1: MongoDB (if local)
```powershell
mongod
```

#### Terminal 2: Redis (if local)  
```powershell
redis-server
```

#### Terminal 3: Backend API
```powershell
cd backend
.\venv\Scripts\Activate.ps1
python app.py
# Runs on http://localhost:5000
```

#### Terminal 4: ML Inference Service
```powershell
cd inference  
.\venv_inference\Scripts\Activate.ps1
uvicorn serve:app --host 0.0.0.0 --port 8001
# Runs on http://localhost:8001
```

#### Terminal 5: Background Worker (Optional)
```powershell
cd backend
.\venv\Scripts\Activate.ps1
celery -A app.worker.celery worker --loglevel=info --pool=solo
```

#### Terminal 6: Frontend
```powershell
cd frontend
npm start
# Runs on http://localhost:3000
```

## 🔍 Verification

1. **Backend Health Check**: Visit `http://localhost:5000/health`
2. **ML Service Health**: Visit `http://localhost:8001/docs` (FastAPI docs)
3. **Frontend**: Visit `http://localhost:3000`

## 📝 Quick Test

1. Open `http://localhost:3000`
2. Click "Connect Gmail" 
3. Complete OAuth flow
4. Wait for initial email sync
5. View your job applications in the dashboard

## 🐳 Docker Alternative (Coming Soon)

For easier deployment, use Docker Compose:
```powershell
docker-compose up -d
```

## 🚨 Troubleshooting

### Common Issues:

1. **Port Already in Use**:
   ```powershell
   netstat -ano | findstr :5000
   # Kill the process using the port
   taskkill /PID <process_id> /F
   ```

2. **Python Module Not Found**:
   - Ensure virtual environment is activated
   - Reinstall requirements: `pip install -r requirements.txt`

3. **MongoDB Connection Error**:
   - Check if MongoDB is running
   - Verify connection string in `.env`

4. **Redis Connection Error**:
   - Check if Redis is running
   - Verify Redis URL in `.env`

5. **Google OAuth Error**:
   - Verify redirect URIs in Google Console
   - Check client ID/secret in `.env`

## 📞 Support

If you encounter issues:
1. Check the logs in each terminal
2. Verify all environment variables are set
3. Ensure all services are running
4. Check firewall/antivirus blocking ports

## 🎉 Next Steps

Once everything is running:
1. Connect your Gmail account
2. Let the system sync your emails
3. Review and correct any misclassified emails
4. Set up automated sync schedules
5. Explore the analytics dashboard

---

**Congratulations! 🎊 CareerSync is now installed and ready to automate your job application tracking!**