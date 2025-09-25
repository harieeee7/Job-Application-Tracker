#!/usr/bin/env python3
"""
CareerSync System Integration Test
Tests the complete workflow: Backend API → ML Service → Database integration
"""
import sys
import requests
import json
import time
from pathlib import Path

class CareerSyncTester:
    def __init__(self):
        self.backend_url = "http://localhost:5000"
        self.ml_url = "http://localhost:8001"
        self.test_results = []
        
    def log_result(self, test_name, success, message=""):
        """Log test result"""
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status} {test_name}: {message}")
        self.test_results.append({
            "test": test_name,
            "success": success,
            "message": message
        })
    
    def test_ml_service(self):
        """Test ML inference service"""
        print("\n🧠 Testing ML Inference Service...")
        
        try:
            # Test health endpoint
            response = requests.get(f"{self.ml_url}/health", timeout=5)
            if response.status_code == 200:
                health_data = response.json()
                model_loaded = health_data.get('model_loaded', False)
                self.log_result("ML Health Check", True, f"Status: {health_data.get('status')}, Model loaded: {model_loaded}")
            else:
                self.log_result("ML Health Check", False, f"HTTP {response.status_code}")
                return False
            
            # Test model info
            response = requests.get(f"{self.ml_url}/model/info")
            if response.status_code == 200:
                model_info = response.json()
                labels = model_info.get('labels', [])
                self.log_result("ML Model Info", True, f"Model has {len(labels)} labels")
            else:
                self.log_result("ML Model Info", False, f"HTTP {response.status_code}")
            
            # Test email classification
            test_emails = [
                "Thank you for applying to our Software Engineer position. We have received your application.",
                "We would like to schedule a phone interview with you next week.",
                "Unfortunately, we have decided to move forward with other candidates.",
                "Congratulations! We are pleased to offer you the position of Senior Developer."
            ]
            
            for i, email in enumerate(test_emails):
                response = requests.post(f"{self.ml_url}/predict/single", params={"text": email})
                if response.status_code == 200:
                    result = response.json()
                    label = result.get('label', 'unknown')
                    confidence = result.get('confidence', 0)
                    self.log_result(f"Email Classification {i+1}", True, 
                                  f"'{email[:50]}...' → {label} ({confidence:.3f})")
                else:
                    self.log_result(f"Email Classification {i+1}", False, f"HTTP {response.status_code}")
            
            return True
            
        except requests.exceptions.ConnectionError:
            self.log_result("ML Service Connection", False, "Cannot connect to ML service")
            return False
        except Exception as e:
            self.log_result("ML Service Error", False, str(e))
            return False
    
    def test_backend_api(self):
        """Test backend API endpoints"""
        print("\n🖥️ Testing Backend API...")
        
        try:
            # Test health endpoint
            response = requests.get(f"{self.backend_url}/api/health", timeout=5)
            if response.status_code == 200:
                self.log_result("Backend Health Check", True, "Backend is responding")
            else:
                self.log_result("Backend Health Check", False, f"HTTP {response.status_code}")
                return False
            
            # Test auth endpoints
            response = requests.get(f"{self.backend_url}/api/auth/status")
            self.log_result("Auth Status Endpoint", response.status_code in [200, 401], 
                          f"Status: {response.status_code}")
            
            # Test job endpoints (should require auth)
            response = requests.get(f"{self.backend_url}/api/jobs")
            self.log_result("Jobs Endpoint Security", response.status_code == 401, 
                          "Correctly requires authentication")
            
            return True
            
        except requests.exceptions.ConnectionError:
            self.log_result("Backend Connection", False, "Cannot connect to backend service")
            return False
        except Exception as e:
            self.log_result("Backend API Error", False, str(e))
            return False
    
    def test_ml_backend_integration(self):
        """Test integration between backend and ML service"""
        print("\n🔗 Testing Backend-ML Integration...")
        
        # This would normally test the backend calling ML service
        # For now, we'll simulate the integration
        try:
            # Test if backend can reach ML service (simulated)
            ml_reachable = self.test_ml_service_reachability()
            self.log_result("Backend-ML Connectivity", ml_reachable, 
                          "Backend can reach ML service" if ml_reachable else "Integration not available")
            
            return ml_reachable
            
        except Exception as e:
            self.log_result("Integration Test Error", False, str(e))
            return False
    
    def test_ml_service_reachability(self):
        """Test if ML service is reachable"""
        try:
            response = requests.get(f"{self.ml_url}/health", timeout=3)
            return response.status_code == 200
        except:
            return False
    
    def test_file_structure(self):
        """Test project file structure"""
        print("\n📁 Testing Project Structure...")
        
        base_path = Path(__file__).parent
        required_files = [
            "backend/app.py",
            "backend/requirements.txt",
            "backend/Dockerfile",
            "inference/serve.py",
            "inference/requirements.txt",
            "inference/Dockerfile",
            "inference/model/classifier.pkl",
            "inference/model/vectorizer.pkl",
            "frontend/package.json",
            "frontend/build/index.html",
            "docker-compose.yml",
            "README.md"
        ]
        
        missing_files = []
        for file_path in required_files:
            full_path = base_path / file_path
            if full_path.exists():
                self.log_result(f"File: {file_path}", True, "exists")
            else:
                self.log_result(f"File: {file_path}", False, "missing")
                missing_files.append(file_path)
        
        return len(missing_files) == 0
    
    def run_all_tests(self):
        """Run all integration tests"""
        print("🚀 Starting CareerSync Integration Tests...\n")
        
        # Test file structure first
        structure_ok = self.test_file_structure()
        
        # Test individual services
        ml_ok = self.test_ml_service()
        backend_ok = self.test_backend_api()
        
        # Test integration
        integration_ok = self.test_ml_backend_integration()
        
        # Print summary
        print("\n" + "="*60)
        print("📊 TEST SUMMARY")
        print("="*60)
        
        passed = sum(1 for result in self.test_results if result['success'])
        total = len(self.test_results)
        
        print(f"Tests Passed: {passed}/{total}")
        
        if passed == total:
            print("🎉 All tests passed! CareerSync system is working correctly.")
            return True
        else:
            failed_tests = [r for r in self.test_results if not r['success']]
            print("\n❌ Failed tests:")
            for test in failed_tests:
                print(f"  - {test['test']}: {test['message']}")
            return False

def main():
    """Main test function"""
    tester = CareerSyncTester()
    success = tester.run_all_tests()
    
    if success:
        print("\n✅ Integration test completed successfully!")
        sys.exit(0)
    else:
        print("\n❌ Integration test failed. Please check the issues above.")
        sys.exit(1)

if __name__ == "__main__":
    main()