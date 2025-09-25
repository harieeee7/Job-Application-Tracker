#!/usr/bin/env python3
"""
Test script for ML inference service
"""
import requests
import json

def test_ml_service():
    base_url = "http://localhost:8001"
    
    try:
        # Test health endpoint
        print("Testing health endpoint...")
        response = requests.get(f"{base_url}/health")
        print(f"Health check: {response.status_code}")
        if response.status_code == 200:
            print(f"Health response: {response.json()}")
        
        # Test model info endpoint
        print("\nTesting model info endpoint...")
        response = requests.get(f"{base_url}/model/info")
        print(f"Model info: {response.status_code}")
        if response.status_code == 200:
            print(f"Model info response: {response.json()}")
        
        # Test single prediction
        print("\nTesting single prediction...")
        test_text = "Thank you for your application. We have received your resume for the Software Engineer position."
        response = requests.post(f"{base_url}/predict/single", params={"text": test_text})
        print(f"Single prediction: {response.status_code}")
        if response.status_code == 200:
            result = response.json()
            print(f"Prediction result: {result}")
            print(f"Predicted label: {result.get('label')}")
            print(f"Confidence: {result.get('confidence', 0):.3f}")
        
        # Test batch prediction
        print("\nTesting batch prediction...")
        test_data = {
            "texts": [
                "Your application has been rejected",
                "We would like to schedule an interview with you",
                "Congratulations! We are pleased to offer you the position"
            ]
        }
        response = requests.post(f"{base_url}/predict", json=test_data)
        print(f"Batch prediction: {response.status_code}")
        if response.status_code == 200:
            results = response.json()
            print(f"Batch results: {len(results.get('predictions', []))} predictions")
            for i, pred in enumerate(results.get('predictions', [])):
                print(f"  Text {i+1}: {pred.get('label')} ({pred.get('confidence', 0):.3f})")
        
    except requests.exceptions.ConnectionError:
        print("❌ Could not connect to ML service. Make sure it's running on port 8001")
    except Exception as e:
        print(f"❌ Error testing ML service: {e}")

if __name__ == "__main__":
    test_ml_service()