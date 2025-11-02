"""
Test script for the Insider Threat Detection API.
"""

import requests
import pandas as pd
import json
import io
from datetime import datetime


def create_sample_csv():
    """Create a sample CSV for testing."""
    sample_data = {
        'date': [
            '01/01/2020 09:00:00', '01/01/2020 09:15:00', '01/01/2020 09:30:00',
            '01/01/2020 10:00:00', '01/01/2020 10:15:00', '01/01/2020 10:30:00',
            '01/01/2020 11:00:00', '01/01/2020 11:15:00', '01/01/2020 11:30:00',
            '01/01/2020 12:00:00', '01/01/2020 12:15:00', '01/01/2020 12:30:00'
        ],
        'user': [
            'USER001', 'USER001', 'USER001',
            'USER002', 'USER002', 'USER002',
            'USER003', 'USER003', 'USER003',
            'USER004', 'USER004', 'USER004'
        ],
        'action_type': [
            'Logon', 'file_access', 'Logoff',
            'Logon', 'file_access', 'Logoff',
            'Logon', 'file_access', 'Logoff',
            'Logon', 'file_access', 'Logoff'
        ],
        'resource': [
            'PC-001', 'document.pdf', 'PC-001',
            'PC-002', 'sensitive.pdf', 'PC-002',
            'PC-003', 'report.pdf', 'PC-003',
            'PC-004', 'confidential.pdf', 'PC-004'
        ],
        'success_flag': [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    }
    
    df = pd.DataFrame(sample_data)
    return df


def test_health_endpoint(base_url="http://localhost:8000"):
    """Test the health check endpoint."""
    print("Testing health endpoint...")
    
    try:
        response = requests.get(f"{base_url}/health")
        
        if response.status_code == 200:
            data = response.json()
            print("✅ Health check passed")
            print(f"   Status: {data['status']}")
            print(f"   Model loaded: {data['model']['loaded']}")
            return True
        else:
            print(f"❌ Health check failed with status {response.status_code}")
            print(f"   Response: {response.text}")
            return False
            
    except requests.exceptions.ConnectionError:
        print("❌ Could not connect to API server")
        print("   Make sure the server is running on http://localhost:8000")
        return False
    except Exception as e:
        print(f"❌ Health check error: {e}")
        return False


def test_predict_endpoint(base_url="http://localhost:8000"):
    """Test the prediction endpoint."""
    print("\nTesting prediction endpoint...")
    
    try:
        # Create sample CSV
        df = create_sample_csv()
        
        # Convert to CSV string
        csv_buffer = io.StringIO()
        df.to_csv(csv_buffer, index=False)
        csv_content = csv_buffer.getvalue()
        
        # Prepare file for upload
        files = {
            'file': ('test_data.csv', csv_content, 'text/csv')
        }
        
        # Make request
        response = requests.post(f"{base_url}/predict", files=files)
        
        if response.status_code == 200:
            data = response.json()
            print("✅ Prediction test passed")
            print(f"   Total users analyzed: {data['global_summary']['total_users_analyzed']}")
            print(f"   Average risk score: {data['global_summary']['average_risk_score']:.3f}")
            print(f"   High risk users: {data['global_summary']['high_risk_users_count']}")
            
            print("\n   Top risky users:")
            for user in data['top_risky_users'][:3]:
                print(f"     {user['user_id']}: {user['risk_score']:.3f} ({user['risk_level']})")
            
            return True
        else:
            print(f"❌ Prediction test failed with status {response.status_code}")
            print(f"   Response: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Prediction test error: {e}")
        return False


def test_model_info_endpoint(base_url="http://localhost:8000"):
    """Test the model info endpoint."""
    print("\nTesting model info endpoint...")
    
    try:
        response = requests.get(f"{base_url}/model-info")
        
        if response.status_code == 200:
            data = response.json()
            print("✅ Model info test passed")
            print(f"   Model path: {data.get('model_path', 'N/A')}")
            print(f"   Model exists: {data.get('model_exists', 'N/A')}")
            print(f"   Model type: {data.get('model_type', 'N/A')}")
            return True
        else:
            print(f"❌ Model info test failed with status {response.status_code}")
            return False
            
    except Exception as e:
        print(f"❌ Model info test error: {e}")
        return False


def test_root_endpoint(base_url="http://localhost:8000"):
    """Test the root endpoint."""
    print("\nTesting root endpoint...")
    
    try:
        response = requests.get(base_url)
        
        if response.status_code == 200:
            data = response.json()
            print("✅ Root endpoint test passed")
            print(f"   Message: {data['message']}")
            print(f"   Version: {data['version']}")
            return True
        else:
            print(f"❌ Root endpoint test failed with status {response.status_code}")
            return False
            
    except Exception as e:
        print(f"❌ Root endpoint test error: {e}")
        return False


def main():
    """Run all API tests."""
    print("=== Insider Threat Detection API Tests ===")
    print(f"Testing API at: http://localhost:8000")
    print(f"Timestamp: {datetime.now()}")
    
    base_url = "http://localhost:8000"
    
    # Run tests
    tests = [
        ("Root Endpoint", test_root_endpoint),
        ("Health Check", test_health_endpoint),
        ("Model Info", test_model_info_endpoint),
        ("Prediction", test_predict_endpoint)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n--- {test_name} ---")
        success = test_func(base_url)
        results.append((test_name, success))
    
    # Summary
    print("\n=== Test Summary ===")
    passed = sum(1 for _, success in results if success)
    total = len(results)
    
    for test_name, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{test_name}: {status}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed!")
    else:
        print("⚠️  Some tests failed. Check the API server and model files.")


if __name__ == "__main__":
    main()
