"""
Comprehensive API tests for the Insider Threat Detection backend.
"""

import pytest
import json
import io
from fastapi.testclient import TestClient


class TestHealthEndpoint:
    """Test the /health endpoint."""
    
    def test_health_endpoint_returns_200(self, client):
        """Test that /health endpoint returns 200 status code."""
        response = client.get("/health")
        assert response.status_code == 200
    
    def test_health_endpoint_returns_json(self, client):
        """Test that /health endpoint returns JSON response."""
        response = client.get("/health")
        assert response.headers["content-type"] == "application/json"
    
    def test_health_endpoint_contains_required_fields(self, client):
        """Test that /health response contains required fields."""
        response = client.get("/health")
        data = response.json()
        
        assert "status" in data
        assert "timestamp" in data
        assert "service" in data
        assert "version" in data
        assert "model" in data
    
    def test_health_endpoint_status_is_healthy(self, client):
        """Test that health status is 'healthy'."""
        response = client.get("/health")
        data = response.json()
        
        assert data["status"] == "healthy"
        assert data["service"] == "Insider Threat Detection API"
        assert data["version"] == "1.0.0"
    
    def test_health_endpoint_model_info(self, client):
        """Test that health endpoint includes model information."""
        response = client.get("/health")
        data = response.json()
        
        assert "model" in data
        assert "loaded" in data["model"]


class TestPredictEndpoint:
    """Test the /predict endpoint."""
    
    def test_predict_endpoint_returns_200_with_valid_csv(self, client, sample_csv_file):
        """Test that /predict endpoint returns 200 with valid CSV file."""
        with open(sample_csv_file, 'rb') as f:
            files = {"file": ("test.csv", f, "text/csv")}
            response = client.post("/predict", files=files)
        
        assert response.status_code == 200
    
    def test_predict_endpoint_returns_json(self, client, sample_csv_file):
        """Test that /predict endpoint returns JSON response."""
        with open(sample_csv_file, 'rb') as f:
            files = {"file": ("test.csv", f, "text/csv")}
            response = client.post("/predict", files=files)
        
        assert response.headers["content-type"] == "application/json"
    
    def test_predict_endpoint_contains_required_keys(self, client, sample_csv_file):
        """Test that /predict response contains 'user_scores' and 'top_risky_users' keys."""
        with open(sample_csv_file, 'rb') as f:
            files = {"file": ("test.csv", f, "text/csv")}
            response = client.post("/predict", files=files)
        
        data = response.json()
        
        # Check for required keys (updated based on actual API response)
        assert "user_scores" in data
        assert "global_summary" in data
        assert "top_risky_users" in data
        assert "prediction_metadata" in data
    
    def test_predict_endpoint_user_scores_structure(self, client, sample_csv_file):
        """Test that user_scores has correct structure."""
        with open(sample_csv_file, 'rb') as f:
            files = {"file": ("test.csv", f, "text/csv")}
            response = client.post("/predict", files=files)
        
        data = response.json()
        user_scores = data["user_scores"]
        
        # Check that user_scores is a dictionary
        assert isinstance(user_scores, dict)
        
        # Check structure of first user score
        if user_scores:
            first_user = list(user_scores.keys())[0]
            user_data = user_scores[first_user]
            
            assert "risk_score" in user_data
            assert "risk_level" in user_data
            assert "confidence" in user_data
            
            # Check data types
            assert isinstance(user_data["risk_score"], (int, float))
            assert isinstance(user_data["risk_level"], str)
            assert isinstance(user_data["confidence"], str)
    
    def test_predict_endpoint_global_summary_structure(self, client, sample_csv_file):
        """Test that global_summary has correct structure."""
        with open(sample_csv_file, 'rb') as f:
            files = {"file": ("test.csv", f, "text/csv")}
            response = client.post("/predict", files=files)
        
        data = response.json()
        global_summary = data["global_summary"]
        
        required_fields = [
            "average_risk_score", "max_risk_score", "min_risk_score",
            "high_risk_users_count", "medium_risk_users_count", 
            "low_risk_users_count", "total_users_analyzed"
        ]
        
        for field in required_fields:
            assert field in global_summary
            assert isinstance(global_summary[field], (int, float))
    
    def test_predict_endpoint_top_risky_users_structure(self, client, sample_csv_file):
        """Test that top_risky_users has correct structure."""
        with open(sample_csv_file, 'rb') as f:
            files = {"file": ("test.csv", f, "text/csv")}
            response = client.post("/predict", files=files)
        
        data = response.json()
        top_risky_users = data["top_risky_users"]
        
        # Check that top_risky_users is a list
        assert isinstance(top_risky_users, list)
        
        # Check structure of first risky user
        if top_risky_users:
            first_user = top_risky_users[0]
            assert "user_id" in first_user
            assert "risk_score" in first_user
            assert "risk_level" in first_user
            
            assert isinstance(first_user["user_id"], str)
            assert isinstance(first_user["risk_score"], (int, float))
            assert isinstance(first_user["risk_level"], str)
    
    def test_predict_endpoint_with_large_csv(self, client, large_sample_csv_content):
        """Test /predict endpoint with large CSV file."""
        csv_content = large_sample_csv_content
        
        files = {"file": ("large_test.csv", io.BytesIO(csv_content.encode()), "text/csv")}
        response = client.post("/predict", files=files)
        
        assert response.status_code == 200
        data = response.json()
        assert "user_scores" in data
        assert "global_summary" in data
    
    def test_predict_endpoint_rejects_non_csv(self, client):
        """Test that /predict endpoint rejects non-CSV files."""
        files = {"file": ("test.txt", io.BytesIO(b"not a csv"), "text/plain")}
        response = client.post("/predict", files=files)
        
        assert response.status_code == 400
        data = response.json()
        assert "File must be a CSV file" in data["detail"]
    
    def test_predict_endpoint_handles_missing_columns(self, client, missing_columns_csv):
        """Test that /predict endpoint handles CSV with missing columns."""
        files = {"file": ("missing_columns.csv", io.BytesIO(missing_columns_csv.encode()), "text/csv")}
        response = client.post("/predict", files=files)
        
        assert response.status_code == 400
        data = response.json()
        assert "Missing required columns" in data["detail"]
    
    def test_predict_endpoint_handles_empty_file(self, client, empty_csv):
        """Test that /predict endpoint handles empty CSV file."""
        files = {"file": ("empty.csv", io.BytesIO(empty_csv.encode()), "text/csv")}
        response = client.post("/predict", files=files)
        
        assert response.status_code == 400
        data = response.json()
        assert "empty" in data["detail"].lower() or "invalid" in data["detail"].lower()
    
    def test_predict_endpoint_without_file(self, client):
        """Test that /predict endpoint returns 422 when no file is provided."""
        response = client.post("/predict")
        assert response.status_code == 422  # Unprocessable Entity


class TestPredictDataframeEndpoint:
    """Test the /predict-dataframe endpoint."""
    
    def test_predict_dataframe_endpoint_with_valid_data(self, client):
        """Test /predict-dataframe endpoint with valid JSON data."""
        data = {
            "records": [
                {
                    "date": "01/01/2020 09:00:00",
                    "user": "USER001",
                    "action_type": "Logon",
                    "resource": "PC-001",
                    "success_flag": 1
                },
                {
                    "date": "01/01/2020 09:15:00",
                    "user": "USER001",
                    "action_type": "file_access",
                    "resource": "document.pdf",
                    "success_flag": 1
                }
            ]
        }
        
        response = client.post("/predict-dataframe", json=data)
        assert response.status_code == 200
        
        result = response.json()
        assert "user_scores" in result
        assert "global_summary" in result
    
    def test_predict_dataframe_endpoint_missing_records(self, client):
        """Test /predict-dataframe endpoint with missing records key."""
        data = {"invalid": "data"}
        
        response = client.post("/predict-dataframe", json=data)
        assert response.status_code == 400
        data = response.json()
        assert "records" in data["detail"]


class TestModelInfoEndpoint:
    """Test the /model-info endpoint."""
    
    def test_model_info_endpoint_returns_200(self, client):
        """Test that /model-info endpoint returns 200 status code."""
        response = client.get("/model-info")
        assert response.status_code == 200
    
    def test_model_info_endpoint_returns_json(self, client):
        """Test that /model-info endpoint returns JSON response."""
        response = client.get("/model-info")
        assert response.headers["content-type"] == "application/json"
    
    def test_model_info_endpoint_contains_model_info(self, client):
        """Test that /model-info response contains model information."""
        response = client.get("/model-info")
        data = response.json()
        
        # Should contain either model info or error
        assert "model_path" in data or "error" in data


class TestRootEndpoint:
    """Test the root endpoint."""
    
    def test_root_endpoint_returns_200(self, client):
        """Test that root endpoint returns 200 status code."""
        response = client.get("/")
        assert response.status_code == 200
    
    def test_root_endpoint_contains_api_info(self, client):
        """Test that root endpoint contains API information."""
        response = client.get("/")
        data = response.json()
        
        assert "message" in data
        assert "version" in data
        assert "endpoints" in data
        assert "Insider Threat Detection API" in data["message"]


class TestErrorHandling:
    """Test error handling across endpoints."""
    
    def test_404_endpoint_not_found(self, client):
        """Test that non-existent endpoints return 404."""
        response = client.get("/nonexistent-endpoint")
        assert response.status_code == 404
    
    def test_cors_headers_present(self, client):
        """Test that CORS headers are present in responses."""
        response = client.get("/health")
        assert "access-control-allow-origin" in response.headers
    
    def test_response_time_reasonable(self, client, sample_csv_file):
        """Test that prediction response time is reasonable."""
        import time
        
        start_time = time.time()
        with open(sample_csv_file, 'rb') as f:
            files = {"file": ("test.csv", f, "text/csv")}
            response = client.post("/predict", files=files)
        end_time = time.time()
        
        assert response.status_code == 200
        assert (end_time - start_time) < 30  # Should complete within 30 seconds
