# Insider Threat Detection API

FastAPI backend service for real-time insider threat detection using LSTM neural networks.

## Features

- **REST API**: FastAPI-based endpoints for threat prediction
- **CSV Upload**: Accept CSV files with user activity data
- **Real-time Processing**: Preprocess and predict threats in real-time
- **Risk Scoring**: Provides detailed risk scores and rankings
- **Health Monitoring**: System health and model status endpoints
- **CORS Support**: Configured for frontend integration

## API Endpoints

### Core Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | API information and available endpoints |
| `GET` | `/health` | Health check and system status |
| `POST` | `/predict` | Upload CSV file for threat prediction |
| `POST` | `/predict-dataframe` | Send JSON data for prediction |
| `GET` | `/model-info` | Get loaded model information |

### Documentation

- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`

## Installation

1. **Install Dependencies**:
   ```bash
   cd backend
   pip install -r requirements.txt
   ```

2. **Ensure Model Files**: Make sure the trained model exists at `../model/lstm_model.h5`

3. **Run the Server**:
   ```bash
   python app.py
   ```
   
   Or using uvicorn directly:
   ```bash
   uvicorn app:app --host 0.0.0.0 --port 8000 --reload
   ```

## Usage

### Health Check

```bash
curl http://localhost:8000/health
```

Response:
```json
{
  "status": "healthy",
  "timestamp": "2024-01-01T12:00:00",
  "service": "Insider Threat Detection API",
  "version": "1.0.0",
  "model": {
    "loaded": true,
    "model_exists": true,
    "model_type": "LSTM"
  }
}
```

### Predict from CSV File

```bash
curl -X POST "http://localhost:8000/predict" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@user_activities.csv"
```

### Predict from JSON Data

```bash
curl -X POST "http://localhost:8000/predict-dataframe" \
     -H "Content-Type: application/json" \
     -d '{
       "records": [
         {
           "date": "01/01/2020 09:00:00",
           "user": "USER001",
           "action_type": "Logon",
           "resource": "PC-001",
           "success_flag": 1
         }
       ]
     }'
```

## CSV Format

The CSV file must contain the following columns:

| Column | Type | Description | Example |
|--------|------|-------------|---------|
| `date` | String | Timestamp of activity | "01/01/2020 09:00:00" |
| `user` | String | User identifier | "USER001" |
| `action_type` | String | Type of activity | "Logon", "file_access" |
| `resource` | String | Resource accessed | "PC-001", "document.pdf" |
| `success_flag` | Integer | Success status (0/1) | 1 |

Example CSV:
```csv
date,user,action_type,resource,success_flag
01/01/2020 09:00:00,USER001,Logon,PC-001,1
01/01/2020 09:15:00,USER001,file_access,document.pdf,1
01/01/2020 09:30:00,USER001,Logoff,PC-001,1
```

## Response Format

### Prediction Response

```json
{
  "user_scores": {
    "USER001": {
      "risk_score": 0.23,
      "risk_level": "Low",
      "confidence": "High"
    }
  },
  "global_summary": {
    "average_risk_score": 0.35,
    "max_risk_score": 0.89,
    "min_risk_score": 0.12,
    "high_risk_users_count": 2,
    "medium_risk_users_count": 5,
    "low_risk_users_count": 8,
    "total_users_analyzed": 15
  },
  "top_risky_users": [
    {
      "user_id": "USER005",
      "risk_score": 0.89,
      "risk_level": "High"
    }
  ],
  "prediction_metadata": {
    "total_users": 15,
    "model_confidence": 0.35,
    "risk_distribution": {
      "low_risk": 8,
      "medium_risk": 5,
      "high_risk": 2
    }
  }
}
```

## Risk Levels

| Risk Score | Risk Level | Description |
|------------|------------|-------------|
| 0.0 - 0.3 | Low | Normal user behavior |
| 0.3 - 0.7 | Medium | Potentially suspicious activity |
| 0.7 - 1.0 | High | High risk of insider threat |

## Testing

Run the test suite:

```bash
python test_api.py
```

This will test all endpoints and verify the API functionality.

## Configuration

### Environment Variables

- `MODEL_PATH`: Path to the trained model file (default: `../model/lstm_model.h5`)
- `HOST`: Server host (default: `0.0.0.0`)
- `PORT`: Server port (default: `8000`)

### CORS Configuration

The API is configured to allow requests from:
- `http://localhost:3000`
- `http://127.0.0.1:3000`
- `http://localhost:3001`
- `http://127.0.0.1:3001`

To modify CORS settings, edit the `CORSMiddleware` configuration in `app.py`.

## Error Handling

The API provides detailed error messages for common issues:

- **400 Bad Request**: Invalid file format, missing columns
- **500 Internal Server Error**: Model loading issues, prediction errors
- **503 Service Unavailable**: Predictor not initialized

## Performance

- **Model Loading**: Models are loaded once at startup
- **Prediction Speed**: ~100-500ms per user (depending on sequence length)
- **Memory Usage**: ~500MB-2GB (depending on model size)
- **Concurrent Requests**: Supports multiple simultaneous predictions

## Development

### Project Structure

```
backend/
├── app.py                 # FastAPI application
├── src/
│   ├── __init__.py       # Package initialization
│   ├── preprocess.py     # Data preprocessing
│   └── predict.py        # Model prediction
├── requirements.txt      # Python dependencies
├── test_api.py          # API tests
└── README.md            # This file
```

### Adding New Endpoints

1. Define the endpoint function in `app.py`
2. Add proper error handling and logging
3. Update the root endpoint documentation
4. Add tests in `test_api.py`

### Custom Model Integration

To use a different model:

1. Update the model path in `InsiderThreatPredictor`
2. Ensure the model has the expected input/output format
3. Update preprocessing if needed
4. Test with the provided test suite

## Troubleshooting

### Common Issues

1. **Model not found**: Ensure `lstm_model.h5` exists in the model directory
2. **Import errors**: Check that all dependencies are installed
3. **CORS errors**: Verify frontend URL is in the allowed origins
4. **Memory issues**: Reduce batch size or sequence length

### Logs

The API logs all requests and errors. Check the console output for detailed information.

## Production Deployment

For production deployment:

1. **Use a production WSGI server**:
   ```bash
   pip install gunicorn
   gunicorn app:app -w 4 -k uvicorn.workers.UvicornWorker
   ```

2. **Set up reverse proxy** (nginx/Apache)

3. **Configure environment variables**

4. **Set up monitoring and logging**

5. **Use HTTPS** for secure communication

## Support

For issues or questions:
1. Check the logs for error details
2. Verify model files and dependencies
3. Test with the provided test suite
4. Review the API documentation at `/docs`
