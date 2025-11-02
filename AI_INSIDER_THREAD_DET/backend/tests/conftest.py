"""
Pytest configuration and fixtures for API tests.
"""

import pytest
import os
import tempfile
import pandas as pd
from fastapi.testclient import TestClient
import sys

# Add the backend directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from app import app


@pytest.fixture
def client():
    """Create a test client for the FastAPI app."""
    return TestClient(app)


@pytest.fixture
def sample_csv_content():
    """Sample CSV content for testing."""
    return """date,user,action_type,resource,success_flag
01/01/2020 09:00:00,USER001,Logon,PC-001,1
01/01/2020 09:15:00,USER001,file_access,document.pdf,1
01/01/2020 09:30:00,USER001,Logoff,PC-001,1
01/01/2020 10:00:00,USER002,Logon,PC-002,1
01/01/2020 10:15:00,USER002,file_access,sensitive.pdf,1
01/01/2020 10:30:00,USER002,Logoff,PC-002,1
01/01/2020 11:00:00,USER003,Logon,PC-003,1
01/01/2020 11:15:00,USER003,file_access,confidential.pdf,1
01/01/2020 11:30:00,USER003,Logoff,PC-003,1
01/01/2020 12:00:00,USER004,Logon,PC-004,1
01/01/2020 12:15:00,USER004,file_access,report.pdf,1
01/01/2020 12:30:00,USER004,Logoff,PC-004,1
01/01/2020 13:00:00,USER005,Logon,PC-005,1
01/01/2020 13:15:00,USER005,file_access,data.xlsx,1
01/01/2020 13:30:00,USER005,Logoff,PC-005,1
01/01/2020 14:00:00,USER006,Logon,PC-006,1
01/01/2020 14:15:00,USER006,file_access,backup.zip,1
01/01/2020 14:30:00,USER006,Logoff,PC-006,1
01/01/2020 15:00:00,USER007,Logon,PC-007,1
01/01/2020 15:15:00,USER007,file_access,code.py,1
01/01/2020 15:30:00,USER007,Logoff,PC-007,1"""


@pytest.fixture
def sample_csv_file(sample_csv_content):
    """Create a temporary CSV file for testing."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        f.write(sample_csv_content)
        temp_file_path = f.name
    
    yield temp_file_path
    
    # Cleanup
    os.unlink(temp_file_path)


@pytest.fixture
def large_sample_csv_content():
    """Large sample CSV content for stress testing."""
    data = []
    users = [f"USER{i:03d}" for i in range(1, 51)]  # 50 users
    action_types = ["Logon", "Logoff", "file_access", "email_send", "print"]
    resources = [f"PC-{i:03d}" for i in range(1, 21)] + [f"file_{i}.pdf" for i in range(1, 31)]
    
    for i in range(1000):  # 1000 records
        data.append({
            'date': f'01/{(i % 30) + 1:02d}/2020 {i % 24:02d}:{i % 60:02d}:00',
            'user': users[i % len(users)],
            'action_type': action_types[i % len(action_types)],
            'resource': resources[i % len(resources)],
            'success_flag': 1 if i % 10 != 0 else 0  # 90% success rate
        })
    
    df = pd.DataFrame(data)
    return df.to_csv(index=False)


@pytest.fixture
def invalid_csv_content():
    """Invalid CSV content for testing error handling."""
    return """invalid,columns,here
row1,col1,col2
row2,col1,col2"""


@pytest.fixture
def missing_columns_csv():
    """CSV with missing required columns."""
    return """date,user,action_type
01/01/2020 09:00:00,USER001,Logon
01/01/2020 09:15:00,USER001,file_access"""


@pytest.fixture
def empty_csv():
    """Empty CSV file."""
    return ""


@pytest.fixture
def malformed_csv():
    """Malformed CSV content."""
    return """date,user,action_type,resource,success_flag
01/01/2020 09:00:00,USER001,Logon,PC-001
01/01/2020 09:15:00,USER001,file_access,document.pdf,1,extra_column"""
