"""
Startup script for the Insider Threat Detection API server.
"""

import uvicorn
import sys
import os

def main():
    """Start the FastAPI server."""
    print("Starting Insider Threat Detection API Server...")
    print("=" * 50)
    
    # Configuration
    host = "0.0.0.0"
    port = 8000
    reload = True
    log_level = "info"
    
    print(f"Server will start at: http://{host}:{port}")
    print(f"API Documentation: http://{host}:{port}/docs")
    print(f"Health Check: http://{host}:{port}/health")
    print("=" * 50)
    
    try:
        # Start the server
        uvicorn.run(
            "app:app",
            host=host,
            port=port,
            reload=reload,
            log_level=log_level,
            access_log=True
        )
    except KeyboardInterrupt:
        print("\nServer stopped by user")
    except Exception as e:
        print(f"Error starting server: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
