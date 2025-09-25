#!/usr/bin/env python3
"""
CareerSync Backend - Main Application Entry Point
"""
import os
import sys

# Add the app directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'app'))

from app import create_app

if __name__ == '__main__':
    app = create_app()
    app.run(
        host='127.0.0.1',  # Use localhost instead of 0.0.0.0 on Windows
        port=int(os.environ.get('PORT', 5000)),
        debug=os.environ.get('FLASK_ENV') == 'development',
        use_reloader=False,  # Disable reloader to fix Windows socket issues
        threaded=True  # Enable threading
    )