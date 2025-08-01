#!/bin/bash

# Chat with Your Docs - Backend Startup Script
echo "🚀 Starting Chat with Your Docs Backend..."

# Check if .env file exists
if [ ! -f ".env" ]; then
    echo "❌ .env file not found. Please create .env file with your GROQ_API_KEY"
    echo "   Copy from .env.example and add your API key"
    exit 1
fi

# Start backend
echo "🔗 Backend will be available at: http://localhost:8000"
echo "📚 API Documentation: http://localhost:8000/docs"
echo "🏥 Health Check: http://localhost:8000/health"
echo ""

uv run python start.py 