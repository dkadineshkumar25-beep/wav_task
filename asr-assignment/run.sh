#!/bin/bash

# ASR Assignment - Complete Startup Script
# Installs FFmpeg, Python dependencies, and starts FastAPI server

set -e  # Exit on error

echo "╔════════════════════════════════════════════════════════════╗"
echo "║  🎤 Hindi ASR Pipeline - Complete Setup & Startup         ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""

# Step 1: Check Python
echo "✅ Step 1: Python version:"
python --version
echo ""

# Step 2: Install FFmpeg
echo "📦 Step 2: Installing FFmpeg..."
if command -v ffmpeg &> /dev/null; then
    echo "✅ FFmpeg already installed:"
    ffmpeg -version | head -1
else
    echo "   Downloading FFmpeg..."
    cd /tmp
    wget -q https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz
    tar -xf ffmpeg-release-amd64-static.tar.xz
    sudo cp ffmpeg-*-amd64-static/ffmpeg /usr/local/bin/
    sudo cp ffmpeg-*-amd64-static/ffprobe /usr/local/bin/
    sudo chmod +x /usr/local/bin/ffmpeg /usr/local/bin/ffprobe
    cd - > /dev/null
    echo "✅ FFmpeg installed:"
    ffmpeg -version | head -1
fi
echo ""

# Step 3: Install Python dependencies
echo "📦 Step 3: Installing Python dependencies..."
if [ -f "requirements.txt" ]; then
    pip install -q --upgrade pip
    pip install -q -r requirements.txt
    echo "✅ Python packages installed!"
else
    echo "⚠️  requirements.txt not found!"
    exit 1
fi
echo ""

# Step 4: Create necessary directories
echo "📁 Step 4: Creating output directories..."
mkdir -p outputs/predictions outputs/metrics outputs/error_samples outputs/cleaned_text
mkdir -p data/raw data/processed data/fleurs
mkdir -p uploads temp_audio
echo "✅ Directories created!"
echo ""

# Step 5: Verify installations
echo "✅ Step 5: Verifying installations..."
echo "   - FFmpeg: $(ffmpeg -version | head -1 | cut -d' ' -f1-3)"
echo "   - FFprobe: $(ffprobe -version | head -1 | cut -d' ' -f1-2)"
echo "   - Python: $(python --version)"
echo ""

# Step 6: Start FastAPI server
echo "╔════════════════════════════════════════════════════════════╗"
echo "║  🚀 Starting FastAPI Server                               ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""
echo "   ➜ API will be available at: http://localhost:8000"
echo "   ➜ Interactive API docs at: http://localhost:8000/docs"
echo "   ➜ Swagger UI at: http://localhost:8000/redoc"
echo "   ➜ Press CTRL+C to stop the server"
echo ""

cd scripts
python -m uvicorn app:app --reload --host 0.0.0.0 --port 8000