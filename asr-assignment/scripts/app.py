"""
FastAPI Server for ASR Evaluation & Transcription
Complete Hindi ASR pipeline with evaluation, normalization, and lattice processing
Supports file upload and URL-based audio input
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import FileResponse
import os
import json
from typing import Optional, List
import shutil
from pathlib import Path
from transformers import pipeline
from jiwer import wer
import requests
import urllib.request
from urllib.parse import urlparse

from compute_wer import WERCalculator
from json_to_reference import merge_segments, convert_json_to_references
from full_evaluation import ASREvaluator, quick_eval
from normalization import safe_normalize, tag_english
from lattice import build_lattice, lattice_match


app = FastAPI(
    title="🎤 Hindi ASR Pipeline API",
    description="Complete Whisper Model Evaluation & Transcription for Hindi ASR with URL support",
    version="1.0.0"
)

# Directories
UPLOAD_DIR = "uploads"
OUTPUT_DIR = "outputs"
TEMP_DIR = "temp_audio"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)

# Load ASR model once (for performance)
asr = pipeline("automatic-speech-recognition", model="openai/whisper-small")


# ============================================================================
# UTILITY FUNCTIONS FOR URL HANDLING
# ============================================================================

def download_from_url(url: str, output_path: str) -> str:
    """
    Download audio file from URL
    
    Args:
        url: URL of audio file
        output_path: Where to save the file
    
    Returns:
        Path to downloaded file
    """
    try:
        # Get filename from URL
        parsed_url = urlparse(url)
        filename = os.path.basename(parsed_url.path) or "audio.wav"
        
        full_path = os.path.join(output_path, filename)
        
        # Download file
        print(f"📥 Downloading from: {url}")
        urllib.request.urlretrieve(url, full_path)
        
        print(f"✅ Downloaded to: {full_path}")
        return full_path
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to download audio: {str(e)}")


# ============================================================================
# ROOT & HEALTH
# ============================================================================

@app.get("/")
async def root():
    """Root endpoint with API documentation"""
    return {
        "service": "🎤 Hindi ASR Pipeline API",
        "version": "1.0.0",
        "sections": {
            "transcription": "Basic speech-to-text endpoints",
            "evaluation": "Single/batch evaluation endpoints",
            "lattice": "Lattice-based evaluation",
            "json_conversion": "JSON segment processing",
            "full_evaluation": "Compare pretrained vs fine-tuned models",
            "metrics": "View results and metrics"
        },
        "docs": "http://localhost:8000/docs"
    }


@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "✅ Running",
        "service": "Hindi ASR Pipeline API",
        "version": "1.0.0"
    }


# ============================================================================
# 1️⃣ BASIC TRANSCRIPTION (Q1-Q2)
# ============================================================================

@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)):
    """
    Q1: Basic Speech-to-Text using Whisper
    Upload an audio file and get the transcription
    
    Returns:
        - transcription: Raw text from Whisper model
    """
    try:
        file_path = f"{TEMP_DIR}/{file.filename}"
        
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        result = asr(file_path)
        text = result["text"]
        
        return {
            "status": "✅ Success",
            "filename": file.filename,
            "transcription": text
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/transcribe_clean")
async def transcribe_clean(file: UploadFile = File(...)):
    """
    Q2: Transcription with Normalization & English Tagging
    Upload audio and get cleaned transcription with normalization and English word tagging
    
    Returns:
        - raw: Original Whisper output
        - normalized: Text after normalization
        - tagged: Text with English words tagged
    """
    try:
        file_path = f"{TEMP_DIR}/{file.filename}"
        
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        raw = asr(file_path)["text"]
        normalized = safe_normalize(raw)
        tagged = tag_english(normalized)
        
        return {
            "status": "✅ Success",
            "filename": file.filename,
            "raw": raw,
            "normalized": normalized,
            "tagged": tagged
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ============================================================================
# 2️⃣ SINGLE FILE EVALUATION (Q3)
# ============================================================================

@app.post("/evaluate_single")
async def evaluate_single(
    file: UploadFile = File(...),
    reference: str = Query(...)
):
    """
    Q3: Evaluate single audio file against reference text
    Compare predicted transcription with ground truth and get WER score
    
    Query Parameters:
        - reference: Ground truth transcription text
    
    Returns:
        - reference: Ground truth
        - prediction: Predicted text from Whisper
        - wer: Word Error Rate score
    """
    try:
        file_path = f"{TEMP_DIR}/{file.filename}"
        
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        pred = asr(file_path)["text"]
        score = wer(reference, pred)
        
        return {
            "status": "✅ Success",
            "reference": reference,
            "prediction": pred,
            "wer": float(score)
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ============================================================================
# 3️⃣ LATTICE EVALUATION (Q4)
# ============================================================================

@app.post("/lattice_eval")
async def lattice_eval(request_data: dict):
    """
    Q4: Lattice-based evaluation (simulates multi-model decoding)
    Build a lattice from multiple hypotheses and find best path
    
    Request body:
    ```json
    {
        "outputs": ["अब काफी है", "अब काफी अब", "अब काफी ये"],
        "reference": "अब काफी है"
    }
    ```
    
    Returns:
        - lattice: Lattice structure
        - lattice_wer: WER of best path through lattice
    """
    try:
        outputs = request_data.get("outputs", [])
        reference = request_data.get("reference", "")
        
        lattice = build_lattice(outputs)
        score = lattice_match(reference, lattice)
        
        return {
            "status": "✅ Success",
            "lattice": lattice,
            "lattice_wer": float(score)
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ============================================================================
# 4️⃣ BATCH EVALUATION
# ============================================================================

@app.post("/batch_evaluate")
async def batch_evaluate(data: list):
    """
    Batch evaluation of multiple predictions
    Compare multiple reference-prediction pairs and get overall WER
    
    Request body:
    ```json
    [
        {"ref": "अब काफी है", "pred": "अब काफी है"},
        {"ref": "यह अच्छा है", "pred": "यह अच्छा होगा"},
        {"ref": "मुझे नहीं पता", "pred": "मुझे पता नहीं"}
    ]
    ```
    
    Returns:
        - wer: Overall WER score
        - samples: Number of samples evaluated
    """
    try:
        refs = [d["ref"] for d in data]
        preds = [d["pred"] for d in data]
        
        score = wer(refs, preds)
        
        return {
            "status": "✅ Success",
            "wer": float(score),
            "samples": len(data)
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ============================================================================
# 5️⃣ JSON SEGMENT UTILITIES
# ============================================================================

@app.post("/api/merge-segments")
async def merge_json_segments(json_data: dict):
    """
    Merge JSON segments to single reference text
    Convert segment-level JSON to single merged text
    
    Request body:
    ```json
    {
        "segments": [
            {"text": "अब"},
            {"text": "काफी"},
            {"text": "अच्छा"}
        ]
    }
    ```
    
    Response:
    ```json
    {
        "reference": "अब काफी अच्छा",
        "length": 3
    }
    ```
    """
    try:
        reference = merge_segments(json_data)
        return {
            "status": "✅ Success",
            "reference": reference,
            "length": len(reference.split())
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/upload-json")
async def upload_json(file: UploadFile = File(...)):
    """
    Upload JSON file and convert all segments to references
    
    Returns:
        - total_references: Number of references extracted
        - output_file: Path where references are saved
    """
    try:
        upload_path = os.path.join(UPLOAD_DIR, file.filename)
        with open(upload_path, 'wb') as f:
            f.write(await file.read())
        
        refs = convert_json_to_references(upload_path)
        
        ref_file = os.path.join(OUTPUT_DIR, "references.json")
        with open(ref_file, 'w', encoding='utf-8') as f:
            json.dump(refs, f, ensure_ascii=False, indent=2)
        
        return {
            "status": "✅ Success",
            "total_references": len(refs),
            "output_file": ref_file,
            "sample_references": refs[:3]
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ============================================================================
# 6️⃣ WER CALCULATION
# ============================================================================

@app.post("/api/calculate-wer")
async def calculate_wer(
    audio_files: List[UploadFile] = File(...),
    model: str = Query("openai/whisper-small"),
    language: str = Query("hi")
):
    """
    Calculate WER for uploaded audio files with specified model
    
    Query Parameters:
        - model: ASR model name (default: openai/whisper-small)
        - language: Language code (default: hi for Hindi)
    
    Returns:
        - predictions: List of predicted transcriptions
    """
    try:
        calculator = WERCalculator(model_name=model)
        
        preds = []
        
        for audio_file in audio_files:
            audio_path = os.path.join(UPLOAD_DIR, audio_file.filename)
            with open(audio_path, 'wb') as f:
                f.write(await audio_file.read())
            
            pred = calculator.get_prediction(audio_path, language=language)
            preds.append(pred)
        
        return {
            "status": "✅ Predictions generated",
            "total_files": len(audio_files),
            "model": model,
            "predictions": preds,
            "note": "Provide references via /api/wer-with-references to calculate WER"
        }
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/wer-with-references")
async def wer_with_references(request_data: dict, model: str = Query("openai/whisper-small")):
    """
    Calculate WER given references and predictions
    
    Request body:
    ```json
    {
        "references": ["अब काफी है", "यह अच्छा है"],
        "predictions": ["अब काफी है", "यह अच्छा होगा"]
    }
    ```
    
    Returns:
        - wer: Word Error Rate
        - cer: Character Error Rate
        - total_samples: Number of samples
        - error_samples: Top errors
    """
    try:
        refs = request_data.get("references", [])
        preds = request_data.get("predictions", [])
        
        if len(refs) != len(preds):
            raise HTTPException(status_code=400, detail="References and predictions length mismatch")
        
        calculator = WERCalculator(model_name=model)
        metrics = calculator.compute_metrics(refs, preds)
        
        return {
            "status": "✅ Success",
            **metrics
        }
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ============================================================================
# 7️⃣ FULL EVALUATION (Pretrained vs Fine-tuned)
# ============================================================================

@app.post("/api/full-evaluation")
async def full_evaluation(
    json_file: UploadFile = File(...),
    pretrained_model: str = Query("openai/whisper-small"),
    finetuned_model: Optional[str] = Query(None)
):
    """
    Full evaluation comparing Pretrained vs Fine-tuned models
    
    Args:
        - json_file: JSON with transcriptions and audio paths
        - pretrained_model: Pretrained model name
        - finetuned_model: Optional fine-tuned model path
    
    Returns:
        - Comparison metrics and detailed report
    """
    try:
        json_path = os.path.join(UPLOAD_DIR, json_file.filename)
        with open(json_path, 'wb') as f:
            f.write(await json_file.read())
        
        evaluator = ASREvaluator(OUTPUT_DIR)
        
        # Evaluate pretrained
        pretrained_metrics = evaluator.evaluate_with_json_and_audio(
            json_file=json_path,
            audio_dir="data/raw",
            model_name=pretrained_model,
            output_prefix="pretrained"
        )
        
        # Evaluate fine-tuned if provided
        finetuned_metrics = None
        if finetuned_model:
            finetuned_metrics = evaluator.evaluate_with_json_and_audio(
                json_file=json_path,
                audio_dir="data/raw",
                model_name=finetuned_model,
                output_prefix="finetuned"
            )
        
        # Generate report
        report = evaluator.create_comparison_report(pretrained_metrics, finetuned_metrics)
        evaluator.save_report(report)
        
        return {
            "status": "✅ Evaluation complete",
            "pretrained": pretrained_metrics,
            "finetuned": finetuned_metrics,
            "report": report
        }
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ============================================================================
# 8️⃣ COMPARISON & REPORTS
# ============================================================================

@app.get("/api/comparison-table")
async def get_comparison_table(
    pretrained_wer: float = Query(0.83),
    finetuned_wer: float = Query(0.52)
):
    """
    Get formatted comparison table for report
    
    Query Parameters:
        - pretrained_wer: WER score of pretrained model
        - finetuned_wer: WER score of fine-tuned model
    
    Example:
        /api/comparison-table?pretrained_wer=0.83&finetuned_wer=0.52
    """
    
    improvement = ((pretrained_wer - finetuned_wer) / pretrained_wer * 100)
    
    table = f"""
╔════════════════════════════════════╦═════════╗
║ Model                              ║ Hindi WER ║
╠════════════════════════════════════╬═════════╣
║ Whisper Small (Pretrained)         ║  {pretrained_wer:.4f}  ║
║ Fine-tuned Whisper Small (Ours)    ║  {finetuned_wer:.4f}  ║
╚════════════════════════════════════╩═════════╝

📊 Improvement: {improvement:.1f}% WER reduction
    """
    
    return {
        "status": "✅ Success",
        "table": table,
        "pretrained_wer": pretrained_wer,
        "finetuned_wer": finetuned_wer,
        "improvement_percent": improvement
    }


@app.get("/api/metrics/summary")
async def get_metrics_summary():
    """Get summary of all saved metrics"""
    try:
        metrics_dir = os.path.join(OUTPUT_DIR, "metrics")
        if not os.path.exists(metrics_dir):
            return {"status": "No metrics available"}
        
        metrics_files = list(Path(metrics_dir).glob("*.json"))
        
        summary = {}
        for mf in metrics_files:
            with open(mf, 'r', encoding='utf-8') as f:
                summary[mf.stem] = json.load(f)
        
        return {
            "status": "✅ Success",
            "metrics": summary
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ============================================================================
# 9️⃣ FILE DOWNLOAD
# ============================================================================

@app.get("/api/download/{filename}")
async def download_file(filename: str):
    """
    Download results files
    
    Example: /api/download/pretrained_metrics.json
    """
    file_path = os.path.join(OUTPUT_DIR, filename)
    
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")
    
    return FileResponse(file_path, media_type="application/octet-stream")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
