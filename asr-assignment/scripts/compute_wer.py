"""
WER Calculation Script for ASR Evaluation
Converts JSON segments to reference text and calculates WER with Whisper models
"""

import json
import os
from pathlib import Path
from typing import List, Dict
import numpy as np
from jiwer import wer, cer
from transformers import pipeline
import librosa
import torch
from tqdm import tqdm


class WERCalculator:
    """Calculate WER between reference and predicted transcripts"""
    
    def __init__(self, model_name="openai/whisper-small", device=None):
        """
        Initialize ASR pipeline
        
        Args:
            model_name: HuggingFace model identifier
            device: "cuda" or "cpu" (auto-detects if None)
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        
        self.device = device
        self.asr = pipeline(
            "automatic-speech-recognition",
            model=model_name,
            device=0 if device == "cuda" else -1
        )
        print(f"✅ Loaded {model_name} on {device}")
    
    @staticmethod
    def merge_segments(json_data: List[Dict]) -> str:
        """
        Convert JSON segments to single reference text
        
        Example:
            [{"text": "अब"}, {"text": "काफी"}] → "अब काफी"
        """
        if isinstance(json_data, str):
            json_data = json.loads(json_data)
        
        texts = [seg.get("text", "") for seg in json_data]
        full_text = " ".join(texts).strip()
        return full_text
    
    def get_prediction(self, audio_path: str, language: str = "hi") -> str:
        """
        Generate prediction from Whisper
        
        Args:
            audio_path: Path to audio file
            language: Language code (e.g., 'hi' for Hindi)
        """
        try:
            result = self.asr(
                audio_path,
                generate_kwargs={"language": language}
            )
            return result["text"].strip()
        except Exception as e:
            print(f"❌ Error processing {audio_path}: {e}")
            return ""
    
    @staticmethod
    def compute_metrics(references: List[str], predictions: List[str]) -> Dict:
        """Calculate WER, CER and other metrics"""
        
        wer_score = wer(references, predictions)
        cer_score = cer(references, predictions)
        
        return {
            "wer": float(wer_score),
            "cer": float(cer_score),
            "total_samples": len(references)
        }
    
    def evaluate_dataset(
        self,
        json_file: str,
        audio_dir: str,
        output_dir: str = "outputs"
    ) -> Dict:
        """
        Evaluate entire dataset
        
        Args:
            json_file: Path to JSON with transcriptions (list of dicts with "text" and "audio_path")
            audio_dir: Directory containing audio files
            output_dir: Output directory for results
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Load JSON
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        refs, preds = [], []
        
        for item in tqdm(data, desc="Evaluating"):
            # Get reference text
            if isinstance(item.get("text"), list):
                ref = self.merge_segments(item["text"])
            else:
                ref = item.get("text", "").strip()
            
            # Get prediction
            audio_path = os.path.join(audio_dir, item.get("audio_path", item.get("audio", "")))
            
            if not os.path.exists(audio_path):
                print(f"⚠️  Audio not found: {audio_path}")
                continue
            
            pred = self.get_prediction(audio_path)
            
            if ref and pred:
                refs.append(ref)
                preds.append(pred)
        
        # Compute metrics
        metrics = self.compute_metrics(refs, preds)
        
        # Save results
        with open(f"{output_dir}/references.json", "w", encoding='utf-8') as f:
            json.dump(refs, f, ensure_ascii=False, indent=2)
        
        with open(f"{output_dir}/predictions.json", "w", encoding='utf-8') as f:
            json.dump(preds, f, ensure_ascii=False, indent=2)
        
        with open(f"{output_dir}/metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)
        
        print(f"\n📊 Results saved to {output_dir}/")
        return metrics


def create_comparison_table(pretrained_wer: float, finetuned_wer: float):
    """Create comparison table for report"""
    
    table = f"""
╔════════════════════════════════════╦═════════╗
║ Model                              ║ Hindi WER ║
╠════════════════════════════════════╬═════════╣
║ Whisper Small (Pretrained)         ║  {pretrained_wer:.2f}   ║
║ Fine-tuned Whisper Small (Ours)    ║  {finetuned_wer:.2f}   ║
╚════════════════════════════════════╩═════════╝

📊 Improvement: {((pretrained_wer - finetuned_wer) / pretrained_wer * 100):.1f}% reduction
    """
    return table


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--json_file", type=str, help="Path to JSON with transcriptions")
    parser.add_argument("--audio_dir", type=str, help="Directory with audio files")
    parser.add_argument("--model", type=str, default="openai/whisper-small", help="Model name")
    parser.add_argument("--output_dir", type=str, default="outputs/metrics", help="Output directory")
    parser.add_argument("--pretrained_wer", type=float, default=0.83, help="Pretrained WER for comparison")
    parser.add_argument("--finetuned_wer", type=float, help="Fine-tuned WER to compute")
    
    args = parser.parse_args()
    
    # Initialize calculator
    calc = WERCalculator(model_name=args.model)
    
    # Evaluate dataset
    if args.json_file and args.audio_dir:
        metrics = calc.evaluate_dataset(args.json_file, args.audio_dir, args.output_dir)
        
        print(f"\n✅ WER Score: {metrics['wer']:.4f}")
        print(f"✅ CER Score: {metrics['cer']:.4f}")
        
        # Create comparison table
        if args.finetuned_wer:
            table = create_comparison_table(args.pretrained_wer, args.finetuned_wer)
            print(table)
            
            with open(f"{args.output_dir}/comparison_table.txt", "w") as f:
                f.write(table)
