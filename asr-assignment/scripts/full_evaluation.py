"""
Complete ASR Evaluation Pipeline
Evaluates Pretrained vs Fine-tuned Whisper models and generates comparison report
"""

import json
import os
from pathlib import Path
from typing import Dict, Tuple
import pandas as pd
from jiwer import wer, cer
from transformers import pipeline
import torch
from tqdm import tqdm

from json_to_reference import merge_segments, convert_json_to_references


class ASREvaluator:
    """Complete evaluation pipeline for ASR models"""
    
    def __init__(self, output_dir="outputs"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(f"{output_dir}/predictions", exist_ok=True)
        os.makedirs(f"{output_dir}/metrics", exist_ok=True)
        os.makedirs(f"{output_dir}/error_samples", exist_ok=True)
    
    @staticmethod
    def load_asr_pipeline(model_name: str, device: str = None):
        """Load ASR pipeline"""
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        
        pipeline_obj = pipeline(
            "automatic-speech-recognition",
            model=model_name,
            device=0 if device == "cuda" else -1
        )
        return pipeline_obj
    
    @staticmethod
    def get_prediction(asr, audio_path: str, language: str = "hi") -> str:
        """Generate prediction for single audio"""
        try:
            result = asr(audio_path, generate_kwargs={"language": language})
            return result["text"].strip()
        except Exception as e:
            print(f"❌ Error processing {audio_path}: {e}")
            return ""
    
    @staticmethod
    def compute_metrics(
        references: list,
        predictions: list
    ) -> Dict:
        """Compute WER, CER and save error samples"""
        
        wer_score = wer(references, predictions)
        cer_score = cer(references, predictions)
        
        error_samples = []
        for i, (ref, pred) in enumerate(zip(references, predictions)):
            if ref != pred:
                error_samples.append({
                    "index": i,
                    "reference": ref,
                    "prediction": pred
                })
        
        return {
            "wer": float(wer_score),
            "cer": float(cer_score),
            "total_samples": len(references),
            "error_count": len(error_samples),
            "error_rate": len(error_samples) / len(references) if references else 0,
            "error_samples": error_samples[:10]  # Top 10 errors
        }
    
    def evaluate_with_json_and_audio(
        self,
        json_file: str,
        audio_dir: str,
        model_name: str,
        output_prefix: str = "pretrained"
    ) -> Dict:
        """
        Evaluate model on custom dataset (JSON + audio)
        
        Args:
            json_file: Path to JSON with transcriptions
            audio_dir: Directory containing audio files
            model_name: Model identifier
            output_prefix: Prefix for output files
        """
        
        # Load JSON and extract references
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Initialize ASR
        asr = self.load_asr_pipeline(model_name)
        
        refs, preds = [], []
        
        # Handle different JSON formats
        if isinstance(data, dict) and "segments" in data:
            items = [data]
        elif isinstance(data, list):
            items = data
        else:
            items = [data]
        
        for item in tqdm(items, desc=f"Evaluating {output_prefix}"):
            # Get reference
            if isinstance(item.get("text"), list):
                ref = merge_segments(item["text"])
            elif isinstance(item.get("segments"), list):
                ref = merge_segments(item["segments"])
            else:
                ref = item.get("text", "").strip()
            
            # Get audio and prediction
            audio_key = item.get("audio_path") or item.get("audio") or item.get("file")
            if not audio_key:
                continue
            
            audio_path = os.path.join(audio_dir, audio_key)
            if not os.path.exists(audio_path):
                print(f"⚠️  Skipping: {audio_path} not found")
                continue
            
            pred = self.get_prediction(asr, audio_path)
            
            if ref and pred:
                refs.append(ref)
                preds.append(pred)
        
        # Compute metrics
        metrics = self.compute_metrics(refs, preds)
        
        # Save outputs
        with open(f"{self.output_dir}/predictions/{output_prefix}_refs.json", "w", encoding='utf-8') as f:
            json.dump(refs, f, ensure_ascii=False, indent=2)
        
        with open(f"{self.output_dir}/predictions/{output_prefix}_preds.json", "w", encoding='utf-8') as f:
            json.dump(preds, f, ensure_ascii=False, indent=2)
        
        with open(f"{self.output_dir}/metrics/{output_prefix}_metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)
        
        with open(f"{self.output_dir}/error_samples/{output_prefix}_errors.json", "w", encoding='utf-8') as f:
            json.dump(metrics["error_samples"], f, ensure_ascii=False, indent=2)
        
        print(f"\n📊 {output_prefix.upper()} Results:")
        print(f"   WER: {metrics['wer']:.4f}")
        print(f"   CER: {metrics['cer']:.4f}")
        print(f"   Samples: {metrics['total_samples']}")
        
        return metrics
    
    def create_comparison_report(
        self,
        pretrained_metrics: Dict,
        finetuned_metrics: Dict = None
    ) -> str:
        """Create comparison report and table"""
        
        report = f"""
╔═══════════════════════════════════════════════════════════════╗
║          ASR MODEL EVALUATION REPORT (Hindi)                  ║
╚═══════════════════════════════════════════════════════════════╝

📊 WHISPER SMALL (PRETRAINED)
   ├─ WER:  {pretrained_metrics['wer']:.4f}
   ├─ CER:  {pretrained_metrics['cer']:.4f}
   ├─ Samples: {pretrained_metrics['total_samples']}
   └─ Errors: {pretrained_metrics['error_count']}

"""
        
        if finetuned_metrics:
            improvement = ((pretrained_metrics['wer'] - finetuned_metrics['wer']) / pretrained_metrics['wer'] * 100)
            
            report += f"""📊 FINE-TUNED WHISPER SMALL
   ├─ WER:  {finetuned_metrics['wer']:.4f}
   ├─ CER:  {finetuned_metrics['cer']:.4f}
   ├─ Samples: {finetuned_metrics['total_samples']}
   └─ Errors: {finetuned_metrics['error_count']}

🎯 IMPROVEMENT
   └─ WER Reduction: {improvement:.1f}%

"""
        
        # Create comparison table
        if finetuned_metrics:
            table_data = {
                "Model": [
                    "Whisper Small (Pretrained)",
                    "Fine-tuned Whisper Small"
                ],
                "Hindi WER": [
                    f"{pretrained_metrics['wer']:.4f}",
                    f"{finetuned_metrics['wer']:.4f}"
                ],
                "CER": [
                    f"{pretrained_metrics['cer']:.4f}",
                    f"{finetuned_metrics['cer']:.4f}"
                ]
            }
        else:
            table_data = {
                "Model": ["Whisper Small (Pretrained)"],
                "Hindi WER": [f"{pretrained_metrics['wer']:.4f}"],
                "CER": [f"{pretrained_metrics['cer']:.4f}"]
            }
        
        df = pd.DataFrame(table_data)
        report += "\n📋 COMPARISON TABLE\n"
        report += df.to_string(index=False)
        report += "\n"
        
        return report
    
    def save_report(self, report_text: str, filename: str = "evaluation_report.txt"):
        """Save report to file"""
        output_path = f"{self.output_dir}/metrics/{filename}"
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report_text)
        print(f"\n✅ Report saved to {output_path}")


# Usage helper
def quick_eval(
    json_file: str,
    audio_dir: str,
    pretrained_model: str = "openai/whisper-small",
    finetuned_model: str = None
):
    """
    Quick evaluation of pretrained and/or fine-tuned models
    
    Usage:
        quick_eval(
            json_file="data/hindi_transcription.json",
            audio_dir="data/raw/",
            pretrained_model="openai/whisper-small",
            finetuned_model="outputs/model"
        )
    """
    
    evaluator = ASREvaluator()
    
    # Evaluate pretrained
    print("🔄 Evaluating Pretrained Model...")
    pretrained_metrics = evaluator.evaluate_with_json_and_audio(
        json_file=json_file,
        audio_dir=audio_dir,
        model_name=pretrained_model,
        output_prefix="pretrained"
    )
    
    # Evaluate fine-tuned (if provided)
    finetuned_metrics = None
    if finetuned_model:
        print("\n🔄 Evaluating Fine-tuned Model...")
        finetuned_metrics = evaluator.evaluate_with_json_and_audio(
            json_file=json_file,
            audio_dir=audio_dir,
            model_name=finetuned_model,
            output_prefix="finetuned"
        )
    
    # Generate report
    report = evaluator.create_comparison_report(pretrained_metrics, finetuned_metrics)
    print(report)
    evaluator.save_report(report)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate ASR models")
    parser.add_argument("--json_file", type=str, required=True, help="JSON with transcriptions")
    parser.add_argument("--audio_dir", type=str, required=True, help="Audio directory")
    parser.add_argument("--pretrained", type=str, default="openai/whisper-small")
    parser.add_argument("--finetuned", type=str, help="Fine-tuned model path")
    parser.add_argument("--output_dir", type=str, default="outputs")
    
    args = parser.parse_args()
    
    quick_eval(
        json_file=args.json_file,
        audio_dir=args.audio_dir,
        pretrained_model=args.pretrained,
        finetuned_model=args.finetuned
    )
