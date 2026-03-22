"""
JSON to Reference Converter
Converts segment-level JSON transcriptions to reference text for WER calculation
"""

import json
import os
from typing import List, Dict, Union
from pathlib import Path


def merge_segments(json_data: Union[str, List[Dict], Dict]) -> str:
    """
    Convert JSON segments to single reference text
    
    Supports multiple formats:
    1. List of dicts: [{"text": "अब"}, {"text": "काफी"}]
    2. Single JSON string: '{"text": "अब"}'
    3. Dict with "segments" key: {"segments": [{"text": "अब"}]}
    
    Returns:
        Single merged text: "अब काफी"
    """
    # Parse if string
    if isinstance(json_data, str):
        try:
            json_data = json.loads(json_data)
        except json.JSONDecodeError:
            return json_data
    
    # Handle list of segments
    if isinstance(json_data, list):
        texts = [seg.get("text", "") for seg in json_data]
        full_text = " ".join(texts).strip()
        return full_text
    
    # Handle dict with segments key
    if isinstance(json_data, dict):
        if "segments" in json_data:
            texts = [seg.get("text", "") for seg in json_data["segments"]]
            full_text = " ".join(texts).strip()
            return full_text
        elif "text" in json_data:
            return json_data["text"].strip()
    
    return ""


def convert_json_to_references(json_file: str, output_file: str = None) -> List[str]:
    """
    Load JSON and convert all segments to references
    
    Args:
        json_file: Path to JSON file
        output_file: Optional output file to save references
    
    Returns:
        List of reference texts
    """
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Handle single item
    if isinstance(data, dict) and "segments" in data:
        references = [merge_segments(data)]
    # Handle multiple items
    elif isinstance(data, list):
        references = [merge_segments(item) for item in data]
    else:
        references = [merge_segments(data)]
    
    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(references, f, ensure_ascii=False, indent=2)
        print(f"✅ Saved {len(references)} references to {output_file}")
    
    return references


def create_dataset_json(
    transcriptions: Dict[str, Union[str, List[Dict]]],
    audio_paths: Dict[str, str],
    output_file: str = "data/dataset.json"
) -> str:
    """
    Create dataset JSON with merged references and audio paths
    
    Args:
        transcriptions: Dict mapping audio_id to JSON segments
        audio_paths: Dict mapping audio_id to audio file path
        output_file: Output file path
    
    Returns:
        Path to created JSON file
    """
    dataset = []
    
    for audio_id in transcriptions:
        ref = merge_segments(transcriptions[audio_id])
        audio_path = audio_paths.get(audio_id, "")
        
        dataset.append({
            "id": audio_id,
            "reference": ref,
            "audio_path": audio_path
        })
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)
    
    print(f"✅ Created dataset with {len(dataset)} items at {output_file}")
    return output_file


def batch_process_jsons(input_dir: str, output_dir: str = "outputs/references"):
    """
    Process all JSON files in a directory
    
    Args:
        input_dir: Directory containing JSON files
        output_dir: Output directory for converted references
    """
    os.makedirs(output_dir, exist_ok=True)
    all_references = []
    
    for json_file in Path(input_dir).glob("*.json"):
        print(f"Processing {json_file.name}...")
        refs = convert_json_to_references(str(json_file))
        all_references.extend(refs)
    
    output_file = os.path.join(output_dir, "all_references.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_references, f, ensure_ascii=False, indent=2)
    
    print(f"\n✅ Processed {len(all_references)} total references -> {output_file}")
    return all_references


# Example usage
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Convert JSON segments to reference text")
    parser.add_argument("--json_file", type=str, help="Single JSON file to convert")
    parser.add_argument("--input_dir", type=str, help="Directory of JSON files to batch process")
    parser.add_argument("--output_file", type=str, help="Output file for references")
    
    args = parser.parse_args()
    
    if args.json_file:
        refs = convert_json_to_references(args.json_file, args.output_file)
        print(f"\n📄 Example references:")
        for i, ref in enumerate(refs[:2]):
            print(f"  {i+1}. {ref[:100]}...")
    
    elif args.input_dir:
        batch_process_jsons(args.input_dir)
