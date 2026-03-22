import os
import json
import requests
import librosa
import soundfile as sf
from tqdm import tqdm

RAW_DIR = "data/raw"
PROC_DIR = "data/processed"

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PROC_DIR, exist_ok=True)

def download(url, path):
    try:
        r = requests.get(url, timeout=10)
        with open(path, "wb") as f:
            f.write(r.content)
    except:
        print("Download failed:", url)

def process_audio(in_path, out_path):
    y, sr = librosa.load(in_path, sr=16000, mono=True)
    sf.write(out_path, y, 16000)

def clean_text(text):
    return text.strip().replace("\n", " ")

def preprocess(metadata_path):
    with open(metadata_path) as f:
        data = json.load(f)

    dataset = []

    for item in tqdm(data):
        rid = item["recording_id"]

        audio_path = f"{RAW_DIR}/{rid}.wav"
        text_path = f"{RAW_DIR}/{rid}.json"

        download(item["rec_url_gcp"], audio_path)
        download(item["transcription_url"], text_path)

        try:
            with open(text_path) as f:
                txt = json.load(f)["text"]
        except:
            continue

        if len(txt.strip()) == 0:
            continue

        out_audio = f"{PROC_DIR}/{rid}.wav"
        process_audio(audio_path, out_audio)

        dataset.append({
            "audio": out_audio,
            "text": clean_text(txt)
        })

    with open(f"{PROC_DIR}/dataset.json", "w") as f:
        json.dump(dataset, f, indent=2)

if __name__ == "__main__":
    preprocess("data/raw/metadata.json")