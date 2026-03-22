import json
from datasets import load_dataset, Audio
from transformers import pipeline
from jiwer import wer
from tqdm import tqdm
import os

OUTPUT_DIR = "outputs"
os.makedirs(f"{OUTPUT_DIR}/predictions", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/metrics", exist_ok=True)

def evaluate_fleurs(model_name="openai/whisper-small"):
    dataset = load_dataset("google/fleurs", "hi_in", split="test")
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))

    asr = pipeline("automatic-speech-recognition", model=model_name)

    refs, preds = [], []

    for item in tqdm(dataset):
        audio = item["audio"]["array"]
        ref = item["transcription"]

        pred = asr(audio)["text"]

        refs.append(ref)
        preds.append(pred)

    score = wer(refs, preds)

    with open(f"{OUTPUT_DIR}/predictions/fleurs_refs.json", "w") as f:
        json.dump(refs, f)

    with open(f"{OUTPUT_DIR}/predictions/fleurs_preds.json", "w") as f:
        json.dump(preds, f)

    with open(f"{OUTPUT_DIR}/metrics/fleurs_wer.txt", "w") as f:
        f.write(str(score))

    print("FLEURS WER:", score)


if __name__ == "__main__":
    evaluate_fleurs()