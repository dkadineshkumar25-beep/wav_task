from datasets import load_dataset, Audio
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments

dataset = load_dataset("json", data_files="data/processed/dataset.json")

dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))

processor = WhisperProcessor.from_pretrained("openai/whisper-small")
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")

def prepare(batch):
    audio = batch["audio"]

    inputs = processor(
        audio["array"],
        sampling_rate=16000,
        return_tensors="pt"
    )

    with processor.as_target_processor():
        labels = processor(batch["text"], return_tensors="pt").input_ids

    batch["input_features"] = inputs.input_features[0]
    batch["labels"] = labels[0]
    return batch

dataset = dataset.map(prepare)

args = Seq2SeqTrainingArguments(
    output_dir="outputs/model",
    per_device_train_batch_size=4,
    learning_rate=1e-5,
    num_train_epochs=3,
    logging_steps=50,
    save_steps=500
)

trainer = Seq2SeqTrainer(
    model=model,
    args=args,
    train_dataset=dataset["train"]
)

trainer.train()