from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch

# 1. Set the model name
model_name = "cardiffnlp/twitter-roberta-base-emotion"

# 2. Load the tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

# 3. Prepare the input text
text = "I am so happy and excited for the party tonight!"
inputs = tokenizer(text, return_tensors="pt")

# 4. Get the model's predictions
with torch.no_grad(): # Use no_grad for inference to save memory and computations
    outputs = model(**inputs)

# 5. Process the output
scores = torch.nn.functional.softmax(outputs.logits, dim=-1)
predicted_class_id = scores.argmax().item()
predicted_label = model.config.id2label[predicted_class_id]

# Print the results
print(f"Predicted Emotion: {predicted_label}")
print("--- All Scores ---")
for i, label in model.config.id2label.items():
    print(f"{label.capitalize()}: {scores[0][i].item():.4f}")