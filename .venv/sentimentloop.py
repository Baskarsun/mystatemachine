from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch

# The model's repository on Hugging Face
model_name = "cardiffnlp/twitter-roberta-base-sentiment"

# Load the tokenizer and the correct model for sequence classification
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)
text = "This is Not a great day!"
inputs = tokenizer(text, return_tensors="pt") # 'pt' for PyTorch tensors

# Pass the inputs through the correct model
outputs = model(**inputs)

# The output now contains 'logits' which are the raw sentiment scores
print(outputs)
# Assuming you've run the corrected code above
scores = torch.nn.functional.softmax(outputs.logits, dim=-1)

# Get the predicted class index
predicted_class_id = scores.argmax().item()

# Get the corresponding label using the model's configuration
sentiment_label = model.config.id2label[predicted_class_id]
print(f"The sentiment is: {sentiment_label}")
print(f"Scores: Negative={scores[0][0].item():.4f}, Neutral={scores[0][1].item():.4f}, Positive={scores[0][2].item():.4f}")