import torch
import torch.optim as optim
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from implicit.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix
import warnings
import gradio as gr

warnings.filterwarnings('ignore')

# ------------------- Step 1: Preprocessing -------------------
def preprocess_data(file_path):
    df = pd.read_csv(file_path, nrows=100)
    df['reviewText'] = df['reviewText'].fillna('')
    user_encoder = LabelEncoder()
    item_encoder = LabelEncoder()
    df['user_id'] = user_encoder.fit_transform(df['reviewerID'])
    df['item_id'] = item_encoder.fit_transform(df['asin'])
    def map_to_sentiment(rating):
        if rating <= 2:
            return 0  # Negative
        elif rating == 3:
            return 1  # Neutral
        else:
            return 2  # Positive
    df['sentiment_label'] = df['overall'].apply(map_to_sentiment)
    df['rating'] = df['overall']
    return df, user_encoder, item_encoder

# ------------------- Step 2: Custom Dataset for DistilBERT -------------------
class ReviewDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

# ------------------- Step 3: Fine-tune DistilBERT -------------------
def fine_tune_bert(df, num_epochs=3, batch_size=16):
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=3)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    model.to(device)

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        df['reviewText'], df['sentiment_label'], test_size=0.2, random_state=42
    )

    train_dataset = ReviewDataset(train_texts.tolist(), train_labels.tolist(), tokenizer)
    val_dataset = ReviewDataset(val_texts.tolist(), val_labels.tolist(), tokenizer)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, pin_memory=True)

    optimizer = optim.AdamW(model.parameters(), lr=2e-5)

    model.train()
    for epoch in range(num_epochs):
        total_loss = 0
        for batch in train_loader:
            input_ids = batch['input_ids'].to(device, non_blocking=True)
            attention_mask = batch['attention_mask'].to(device, non_blocking=True)
            labels = batch['labels'].to(device, non_blocking=True)

            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            total_loss += loss.item()

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

        print(f"Epoch {epoch+1}/{num_epochs}, Average Loss: {total_loss/len(train_loader):.4f}")

    model.eval()
    total_correct = 0
    total_samples = 0
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch['input_ids'].to(device, non_blocking=True)
            attention_mask = batch['attention_mask'].to(device, non_blocking=True)
            labels = batch['labels'].to(device, non_blocking=True)

            outputs = model(input_ids, attention_mask=attention_mask)
            predictions = torch.argmax(outputs.logits, dim=1)
            total_correct += (predictions == labels).sum().item()
            total_samples += labels.size(0)

    print(f"Validation Accuracy: {total_correct/total_samples:.4f}")

    return model, tokenizer

# ------------------- Step 4: Sentiment Analysis with Fine-tuned DistilBERT -------------------
def sentiment_analysis_bert(df, model, tokenizer, batch_size=32):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    model.to(device)
    model.eval()

    sentiment_map = {0: 'negative', 1: 'neutral', 2: 'positive'}
    sentiments = []

    for i in range(0, len(df), batch_size):
        batch_texts = df['reviewText'].iloc[i:i+batch_size].tolist()
        inputs = tokenizer(batch_texts, return_tensors='pt', truncation=True, padding=True, max_length=512)
        inputs = {key: val.to(device, non_blocking=True) for key, val in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            batch_sentiments = torch.argmax(logits, dim=1).cpu().numpy()
            sentiments.extend([sentiment_map[s] for s in batch_sentiments])

    df['sentiment'] = sentiments
    return df

# ------------------- Step 5: Collaborative Filtering with Implicit -------------------
def collaborative_filtering(df):
    user_item_matrix = df.pivot_table(index='user_id', columns='item_id', values='rating', fill_value=0)
    user_item_sparse = csr_matrix(user_item_matrix.values.astype(np.float64))
    user_item_sparse.indices = user_item_sparse.indices.astype(np.int32)
    user_item_sparse.indptr = user_item_sparse.indptr.astype(np.int32)

    als_model = AlternatingLeastSquares(factors=50, regularization=0.1, iterations=5, random_state=42)

    als_model.fit(user_item_sparse)
    print("ALS model fitted successfully.")

    def compute_rmse(model, df_non_zero):
        predictions, actuals = [], df_non_zero['rating'].values
        mean_rating = df_non_zero['rating'].mean()
        for _, row in df_non_zero.iterrows():
            user, item = int(row['user_id']), int(row['item_id'])
            try:
                pred = np.dot(model.user_factors[user], model.item_factors[item])
            except:
                pred = mean_rating
            predictions.append(pred)
        return np.sqrt(((np.array(predictions)-actuals)**2).mean())

    df_non_zero = df[df['rating'] > 0]
    print(f"ALS RMSE: {compute_rmse(als_model, df_non_zero):.4f}")

    return als_model, None, None, user_item_matrix

# ------------------- Step 6: Hybrid Recommendation System -------------------
def hybrid_recommendation(df, user_id, user_encoder, item_encoder, als_model, user_based_model, item_based_model, user_item_matrix, top_n=5):
    try:
        encoded_user_id = user_encoder.transform([user_id])[0]
    except:
        return f"User {user_id} not found in the dataset."

    sentiment_scores = {'positive': 1.0, 'neutral': 0.0, 'negative': -1.0}
    df['sentiment_score'] = df['sentiment'].map(sentiment_scores)

    all_items = df['item_id'].unique()
    hybrid_scores = []
    mean_rating = df['rating'].mean()
    for item_id in all_items:
        try:
            als_pred = np.dot(als_model.user_factors[encoded_user_id], als_model.item_factors[item_id])
        except:
            als_pred = mean_rating
        item_sentiment = df[df['item_id'] == item_id]['sentiment_score'].mean()
        hybrid_scores.append((item_id, 0.7 * als_pred + 0.3 * item_sentiment))

    hybrid_scores.sort(key=lambda x: x[1], reverse=True)
    top_items = hybrid_scores[:top_n]
    return [item_encoder.inverse_transform([iid])[0] for iid, _ in top_items]

# ------------------- Main Execution -------------------
def main(file_path, top_n=5):
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    df, user_encoder, item_encoder = preprocess_data(file_path)
    model, tokenizer = fine_tune_bert(df)
    df = sentiment_analysis_bert(df, model, tokenizer)
    als_model, _, _, user_item_matrix = collaborative_filtering(df)

    # Gradio Interface
    user_list = sorted(df['reviewerID'].unique().tolist())
    def gradio_recommend(user_id):
        return hybrid_recommendation(df, user_id, user_encoder, item_encoder, als_model, None, None, user_item_matrix, top_n)

    iface = gr.Interface(
        fn=gradio_recommend,
        inputs=gr.Dropdown(user_list, label="Select User ID"),
        outputs=gr.List(label="Top Recommendations (ASIN)"),
        title="Hybrid Music Instruments Recommender",
        description="Select a user from the dropdown to get top-5 instrument recommendations."
    )
    iface.launch(server_name='0.0.0.0', share=False)

if __name__ == "__main__":
    main('Musical_instruments_reviews.csv', top_n=5)
