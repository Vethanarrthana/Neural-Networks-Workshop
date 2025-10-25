import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# --- Step 1: Data ---
data = {
    'review': [
        'I loved the movie, it was fantastic!',
        'What a great film, I will watch it again.',
        'An amazing experience, truly a masterpiece.',
        'I enjoyed the movie, it was wonderful and touching.',
        'The acting was superb, really loved it.',
        'Such a beautiful and heartwarming film!',
        'I hated the movie, it was terrible.',
        'What a boring film, I will not watch it again.',
        'A dreadful experience, truly a disaster.',
        'The plot was bad and the acting was awful.'
    ],
    'sentiment': [
        'positive', 'positive', 'positive', 
        'positive', 'positive', 'positive', 
        'negative', 'negative', 'negative', 'negative'
    ]
}

df = pd.DataFrame(data)

# --- Step 2: Text preprocessing ---
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df['review']).toarray()
le = LabelEncoder()
y = le.fit_transform(df['sentiment'])

# --- Step 3: Split dataset ---
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Step 4: Build model ---
model = Sequential([
    Dense(10, input_dim=X.shape[1], activation='relu'),
    Dense(6, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

# --- Step 5: Train model ---
model.fit(x_train, y_train, epochs=150, batch_size=2, verbose=0)

# --- Step 6: Evaluate ---
loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
print(f'Test Accuracy: {accuracy*100:.2f}%')

# --- Step 7: Predict sample ---
sample_reviews = ['I really enjoyed the movie, it was wonderful!']
sample_X = vectorizer.transform(sample_reviews).toarray()
predictions = model.predict(sample_X)

print("\n--- Sample Review Prediction ---")
print("Predicted Sentiment:", 'positive' if predictions[0][0] > 0.5 else 'negative')