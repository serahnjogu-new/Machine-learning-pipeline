
# 🎵 Spotify Genre Classification

Machine learning project that predicts music genres using Spotify audio features.

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)

## 🎯 Overview

Classifies songs into 6 genres (EDM, Latin, Pop, R&B, Rap, Rock) using Random Forest based on audio features like danceability, energy, and tempo.

**Results:** 63.45% accuracy on 32,828 songs

## 📊 Dataset Features

12 audio features from Spotify:
- `danceability`, `energy`, `key`, `loudness`, `mode`
- `speechiness`, `acousticness`, `instrumentalness`
- `liveness`, `valence`, `tempo`, `duration_ms`

## 🚀 Quick Start

### Installation
```bash
git clone https://github.com/serahnjogu-new/spotify-genre-classification.git
cd spotify-genre-classification
pip install -r requirements.txt
```

### Make Predictions
```python
import joblib
import pandas as pd

# Load model
model = joblib.load('models/spotify_genre_classifier_final.pkl')
scaler = joblib.load('models/scaler_final.pkl')
le = joblib.load('models/label_encoder_final.pkl')

# Predict
new_song = [[0.8, 0.9, 5, -4.5, 1, 0.04, 0.01, 0.0, 0.12, 0.7, 128, 200000]]
prediction = model.predict(scaler.transform(new_song))
print(f"Genre: {le.inverse_transform(prediction)[0]}")
```

## 📈 Model Performance

| Genre | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| Latin | 0.73 | 0.69 | 0.71 |
| Rap | 0.69 | 0.73 | 0.71 |
| EDM | 0.68 | 0.62 | 0.65 |
| R&B | 0.62 | 0.60 | 0.61 |
| Rock | 0.60 | 0.58 | 0.59 |
| Pop | 0.55 | 0.63 | 0.59 |

**Top Features:** Danceability (14.6%), Energy (13.3%), Loudness (12.1%)

## 📁 Project Structure
```
├── data/                  # Dataset files
├── models/                # Trained models
├── notebooks/             # Jupyter notebooks
├── src/                   # Source code
├── requirements.txt
└── README.md
```

## 🛠️ Tech Stack

- Python 3.8+
- scikit-learn
- pandas, numpy
- matplotlib, seaborn

## 👤 Author

**Serah Njogu**
- GitHub: [@serahnjogu-new](https://github.com/serahnjogu-new)

## 🙏 Acknowledgments

Dataset from Kaggle | Powered by Spotify API

---

⭐ Star this repo if you find it helpful!
