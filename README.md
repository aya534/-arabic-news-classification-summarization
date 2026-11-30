
# Arabic News Classification and Text Summarization

A university NLP project that combines Arabic text preprocessing, news classification, and extractive text summarization.

## Features

- Arabic text preprocessing and normalization.
- Arabic stopword removal and stemming using ISRIStemmer.
- TF-IDF text feature extraction.
- News classification using six machine learning algorithms:
  - Ridge Classifier
  - Random Forest
  - Logistic Regression
  - K-Nearest Neighbors
  - Decision Tree
  - Gaussian Naive Bayes
- Extractive text summarization using NLTK and word-frequency scoring.

## Project Structure

```text
Practical/
├── src/
│   ├── __init__.py
│   └── summarization.py
├── main.py
├── test_summarization.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository and install dependencies:

```bash
pip install -r requirements.txt
```

Download the required NLTK resources:

```python
import nltk

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
```

## Running the Summarization Test

```bash
python test_summarization.py
```

## Notes

- The datasets and trained model files are not included in this repository.
- The current main application expects the Arabic dataset at a local file path that must be configured before running it.
- This project represents the original university implementation, with ongoing improvements planned.

## Technologies

Python, NLTK, NumPy, Pandas, Scikit-learn.
