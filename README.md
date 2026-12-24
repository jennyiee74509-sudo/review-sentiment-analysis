# Customer review sentiment analysis

This Flask app classifies English fashion reviews as Negative, Neutral or Positive. It uses a TF-IDF vectorizer with unigrams and bigrams and a logistic regression classifier with balanced class weights.

## Run the web app

Use Python 3.13 in a virtual environment. From the repository root, run

```bash
python -m pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000/ and enter a review or choose an example. Click **Predict sentiment**. The app loads model.pkl and vectorizer.pkl from the project root and renders templates/index.html. It does not need the training CSV. Only load trusted model files.

## Reproduce the analysis in Colab

The training notebook is included in the coursework submission. Download [Women's E-Commerce Clothing Reviews](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews) by nicapotato (Kaggle, CC0). Rename the extracted CSV to reviews.csv, upload it in Colab's Files panel, and run the notebook from top to bottom. Enter an English review at the interactive prompt. The notebook uses pandas, NumPy, Matplotlib, seaborn, scikit-learn and joblib. Keep both exported .pkl files from the same run.

## Evaluation

Ratings serve as approximate sentiment labels. One or two stars indicate Negative, three Neutral and four or five Positive. The training, validation and test sets contain distinct products. On 4,440 held-out reviews the model achieved 81.9% accuracy, 0.638 macro F1 and 56.9% negative recall. Mixed reviews may be misclassified. Keep human review in the complaint process.

## Render

Connect the GitHub repository to a Python Web Service. Set PYTHON_VERSION to 3.13.18 to match the training environment. Build with `pip install -r requirements.txt` and start with `gunicorn app:app`.

## References

- [scikit-learn TF-IDF](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
- [scikit-learn logistic regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [Flask on Render](https://render.com/docs/deploy-flask)

ChatGPT assisted with code, documentation and the web interface.
