from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load the trained model and TF-IDF vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    probabilities = None
    review = ""

    if request.method == "POST":

        # Receive customer review
        review = request.form.get("review", "").strip()

        if review:

            # Clean text
            clean_review = " ".join(review.lower().split())

            # Convert text into numerical features
            X = vectorizer.transform([clean_review])

            # Predict sentiment
            prediction = model.predict(X)[0]

            # Calculate prediction probabilities
            scores = model.predict_proba(X)[0]

            probabilities = {
                label: round(score * 100, 1)
                for label, score in zip(model.classes_, scores)
            }

    return render_template(
        "index.html",
        prediction=prediction,
        probabilities=probabilities,
        review=review
    )


if __name__ == "__main__":
    app.run()
