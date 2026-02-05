import numpy as np
from sklearn.model_selection import train_test_split

from preprocessing.data_loader import load_data

from models_scratch.logistic_regression import LogisticRegressionScratch
from models_scratch.knn import KNN
from models_scratch.naive_bayes import NaiveBayes
from models_scratch.perceptron import Perceptron
from models_scratch.svm_linear import LinearSVM

from evaluation.metrics import accuracy, precision, recall, f1_score


def evaluate_model(name, y_true, y_pred):
    print(f"\n{name}")
    print("-" * len(name))
    print("Accuracy :", round(accuracy(y_true, y_pred), 4))
    print("Precision:", round(precision(y_true, y_pred), 4))
    print("Recall   :", round(recall(y_true, y_pred), 4))
    print("F1-score :", round(f1_score(y_true, y_pred), 4))


def main():
    # Load dataset
    X, y = load_data("data/breast_cancer_wisconsin_diagnostic.csv")

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ---------------- SCRATCH MODELS ----------------

    # Logistic Regression
    lr = LogisticRegressionScratch(lr=0.01, epochs=1000)
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)
    evaluate_model("Logistic Regression (Scratch)", y_test, y_pred_lr)

    # KNN
    knn = KNN(k=5)
    knn.fit(X_train, y_train)
    y_pred_knn = knn.predict(X_test)
    evaluate_model("KNN (Scratch)", y_test, y_pred_knn)

    # Naive Bayes
    nb = NaiveBayes()
    nb.fit(X_train, y_train)
    y_pred_nb = nb.predict(X_test)
    evaluate_model("Naive Bayes (Scratch)", y_test, y_pred_nb)

    # Perceptron
    perceptron = Perceptron(lr=0.01, epochs=1000)
    perceptron.fit(X_train, y_train)
    y_pred_p = perceptron.predict(X_test)
    evaluate_model("Perceptron (Scratch)", y_test, y_pred_p)

    # Linear SVM
    svm = LinearSVM(lr=0.001, lambda_param=0.01, epochs=1000)
    svm.fit(X_train, y_train)
    y_pred_svm = svm.predict(X_test)
    evaluate_model("Linear SVM (Scratch)", y_test, y_pred_svm)


if __name__ == "__main__":
    main()
