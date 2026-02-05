import numpy as np


class NaiveBayes:
    def __init__(self):
        self.classes = None
        self.mean = {}
        self.var = {}
        self.priors = {}

    def fit(self, X, y):
        self.classes = np.unique(y)

        for c in self.classes:
            X_c = X[y == c]
            self.mean[c] = X_c.mean(axis=0)
            self.var[c] = X_c.var(axis=0)
            self.priors[c] = X_c.shape[0] / X.shape[0]

    def _gaussian_pdf(self, class_label, x):
        mean = self.mean[class_label]
        var = self.var[class_label]

        numerator = np.exp(- (x - mean) ** 2 / (2 * var))
        denominator = np.sqrt(2 * np.pi * var)

        return numerator / denominator

    def predict(self, X):
        predictions = []

        for x in X:
            posteriors = []

            for c in self.classes:
                prior = np.log(self.priors[c])
                conditional = np.sum(np.log(self._gaussian_pdf(c, x)))
                posteriors.append(prior + conditional)

            predictions.append(self.classes[np.argmax(posteriors)])

        return np.array(predictions)
