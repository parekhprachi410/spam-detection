import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix

# LOAD DATASET
df = pd.read_csv("spam_detection_dataset.csv")

print(df.head())

# FEATURES + TARGET
X = df.drop("is_spam", axis=1)
y = df["is_spam"]

# TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# MODEL
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# TRAIN
model.fit(X_train, y_train)

# PREDICT
predictions = model.predict(X_test)

# METRICS
accuracy = accuracy_score(y_test,predictions)

print("\nAccuracy:",accuracy)

print("\nClassification Report:")
print(classification_report(y_test,predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test,predictions))

# SAVE MODEL
joblib.dump(model,"spam_model.pkl")

print("\nModel saved successfully.")