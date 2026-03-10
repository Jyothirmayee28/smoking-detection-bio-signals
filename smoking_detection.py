import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

data = {
    "heart_rate": [72, 85, 90, 60, 88],
    "stress_level": [3, 8, 9, 2, 7],
    "smoker": [0, 1, 1, 0, 1]
}

df = pd.DataFrame(data)

X = df[["heart_rate", "stress_level"]]
y = df["smoker"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier()
model.fit(X_train, y_train)

print("Model trained successfully")
