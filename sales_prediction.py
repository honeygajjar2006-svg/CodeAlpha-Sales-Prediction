import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

# Load Dataset
df = pd.read_csv("Advertising.csv")

print("\nFIRST 5 RECORDS:\n")
print(df.head())

print("\nDATASET SHAPE:")
print(df.shape)

print("\nDATASET INFORMATION:")
print(df.info())

print("\nNULL VALUES:")
print(df.isnull().sum())

print("\nSTATISTICAL SUMMARY:")
print(df.describe())

# Correlation Heatmap
plt.figure(figsize=(8,6))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.show()

# Pairplot
sns.pairplot(df)

plt.show()

# Features
X = df[['TV', 'Radio', 'Newspaper']]

# Target
y = df['Sales']

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train Model
model = LinearRegression()

model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluation
print("\nR2 SCORE:")
print(r2_score(y_test, y_pred))

print("\nMEAN ABSOLUTE ERROR:")
print(mean_absolute_error(y_test, y_pred))

print("\nMEAN SQUARED ERROR:")
print(mean_squared_error(y_test, y_pred))

# Actual vs Predicted
plt.figure(figsize=(8,6))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")

plt.title("Actual vs Predicted Sales")

plt.show()

print("\nPROJECT COMPLETED SUCCESSFULLY")