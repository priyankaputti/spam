import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
df = pd.DataFrame({
    "Calls": [1, 1, 0, 0],  
    "Call_Label": [1, 1, 0, 0]  
})
x = df[["Calls"]]
y = df["Call_Label"]
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2,
)
model = DecisionTreeClassifier()
model.fit(x_train, y_train)
prediction = model.predict([[1]])
print("Prediction:", "Spam" if prediction[0] == 1 else "Not Spam")
