import pandas as pd
import matplotlib.pyplot as plt
import numpy as np 
import seaborn as sb
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

data = pd.read_csv("student_data.csv")

X = data[["hours", "attendance", "sleep"]]

y = data["performance"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = DecisionTreeClassifier()

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy * 100, "%")

hours = int(input("Enter study hours: "))
attendance = int(input("Enter attendance percentage: "))
sleep = int(input("Enter sleep hours: "))

new_student = pd.DataFrame({
    "hours": [hours],
    "attendance": [attendance],
    "sleep": [sleep]
})

result = model.predict(new_student)

print("Predicted Performance:", result[0])

performance_map = {
    "Poor": 1,
    "Average": 2,
    "Good": 3,
    "Excellent": 4
}

performance_values = data["performance"].map(performance_map)
performance_map = {
    "Poor": 1,
    "Average": 2,
    "Good": 3,
    "Excellent": 4
}

performance_values = data["performance"].map(performance_map)

plt.scatter(data["hours"], performance_values)

plt.yticks([1, 2, 3, 4],
           ["Poor", "Average", "Good", "Excellent"])

plt.xlabel("Study Hours")
plt.ylabel("Performance")

plt.title("Student Performance Prediction")

plt.grid(True)

plt.show()
from mpl_toolkits.mplot3d import Axes3D

performance_map = {
    "Poor": 1,
    "Average": 2,
    "Good": 3,
    "Excellent": 4
}

performance_values = data["performance"].map(performance_map)

fig = plt.figure()

ax = fig.add_subplot(111, projection='3d')

ax.scatter(
    data["hours"],
    data["attendance"],
    performance_values
)

ax.set_xlabel("Study Hours")
ax.set_ylabel("Attendance")
ax.set_zlabel("Performance")

ax.set_zticks([1, 2, 3, 4])
ax.set_zticklabels(["Poor", "Average", "Good", "Excellent"])

plt.title("Student Performance Prediction")

plt.show()