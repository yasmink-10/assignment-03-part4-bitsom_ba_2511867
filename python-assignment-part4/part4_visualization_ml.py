# Task 1 — Data Exploration with Pandas
import pandas as pd
df = pd.read_csv(r"C:\Users\yasmi\OneDrive\Documents\assignment-03-bitsom_ba_2511867\python-assignment-part4\students.csv")
# 1.
print("First 5 rows:")
print(df.head())
# 2.
print("\nShape of dataset:")
print(df.shape)
# 3.
print("\nSummary statistics:")
print(df.describe())
# 4.
print("\nPass/Fail count:")
print(df['passed'].value_counts())
# 5.
subjects = ['math', 'science', 'english', 'history', 'pe']
print("\nAverage scores for PASS students:")
print(df[df['passed'] == 1]
[subjects].mean())
print("\nAverage scores for FAIL students:")
print(df[df['passed'] == 0]
[subjects].mean())
# 6. 
df['average'] = df[subjects].mean(axis=1)
top_student = df.loc[df['average'].idxmax()]
print("\nStudent with highest average:")
print(top_student['name'], "with average:", top_student['average'])

#Task 2 — Data Visualization with Matplotlib
subject_cols = ['math', 'science', 'english', 'history', 'pe']
import matplotlib.pyplot as plt
df['avg_score'] = df[subject_cols].mean(axis=1)
# 1. 
avg_scores = df[subject_cols].mean()
plt.figure()
plt.bar(subject_cols, avg_scores)
plt.title("Average score as per subject")
plt.xlabel("Subjects")
plt.ylabel("Average Score")
plt.savefig("plot1_bar.png")
plt.show()

# 2.
plt.figure()
plt.hist(df['math'], bins=5)
mean_math = df['math'].mean()
plt.axvline(mean_math, linestyle='dashed')
plt.title("Distribution of Math Scores")
plt.xlabel("Math Score")
plt.ylabel("Frequency")
plt.savefig("plot2_hist.png")
plt.show()

# 3. 
plt.figure()
pass_students = df[df['passed'] == 1]
fail_students = df[df['passed'] == 0]
plt.scatter(pass_students['study_hours_per_day'], pass_students['avg_score'], label = "Pass")
plt.scatter(fail_students['study_hours_per_day'], fail_students['avg_score'], label = "Fail")
plt.title("Study Hours vs Average Score")
plt.xlabel("Study Hours per Day")
plt.ylabel("Average Score")
plt.legend()
plt.savefig("plot3_scatter.png")
plt.show()

# 4.
pass_attendance = df[df['passed'] == 1]['attendance_pct']
fail_attendance = df[df['passed'] == 0]['attendance_pct']
plt.figure()
plt.boxplot([pass_attendance, fail_attendance], labels=['Pass', 'Fail'])
plt.title("Attendance Distribution for Passing vs Failing students")
plt.ylabel("Attendance in %")
plt.savefig("plot4_box.png")
plt.show()

# 5. 
plt.figure()
plt.plot(df['name'], df['math'], marker='o', label='Math')
plt.plot(df['name'], df['science'], marker='x', label='Science')
plt.title("Math vs Science Scores")
plt.xlabel("Student Name")
plt.ylabel("Score")
plt.xticks(rotation=45)
plt.legend()
plt.savefig("plot5_line.png")
plt.show()

#Task 3 — Data Visualization with Seaborn

# 1.
import seaborn as sns
plt.figure(figsize=(10,5))
# Plot for Math
ax1 = plt.subplot(1, 2, 1)
sns.barplot(data=df, x='passed', y='math', ax=ax1)
ax1.set_title("Average Math Score (Pass vs Fail)")
ax1.set_xlabel("Passed (0=Fail, 1=Pass)")
ax1.set_ylabel("Math Score")
#Plot for Science
ax2 = plt.subplot(1, 2, 2)
sns.barplot(data=df, x='passed', y='science', ax=ax2)
ax2.set_title("Average Science Score (Pass vs Fail)")
ax2.set_xlabel("Passed (0=Fail, 1=Pass)")
ax2.set_ylabel("Science Score")
plt.tight_layout()
plt.savefig("plot6_seaborn.png")
plt.show()

# 2.
plt.figure()
# Passed group
sns.regplot(
    data=df[df['passed'] == 1],
    x='attendance_pct',
    y='avg_score',
    label='Pass'
)
# Failed group
sns.regplot(
    data=df[df['passed'] == 0],
    x='attendance_pct',
    y='avg_score',
    label='Fail'
)
plt.title("Attendance vs Average Score")
plt.xlabel("Attendance in %")
plt.ylabel("Average Score")
plt.legend()
plt.savefig("plot7_seaborn.png")
plt.show()
# Seaborn is easy to use for statistical plots.
# Seaborn gives quick and clear visualization.

# Task 4 — Machine Learning with scikit-learn
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Step 1.
df = pd.read_csv(r"C:\Users\yasmi\OneDrive\Documents\assignment-03-bitsom_ba_2511867\python-assignment-part4\students.csv")

# Separating Features and target
features = ['math', 'science', 'english', 'history', 'pe', 'attendance_pct', 'study_hours_per_day']
X = df[features]
y = df['passed']

# Spilting Train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale feature using standardscaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 2.
model = LogisticRegression()
model.fit(X_train_scaled, y_train)

# Training accuracy
train_acc = model.score(X_train_scaled, y_train)
print("Training Accuracy:", train_acc)

# Test prediction
y_pred = model.predict(X_test_scaled)

# Step 3.
test_acc = accuracy_score(y_test, y_pred)
print("Test Accuracy:", test_acc)

# Predictions with names
print("\nPredictions on test data:")
test_names = df.loc[X_test.index, 'name']

for name, actual, pred in zip(test_names, y_test, y_pred):
    result = "✅ Correct" if actual == pred else "❌ Wrong"
    print(f"{name} → Actual: {actual}, Predicted: {pred} → {result}")

# Step 4.
coefficients = model.coef_[0]

feature_importance = list(zip(features, coefficients))

# Sorting by absolute value
feature_importance.sort(key=lambda x: abs(x[1]), reverse=True)

print("\nFeature Importance:")
for feature, coef in feature_importance:
    print(f"{feature}: {coef:.4f}")

# Plot feature importance
features_sorted = [f[0] for f in feature_importance]
coeffs_sorted = [f[1] for f in feature_importance]

colors = ['green' if c > 0 else 'red' for c in coeffs_sorted]

plt.figure()
plt.barh(features_sorted, coeffs_sorted)
for i, v in enumerate(coeffs_sorted):
    plt.text(v, i, f"{v:.2f}")

plt.title("Feature Importance (Logistic Regression)")
plt.xlabel("Coefficient Value")
plt.ylabel("Features")

plt.savefig("plot8_feature_importance.png")
plt.show()

# Step 5
new_student = [[75, 70, 68, 65, 80, 82, 3.2]]

new_scaled = scaler.transform(new_student)

prediction = model.predict(new_scaled)[0]
probability = model.predict_proba(new_scaled)[0]

result = "Pass" if prediction == 1 else "Fail"

print("\nNew Student Prediction:")
print("Prediction:", result)
print("Probability (Fail, Pass):", probability)