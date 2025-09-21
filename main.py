#random forest algorithim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sb

data = pd.read_csv("college_student_placement_dataset.csv")

print(data.head())
print(data.info())

from sklearn.preprocessing import LabelEncoder

label_encoder = LabelEncoder()

data["College_ID"] = label_encoder.fit_transform(data["College_ID"])
data["Internship_Experience"] = label_encoder.fit_transform(data["Internship_Experience"])
data["Placement"] = label_encoder.fit_transform(data["Placement"])

X = data[["College_ID", "IQ", "Prev_Sem_Result", "CGPA", "Academic_Performance", 
          "Internship_Experience", "Extra_Curricular_Score", "Communication_Skills", 
          "Projects_Completed"]]
y = data["Placement"]

from sklearn.model_selection import train_test_split

X_test,X_train,y_test,y_train = train_test_split(X,y,test_size=0.2,random_state=2)

from sklearn.ensemble import RandomForestClassifier
classifier = RandomForestClassifier(n_estimators=100)
classifier.fit(X_train,y_train)

y_pred = classifier.predict(X_test)

from sklearn.metrics import confusion_matrix, accuracy_score

acc = accuracy_score(y_test,y_pred)
print(acc*100)

matrix = confusion_matrix(y_test,y_pred)

sb.heatmap(matrix,annot=True,fmt="d")
plt.title("Confusion_matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# Feature Importance
importances = classifier.feature_importances_
features = X.columns

plt.figure(figsize=(10,6))
plt.barh(features, importances)
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.title("Feature Importance in Placement Prediction")
plt.show()
