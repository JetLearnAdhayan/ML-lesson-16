#random forest algorithim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sb

data = pd.read_csv(r"C:\Users\Adhay\OneDrive\Desktop\Python\Machine Learning (3)\Lesson 16\college_student_placement_dataset.csv")

print(data.head())
print(data.info())

from sklearn.preprocessing import LabelEncoder

LabelEncoder = LabelEncoder()

data["Internship_Experience"] = LabelEncoder.fit_transform(data["Internship_Experience"])
data["Placement"] = LabelEncoder.fit_transform(data["Placement"])


X = data[["IQ","Prev_Sem_Result","CGPA","Academic_Performance","Internship_Experience","Extra_Curricular_Score","Communication_Skills","Projects_Completed"]]
y = data["Placement"]

from sklearn.model_selection import train_test_split

