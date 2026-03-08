#-------------------------------------------------------------------------
# AUTHOR: your name
# FILENAME: title of the source file
# SPECIFICATION: description of the program
# FOR: CS 4210- Assignment #2
# TIME SPENT: how long it took you to complete the assignment
#-----------------------------------------------------------*/

#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

#Importing some Python libraries
from sklearn.naive_bayes import GaussianNB
import pandas as pd
import os

dbTraining = []
dbTest = []

# ensure correct paths based on script location
script_dir = os.path.dirname(os.path.abspath(__file__))

#Reading the training data using Pandas
df = pd.read_csv(os.path.join(script_dir, 'weather_training.csv'))
for _, row in df.iterrows():
    dbTraining.append(row.tolist())

#Transform the original training features to numbers and add them to the 4D array X.
#For instance Sunny = 1, Overcast = 2, Rain = 3, X = [[3, 1, 1, 2], [1, 3, 2, 2], ...]]
#--> add your Python code here
outlook_map = {'Sunny':1, 'Overcast':2, 'Rain':3}
temp_map = {'Hot':1, 'Mild':2, 'Cool':3}
humidity_map = {'High':1, 'Normal':2}
wind_map = {'Weak':1, 'Strong':2}

X = []
Y = []
for row in dbTraining:
    # row format: Day,Outlook,Temperature,Humidity,Wind,PlayTennis
    X.append([outlook_map[row[1]], temp_map[row[2]], humidity_map[row[3]], wind_map[row[4]]])

#Transform the original training classes to numbers and add them to the vector Y.
#For instance Yes = 1, No = 2, so Y = [1, 1, 2, 2, ...]
#--> add your Python code here
for row in dbTraining:
    Y.append(1 if row[5] == 'Yes' else 2)

#Fitting the naive bayes to the data using smoothing
#--> add your Python code here
clf = GaussianNB()
clf.fit(X, Y)

#Reading the test data using Pandas
df = pd.read_csv(os.path.join(script_dir, 'weather_test.csv'))
for _, row in df.iterrows():
    dbTest.append(row.tolist())

#Printing the header os the solution
#--> add your Python code here
print("Day	Outlook	Temp	Humidity	Wind	Prediction")

#Use your test samples to make probabilistic predictions. For instance: clf.predict_proba([[3, 1, 2, 1]])[0]
#--> add your Python code here
for row in dbTest:
    # convert features
    features = [outlook_map[row[1]], temp_map[row[2]], humidity_map[row[3]], wind_map[row[4]]]
    probs = clf.predict_proba([features])[0]
    # prob for class 1 (Yes) and class 2 (No); classifier returns in order of classes_ attribute
    # we know classes_ should be [1,2]
    prob_yes = probs[list(clf.classes_).index(1)]
    prob_no = probs[list(clf.classes_).index(2)]
    predicted = 'Yes' if prob_yes >= prob_no else 'No'
    confidence = max(prob_yes, prob_no)
    if confidence >= 0.75:
        print(f"{row[0]}	{row[1]}	{row[2]}	{row[3]}	{row[4]}	{predicted} ({confidence:.2f})")


