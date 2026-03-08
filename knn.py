#-------------------------------------------------------------------------
# AUTHOR: Michael Kaitel
# FILENAME: knn.py
# SPECIFICATION: Implement KNN classifier for email classification
# FOR: CS 4210- Assignment #2
# TIME SPENT: how long it took you to complete the assignment
#-----------------------------------------------------------*/
#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

#Importing some Python libraries
from sklearn.neighbors import KNeighborsClassifier
import pandas as pd
import os

# ensure correct path
script_dir = os.path.dirname(os.path.abspath(__file__))

#Reading the data in a csv file using pandas
db = []
df = pd.read_csv(os.path.join(script_dir, 'email_classification.csv'))
for _, row in df.iterrows():
    db.append(row.tolist())

#Loop your data to allow each instance to be your test set
error_count = 0
for idx in range(len(db)):
    i = db[idx]

    #Add the training features to the 20D array X removing the instance that will be used for testing in this iteration.
    #For instance, X = [[1, 2, 3, 4, 5, ..., 20]].
    #Convert each feature value to float to avoid warning messages
    #--> add your Python code here
    X = []
    Y = []
    for j, row in enumerate(db):
        if j == idx:
            continue
        # features are all but last column
        X.append([float(val) for val in row[:-1]])
        Y.append(1.0 if row[-1] == 'spam' else 0.0)

    #Store the test sample of this iteration in the vector testSample
    #--> add your Python code here
    testSample = i

    #Fitting the knn to the data using k = 1 and Euclidean distance (L2 norm)
    #--> add your Python code here
    clf = KNeighborsClassifier(n_neighbors=1, p=2)
    clf.fit(X, Y)

    #Use your test sample in this iteration to make the class prediction. For instance:
    #class_predicted = clf.predict([[1, 2, 3, 4, 5, ..., 20]])[0]
    #--> add your Python code here
    features = [float(val) for val in testSample[:-1]]
    class_predicted = clf.predict([features])[0]

    #Compare the prediction with the true label of the test instance to start calculating the error rate.
    #--> add your Python code here
    true_label = 1.0 if testSample[-1] == 'spam' else 0.0
    if class_predicted != true_label:
        error_count += 1

#Print the error rate
#--> add your Python code here
error_rate = error_count / len(db)
print(f"Error rate: {error_rate}")






