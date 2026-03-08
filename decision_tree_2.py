#-------------------------------------------------------------------------
# AUTHOR: Michael Kaitel
# FILENAME: decision_tree_2.py
# SPECIFICATION: read the files
#contact_lens_training_1.csv, contact_lens_training_2.csv, and contact_lens_training_3.csv. Each
#training set has a different number of instances (10, 100, 1000 samples). You need to produce trees
#with max depth 5 (pre-pruning strategy) in sklearn. Your goal is to train, test, and output the
#performance of the 3 models created by using each training set on the test set provided
#(contact_lens_test.csv). You must repeat this process 10 times (train and test using a different training
#set), choosing the average accuracy as the final classification performance of each model.
# FOR: CS 4210- Assignment #2
# TIME SPENT: how long it took you to complete the assignment
#-----------------------------------------------------------*/

#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

#Importing some Python libraries
from sklearn import tree
import pandas as pd
import os

# Get the directory where this script is located
script_dir = os.path.dirname(os.path.abspath(__file__))

dataSets = ['contact_lens_training_1.csv', 'contact_lens_training_2.csv', 'contact_lens_training_3.csv']

#Reading the test data in a csv file using pandas
dbTest = []
df_test = pd.read_csv(os.path.join(script_dir, 'contact_lens_test.csv'))
for _, row in df_test.iterrows():
    dbTest.append(row.tolist())

for ds in dataSets:

    dbTraining = []
    X = []
    Y = []

    #Reading the training data in a csv file using pandas
    # --> add your Python code here
    df = pd.read_csv(os.path.join(script_dir, ds))
    for _, row in df.iterrows():
        dbTraining.append(row.tolist())

    #Transform the original categorical training features to numbers and add to the 4D array X.
    #For instance Young = 1, Prepresbyopic = 2, Presbyopic = 3, X = [[1, 1, 1, 1], [2, 2, 2, 2], ...]]
    #--> add your Python code here
    age_map = {'Young': 1, 'Prepresbyopic': 2, 'Presbyopic': 3}
    prescription_map = {'Myope': 1, 'Hypermetrope': 2}
    astigmatism_map = {'Yes': 1, 'No': 2}
    tear_rate_map = {'Normal': 1, 'Reduced': 2}
    
    for data in dbTraining:
        X.append([age_map[data[0]], prescription_map[data[1]], astigmatism_map[data[2]], tear_rate_map[data[3]]])

    #Transform the original categorical training classes to numbers and add to the vector Y.
    #For instance Yes = 1 and No = 2, Y = [1, 1, 2, 2, ...]
    #--> add your Python code here
    class_map = {'Yes': 1, 'No': 2}
    
    for data in dbTraining:
        Y.append(class_map[data[4]])

    total_accuracy = 0
    
    #Loop your training and test tasks 10 times here
    for i in range (10):

       # fitting the decision tree to the data using entropy as your impurity measure and maximum depth = 5
       # --> addd your Python code here
       clf = tree.DecisionTreeClassifier(criterion='entropy', max_depth=5)
       clf.fit(X, Y)

       #Read the test data and add this data to dbTest
       #--> add your Python code here
       correct_count = 0

       for data in dbTest:
           #Transform the features of the test instances to numbers following the same strategy done during training,
           #and then use the decision tree to make the class prediction. For instance: class_predicted = clf.predict([[3, 1, 2, 1]])[0]
           #where [0] is used to get an integer as the predicted class label so that you can compare it with the true label
           #--> add your Python code here
           test_feature = [age_map[data[0]], prescription_map[data[1]], astigmatism_map[data[2]], tear_rate_map[data[3]]]
           class_predicted = clf.predict([test_feature])[0]

           #Compare the prediction with the true label (located at data[4]) of the test instance to start calculating the accuracy.
           #--> add your Python code here
           if class_predicted == class_map[data[4]]:
               correct_count += 1
       
       accuracy = correct_count / len(dbTest)
       total_accuracy += accuracy

    #Find the average of this model during the 10 runs (training and test set)
    #--> add your Python code here
    average_accuracy = total_accuracy / 10

    #Print the average accuracy of this model during the 10 runs (training and test set).
    #Your output should be something like that: final accuracy when training on contact_lens_training_1.csv: 0.2
    #--> add your Python code here
    print(f"final accuracy when training on {ds}: {average_accuracy}")




