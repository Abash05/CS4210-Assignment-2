#-------------------------------------------------------------------------
# AUTHOR: Ahmad Sawalha
# FILENAME: decision_tree_2.py
# SPECIFICATION: a program that trains a decision tree classifier and tests the accuracy of the model
# FOR: CS 4210- Assignment #2
# TIME SPENT: 45 minutes
#-----------------------------------------------------------*/

#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

#Importing some Python libraries
from sklearn import tree
import pandas as pd

dataSets = ['contact_lens_training_1.csv', 'contact_lens_training_2.csv', 'contact_lens_training_3.csv']

#Reading the test data in a csv file using pandas
dbTest = []
df_test = pd.read_csv('contact_lens_test.csv')
for _, row in df_test.iterrows():
    dbTest.append(row.tolist())

for ds in dataSets:

    dbTraining = []
    X = []
    Y = []

    #Reading the training data in a csv file using pandas
    # --> add your Python code here
    dbTraining = pd.read_csv(ds).values.tolist()

    #Transform the original categorical training features to numbers and add to the 4D array X.
    
    #For instance Young = 1, Prepresbyopic = 2, Presbyopic = 3, X = [[1, 1, 1, 1], [2, 2, 2, 2], ...]]
    #--> add your Python code here
    for row in dbTraining:
        if row[0] == 'Young':
            age = 1
        elif row[0] == 'Prepresbyopic':
            age = 2
        else:
            age = 3

        if row[1] == 'Myope':
            spectacle = 1
        else:
            spectacle = 2

        if row[2] == 'Yes':
            astigmatism = 1
        else:
            astigmatism = 2

        if row[3] == 'Reduced':
            tear = 1
        else:
            tear = 2

        X.append([age, spectacle, astigmatism, tear])

    #Transform the original categorical training classes to numbers and add to the vector Y.
    #For instance Yes = 1 and No = 2, Y = [1, 1, 2, 2, ...]
    #--> add your Python code here
    for row in dbTraining:
        if row[4] == 'Yes':
            Y.append(1)
        else:
            Y.append(0)

    run_accuracies = []

    #Loop your training and test tasks 10 times here
    for i in range (10):

       # fitting the decision tree to the data using entropy as your impurity measure and maximum depth = 5
       # --> addd your Python code here
       clf = tree.DecisionTreeClassifier(criterion='entropy', max_depth=5, random_state=i)
       clf = clf.fit(X, Y)

       correct = 0

       #Read the test data and add this data to dbTest
       #--> add your Python code here

       for data in dbTest:
           #Transform the features of the test instances to numbers following the same strategy done during training,
           #and then use the decision tree to make the class prediction. For instance: class_predicted = clf.predict([[3, 1, 2, 1]])[0]
           #where [0] is used to get an integer as the predicted class label so that you can compare it with the true label
           #--> add your Python code here
           age = 1 if data[0] == 'Young' else (2 if data[0] == 'Prepresbyopic' else 3)
           spectacle = 1 if data[1] == 'Myope' else 2
           astigmatism = 1 if data[2] == 'Yes' else 2
           tear = 1 if data[3] == 'Reduced' else 2

           class_predicted = clf.predict([[age, spectacle, astigmatism, tear]])[0]

           #Compare the prediction with the true label (located at data[4]) of the test instance to start calculating the accuracy.
           #--> add your Python code here
           true_label = 1 if data[4] == 'Yes' else 0
           if class_predicted == true_label:
               correct += 1
       accuracy = correct / len(dbTest)
       run_accuracies.append(accuracy)

    #Find the average of this model during the 10 runs (training and test set)
    #--> add your Python code here
    average_accuracy = sum(run_accuracies) / 10

    #Print the average accuracy of this model during the 10 runs (training and test set).
    #Your output should be something like that: final accuracy when training on contact_lens_training_1.csv: 0.2
    #--> add your Python code here
    print(f'final accuracy when training on {ds}: {average_accuracy}') 
    
    

