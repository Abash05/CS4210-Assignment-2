#-------------------------------------------------------------------------
# AUTHOR: Ahmad Sawalha
# FILENAME: knn.py
# SPECIFICATION: Using KNN to classify emails into spam and non-spam classes
# FOR: CS 4210- Assignment #2
# TIME SPENT: 30 minutes
#-----------------------------------------------------------*/

#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

#Importing some Python libraries
from sklearn.neighbors import KNeighborsClassifier
import pandas as pd

#Reading the data in a csv file using pandas
db = []
df = pd.read_csv('email_classification.csv')
for _, row in df.iterrows():
    db.append(row.tolist())

#Loop your data to allow each instance to be your test set
error_count = 0
for idx, inst in enumerate(db):

    #Add the training features to the 20D array X removing the instance that will be used for testing in this iteration.
    #For instance, X = [[1, 2, 3, 4, 5, ..., 20]].
    #Convert each feature value to float to avoid warning messages
    
    #Transform the original training classes to numbers and add them to the vector Y.
    X = []
    Y = []
    for j, row in enumerate(db):
        if j != idx:
            X.append([float(x) for x in row[:-1]])
            Y.append(1 if row[-1] == 'spam' else 0)

    #Store the test sample of this iteration in the vector testSample
    testSample = [float(x) for x in inst[:-1]]

    #Fitting the knn to the data using k = 1 and Euclidean distance (L2 norm)
    clf = KNeighborsClassifier(n_neighbors=1, metric='euclidean')
    clf.fit(X, Y)

    #Use your test sample in this iteration to make the class prediction. For instance:
    #class_predicted = clf.predict([[1, 2, 3, 4, 5, ..., 20]])[0]
    class_predicted = clf.predict([testSample])[0]

    #Compare the prediction with the true label of the test instance to start calculating the error rate.
    true_label = 1 if inst[-1] == 'spam' else 0
    if class_predicted != true_label:
        error_count += 1    

#Print the error rate
#--> add your Python code here
error_rate = error_count / len(db)
print(f'Error rate: {error_rate:.2f}')  






