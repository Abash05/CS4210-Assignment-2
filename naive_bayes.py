#-------------------------------------------------------------------------
# AUTHOR: Ahmad Sawalha
# FILENAME: naive_bayes.py
# SPECIFICATION: Using Naive Bayes to classify weather conditions
# FOR: CS 4210- Assignment #2
# TIME SPENT: 1 hour
#-----------------------------------------------------------*/

#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

#Importing some Python libraries
from sklearn.naive_bayes import GaussianNB
import pandas as pd

dbTraining = []
dbTest = []

#Reading the training data using Pandas
df = pd.read_csv('weather_training.csv')
for _, row in df.iterrows():
    dbTraining.append(row.tolist())

#Transform the original training features to numbers and add them to the 4D array X.
#For instance Sunny = 1, Overcast = 2, Rain = 3, X = [[3, 1, 1, 2], [1, 3, 2, 2], ...]]
#--> add your Python code here
X = []
for row in dbTraining:
    transformed_row = []
    for i, val in enumerate(row[1:-1]):  # skip Day and last column (class)
        if i == 0:  # Outlook column
            if val == 'Sunny':
                transformed_row.append(1)
            elif val == 'Overcast':
                transformed_row.append(2)
            else:  # Rain
                transformed_row.append(3)
        elif i == 1:  # Temperature column
            if val == 'Hot':
                transformed_row.append(1)
            elif val == 'Mild':
                transformed_row.append(2)
            else:  # Cool
                transformed_row.append(3)
        elif i == 2:  # Humidity column
            if val == 'High':
                transformed_row.append(1)
            else:  # Normal
                transformed_row.append(2)
        else:  # Wind column
            if val == 'Strong':
                transformed_row.append(1)
            else:  # Weak
                transformed_row.append(2)
    X.append(transformed_row)

#Transform the original training classes to numbers and add them to the vector Y.
#For instance Yes = 1, No = 2, so Y = [1, 1, 2, 2, ...]
#--> add your Python code here
Y = []
for row in dbTraining:
    if row[-1] == 'Yes':
        Y.append(1)
    else:  # No
        Y.append(2)

#Fitting the naive bayes to the data using smoothing
#--> add your Python code here
clf = GaussianNB(var_smoothing=1e-9)
clf.fit(X, Y)   

#Reading the test data using Pandas//
df = pd.read_csv('weather_test.csv')
for _, row in df.iterrows():
    dbTest.append(row.tolist())

#Printing the header os the solution
#--> add your Python code here
print('Day, Outlook, Temperature, Humidity, Wind, PlayTennis, Confidence')

#Use your test samples to make probabilistic predictions. For instance: clf.predict_proba([[3, 1, 2, 1]])[0]
#--> add your Python code here
for row in dbTest:
    test_sample = []
    for i, val in enumerate(row[1:-1]):  # skip Day and PlayTennis
        if i == 0:  # Outlook column
            if val == 'Sunny':
                test_sample.append(1)
            elif val == 'Overcast':
                test_sample.append(2)
            else:  # Rain
                test_sample.append(3)
        elif i == 1:  # Temperature column
            if val == 'Hot':
                test_sample.append(1)
            elif val == 'Mild':
                test_sample.append(2)
            else:  # Cool
                test_sample.append(3)
        elif i == 2:  # Humidity column
            if val == 'High':
                test_sample.append(1)
            else:  # Normal
                test_sample.append(2)
        else:  # Wind column
            if val == 'Strong':
                test_sample.append(1)
            else:  # Weak
                test_sample.append(2)

    probabilities = clf.predict_proba([test_sample])[0]

    predicted_index = probabilities.argmax()
    predicted_label = clf.classes_[predicted_index]   # this is 1 or 2

    predicted_class = 'Yes' if predicted_label == 1 else 'No'
    confidence = probabilities[predicted_index]
    
    # Only print if confidence >= 0.75
    if confidence >= 0.75:
        print(f"{row[0]}, {row[1]}, {row[2]}, {row[3]}, {row[4]}, {predicted_class}, {confidence:.2f}")


