import tensorflow as tf
from tensorflow import keras
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import joblib

heart_df = pd.read_csv('C:\\Users\\Mili\\Desktop\\HackTJ_2026_CSNM\\heart_disease_dataset_kaggle.csv')

X = heart_df.drop(columns=['target']) # Don't tell the answer while training!
y = heart_df['target'] # y is the outcome we're looking for/heart disease vs. not heart disease

scaler = StandardScaler() # scales all data to be centered on 0 so data with higher values aren't treated as more important
X_scaled = scaler.fit_transform(X)
joblib.dump(scaler, 'C:\\Users\\Mili\\Desktop\\HackTJ_2026_CSNM\\scaler.pkl')

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2) # splits the data into training and test datasets

# model with three layers
model = keras.Sequential([
    keras.layers.Dense(64, activation='relu', input_shape=[X_train.shape[1]]),
    keras.layers.Dense(16, activation='relu'),
    keras.layers.Dense(1, activation='sigmoid') # 0 to 1 probability
])

# compile the model
model.compile(optimizer='adam', 
              loss='binary_crossentropy', # we're looking for a binary answer (heart disease vs. no heart disease)
              metrics=['accuracy'])

print("Training...")
model.fit(X_train, y_train, epochs=50, verbose=1) # fit the model, 50 passes through dataset

print("\nTesting on unseen data:")
model.evaluate(X_test, y_test) # test if it gives accurate resutls

print('\nComparison...')

predictions = model.predict(X_test)
binary_predictions = (predictions > 0.5).astype(int)

model.save("C:\\Users\\Mili\\Desktop\\HackTJ_2026_CSNM\\heart_disease_id.h5")

plt.scatter(predictions, y_test, c = 'red')
plt.savefig('C:\\Users\\Mili\\Desktop\\HackTJ_2026_CSNM\\plots\\acc_plot.jpg') # in future, could test different configurations, etc., and see how that affects accuracy
