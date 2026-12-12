import os
import numpy as np
from tensorflow.keras.utils import to_categorical

from keras.layers import Input, Dense
from keras.models import Model

is_init = False
size = -1

label = []
dictionary = {}
c = 0

for i in os.listdir():
    if i.endswith(".npy") and not i.startswith("labels"):
        if not is_init:
            is_init = True
            X = np.load(i)
            size = X.shape[0]
            y = np.array([i.split(".")[0]] * size).reshape(-1, 1)
        else:
            X = np.concatenate((X, np.load(i)))
            y = np.concatenate(
                (y, np.array([i.split(".")[0]] * size).reshape(-1, 1))
            )

        label.append(i.split(".")[0])
        dictionary[i.split(".")[0]] = c
        c += 1

print("Classes:", label)
print("Dictionary:", dictionary)
print("Dataset shape:", X.shape)

for i in range(y.shape[0]):
    y[i, 0] = dictionary[y[i, 0]]

y = np.array(y, dtype="int32")
y = to_categorical(y)

# Shuffle dataset
X_new = X.copy()
y_new = y.copy()

counter = 0
cnt = np.arange(X.shape[0])
np.random.shuffle(cnt)

for i in cnt:
    X_new[counter] = X[i]
    y_new[counter] = y[i]
    counter += 1

# Neural Network
ip = Input(shape=(X.shape[1],))

m = Dense(128, activation="tanh")(ip)
m = Dense(64, activation="tanh")(m)

op = Dense(y.shape[1], activation="softmax")(m)

model = Model(inputs=ip, outputs=op)

model.compile(
    optimizer="rmsprop",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nStarting training...\n")

model.fit(
    X_new,
    y_new,
    epochs=80,
    verbose=1
)

model.save("model.h5")
np.save("labels.npy", np.array(label))

print("\nTraining completed!")
print("Model saved as: model.h5")
print("Labels saved as: labels.npy")