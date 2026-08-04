import tensorflow as tf

def create_model():
    model = tf.keras.Sequential([ 

        tf.keras.layers.InputLayer(shape=(2,)),

        tf.keras.layers.Dense(32, activation="tanh"),
        tf.keras.layers.Dense(32, activation="tanh"),

        tf.keras.layers.Dense(1)])
    return model