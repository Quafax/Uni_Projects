import tensorflow as tf
import numpy as np


class MLP(tf.keras.Model):
    def __init__(self, n_actions, **kwargs):
        super().__init__(**kwargs)

        self.n_actions = n_actions
        
        self.layer_in = tf.keras.layers.Dense(128, activation="relu")
        self.layer_1 = tf.keras.layers.Dense(128, activation="relu")

        #old output layer but i implemented duelling netwokr
        #self.layer_out = tf.keras.layers.Dense(n_actions, activation=None)

        #duelling network output layer, still no activation
        self.layer_value = tf.keras.layers.Dense(1)
        self.layer_advantage = tf.keras.layers.Dense(n_actions)

    def call(self, X):
        Z = self.layer_in(X)
        Z = self.layer_1(Z)

        #the duelling layer call
        V = self.layer_value(Z)
        A = self.layer_advantage(Z)

        #mean the layers
        Q = V + (A - tf.reduce_mean(A, axis=1, keepdims=True))
        #same dimensions as before in output
        return Q

        #old return function 
        #return self.layer_out(Z)

    #basically episoln greedy
    def sample(self, observation, epsilon):
        #the epsioln case
        if np.random.random() < epsilon:
            return np.random.randint(self.n_actions)
        else:
            #get observation and put it in batch size
            X = tf.convert_to_tensor(observation[None, :], dtype=tf.float32)
            #get Qs
            Q = self(X)
            #return best action
            return int(tf.argmax(Q[0]).numpy())