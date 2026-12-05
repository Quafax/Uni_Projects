import numpy as np
import tensorflow as tf

#just the exact same as in the homeowkr pdf
class ReplayBuffer:
    def __init__(self, capacity, obs_dim):
        self.capacity, self.obs_dim = capacity, obs_dim
        self.s = np.zeros((capacity, obs_dim), np.float32)
        self.a = np.zeros(capacity, np.int32)
        self.r = np.zeros(capacity, np.float32)
        self.terminal = np.zeros(capacity, bool)

        #next entry index pointer
        self.ptr = 0
        self.n = 0

        #save priority for every entry
        self.priorities = np.zeros(capacity, np.float32)
        self.max_priority = 1.0

    def add(self, s, a=0, r=0.0, terminal=False):
        i = self.ptr
        self.s[i], self.a[i], self.r[i], self.terminal[i] = (s, a, r, terminal)

        #priorities initializing
        #terminal case
        if terminal: 
            self.priorities[i] = 0.0
        #every other case
        else:
            self.priorities[i]=self.max_priority

        self.ptr = (i + 1) % self.capacity
        self.n = min(self.n + 1, self.capacity)

    def sample(self, n_step,gamma,omega,beta):
        """
        nstep is for multi step, so reward cal
        gamma is in generell for weighting of rewards
        emga and beta are for taking the starting points with probability
        
        """
        #oldest bec of multistep
        oldest = (self.ptr - self.n) % self.capacity

        #starting points with probablity
        #get all starting points
        valid_indices = (
            oldest + np.arange(self.n - n_step)
        ) % self.capacity

        #remove invalid starting points
        for k in range(n_step):
            indices = (valid_indices + k) % self.capacity
            valid_indices = valid_indices[~self.terminal[indices]]

        # gather probabilities and sukm 
        priorities = self.priorities[valid_indices]
        probabilities = priorities**omega
        probabilities /= np.sum(probabilities)

        #select one at random on base of the probabilities
        selected = np.random.choice(
            len(valid_indices), p=probabilities
        )

        #index of our starting point
        i = valid_indices[selected]

        #get next indices for multi step
        indices = [
            (i + k) % self.capacity
            for k in range(n_step + 1)
        ]

        #now calculate the rewards
        
        R = 0.0

        for k  in range(n_step):
            #weight and sum rewards
            R += gamma**k * self.r[indices[k]]
        j = indices[-1]

        #we have to correc the 
        #calc weight of selected experience
        weight = (len(valid_indices) * probabilities[selected])**(-beta)

        #here is a problem with dividing by 0, thats a problem i have to fix
        weight /= (len(valid_indices) * probabilities.min())**(-beta)
        return (
            self.s[i],
            self.a[i],
            np.float32(R),
            self.s[j],
            np.float32(self.terminal[j]),
            np.int32(i),
            np.float32(weight)
        )

    def as_dataset(self, batch_size, n_step,gamma,omega,beta):
        def gen():
            while True:
                yield self.sample(n_step,gamma,omega,beta)
        #we need to make more signatures then
        signature = (
            tf.TensorSpec((self.obs_dim,), tf.float32),
            tf.TensorSpec((), tf.int32),
            tf.TensorSpec((), tf.float32),
            tf.TensorSpec((self.obs_dim,), tf.float32),
            tf.TensorSpec((), tf.float32),
            tf.TensorSpec((), tf.int32),
            tf.TensorSpec((), tf.float32)
        )

        dataset = tf.data.Dataset.from_generator(
            gen, output_signature=signature
        )
        #delete the prefetch of process bec we change the priorities in replay bufer
        process = lambda ds: ds.batch(batch_size)

        dataset = dataset.apply(process)

        return iter(dataset)

    #we need a update prioriites function so we can update them in the replay buffer
    def update_priorities(self, indices, td_errors, priority_epsilon):

        #calc new prioris
        priorities = np.abs(td_errors) + priority_epsilon

        #update them
        self.priorities[indices] = priorities

        #update the maximum priorities
        self.max_priority = max(
            self.max_priority,
            np.max(priorities)
        )



    def save(self, path):
        #add save priorites
        np.savez(
            path,
            s=self.s,
            a=self.a,
            r=self.r,
            terminal=self.terminal,
            ptr=self.ptr,
            n=self.n,
            priorities=self.priorities,
            max_priority=self.max_priority
        )

    def load(self, path):
        if not path.endswith(".npz"):
            path += ".npz"

        d = np.load(path)

        self.s = d["s"]
        self.a = d["a"]
        self.r = d["r"]
        self.terminal = d["terminal"]

        self.ptr, self.n = int(d["ptr"]), int(d["n"])
        self.capacity, self.obs_dim = self.s.shape
        #load priorioties
        self.priorities = d["priorities"]
        self.max_priority = float(d["max_priority"])