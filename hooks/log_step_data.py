import numpy as np


class LogStepData:

    def __init__(self, workspace):
        self.initialised = False
        self.workspace = workspace
        workspace.log_buffer = self

    def __call__(self, _, observation, action, reward):
        if not self.initialised:
            self._initialise()

        np.copyto(self.observations[self.idx], observation)
        np.copyto(self.actions[self.idx], action)
        np.copyto(self.rewards[self.idx], reward)

        self.idx = (self.idx + 1) % self.capacity

    def sample_sa_and_labels(self, num_samples):
        if not self.initialised:
            self._initialise()

        all_sa = np.concatenate([self.observations, self.actions], axis=-1)

        sample_i_1 = np.random.choice(self.idx, size=num_samples, replace=True)
        sample_i_2 = np.random.choice(self.idx, size=num_samples, replace=True)

        sa_t_1 = all_sa[sample_i_1]
        sa_t_2 = all_sa[sample_i_2]

        r_t_1 = self.rewards[sample_i_1]
        r_t_2 = self.rewards[sample_i_2]
        labels = 1 * (r_t_1 < r_t_2)

        return sa_t_1, sa_t_2, labels

    def _initialise(self):
        self.idx = 0
        self.capacity = self.workspace.cfg.log_buffer_capacity
        obs_shape = self.workspace.env.observation_space.shape
        act_shape = self.workspace.env.action_space.shape

        self.observations = np.empty((self.capacity, *obs_shape), dtype=np.float32)
        self.actions = np.empty((self.capacity, *act_shape), dtype=np.float32)
        self.rewards = np.empty((self.capacity, 1), dtype=np.float32)

        self.initialised = True
