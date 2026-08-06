import numpy as np

import torch
from torch import nn
import wandb 

from scipy.stats import wasserstein_distance
from sklearn.metrics import pairwise_distances


from itertools import combinations

class LogDiversityMetrics:
    def __init__(self, _):
        pass

    def __call__(self, workspace):
        reward_model = workspace.reward_model
        metrics = self.calculate_metrics(reward_model)
        wandb.log(metrics)

    def calculate_metrics(self, reward_model):
        metrics = {
            "diversity/em": self.calculate_earth_mover_distance(reward_model),
            "diversity/l2": self.calculate_l2_distance(reward_model)
        }
        return metrics

    def calculate_earth_mover_distance(self, rm):
        sequences = self._get_valid_sequences(rm)
        pairwise_combinations = combinations(sequences, 2)
        distances = [self._earth_movers_distance(traj1, traj2) for traj1, traj2 in pairwise_combinations]
        return np.mean(distances) if distances else 0


    def calculate_l2_distance(self, rm):
        sequences = self._get_valid_sequences(rm) 
        pairwise_combinations = combinations(sequences, 2)
        distances = [self._average_l2_distance(traj1, traj2) for traj1, traj2 in pairwise_combinations]
        return np.mean(distances) if distances else 0

    def _get_valid_sequences(self, rm):

        len_traj, max_len = len(rm.inputs[0][0]), len(rm.inputs[0])

        if len(rm.inputs[0][-1]) < len_traj:
            max_len = max_len - 1

        train_inputs = []
        train_targets = []

        for i in range(rm.pop_size):
            inputs_i = np.array(rm.inputs[i][:max_len])    # (mb_size, T, dim s&a)
            targets_i = np.array(rm.targets[i][:max_len])

            train_inputs.append(inputs_i)  
            train_targets.append(targets_i)  

        len_traj, max_len = len(rm.inputs[0][0]), len(rm.inputs[0])

        if len(rm.inputs[0][-1]) < len_traj:
            max_len = max_len - 1
            
        return [np.array(rm.inputs[i][:max_len]) for i in range(rm.pop_size)]

    @staticmethod
    def _earth_movers_distance(sequences, twin_sequences):
        states1 = sequences.reshape(-1, sequences.shape[-1])
        states2 = twin_sequences.reshape(-1, twin_sequences.shape[-1])
        distances = [wasserstein_distance(states1[:, d], states2[:, d]) for d in range(states1.shape[1])]
        return np.mean(distances)

    @staticmethod
    def _average_l2_distance(sequences, twin_sequences):
        states1 = sequences.reshape(-1, sequences.shape[-1])
        states2 = twin_sequences.reshape(-1, twin_sequences.shape[-1])
        distances = pairwise_distances(states1, states2, metric='euclidean')
        return np.mean(np.min(distances, axis=1))
