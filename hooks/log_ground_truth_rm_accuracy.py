import wandb
from utils import ground_truth_train_acc


class LogGroundTruthRMAccuracy:

    def __init__(self, _):
        pass

    def __call__(self, workspace):
        accuracy = ground_truth_train_acc(
            workspace.reward_model,
            workspace.log_buffer,
            workspace.cfg.ground_truth_rm_num_samples,
        )

        wandb.log({"train/true_reward_model_accuracy": accuracy})
