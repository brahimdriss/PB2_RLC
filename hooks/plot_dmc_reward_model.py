from typing import Any, Dict, List, Tuple, Union

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import torch
import wandb
from dm_control import suite
from scipy.interpolate import RBFInterpolator
from scipy.stats import gaussian_kde
from sklearn.cluster import KMeans

# from reward_ensemble import RewardEnsembleHybrid


def bin_average_2d(xs, ys, zs, num=100):
    bin_coords = (
        np.linspace(xs.min(), xs.max(), num),
        np.linspace(ys.min(), ys.max(), num),
    )

    # Average the values in the bin
    bin, _, _ = np.histogram2d(xs, ys, weights=zs, bins=bin_coords)
    bin_count, _, _ = np.histogram2d(xs, ys, bins=bin_coords)
    bin[bin_count != 0] /= bin_count[bin_count != 0]
    bin = bin.flatten()

    # Extract points with non-zero counts
    mask = bin != 0
    grid = np.stack(np.meshgrid(bin_coords[0][1:], bin_coords[1][1:]), axis=-1).reshape(
        -1, 2
    )
    return grid[mask], bin[mask]


def binned_contourf(xs, ys, zs, num=100, smoothing=1.0, neighbors=100, **kwargs):
    grid_xy = np.mgrid[
        np.min(xs) : np.max(xs) : num * 1j, np.min(ys) : np.max(ys) : num * 1j
    ]
    grid_xy_flat = grid_xy.reshape(2, -1).T

    xys, zs = bin_average_2d(xs, ys, zs, num)
    interpolator = RBFInterpolator(
        xys, zs, smoothing=smoothing, neighbors=neighbors, kernel="linear"
    )
    grid_z_flat = interpolator(grid_xy_flat)
    grid_z = grid_z_flat.reshape(grid_xy[0].shape)

    return plt.contourf(*grid_xy, grid_z, **kwargs)


class PlotDMCRewardModel:
    def __init__(self, _):
        pass

    @torch.no_grad()
    def __call__(self, workspace):
        # These plots are DeepMindControl suite specific
        self.env = workspace.env.unwrapped

        if "dmc" not in self.env.spec.id:
            return

        rm = workspace.reward_model

        common_args = {
            "env_name": workspace.cfg.env,
            "replay_buffer": workspace.replay_buffers[0],
            "last_infos": workspace.infos_since_feedback,
            "last_put_infos_t_1": rm.last_put_infos_t_1,
            "last_put_infos_t_2": rm.last_put_infos_t_2,
            "last_put_labels": rm.last_put_labels,
        }

        self.plot_reward_model(rm.ensemble, rm, **common_args)


    def plot_reward_model(
        self,
        ensemble,
        rm, 
        env_name,
        replay_buffer,
        last_infos,
        last_put_infos_t_1,
        last_put_infos_t_2,
        last_put_labels,
        prefix="MujocoPlots/",
        plot_extras=True,
    ):
        ensemble_size = len(ensemble)

        # Get all states, actions, rewards and reward components from the replay buffer
        idx = len(replay_buffer)
        states = replay_buffer.obses[:idx]
        actions = replay_buffer.actions[:idx]
        infos = replay_buffer.infos[:idx]

        all_sa = np.concatenate([states, actions], axis=-1)
        
        all_rx, all_ry, all_r_gt = self.get_reward_comp_arrays(infos)
        key_x, key_y = self.get_component_key_names(infos[0])

        # Get the same for the last queries
        has_queries = len(last_put_labels) > 0

        if has_queries:
            last_infos_t_1 = sum(last_put_infos_t_1, [])
            last_infos_t_2 = sum(last_put_infos_t_2, [])
            last_labels = np.concatenate(last_put_labels, axis=0)

        # Compute ensemble rewards
        r_hats = self.compute_ensemble_rewards(rm, all_sa)

        # Only plot all the individual reward models when there are no more than 5,
        # otherwise just plot the first three + mean/std
        
        num_plots = 2
        # Reward model plots
        for m in range(num_plots):
            # Skip the "Average reward model" if we only have one ensemble member
            if m == 1 and ensemble_size == 0:
                continue

            fig = plt.figure(dpi=200)
            plt.gca().set_box_aspect(1)
            plt.xlabel(key_x)
            plt.ylabel(key_y)

            # breakpoint()

            # Contour plot
            if m == 0:
                ctf = plt.tricontourf(all_rx, all_ry, all_r_gt, cmap=cm.jet)  # type: ignore
            elif m == 1:
                ctf = binned_contourf(all_rx, all_ry, r_hats, cmap=cm.jet)  # type: ignore
            else:
                continue


            plt.colorbar(ctf, fraction=0.046, pad=0.04)
            fig.tight_layout()

            if m == 0:
                label = prefix + "Ground truth"
            elif m == 1:
                label = prefix + "Reward model (mean)"
            else:
                label = prefix + f"Reward model {m-n_extra}"

            wandb.log({label: wandb.Image(fig)})  # type: ignore
            plt.close()
        
        if ensemble_size > 1:
            # ... or plot the std via sample approx if ensembled
            fig = plt.figure(dpi=200)
            plt.gca().set_box_aspect(1)
            plt.xlabel(key_x)
            plt.ylabel(key_y)

            std = np.std(r_hats, axis=0)
            ctf = binned_contourf(all_rx, all_ry, std, cmap=cm.jet)  # type: ignore

            plt.colorbar(ctf, fraction=0.046, pad=0.04)
            fig.tight_layout()

            label = prefix + "Reward model std (empirical)"
            wandb.log({label: wandb.Image(fig)})  # type: ignore
            plt.close()

        # Plot the state visit distribution
        fig = self.plot_state_visit_distribution(
            env_name, last_infos, all_rx, all_ry, key_x, key_y
        )

        wandb.log({"MujocoPlots/State visit distribution": wandb.Image(fig)})  # type: ignore
        plt.close()

    def plot_queries(
        self,
        member: int,
        infos_t_1: List[List[Dict[str, float]]],
        infos_t_2: List[List[Dict[str, float]]],
        labels: np.ndarray,
    ) -> None:

        rx_1, ry_1, _ = self.get_reward_comp_arrays(infos_t_1)
        rx_2, ry_2, _ = self.get_reward_comp_arrays(infos_t_2)

        query_1_coords = [np.stack([x, y], axis=-1) for x, y in zip(rx_1, ry_1)]
        query_2_coords = [np.stack([x, y], axis=-1) for x, y in zip(rx_2, ry_2)]

        for n, query in enumerate((query_1_coords[member], query_2_coords[member])):
            for label in (0, 1):
                mask = (labels[member] == int(label == n)).squeeze(-1)
                if np.any(mask):
                    plt.plot(
                        query[mask][:, :, 0].T,
                        query[mask][:, :, 1].T,
                        color="black",
                        linestyle="solid" if label else "dotted",
                        linewidth=0.4,
                        alpha=0.5,
                    )

    def plot_state_visit_distribution(
        self, env_name, last_infos, all_rx, all_ry, key_x, key_y
    ):
        fig, axd = plt.subplot_mosaic(
            [
                ["left 1", "right"],
                ["left 2", "right"],
                ["left 3", "right"],
                ["left 4", "right"],
            ],
            dpi=200,
            figsize=(6, 3.5),
            layout="tight",
        )
        right_ax = axd["right"]

        last_rx, last_ry, _ = self.get_reward_comp_arrays(last_infos)
        last_rxy = np.stack([last_rx, last_ry], axis=-1)

        # Plot state distribution
        density_pdf = gaussian_kde(last_rxy.T)
        state_density = density_pdf([all_rx, all_ry])
        ctf = right_ax.tricontourf(all_rx, all_ry, state_density)
        plt.colorbar(ctf, ax=right_ax, fraction=0.046, pad=0.04)
        right_ax.set_box_aspect(1)
        right_ax.set_xlabel(key_x)
        right_ax.set_ylabel(key_y)

        # Plot annotated centroids (ignoring the lowest 20% density points)
        last_rxy_density = density_pdf(last_rxy.T)
        threshold = 0.2 * (np.max(last_rxy_density) + np.min(last_rxy_density)) / 2.0
        high_density_mask = last_rxy_density > threshold
        high_density_rxy = last_rxy[high_density_mask]
        high_density_infos = [last_infos[i] for i in np.nonzero(high_density_mask)[0]]
        centroid_indices = self.KMeans_nearest_indices(high_density_rxy)

        for k, centroid_i in enumerate(centroid_indices):
            centroid_xy = high_density_rxy[centroid_i]
            right_ax.scatter(*centroid_xy, c="whitesmoke", s=5)
            right_ax.annotate(
                chr(ord("@") + k + 1),
                xy=high_density_rxy[centroid_i],
                c="whitesmoke",
                verticalalignment="bottom",
                horizontalalignment=(
                    "right" if centroid_xy[0] > 0.9 * np.max(all_rx) else "left"
                ),
            )

        left_axes = [ax for name, ax in axd.items() if name != "right"]

        # Plot snapshots of the environment in the left panels
        for i, ax in enumerate(left_axes):
            internal_state = high_density_infos[centroid_indices[i]]["internal_state"]
            self.plot_snapshot(env_name, ax, internal_state, chr(ord("@") + i + 1))

        return fig

    @staticmethod
    def plot_snapshot(env_name: str, ax: Any, physics_state: Any, label: str):
        domain_name = env_name.split("_")[0]
        task_name = "_".join(env_name.split("_")[1:])
        env = suite.load(domain_name, task_name)
        env.reset()
        env.physics.set_state(physics_state)
        ax.imshow(env.physics.render(height=240, width=240), aspect="equal")
        ax.annotate(
            label,
            xy=[10, 10],
            color="whitesmoke",
            horizontalalignment="left",
            verticalalignment="top",
        )
        ax.axis("off")

    @staticmethod
    def KMeans_nearest_indices(xs: np.ndarray) -> np.ndarray:
        kmeans = KMeans(n_clusters=4, n_init="auto").fit(xs)
        centroids = kmeans.cluster_centers_
        indices = np.array(
            [np.linalg.norm(xs - c, axis=1).argmin(axis=0) for c in centroids]
        )
        return indices

    def compute_ensemble_rewards(
        self, rm: Any, sa: np.ndarray, batch_size: int = 1024
    ) -> np.ndarray:
        assert sa.ndim == 2
        all_r_hats = []
        sa_batches = np.array_split(sa, np.arange(batch_size, sa.shape[0], batch_size))

        for sa_batch in sa_batches:
            r_hat = rm.r_hat_member(sa_batch)

            if isinstance(r_hat, np.ndarray):
                r_hat = torch.from_numpy(r_hat)

            all_r_hats.append(r_hat)
        
        return torch.cat(all_r_hats, dim=0).cpu().numpy().squeeze(-1)

    def compute_probabilistic_std(
        self, ensemble: Any, sa: np.ndarray, batch_size: int = 1024
    ) -> np.ndarray:
        assert sa.ndim == 2
        all_log_std = []
        sa_batches = np.array_split(sa, np.arange(batch_size, sa.shape[0], batch_size))

        for sa_batch in sa_batches:
            all_log_std.append(ensemble.mu_log_std(sa_batch)[1])

        return torch.concatenate(all_log_std, dim=1).exp().cpu().numpy().squeeze(-1)

    def get_component_key_names(self, info: Dict[str, Dict[str, Any]]) -> List[str]:
        keys = list(info["reward_components"].keys())
        assert len(keys) == 3
        assert "reward" in keys

        keys.remove("reward")
        return keys

    def get_reward_comp_arrays(
        self,
        infos: Union[
            List[Dict[str, Dict[str, Any]]], List[List[Dict[str, Dict[str, Any]]]]
        ],
    ) -> Union[
        Tuple[np.ndarray, np.ndarray, np.ndarray],
        Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]],
    ]:
        if isinstance(infos[0], list):
            outputs = [self.get_reward_comp_arrays(info) for info in infos]
            return tuple(zip(*outputs))

        key_x, key_y = self.get_component_key_names(infos[0])

        x = np.array([d["reward_components"][key_x] for d in infos])
        y = np.array([d["reward_components"][key_y] for d in infos])
        rewards = np.array([d["reward_components"]["reward"] for d in infos])

        return x, y, rewards
