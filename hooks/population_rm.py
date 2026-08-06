from typing import List, Tuple, Any
from contextlib import contextmanager

import matplotlib.cm as cm
import matplotlib.pyplot as plt
from matplotlib.path import Path
import numpy as np
import torch
import wandb

from gym.envs.classic_control.pendulum import PendulumEnv
from scipy.stats import gaussian_kde

from rlkit.envs.wrappers import ContinuousGridWorld

import utils
import time

@contextmanager
def polar_plot(**kwargs):
    try:
        fig = plt.figure(dpi=200, **kwargs)
        ax = fig.add_subplot(projection="polar")
        ax.set_theta_zero_location("N")  # type: ignore
        ax.grid(False)

        yield fig, ax
    finally:
        plt.close()


class PopulationRewardModel:
    def __init__(self, _):
        pass

    def __call__(self, workspace):
        rm = workspace.reward_model
        # disentangled = workspace.cfg.get("disentangled")


        self.env = workspace.env.unwrapped
        self.agents = workspace.agents
        self.step = workspace.step
        self.queries = []
        self.pop_size = rm.pop_size

        # Grid world plots
        if isinstance(self.env, ContinuousGridWorld):
            
            # Plot State distributions
            obses = workspace.obs_since_feedback
            for idx, obs in enumerate(obses):
                fig, ax = self.grid_state_distribution(obs)
                fig.tight_layout()
                wandb.log({f"visitations/State visit distribution {idx}": wandb.Image(fig)})
                plt.close(fig)

            
            # Plot diversity rewards
            if hasattr(workspace.cfg, 'disc'):
                disc = workspace.discriminator

                if disc.training:
                    for member in range(rm.pop_size):
                        fig, ax = self.grid_reward_diayn(disc, member=member)
                        fig.tight_layout()
                        wandb.log({f"Diversity rewards/Agent {member}": wandb.Image(fig)})
                        plt.close(fig)
            
            fig, ax = self.grid_reward_model(rm, member=None)
            fig.tight_layout()
            wandb.log({f"reward_models/Ensemble reward": wandb.Image(fig)})
            plt.close(fig)
            
            for idx, agent in enumerate(self.agents):
                fig, ax = self.grid_q_function(agent)
                fig.tight_layout()
                wandb.log({f"Q_functions/Agent {idx}": wandb.Image(fig)})
                plt.close(fig)

            for idx in range(rm.pop_size):
                fig, ax= self.plot_trajectories(rm, idx)
                fig.tight_layout()
                wandb.log({f"Trajectories/Agent {idx}": wandb.Image(fig)})
                plt.close(fig)

            # Plot rm visitation:
            max_len = rm.capacity if rm.buffer_full else rm.buffer_index
            q1 = rm.buffer_seg1[:max_len][:,:,:2].reshape(-1,2)
            q2 = rm.buffer_seg2[:max_len][:,:,:2].reshape(-1,2)
            rm_states = np.concatenate([q1,q2])
            
            fig, ax = self.grid_state_distribution(rm_states, resolution=25)
            fig.tight_layout()
            wandb.log({f"reward_models/RM state distribution (Queries)": wandb.Image(fig)})
            plt.close(fig)

            if hasattr(rm, 'queries'):
                    last_sa_t_1 = rm.queries[-1][0]
                    last_sa_t_2 = rm.queries[-1][1]
                    t1 = last_sa_t_1[:,:,:2].reshape(-1,2)
                    t2 = last_sa_t_2[:,:,:2].reshape(-1,2)
                    self.queries.append((t1,t2))

                    fig, ax= self.plot_query(t1, t2)
                    fig.tight_layout()
                    wandb.log({"queries/Current Query": wandb.Image(fig)})
                    plt.close(fig)


        elif workspace.cfg.env == "PointMaze":
            obses = workspace.obs_since_feedback
            for idx, obs in enumerate(obses):
                fig, ax = self.maze_state_distribution(obs)
                fig.tight_layout()
                wandb.log({f"visitations/State visit distribution {idx}": wandb.Image(fig)})
                plt.close(fig)

            # Plot diversity rewards
            if hasattr(workspace.cfg, 'disc'):
                disc = workspace.discriminator

                if disc.training:
                    for member in range(rm.pop_size):
                        fig, ax = self.maze_reward_diayn(disc, member=member)
                        fig.tight_layout()
                        wandb.log({f"Diversity rewards/Agent {member}": wandb.Image(fig)})
                        plt.close(fig)
            
            fig, ax = self.maze_reward_model(rm, member=None)
            fig.tight_layout()
            wandb.log({f"reward_models/Ensemble reward": wandb.Image(fig)})
            plt.close(fig)
            

            

            for idx, obs in enumerate(obses):
                # For spatial velocity analysis
                fig, axs = self.maze_velocity_distribution(obs)
                wandb.log({f"velocity/Velocity Distribution {idx}": wandb.Image(fig)})
                plt.close(fig)


        if hasattr(rm, 'queries_rewards'):
            fig, axs = self.plot_queries_rewards(rm.queries_rewards[0][0].flatten(), rm.queries_rewards[0][1].flatten())
            wandb.log({"queries/Queries rewards": wandb.Image(fig)})
            plt.close(fig)
                
    def grid_state_distribution(self, previous_obs, grid_size=10, resolution=20):
            coords = np.stack(previous_obs)
            x = np.linspace(0, grid_size, resolution)
            y = np.linspace(0, grid_size, resolution)
            X, Y = np.meshgrid(x, y)

            fig, ax = plt.subplots(figsize=(8, 6))
            heatmap, xedges, yedges = np.histogram2d(coords[:, 0], coords[:, 1], bins=resolution, range=[[0, grid_size], [0, grid_size]])
            extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]

            heatmap_log = np.log1p(heatmap)

            # Plot the heatmap
            c = ax.imshow(heatmap_log.T, extent=extent, origin='lower', cmap='viridis', interpolation='nearest')
            fig.colorbar(c, ax=ax, label='Visitation Density')

            ax.set_xlabel('X coordinate')
            ax.set_ylabel('Y coordinate')
            ax.set_title('State visit distribution')

            return fig, ax

    def grid_reward_model(self, reward_model, num=100, grid_size=10, resolution=100, member=None):
        x = np.linspace(0, grid_size, resolution)
        y = np.linspace(0, grid_size, resolution)
        X, Y = np.meshgrid(x, y)

        X_flat = X.flatten()
        Y_flat = Y.flatten()

        action_space_low = -1.0
        action_space_high = 1.0
        actions = np.random.uniform(action_space_low, action_space_high, size=(num, 2))

        input_array = np.array([[x, y, action[0], action[1]] for x, y in zip(X_flat, Y_flat) for action in actions])

        if member is not None:
            mean_rewards = reward_model.r_hat_member(input_array, member).cpu().flatten().detach().numpy()
        else:
            nde = reward_model.de
            rewards = np.zeros((input_array.shape[0], nde))
            for de in range(nde):
                rewards[:, de] = reward_model.r_hat_member(input_array, de).cpu().flatten().detach().numpy()
            mean_rewards = rewards.mean(axis=1)

        rewards = mean_rewards.reshape((resolution * resolution, num))
        mean_rewards = rewards.mean(axis=1)
        state_values = mean_rewards.reshape((resolution, resolution))

        fig, ax = plt.subplots(figsize=(8, 6))
        c = ax.imshow(state_values, extent=[0, grid_size, 0, grid_size], cmap='viridis', origin='lower')

        fig.colorbar(c, ax=ax)

        # Try to add contour lines if possible
        try:
            levels = np.linspace(state_values.min(), state_values.max(), 10)
            # Check if levels are strictly increasing
            if np.all(np.diff(levels) > 0):
                contour = ax.contour(X, Y, state_values, levels=levels, 
                                colors='white', linewidths=0.5)
                ax.clabel(contour, fmt='%2.2f', colors='white', fontsize=8)
        except (ValueError, RuntimeWarning) as e:
            print(f"Skipping contour lines due to error: {str(e)}")

        ax.set_xlabel('X coordinate')
        ax.set_ylabel('Y coordinate')
        ax.set_title('Reward model state values')

        return fig, ax

    def grid_reward_diayn(self, discriminator, num=100, grid_size=10, resolution=100, member=None):
        x = np.linspace(0, grid_size, resolution)
        y = np.linspace(0, grid_size, resolution)
        X, Y = np.meshgrid(x, y)

        X_flat = X.flatten()
        Y_flat = Y.flatten()

        input_array = np.array([[x, y] for x, y in zip(X_flat, Y_flat)])
        mean_rewards = discriminator.compute_intrinsic_reward(input_array, member)

        state_values = mean_rewards.reshape((resolution, resolution))

        fig, ax = plt.subplots(figsize=(8, 6))
        c = ax.imshow(state_values, extent=[0, grid_size, 0, grid_size], cmap='viridis', origin='lower')

        fig.colorbar(c, ax=ax)

        levels = np.linspace(state_values.min(), state_values.max(), 10)
        contour = ax.contour(X, Y, state_values, levels=levels, colors='white', linewidths=0.5)
        ax.clabel(contour, fmt='%2.2f', colors='white', fontsize=8)

        ax.set_xlabel('X coordinate')
        ax.set_ylabel('Y coordinate')
        ax.set_title('Reward model state values')

        return fig, ax

    def grid_q_function(self, agent, num=100, grid_size=10, resolution=100, sample_actions=False):
        x = np.linspace(0, grid_size, resolution)
        y = np.linspace(0, grid_size, resolution)
        X, Y = np.meshgrid(x, y)

        X_flat = X.flatten()
        Y_flat = Y.flatten()

        states = torch.FloatTensor(np.stack([X_flat, Y_flat], axis=1)).to(agent.device)
        
        actions_list = []
        with torch.no_grad():
            for i in range(len(states)):
                    with utils.eval_mode(agent):
                        dist = agent.actor(states[i].unsqueeze(0))
                        action = dist.sample() if sample_actions else dist.mean 
                        actions_list.append(action)

        actions = torch.cat(actions_list, dim=0).clamp(*agent.action_range)

        with torch.no_grad():
            with utils.eval_mode(agent):
                if hasattr(agent, 'ext_critic'):
                    q1_values, q2_values = agent.ext_critic(states, actions)
                else:
                    q1_values, q2_values = agent.critic(states, actions)
                q_values = torch.min(q1_values, q2_values).cpu().numpy() 

        q_values = q_values.reshape((resolution, resolution))

        fig, ax = plt.subplots(figsize=(8, 6))
        c = ax.imshow(q_values, extent=[0, grid_size, 0, grid_size], cmap='viridis', origin='lower')

        fig.colorbar(c, ax=ax)

        levels = np.linspace(q_values.min(), q_values.max(), 10)
        contour = ax.contour(X, Y, q_values, levels=levels, colors='white', linewidths=0.5)
        ax.clabel(contour, fmt='%2.2f', colors='white', fontsize=8)

        ax.set_xlabel('X coordinate')
        ax.set_ylabel('Y coordinate')
        ax.set_title('SAC Agent Q-function (Policy Sampled Actions)')

        return fig, ax


    def grid_true_reward(self):
        env = self.env
        fig, ax = plt.subplots(figsize=(8, 6))
        x = np.linspace(0, env.width, 100)
        y = np.linspace(0, env.height, 100)
        
        X, Y = np.meshgrid(x, y)
        rewards = -np.sqrt((X - (env.width))**2 + (Y - (env.height))**2)
        
        ax.imshow(rewards, extent=[0, env.width, 0, env.height], origin='lower', cmap='viridis', interpolation='nearest')
        fig.colorbar(ax.imshow(rewards, extent=[0, env.width, 0, env.height], origin='lower', cmap='viridis', interpolation='nearest'), ax=ax, label='Reward')

        # Draw the walls
        for wall in env.walls:
            ax.plot([wall[0], wall[2]], [wall[1], wall[3]], color='black', linewidth=3)

        ax.set_xlim(0, env.width)
        ax.set_ylim(0, env.height)
        ax.grid(True, which='both')
        ax.set_xticks(np.arange(0, env.width+1, 1))
        ax.set_yticks(np.arange(0, env.height+1, 1))
        
        ax.set_title('Continuous Grid Environment')
        ax.set_xlabel('X Position')
        ax.set_ylabel('Y Position')


        return fig, ax

    def plot_query(self, t1, t2, grid_size=10):
        points1 = t1
        points2 = t2 
        
        fig, ax = plt.subplots(figsize=(8, 6))

        colors1 = np.linspace(0.2, 1, len(points1))
        colors2 = np.linspace(0.2, 1, len(points2))

        for i, point in enumerate(points1[:-1]):
            plt.plot(points1[i:i+2, 0], points1[i:i+2, 1], color=plt.cm.viridis(colors1[i]))
            plt.scatter(point[0], point[1], color=plt.cm.viridis(colors1[i]), marker='o')

        # Plot the last point of the first trajectory
        plt.scatter(points1[-1, 0], points1[-1, 1], color=plt.cm.viridis(colors1[-1]), marker='o')

        for i, point in enumerate(points2[:-1]):
            plt.plot(points2[i:i+2, 0], points2[i:i+2, 1], color=plt.cm.plasma(colors2[i]), linestyle='dashed')
            plt.scatter(point[0], point[1], color=plt.cm.plasma(colors2[i]), marker='o')

        plt.scatter(points2[-1, 0], points2[-1, 1], color=plt.cm.plasma(colors2[-1]), marker='o')


        ax.set_xlim(0, grid_size)
        ax.set_ylim(0, grid_size)

        ax.set_xlabel('X coordinate')
        ax.set_ylabel('Y coordinate')
        ax.set_title('Query')

        return fig, ax
    
    def plot_all_queries(self, trajectories, grid_size=10):
        fig, ax = plt.subplots(figsize=(8, 6))
        
        num_trajectories = len(trajectories)
        color_map = plt.cm.viridis  


        for idx, (t1, t2) in enumerate(trajectories):

            alpha = (idx + 1) / num_trajectories 
            color = color_map(alpha) 
            
            for i in range(len(t1) - 1):
                ax.plot(t1[i:i+2, 0], t1[i:i+2, 1], color=color, alpha=alpha)
                ax.scatter(t1[i, 0], t1[i, 1], color=color, marker='o', alpha=alpha)
            ax.scatter(t1[-1, 0], t1[-1, 1], color=color, marker='o', alpha=alpha)
            
            for i in range(len(t2) - 1):
                ax.plot(t2[i:i+2, 0], t2[i:i+2, 1], color=color, linestyle='dashed', alpha=alpha)
                ax.scatter(t2[i, 0], t2[i, 1], color=color, marker='o', alpha=alpha)
            ax.scatter(t2[-1, 0], t2[-1, 1], color=color, marker='o', alpha=alpha)
        
        ax.set_xlim(0, grid_size)
        ax.set_ylim(0, grid_size)

        ax.set_xlabel('X coordinate')
        ax.set_ylabel('Y coordinate')
        ax.set_title('Query')

        return fig, ax

    def plot_trajectories(self, rm, index, grid_size=10):
        sequences = rm.inputs[index]

        fig, ax = fig, ax = plt.subplots(figsize=(8, 6))

        num_points = len(sequences[0])
        for seq in sequences:
                if len(seq) == num_points:
                    colors = np.linspace(0, 1, num_points)
                    for i in range(num_points - 1):
                        plt.plot(seq[i:i+2, 0], seq[i:i+2, 1], color=plt.cm.jet(colors[i]))

        ax.set_xticks(np.arange(0, grid_size+1, 1))
        ax.set_yticks(np.arange(0, grid_size+1, 1))
        ax.grid(True)

        plt.xlabel('X-axis')
        plt.ylabel('Y-axis')
        plt.title('Trajectories')

        return fig, ax

    def visualize_cumulative_rewards(self, queries):
        sa_t_1, sa_t_2, r_t_1, r_t_2 = queries

        r_t_1 = np.array(r_t_1)  
        r_t_2 = np.array(r_t_2)  

        cumulative_r_t_1 = np.cumsum(r_t_1, axis=1)  
        cumulative_r_t_2 = np.cumsum(r_t_2, axis=1)  
                
        fig, ax = plt.subplots(5, 2, figsize=(20, 20)) 

        num_queries = sa_t_1.shape[0]
        for i in range(num_queries):
            row, col = divmod(i, 2)
            ax[row, col].plot(cumulative_r_t_1[i], label=f'Trajectory {i+1} r_t_1', alpha=0.6, linestyle='-', marker='o')
            ax[row, col].plot(cumulative_r_t_2[i], label=f'Trajectory {i+1} r_t_2', alpha=0.6, linestyle='--', marker='x')
            ax[row, col].set_xlabel('Time Steps')
            ax[row, col].set_ylabel('Cumulative Sum of Rewards')
            ax[row, col].set_title(f'Trajectory {i + 1}')
            ax[row, col].legend()

        plt.tight_layout()
        plt.close(fig)
        return fig, ax
    
    def maze_state_distribution(self, obs):       
        fig, ax = plt.subplots(figsize=(8, 8), dpi=100)
        
        ax.set_facecolor('white')
        
        verts = [
            # Outer rectangle minus U-shape
            (-1.5, -1.5), # bottom-left corner
            (1.5, -1.5),  # bottom-right corner
            (1.5, 1.5),   # top-right corner
            (-1.5, 1.5),  # top-left corner
            (-1.5, 0.5),  # left side, entrance to U
            (0.5, 0.5),   # top of U
            (0.5, -0.5),  # right side of U
            (-1.5, -0.5), # bottom of U
            (-1.5, -1.5), # back to start
        ]
        
        maze_boundary = Path(verts, closed=True)
        self.plot_antmaze_template(ax)
        positions = np.array([[o[0], o[1]] for o in obs if not np.isnan(o[0]) and not np.isnan(o[1])])
        
        if len(positions) > 0:
            heatmap, xedges, yedges = np.histogram2d(
                positions[:, 0], 
                positions[:, 1], 
                bins=40, 
                range=[[-2, 2], [-2, 2]]
            )
            
            X, Y = np.meshgrid((xedges[1:] + xedges[:-1])/2, (yedges[1:] + yedges[:-1])/2)
            X_flat, Y_flat = X.flatten(), Y.flatten()
            
            points = np.vstack((X_flat, Y_flat)).T
            mask = np.logical_not(maze_boundary.contains_points(points)).reshape(X.shape)
            
            masked_heatmap = np.ma.array(heatmap.T, mask=mask)
            
            cmap = plt.cm.viridis.copy()
            cmap.set_bad('white', 1.0)
            
            extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]
            im = ax.imshow(masked_heatmap, cmap=cmap, extent=extent, origin='lower', alpha=0.8)
            
            cbar = fig.colorbar(im, ax=ax)
            cbar.set_label('Visitation Count')
            
            if hasattr(self, 'start_pos') and self.start_pos is not None:
                ax.scatter(self.start_pos[0], self.start_pos[1], color='green', s=150, marker='o', label='Start')
            
            if hasattr(self, 'goal_pos') and self.goal_pos is not None:
                ax.scatter(self.goal_pos[0], self.goal_pos[1], color='red', s=150, marker='*', label='Goal')
        
        ax.set_xlim(-2, 2)
        ax.set_ylim(-2, 2)
        
        ax.set_title("State Visitation Distribution")
        ax.set_xlabel("X Position")
        ax.set_ylabel("Y Position")
        
        ax.grid(True, alpha=0.3)
        
        if (hasattr(self, 'start_pos') and self.start_pos is not None) or \
        (hasattr(self, 'goal_pos') and self.goal_pos is not None):
            ax.legend()
        
        return fig, ax

    def plot_antmaze_template(self, ax=None):        
        if ax is None:
            fig = plt.figure(figsize=(10, 10), dpi=100)
            ax = fig.add_subplot(111, aspect='equal')
        
        # Draw outer boundary
        # Bottom horizontal wall
        ax.plot([-1.5, 1.5], [-1.5, -1.5], 'k-', linewidth=2)
        # Right vertical wall
        ax.plot([1.5, 1.5], [-1.5, 1.5], 'k-', linewidth=2)
        # Top horizontal wall
        ax.plot([-1.5, 1.5], [1.5, 1.5], 'k-', linewidth=2)
        # Left bottom vertical wall
        ax.plot([-1.5, -1.5], [-1.5, -0.5], 'k-', linewidth=2)
        # Left top vertical wall
        ax.plot([-1.5, -1.5], [0.5, 1.5], 'k-', linewidth=2)
        
        # Draw inner U-shape walls
        # Bottom horizontal wall of the U
        ax.plot([-1.5, 0.5], [-0.5, -0.5], 'k-', linewidth=2)
        # Right vertical wall of the U
        ax.plot([0.5, 0.5], [-0.5, 0.5], 'k-', linewidth=2)
        # Top horizontal wall of the U
        ax.plot([-1.5, 0.5], [0.5, 0.5], 'k-', linewidth=2)
        
        return ax

    def maze_reward_model(self, reward_model, num=10, resolution=30, member=None):      
        x_min, x_max = -1.5, 1.5
        y_min, y_max = -1.5, 1.5
        
        x = np.linspace(x_min, x_max, resolution)
        y = np.linspace(y_min, y_max, resolution)
        X, Y = np.meshgrid(x, y)
        
        verts = [
            # Outer rectangle minus U-shape
            (-1.5, -1.5),  # bottom-left corner
            (1.5, -1.5),   # bottom-right corner
            (1.5, 1.5),    # top-right corner
            (-1.5, 1.5),   # top-left corner
            (-1.5, 0.5),   # left side, entrance to U
            (0.5, 0.5),    # top of U
            (0.5, -0.5),   # right side of U
            (-1.5, -0.5),  # bottom of U
            (-1.5, -1.5),  # back to start
        ]
        
        maze_boundary = Path(verts, closed=True)
        
        X_flat = X.flatten()
        Y_flat = Y.flatten()
        
        points = np.vstack((X_flat, Y_flat)).T
        mask = np.logical_not(maze_boundary.contains_points(points, radius=0.01))

        action_space_low = -1.0
        action_space_high = 1.0
        actions = np.random.uniform(action_space_low, action_space_high, size=(num, 2))
                
        try:
            batch_size = 100
            num_positions = len(X_flat)
            state_rewards = np.zeros(num_positions)
            actions_processed = 0
            
            for action_idx, action in enumerate(actions):
                for pos_start in range(0, num_positions, batch_size):
                    pos_end = min(pos_start + batch_size, num_positions)
                    batch_positions = np.array([[x, y] for x, y in zip(X_flat[pos_start:pos_end], Y_flat[pos_start:pos_end])])
                    
                    zeros = np.zeros((len(batch_positions), 2))
                    action_repeated = np.tile(action, (len(batch_positions), 1))
                    input_array = np.hstack([batch_positions, zeros, action_repeated])
                    
                    if member is not None:
                        batch_rewards = reward_model.r_hat_member(input_array, member).cpu().detach().numpy().flatten()
                    else:

                        batch_ensemble_rewards = []
                        for de in range(reward_model.de):
                            batch_de_rewards = reward_model.r_hat_member(input_array, de).cpu().detach().numpy().flatten()
                            batch_ensemble_rewards.append(batch_de_rewards)
                        batch_rewards = np.mean(batch_ensemble_rewards, axis=0)
                    
                    state_rewards[pos_start:pos_end] += batch_rewards
                
                actions_processed += 1

            
            if actions_processed > 0:
                state_rewards /= actions_processed
            
            state_values = state_rewards.reshape((resolution, resolution))
        
        except Exception as e:
            print(f"Error processing actions: {str(e)}")
            fig, ax = plt.subplots(figsize=(8, 8))
            ax.text(0.5, 0.5, f"Error: {str(e)}", ha='center', va='center')
            return fig, ax
        
        masked_state_values = np.ma.array(state_values, mask=mask.reshape(resolution, resolution))
        
        fig, ax = plt.subplots(figsize=(8, 8))
        
        ax.set_facecolor('white')
        
        self.plot_antmaze_template(ax)
        
        cmap = plt.cm.viridis.copy()
        cmap.set_bad('white', 1.0)
        
        c = ax.imshow(masked_state_values, extent=[x_min, x_max, y_min, y_max], 
                    cmap=cmap, origin='lower', alpha=0.8)
        
        fig.colorbar(c, ax=ax, label='Reward Value')
        
        try:
            valid_values = masked_state_values.compressed()
            if len(valid_values) > 0:
                levels = np.linspace(valid_values.min(), valid_values.max(), 10)
                if np.all(np.diff(levels) > 0):
                    contour = ax.contour(X, Y, masked_state_values, levels=levels, 
                                    colors='white', linewidths=0.5)
                    ax.clabel(contour, fmt='%2.2f', colors='white', fontsize=8)
        except (ValueError, RuntimeWarning) as e:
            print(f"Skipping contour lines due to error: {str(e)}")
        
        ax.set_xlabel('X coordinate')
        ax.set_ylabel('Y coordinate')
        ax.set_title('Reward Model State Values')
        
        ax.set_xlim(-2.0, 2.0)
        ax.set_ylim(-2.0, 2.0)
        
        return fig, ax

    def maze_q_function(self, agent, resolution=40, sample_actions=False):

        x_min, x_max = -2, 2
        y_min, y_max = -2, 2
        
        x = np.linspace(x_min, x_max, resolution)
        y = np.linspace(y_min, y_max, resolution)
        X, Y = np.meshgrid(x, y)
        
        verts = [
            # Outer rectangle minus U-shape
            (-1.5, -1.5),  # bottom-left corner
            (1.5, -1.5),   # bottom-right corner
            (1.5, 1.5),    # top-right corner
            (-1.5, 1.5),   # top-left corner
            (-1.5, 0.5),   # left side, entrance to U
            (0.5, 0.5),    # top of U
            (0.5, -0.5),   # right side of U
            (-1.5, -0.5),  # bottom of U
            (-1.5, -1.5),  # back to start
        ]
        
        maze_boundary = Path(verts, closed=True)
        
        X_flat = X.flatten()
        Y_flat = Y.flatten()
        
        points = np.vstack((X_flat, Y_flat)).T
        mask = np.logical_not(maze_boundary.contains_points(points))
        
        states = torch.FloatTensor(np.hstack([
            np.vstack([X_flat, Y_flat]).T,  # Position (x, y)
            np.zeros((len(X_flat), 2))      # Velocity (vx, vy) = (0, 0)
        ])).to(agent.device)
        
        # Get actions from policy
        actions_list = []
        with torch.no_grad():
            for i in range(0, len(states), 100): 
                batch = states[i:i+100]
                with utils.eval_mode(agent):
                    dist = agent.actor(batch)
                    action = dist.sample() if sample_actions else dist.mean 
                    actions_list.append(action)
        
        actions = torch.cat(actions_list, dim=0).clamp(*agent.action_range)
        
        # Get Q-values
        q_values = []
        with torch.no_grad():
            with utils.eval_mode(agent):
                for i in range(0, len(states), 100):  
                    batch_states = states[i:i+100]
                    batch_actions = actions[i:i+100]
                    
                    if hasattr(agent, 'ext_critic'):
                        q1_batch, q2_batch = agent.ext_critic(batch_states, batch_actions)
                    else:
                        q1_batch, q2_batch = agent.critic(batch_states, batch_actions)
                    
                    q_batch = torch.min(q1_batch, q2_batch).cpu().numpy()
                    q_values.append(q_batch)
        
        q_values = np.concatenate(q_values).flatten()
        
        # Reshape Q-values to match grid
        q_values = q_values.reshape((resolution, resolution))
        
        # Mask out areas outside the maze
        masked_q_values = np.ma.array(q_values, mask=mask.reshape(resolution, resolution))
        
        fig, ax = plt.subplots(figsize=(8, 8))
        
        ax.set_facecolor('white')
        
        self.plot_antmaze_template(ax)
        cmap = plt.cm.viridis.copy()
        cmap.set_bad('white', 1.0)
        
        c = ax.imshow(masked_q_values, extent=[x_min, x_max, y_min, y_max], 
                    cmap=cmap, origin='lower', alpha=0.8)
        
        fig.colorbar(c, ax=ax, label='Q-Value')
        
        try:
            valid_values = masked_q_values.compressed()
            if len(valid_values) > 0:
                levels = np.linspace(valid_values.min(), valid_values.max(), 10)
                if np.all(np.diff(levels) > 0):
                    contour = ax.contour(X, Y, masked_q_values, levels=levels, 
                                    colors='white', linewidths=0.5)
                    ax.clabel(contour, fmt='%2.2f', colors='white', fontsize=8)
        except (ValueError, RuntimeWarning) as e:
            print(f"Skipping contour lines due to error: {str(e)}")
        
        ax.set_xlabel('X coordinate')
        ax.set_ylabel('Y coordinate')
        ax.set_title('SAC Agent Q-function')
        
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        
        return fig, ax

    def maze_plot_trajectories(self, rm, index):
        fig, ax = plt.subplots(figsize=(8, 8))
        
        ax.set_facecolor('white')
        self.plot_antmaze_template(ax)
        
        sequences = rm.inputs
        
        if sequences:
            num_points = len(sequences[0])
            
            for seq in sequences:
                if len(seq) == num_points:
                    colors = np.linspace(0, 1, num_points)
                    
                    for i in range(num_points - 1):
                        plt.plot(seq[i:i+2, 0], seq[i:i+2, 1], color=plt.cm.jet(colors[i]), linewidth=1.5)
                    
                    plt.scatter(seq[0, 0], seq[0, 1], color='green', s=50, marker='o')
                    plt.scatter(seq[-1, 0], seq[-1, 1], color='red', s=50, marker='x')
        
        ax.set_xlim(-2, 2)
        ax.set_ylim(-2, 2)
        
        ax.set_xlabel('X coordinate')
        ax.set_ylabel('Y coordinate')
        ax.set_title(f'Trajectories')
        
        return fig, ax

    def maze_reward_diayn(self, discriminator, resolution=40, member=None):
        x_min, x_max = -2, 2
        y_min, y_max = -2, 2

        x = np.linspace(x_min, x_max, resolution)
        y = np.linspace(y_min, y_max, resolution)
        X, Y = np.meshgrid(x, y)
        
        verts = [
            # Outer rectangle minus U-shape
            (-1.5, -1.5),  # bottom-left corner
            (1.5, -1.5),   # bottom-right corner
            (1.5, 1.5),    # top-right corner
            (-1.5, 1.5),   # top-left corner
            (-1.5, 0.5),   # left side, entrance to U
            (0.5, 0.5),    # top of U
            (0.5, -0.5),   # right side of U
            (-1.5, -0.5),  # bottom of U
            (-1.5, -1.5),  # back to start
        ]
        
        maze_boundary = Path(verts, closed=True)

        X_flat = X.flatten()
        Y_flat = Y.flatten()
        
        points = np.vstack((X_flat, Y_flat)).T
        mask = np.logical_not(maze_boundary.contains_points(points))
        
        try:
            input_array = np.array([[x, y, 0.0, 0.0] for x, y in zip(X_flat, Y_flat)])
            mean_rewards = discriminator.compute_intrinsic_reward(input_array, member)
        
        except (RuntimeError, ValueError) as e:
            print(f"Using positions only due to error: {str(e)}")
            input_array = np.array([[x, y] for x, y in zip(X_flat, Y_flat)])
            mean_rewards = discriminator.compute_intrinsic_reward(input_array, member)
        
        state_values = mean_rewards.reshape((resolution, resolution))
        
        masked_state_values = np.ma.array(state_values, mask=mask.reshape(resolution, resolution))
        
        fig, ax = plt.subplots(figsize=(8, 8))
        
        ax.set_facecolor('white')
        
        self.plot_antmaze_template(ax)
        
        cmap = plt.cm.viridis.copy()
        cmap.set_bad('white', 1.0)
        
        c = ax.imshow(masked_state_values, extent=[x_min, x_max, y_min, y_max], 
                    cmap=cmap, origin='lower', alpha=0.8)
        
        fig.colorbar(c, ax=ax, label='DIAYN Reward')
        
        try:
            valid_values = masked_state_values.compressed()
            if len(valid_values) > 0:
                levels = np.linspace(valid_values.min(), valid_values.max(), 10)
                if np.all(np.diff(levels) > 0):
                    contour = ax.contour(X, Y, masked_state_values, levels=levels, 
                                    colors='white', linewidths=0.5)
                    ax.clabel(contour, fmt='%2.2f', colors='white', fontsize=8)
        except (ValueError, RuntimeWarning) as e:
            print(f"Skipping contour lines due to error: {str(e)}")
        
        ax.set_xlabel('X coordinate')
        ax.set_ylabel('Y coordinate')
        ax.set_title(f'DIAYN Discriminator Rewards (Skill {member})' if member is not None else 'DIAYN Discriminator Rewards')
        
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        
        return fig, ax


    def maze_velocity_distribution(self, obs):
        fig, axs = plt.subplots(1, 2, figsize=(16, 7), dpi=100)
        for ax in axs:
            ax.set_facecolor('white')
        
        verts = [
            # Outer rectangle minus U-shape
            (-1.5, -1.5), # bottom-left corner
            (1.5, -1.5),  # bottom-right corner
            (1.5, 1.5),   # top-right corner
            (-1.5, 1.5),  # top-left corner
            (-1.5, 0.5),  # left side, entrance to U
            (0.5, 0.5),   # top of U
            (0.5, -0.5),  # right side of U
            (-1.5, -0.5), # bottom of U
            (-1.5, -1.5), # back to start
        ]
        
        maze_boundary = Path(verts, closed=True)

        for ax in axs:
            self.plot_antmaze_template(ax)
        
        valid_obs = []
        for o in obs:
            if len(o) >= 4 and not np.isnan(o[0]) and not np.isnan(o[1]) and not np.isnan(o[2]) and not np.isnan(o[3]):
                valid_obs.append(o)
                
        if not valid_obs:
            for ax in axs:
                ax.text(0, 0, "No valid velocity data", ha='center', va='center', fontsize=14)
            return fig, axs
        
        valid_obs = np.array(valid_obs)
        positions = valid_obs[:, :2]  # x, y positions
        velocities = valid_obs[:, 2:4]  # x, y velocities
        
        velocity_magnitude = np.sqrt(velocities[:, 0]**2 + velocities[:, 1]**2)
        velocity_direction = np.arctan2(velocities[:, 1], velocities[:, 0])  # in radians
        
        x_edges = np.linspace(-2, 2, 40+1)
        y_edges = np.linspace(-2, 2, 40+1)
        
        position_counts, _, _ = np.histogram2d(
            positions[:, 0], 
            positions[:, 1], 
            bins=[x_edges, y_edges]
        )
        position_counts = np.maximum(position_counts, 1)  # Avoid division by zero
        
        x_centers = (x_edges[1:] + x_edges[:-1])/2
        y_centers = (y_edges[1:] + y_edges[:-1])/2
        X, Y = np.meshgrid(x_centers, y_centers)
        
        X_flat, Y_flat = X.flatten(), Y.flatten()
        points = np.vstack((X_flat, Y_flat)).T
        mask = np.logical_not(maze_boundary.contains_points(points)).reshape(X.shape)
        
        avg_magnitude = np.zeros_like(position_counts)
        avg_vx = np.zeros_like(position_counts)
        avg_vy = np.zeros_like(position_counts)
        
        for i, (pos, vel_mag, vx, vy) in enumerate(zip(positions, velocity_magnitude, velocities[:, 0], velocities[:, 1])):
            x_idx = np.digitize(pos[0], x_edges) - 1
            y_idx = np.digitize(pos[1], y_edges) - 1
            if 0 <= x_idx < avg_magnitude.shape[0] and 0 <= y_idx < avg_magnitude.shape[1]:
                avg_magnitude[x_idx, y_idx] += vel_mag
                avg_vx[x_idx, y_idx] += vx
                avg_vy[x_idx, y_idx] += vy
        
        avg_magnitude = avg_magnitude / position_counts
        avg_vx = avg_vx / position_counts
        avg_vy = avg_vy / position_counts
        
        masked_magnitude = np.ma.array(avg_magnitude.T, mask=mask)
        masked_vx = np.ma.array(avg_vx.T, mask=mask)
        masked_vy = np.ma.array(avg_vy.T, mask=mask)

        cmap = plt.cm.viridis.copy()
        cmap.set_bad('white', 1.0)
        
        extent = [x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]]
        im1 = axs[0].imshow(masked_magnitude, cmap=cmap, extent=extent, origin='lower', alpha=0.8)
        
        cbar1 = fig.colorbar(im1, ax=axs[0])
        cbar1.set_label('Average Velocity Magnitude')
        
        downsample = 2 
        masked_vx_ds = masked_vx[::downsample, ::downsample]
        masked_vy_ds = masked_vy[::downsample, ::downsample]
        X_ds = X[::downsample, ::downsample]
        Y_ds = Y[::downsample, ::downsample]
        
        magnitude_ds = np.sqrt(masked_vx_ds**2 + masked_vy_ds**2)
        normalized_vx = masked_vx_ds / (magnitude_ds + 1e-10) 
        normalized_vy = masked_vy_ds / (magnitude_ds + 1e-10)
        
        quiver = axs[1].quiver(
            X_ds, Y_ds, normalized_vx, normalized_vy,
            magnitude_ds, cmap=cmap, 
            scale=25, width=0.004,
            clim=[masked_magnitude.min(), masked_magnitude.max()]
        )
        
        cbar2 = fig.colorbar(quiver, ax=axs[1])
        cbar2.set_label('Velocity Magnitude')
        
        axs[0].set_title("Average Velocity Magnitude")
        axs[1].set_title("Velocity Direction")
        
        for ax in axs:
            ax.set_xlabel("X Position")
            ax.set_ylabel("Y Position")
            ax.set_xlim(-2, 2)
            ax.set_ylim(-2, 2)
            ax.grid(True, alpha=0.3)
        
        fig.tight_layout()
        return fig, axs
    
    def maze_reward_cardinal_velocities(self, reward_model, velocity_magnitude=3.0, num_actions=100, resolution=30, member=None):
        start_time = time.time()
        
        cardinal_velocities = [
            (0, velocity_magnitude),  # North (up)
            (velocity_magnitude, 0),  # East (right)
            (0, -velocity_magnitude), # South (down)
            (-velocity_magnitude, 0)  # West (left)
        ]
        
        direction_names = ["(Up)", "(Right)", "(Down)", "(Left)"]
        
        x_min, x_max = -1.5, 1.5
        y_min, y_max = -1.5, 1.5
        
        x = np.linspace(x_min, x_max, resolution)
        y = np.linspace(y_min, y_max, resolution)
        X, Y = np.meshgrid(x, y)
        
        verts = [
            # Outer rectangle minus U-shape
            (-1.5, -1.5), # bottom-left corner
            (1.5, -1.5),  # bottom-right corner
            (1.5, 1.5),   # top-right corner
            (-1.5, 1.5),  # top-left corner
            (-1.5, 0.5),  # left side, entrance to U
            (0.5, 0.5),   # top of U
            (0.5, -0.5),  # right side of U
            (-1.5, -0.5), # bottom of U
            (-1.5, -1.5), # back to start
        ]
        
        maze_boundary = Path(verts, closed=True)
        
        fig, axs = plt.subplots(2, 2, figsize=(15, 15))
        axs = axs.flatten()

        X_flat = X.flatten()
        Y_flat = Y.flatten()
        
        points = np.vstack((X_flat, Y_flat)).T
        mask = np.logical_not(maze_boundary.contains_points(points, radius=0.01))
        
        action_space_low = -1.0
        action_space_high = 1.0
        actions = np.random.uniform(action_space_low, action_space_high, size=(num_actions, 2))
        

        all_rewards = []
        
        reward_grids = []
        for i, (vx, vy) in enumerate(cardinal_velocities):
            try:
                batch_size = 100
                num_positions = len(X_flat)
                state_rewards = np.zeros(num_positions)
                
                for pos_start in range(0, num_positions, batch_size):
                    pos_end = min(pos_start + batch_size, num_positions)
                    batch_positions = np.array([[x, y] for x, y in zip(X_flat[pos_start:pos_end], Y_flat[pos_start:pos_end])])
                    
                    batch_rewards_sum = np.zeros(len(batch_positions))
                    actions_processed = 0
                    
                    for action in actions:
                        try:
                            velocity_array = np.tile([vx, vy], (len(batch_positions), 1))
                            action_array = np.tile(action, (len(batch_positions), 1))
                            input_array = np.hstack([batch_positions, velocity_array, action_array])
                            
                            if member is not None:
                                action_rewards = reward_model.r_hat_member(input_array, member).cpu().detach().numpy().flatten()
                            else:

                                action_ensemble_rewards = []
                                for de in range(reward_model.de):
                                    action_de_rewards = reward_model.r_hat_member(input_array, de).cpu().detach().numpy().flatten()
                                    action_ensemble_rewards.append(action_de_rewards)
                                action_rewards = np.mean(action_ensemble_rewards, axis=0)
                            
 
                            batch_rewards_sum += action_rewards
                            actions_processed += 1
                            
                        except Exception as e:
                            print(f"Error processing action: {str(e)}")
                            continue
                    
                    if actions_processed > 0:
                        batch_rewards_avg = batch_rewards_sum / actions_processed
                        state_rewards[pos_start:pos_end] = batch_rewards_avg
                    

                    if pos_start % (5 * batch_size) == 0:
                        progress = 100 * pos_end / num_positions
                
                reward_grid = state_rewards.reshape((resolution, resolution))
                masked_rewards = np.ma.array(reward_grid, mask=mask.reshape(resolution, resolution))
                reward_grids.append(masked_rewards)
                
                all_rewards.append(masked_rewards.compressed())
                
            except Exception as e:
                print(f"Error processing direction {direction_names[i]}: {str(e)}")
                reward_grid = np.zeros((resolution, resolution))
                masked_rewards = np.ma.array(reward_grid, mask=mask.reshape(resolution, resolution))
                reward_grids.append(masked_rewards)
        

        if all_rewards:
            all_rewards_flat = np.concatenate(all_rewards)
            vmin = np.min(all_rewards_flat)
            vmax = np.max(all_rewards_flat)
        else:
            vmin, vmax = -1, 1  
        

        cmap = plt.cm.viridis.copy()
        cmap.set_bad('white', 1.0)
        
        images = []
        for i, (masked_rewards, direction_name) in enumerate(zip(reward_grids, direction_names)):
            ax = axs[i]
            

            self.plot_antmaze_template(ax)
            

            im = ax.imshow(masked_rewards, extent=[x_min, x_max, y_min, y_max], 
                        cmap=cmap, origin='lower', alpha=0.8, vmin=vmin, vmax=vmax)
            images.append(im)
            

            ax.set_title(f"Reward with Velocity: {direction_name}", fontsize=12)
            ax.set_xlabel("X Position")
            ax.set_ylabel("Y Position")
            
            ax.set_xlim(-2.0, 2.0)
            ax.set_ylim(-2.0, 2.0)
            

            center_x, center_y = -1.0, -1.3  
            
            vx, vy = cardinal_velocities[i]
            

            arrow_scale = 0.15  
            ax.arrow(center_x, center_y, vx * arrow_scale, vy * arrow_scale, 
                    head_width=0.07, head_length=0.1, fc='red', ec='red', linewidth=2)
            
            ax.text(center_x + 0.05, center_y - 0.15, 
                f"v = ({vx:.1f}, {vy:.1f})", 
                color='black', fontsize=10, 
                bbox=dict(facecolor='white', alpha=0.7, boxstyle='round'))
            
            try:
                levels = np.linspace(vmin, vmax, 8)
                contour = ax.contour(X, Y, masked_rewards, levels=levels, 
                                colors='white', linewidths=0.5, alpha=0.7)
                ax.clabel(contour, fmt='%.2f', colors='white', fontsize=8)
            except:
                pass  
        

        fig.subplots_adjust(right=0.9)
        cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
        cbar = fig.colorbar(images[0], cax=cbar_ax)
        cbar.set_label('Reward Value')
        
        elapsed_time = time.time() - start_time
        fig.suptitle(
            f"Reward Model Response to Cardinal Velocity Directions\n" + 
            f"|v| = {velocity_magnitude}, Averaged over {num_actions} actions\n" +
            f"(Computation time: {elapsed_time:.1f}s)",
            fontsize=16, y=0.98
        )
        

        fig.tight_layout(rect=[0, 0, 0.9, 0.95])
        
        return fig, axs

    def maze_velocity_distribution_improved(self, obs):
        fig, axs = plt.subplots(1, 2, figsize=(16, 7), dpi=100)
        
    
        for ax in axs:
            ax.set_facecolor('white')
            
        wall_segments = [
            # Outer walls
            [(-1.5, -1.5), (1.5, -1.5)],   # Bottom horizontal
            [(1.5, -1.5), (1.5, 1.5)],     # Right vertical
            [(1.5, 1.5), (-1.5, 1.5)],     # Top horizontal
            [(-1.5, 1.5), (-1.5, 0.5)],    # Top left vertical
            [(-1.5, -0.5), (-1.5, -1.5)],  # Bottom left vertical
            
            # Inner U-shape walls
            [(-1.5, 0.5), (0.5, 0.5)],     # Top of U
            [(0.5, 0.5), (0.5, -0.5)],     # Right side of U
            [(0.5, -0.5), (-1.5, -0.5)]    # Bottom of U
        ]

        verts = [
            # Outer rectangle minus U-shape
            (-1.5, -1.5), # bottom-left corner
            (1.5, -1.5),  # bottom-right corner
            (1.5, 1.5),   # top-right corner
            (-1.5, 1.5),  # top-left corner
            (-1.5, 0.5),  # left side, entrance to U
            (0.5, 0.5),   # top of U
            (0.5, -0.5),  # right side of U
            (-1.5, -0.5), # bottom of U
            (-1.5, -1.5), # back to start
        ]
        

        maze_boundary = Path(verts, closed=True)

        valid_obs = []
        for o in obs:
            if len(o) >= 4 and not np.isnan(o[0]) and not np.isnan(o[1]) and not np.isnan(o[2]) and not np.isnan(o[3]):
                valid_obs.append(o)
                
        if not valid_obs:
            for ax in axs:
                ax.text(0, 0, "No valid velocity data", ha='center', va='center', fontsize=14)
            return fig, axs
        
        valid_obs = np.array(valid_obs)
        positions = valid_obs[:, :2]  # x, y positions
        velocities = valid_obs[:, 2:4]  # x, y velocities
        
        velocity_magnitude = np.sqrt(velocities[:, 0]**2 + velocities[:, 1]**2)
        
        max_vel = np.max(velocity_magnitude)
        mean_vel = np.mean(velocity_magnitude)
        std_vel = np.std(velocity_magnitude)
        median_vel = np.median(velocity_magnitude)
        
        near_clip_count = np.sum(np.abs(velocities) > 4.8)  # Count components within 0.2 of clip boundary
        near_clip_percent = 100 * near_clip_count / (len(velocities) * 2)  # Times 2 for x and y components
        
        x_edges = np.linspace(-2, 2, 40+1)
        y_edges = np.linspace(-2, 2, 40+1)
        
        position_counts, _, _ = np.histogram2d(
            positions[:, 0], 
            positions[:, 1], 
            bins=[x_edges, y_edges]
        )
        position_counts = np.maximum(position_counts, 1) 
        
        x_centers = (x_edges[1:] + x_edges[:-1])/2
        y_centers = (y_edges[1:] + y_edges[:-1])/2
        X, Y = np.meshgrid(x_centers, y_centers)
        
        X_flat, Y_flat = X.flatten(), Y.flatten()
        points = np.vstack((X_flat, Y_flat)).T
        mask = np.logical_not(maze_boundary.contains_points(points)).reshape(X.shape)
        
        avg_magnitude = np.zeros_like(position_counts)
        avg_vx = np.zeros_like(position_counts)
        avg_vy = np.zeros_like(position_counts)
        
        for i, (pos, vel_mag, vx, vy) in enumerate(zip(positions, velocity_magnitude, velocities[:, 0], velocities[:, 1])):
            x_idx = np.digitize(pos[0], x_edges) - 1
            y_idx = np.digitize(pos[1], y_edges) - 1
            if 0 <= x_idx < avg_magnitude.shape[0] and 0 <= y_idx < avg_magnitude.shape[1]:
                avg_magnitude[x_idx, y_idx] += vel_mag
                avg_vx[x_idx, y_idx] += vx
                avg_vy[x_idx, y_idx] += vy
        
        avg_magnitude = avg_magnitude / position_counts
        avg_vx = avg_vx / position_counts
        avg_vy = avg_vy / position_counts

        masked_magnitude = np.ma.array(avg_magnitude.T, mask=mask)
        masked_vx = np.ma.array(avg_vx.T, mask=mask)
        masked_vy = np.ma.array(avg_vy.T, mask=mask)
        

        cmap = plt.cm.plasma.copy()  
        cmap.set_bad('white', 1.0)
        

        vmax = np.sqrt(50)  
        

        extent = [x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]]
        im1 = axs[0].imshow(masked_magnitude, cmap=cmap, extent=extent, origin='lower', alpha=0.8, vmin=0, vmax=vmax)
        

        cbar1 = fig.colorbar(im1, ax=axs[0])
        cbar1.set_label('Average Velocity Magnitude (m/s)')
        

        for segment in wall_segments:
            axs[0].plot([segment[0][0], segment[1][0]], [segment[0][1], segment[1][1]], 'k-', linewidth=2)
        
        stats_text = (
            f"Max: {max_vel:.2f} m/s\n"
            f"Mean: {mean_vel:.2f} m/s\n"
            f"Median: {median_vel:.2f} m/s\n"
            f"% Near clip: {near_clip_percent:.1f}%"
        )
        axs[0].text(-1.9, 1.8, stats_text, fontsize=10,
                bbox=dict(facecolor='white', alpha=0.7, boxstyle='round'))
        

        downsample = 2 
        masked_vx_ds = masked_vx[::downsample, ::downsample]
        masked_vy_ds = masked_vy[::downsample, ::downsample]
        X_ds = X[::downsample, ::downsample]
        Y_ds = Y[::downsample, ::downsample]
        
        magnitude_ds = np.sqrt(masked_vx_ds**2 + masked_vy_ds**2)
        

        normalized_vx = masked_vx_ds / (magnitude_ds + 1e-10) 
        normalized_vy = masked_vy_ds / (magnitude_ds + 1e-10)
        

        quiver = axs[1].quiver(
            X_ds, Y_ds, normalized_vx, normalized_vy,
            magnitude_ds, cmap=cmap, 
            scale=20, width=0.005,
            clim=[0, vmax]  
        )
        
        for segment in wall_segments:
            axs[1].plot([segment[0][0], segment[1][0]], [segment[0][1], segment[1][1]], 'k-', linewidth=2)
        

        cbar2 = fig.colorbar(quiver, ax=axs[1])
        cbar2.set_label('Velocity Magnitude (m/s)')
        

        ref_vel = 5.0 
        ref_x, ref_y = -1.8, -1.8
        axs[1].arrow(ref_x, ref_y, 0.2, 0, head_width=0.07, head_length=0.05, fc='r', ec='r')
        axs[1].text(ref_x + 0.3, ref_y, f"{ref_vel} m/s", color='red', fontsize=10)
        
        axs[0].set_title("Average Velocity Magnitude")
        axs[1].set_title("Velocity Direction")
        
        for ax in axs:
            ax.set_xlabel("X Position")
            ax.set_ylabel("Y Position")
            ax.set_xlim(-2, 2)
            ax.set_ylim(-2, 2)
            ax.grid(True, alpha=0.3)
        
        fig.tight_layout()
        return fig, axs

    def plot_queries_rewards(self, sum_r_t_1, sum_r_t_2):

        max_values = np.maximum(sum_r_t_1, sum_r_t_2)
        min_values = np.minimum(sum_r_t_1, sum_r_t_2)
        differences = max_values - min_values

        def symmetric_diff(a, b):
            return 0.0 if a == b == 0 else abs(a - b) / ((abs(a) + abs(b)) / 2) * 100

        sym_diffs = [symmetric_diff(a, b) for a, b in zip(sum_r_t_1, sum_r_t_2)]


        fig, ax = plt.subplots(figsize=(12, 6))

        x = np.arange(len(sum_r_t_1))
        width = 0.35

        max_bars = ax.bar(x, max_values, width, color='#8884d8', label='Max Value')

        min_bars = ax.bar(x, min_values, width, color='#82ca9d', label='Min Value')

        diff_bars = ax.bar(x, differences, width, bottom=min_values, color='#d3d3d3', label='Difference')

        for i, (diff, max_val) in enumerate(zip(sym_diffs, max_values)):
            ax.annotate(f'{diff:.1f}%', xy=(i, max_val + 2), ha='center', fontsize=9)

        ax.set_xlabel('Pair Index')
        ax.set_ylabel('Values')
        ax.set_title('Queries rewards sum')
        ax.set_xticks(x)
        ax.set_xticklabels([f'Pair {i+1}' for i in range(len(x))])
        ax.legend()

        cell_text = []
        for i in range(len(sum_r_t_1)):
            cell_text.append([f'{sum_r_t_1[i]:.1f}', f'{sum_r_t_2[i]:.1f}', f'{sym_diffs[i]:.1f}%'])

        plt.table(cellText=cell_text,
                colLabels=['sum_r_t_1', 'sum_r_t_2', 'Sym Diff'],
                loc='bottom',
                bbox=[0.0, -0.40, 1.0, 0.25])

        plt.subplots_adjust(bottom=0.3)
        
        return fig, ax
