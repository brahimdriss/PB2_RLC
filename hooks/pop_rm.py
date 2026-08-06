from typing import List, Tuple, Any
from contextlib import contextmanager

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import torch
import wandb

from gym.envs.classic_control.pendulum import PendulumEnv
from scipy.stats import gaussian_kde

from rlkit.envs.wrappers import ContinuousGridWorld

import utils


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
            

            for idx in range(rm.pop_size):
                fig, ax= self.maze_plot_trajectories(rm, idx)
                fig.tight_layout()
                wandb.log({f"Trajectories/Agent {idx}": wandb.Image(fig)})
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
        import matplotlib.pyplot as plt
        import numpy as np
        import matplotlib.patches as patches
        from matplotlib.path import Path
        
        fig, ax = plt.subplots(figsize=(8, 8), dpi=100)
        
        ax.set_facecolor('white')
        
        verts = [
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
        import matplotlib.pyplot as plt
        
        if ax is None:
            fig = plt.figure(figsize=(10, 10), dpi=100)
            ax = fig.add_subplot(111, aspect='equal')
        

        ax.plot([-1.5, 1.5], [-1.5, -1.5], 'k-', linewidth=2)
        ax.plot([1.5, 1.5], [-1.5, 1.5], 'k-', linewidth=2)
        ax.plot([-1.5, 1.5], [1.5, 1.5], 'k-', linewidth=2)
        ax.plot([-1.5, -1.5], [-1.5, -0.5], 'k-', linewidth=2)
        ax.plot([-1.5, -1.5], [0.5, 1.5], 'k-', linewidth=2)

        ax.plot([-1.5, 0.5], [-0.5, -0.5], 'k-', linewidth=2)
        ax.plot([0.5, 0.5], [-0.5, 0.5], 'k-', linewidth=2)
        ax.plot([-1.5, 0.5], [0.5, 0.5], 'k-', linewidth=2)
        
        return ax

    def maze_reward_model(self, reward_model, num=10, resolution=30, member=None):

        import matplotlib.pyplot as plt
        import numpy as np
        import torch
        from matplotlib.path import Path
        

        x_min, x_max = -1.5, 1.5
        y_min, y_max = -1.5, 1.5
        

        x = np.linspace(x_min, x_max, resolution)
        y = np.linspace(y_min, y_max, resolution)
        X, Y = np.meshgrid(x, y)

        verts = [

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
        
        print(f"Processing {len(X_flat)} positions with {len(actions)} actions")
        
        try:
            batch_size = 100
            num_positions = len(X_flat)
            state_rewards = np.zeros(num_positions)
            actions_processed = 0
            
            for action_idx, action in enumerate(actions):
                for pos_start in range(0, num_positions, batch_size):
                    pos_end = min(pos_start + batch_size, num_positions)
                    batch_positions = np.array([[x, y] for x, y in zip(X_flat[pos_start:pos_end], Y_flat[pos_start:pos_end])])
                    
                    # Try with state = [x, y, vx, vy, action_x, action_y] (6D)
                    zeros = np.zeros((len(batch_positions), 2))  # Zero velocity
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
                if action_idx % 10 == 0:
                    print(f"Processed {action_idx+1}/{len(actions)} actions")
            
            if actions_processed > 0:
                state_rewards /= actions_processed
            
            state_values = state_rewards.reshape((resolution, resolution))
        
        except Exception as e:
            print(f"Error processing actions: {str(e)}")
            # Return empty plot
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
        import matplotlib.pyplot as plt
        import numpy as np
        import torch
        import utils 
        from matplotlib.path import Path
        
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
            np.vstack([X_flat, Y_flat]).T,  
            np.zeros((len(X_flat), 2)) 
        ])).to(agent.device)
        
        actions_list = []
        with torch.no_grad():
            for i in range(0, len(states), 100): 
                batch = states[i:i+100]
                with utils.eval_mode(agent):
                    dist = agent.actor(batch)
                    action = dist.sample() if sample_actions else dist.mean 
                    actions_list.append(action)
        
        actions = torch.cat(actions_list, dim=0).clamp(*agent.action_range)
        
        q_values = []
        with torch.no_grad():
            with utils.eval_mode(agent):
                for i in range(0, len(states), 100):  # Process in batches
                    batch_states = states[i:i+100]
                    batch_actions = actions[i:i+100]
                    
                    if hasattr(agent, 'ext_critic'):
                        q1_batch, q2_batch = agent.ext_critic(batch_states, batch_actions)
                    else:
                        q1_batch, q2_batch = agent.critic(batch_states, batch_actions)
                    
                    q_batch = torch.min(q1_batch, q2_batch).cpu().numpy()
                    q_values.append(q_batch)
        
        q_values = np.concatenate(q_values).flatten()
        
        q_values = q_values.reshape((resolution, resolution))
        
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
        import matplotlib.pyplot as plt
        import numpy as np
        
        fig, ax = plt.subplots(figsize=(8, 8))
        
        ax.set_facecolor('white')
        
        self.plot_antmaze_template(ax)
        
        sequences = rm.inputs[index]
        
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
        ax.set_title(f'Trajectories (Ensemble Member {index})')
        
        return fig, ax

    def maze_reward_diayn(self, discriminator, resolution=40, member=None):
        import matplotlib.pyplot as plt
        import numpy as np
        import torch
        from matplotlib.path import Path
        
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
        
        # Set plot limits
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        
        return fig, ax
