import os
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F
import hydra
import wandb
import utils
from tqdm import tqdm
from agent.sac_RIME import SACAgent, compute_state_entropy
from config.RIME import RIMEConfig
from replay_buffer import ReplayBuffer
from reward_model_RIME import RIMERewardModel, set_device_RIME


class Workspace:
    def __init__(self, cfg):
        if cfg.wandb:
            wandb.init(project=cfg.wandb_project, entity=cfg.wandb_entity, config=cfg)
            wandb.run.name = f"{cfg.env}_{cfg.experiment}_{cfg.max_feedback}_{cfg.num_interact}_{cfg.seed}"
        self.work_dir = os.getcwd()
        print(f'workspace: {self.work_dir}')

        self.reward_tracker = utils.LogRes(f"{cfg.env}_{cfg.experiment}_{cfg.max_feedback}_{cfg.num_interact}_{cfg.seed}_{cfg.teacher_eps_equal}")
        self.reward_tracker.set_step(0)

        self.cfg = cfg

        utils.set_seed_everywhere(cfg.seed)
        self.device = torch.device(cfg.device)
        
        # make env
        if 'metaworld' in cfg.env:
            self.env = utils.make_metaworld_env(cfg)
            self.log_success = True
            k = 600
            tau = 0.001

            self.env.seed(cfg.seed)
            self.env.action_space.seed(cfg.seed)
            self.env.observation_space.seed(cfg.seed)
            self.env.goal_space.seed(cfg.seed)
        else:
            self.env = utils.make_env(cfg)
            self.log_success = False
            k = 60
            tau = 0.001
        
        obs_dim = self.env.observation_space.shape[0]
        action_dim = self.env.action_space.shape[0]
        action_range = [
            float(self.env.action_space.low.min()),
            float(self.env.action_space.high.max())
        ]
        self.agent = SACAgent(
            obs_dim, action_dim, action_range, cfg
        )

        self.replay_buffer = ReplayBuffer(
            self.env.observation_space.shape,
            self.env.action_space.shape,
            int(cfg.replay_buffer_capacity),
            self.device
        )
        
        # for logging
        self.total_feedback = 0
        self.labeled_feedback = 0
        self.step = 0
        self.last_train_acc = 0.0
        self.last_reward_train_steps = 0

        # instantiating the reward model
        self.reward_model = RIMERewardModel(
            cfg.seed,
            device=self.device,
            k=k,
            threshold_variance=cfg.threshold_variance,
            threshold_alpha=cfg.threshold_alpha,
            threshold_beta_init=cfg.threshold_beta_init,
            threshold_beta_min=cfg.threshold_beta_min,
            flipping_tau=tau,
            num_warmup_steps=int(1/3*cfg.max_feedback/cfg.reward_batch*cfg.least_reward_update+0.5),
            ds=self.env.observation_space.shape[0],
            da=self.env.action_space.shape[0],
            ensemble_size=cfg.ensemble_size,
            size_segment=cfg.segment,
            activation=cfg.activation, 
            lr=cfg.reward_lr,
            mb_size=cfg.reward_batch, 
            large_batch=cfg.large_batch, 
            label_margin=cfg.label_margin, 
            teacher_beta=cfg.teacher_beta, 
            teacher_gamma=cfg.teacher_gamma, 
            teacher_eps_mistake=cfg.teacher_eps_mistake, 
            teacher_eps_skip=cfg.teacher_eps_skip, 
            teacher_eps_equal=cfg.teacher_eps_equal,
        )
        
    def evaluate(self):
        average_episode_reward = 0
        average_true_episode_reward = 0
        success_rate = 0
        num_eval_episodes = self.cfg.num_eval_episodes
        
        for episode in range(num_eval_episodes):
            obs = self.env.reset()
            self.agent.reset()
            done = False
            episode_reward = 0
            true_episode_reward = 0
            if self.log_success:
                episode_success = 0

            while not done:
                with utils.eval_mode(self.agent):
                    action = self.agent.act(obs, sample=False)
                reward_hat = self.reward_model.r_hat(np.concatenate([obs, action], axis=-1))
                obs, reward, done, extra = self.env.step(action)
                
                episode_reward += reward_hat
                true_episode_reward += reward
                if self.log_success:
                    episode_success = max(episode_success, extra['success'])
                
            average_episode_reward += episode_reward
            average_true_episode_reward += true_episode_reward
            if self.log_success:
                success_rate += episode_success
            
        average_episode_reward /= num_eval_episodes
        average_true_episode_reward /= num_eval_episodes
        if self.log_success:
            success_rate /= num_eval_episodes
            success_rate *= 100.0

        if self.cfg.wandb:
            if self.log_success:
                wandb.log({'episode_reward': average_episode_reward,
                          'true_episode_reward': average_true_episode_reward,
                          'success_rate': success_rate})
            else:
                wandb.log({'episode_reward': average_episode_reward,
                          'true_episode_reward': average_true_episode_reward})

        return average_true_episode_reward, average_episode_reward, success_rate
    
    def learn_reward(self, first_flag=0):
                
        # get feedbacks
        labeled_queries = 0
        if first_flag == 1:
            # if it is first time to get feedback, need to use random sampling
            labeled_queries = self.reward_model.uniform_sampling()
        else:
            if self.cfg.feed_type == 0:
                labeled_queries = self.reward_model.uniform_sampling()
            elif self.cfg.feed_type == 1:
                labeled_queries = self.reward_model.disagreement_sampling()
            elif self.cfg.feed_type == 2:
                labeled_queries = self.reward_model.entropy_sampling()
            elif self.cfg.feed_type == 3:
                labeled_queries = self.reward_model.kcenter_sampling()
            elif self.cfg.feed_type == 4:
                labeled_queries = self.reward_model.kcenter_disagree_sampling()
            elif self.cfg.feed_type == 5:
                labeled_queries = self.reward_model.kcenter_entropy_sampling()
            elif self.cfg.feed_type == 6:
                labeled_queries = self.reward_model.uniform_sampling()
                raise NotImplementedError
        
        self.total_feedback += self.reward_model.mb_size
        self.labeled_feedback += labeled_queries
        
        train_acc = 0
        if self.labeled_feedback > 0:
            # update reward
            for epoch in range(self.cfg.reward_update):
                debug = False
                if epoch % 5 == 0 or epoch == self.cfg.reward_update - 1:
                    debug = True

                train_acc = self.reward_model.train_reward(debug=debug)
                total_acc = np.mean(train_acc)

                # early stop
                if total_acc > 0.98 and epoch > self.cfg.least_reward_update:
                    break

            self.last_train_acc = total_acc
            self.last_reward_train_steps = epoch + 1

            # Log reward model training accuracy
            if self.cfg.wandb:
                wandb.log({'train_acc': total_acc, 'labeled_feedback': self.labeled_feedback})

    def run(self):
        episode, episode_reward, done = 0, 0, True
        if self.log_success:
            episode_success = 0
        true_episode_reward = 0

        # store train returns of recent 10 episodes
        avg_train_true_return = deque([], maxlen=10)

        interact_count = 0
        with tqdm(total=self.cfg.num_train_steps) as pbar:
            while self.step < self.cfg.num_train_steps:

                # if done, evaluate & reset
                if done:
                    # evaluate agent periodically
                    if self.step > 0 and self.step % self.cfg.eval_frequency == 0:
                        ep_reward, ep_reward_hat, success_rate = self.evaluate()

                        self.reward_tracker.set_step(self.step)
                        log_dict = {
                            "true_episode_reward": ep_reward,
                            "episode_reward": ep_reward_hat,
                        }

                        # Add success rate if MetaWorld environment
                        if self.log_success:
                            log_dict["success_rate"] = success_rate

                        log_dict["train_acc"] = self.last_train_acc
                        log_dict["reward_train_steps"] = self.last_reward_train_steps
                        self.reward_tracker.log(log_dict)

                    obs = self.env.reset()
                    self.agent.reset()
                    done = False
                    episode_reward = 0
                    avg_train_true_return.append(true_episode_reward)
                    true_episode_reward = 0
                    if self.log_success:
                        episode_success = 0
                    episode_step = 0
                    episode += 1

                # sample action for data collection
                if self.step < self.cfg.num_seed_steps:
                    action = self.env.action_space.sample()
                else:
                    with utils.eval_mode(self.agent):
                        action = self.agent.act(obs, sample=True)

                # run training update
                if self.step == (self.cfg.num_seed_steps + self.cfg.num_unsup_steps):
                    # update schedule
                    if self.cfg.reward_schedule == 1:
                        frac = (self.cfg.num_train_steps-self.step) / self.cfg.num_train_steps
                        if frac == 0:
                            frac = 0.01
                    elif self.cfg.reward_schedule == 2:
                        frac = self.cfg.num_train_steps / (self.cfg.num_train_steps-self.step +1)
                    else:
                        frac = 1
                    self.reward_model.change_batch(frac)

                    # update margin --> not necessary / will be updated soon
                    new_margin = np.mean(avg_train_true_return) * (self.cfg.segment / self.env._max_episode_steps)
                    self.reward_model.set_teacher_thres_skip(new_margin)
                    self.reward_model.set_teacher_thres_equal(new_margin)

                    # relabel buffer due to training of reward model during unsup steps
                    self.replay_buffer.relabel_with_predictor(self.reward_model)

                    # first learn reward
                    self.reward_model.set_lr_schedule()
                    self.learn_reward(first_flag=1)

                    # relabel buffer
                    self.replay_buffer.relabel_with_predictor(self.reward_model)

                    # update agent
                    self.agent.update_after_reset(
                        self.replay_buffer, self.step,
                        gradient_update=self.cfg.reset_update,
                        policy_update=True)

                    # reset interact_count
                    interact_count = 0

                # 3 differences from above: first_flag, corner case, update method (reset critic)
                elif self.step > self.cfg.num_seed_steps + self.cfg.num_unsup_steps:
                    # update reward function
                    if self.total_feedback < self.cfg.max_feedback:
                        if interact_count == self.cfg.num_interact:
                            # update schedule
                            if self.cfg.reward_schedule == 1:
                                frac = (self.cfg.num_train_steps-self.step) / self.cfg.num_train_steps
                                if frac == 0:
                                    frac = 0.01
                            elif self.cfg.reward_schedule == 2:
                                frac = self.cfg.num_train_steps / (self.cfg.num_train_steps-self.step +1)
                            else:
                                frac = 1
                            self.reward_model.change_batch(frac)

                            if self.reward_model.teacher_eps_equal > 0:
                                self.reward_model.teacher_eps_equal -= self.cfg.teacher_eps_equal / (self.cfg.max_feedback // self.cfg.reward_batch)

                            # corner case: new total feed > max feed
                            if self.reward_model.mb_size + self.total_feedback > self.cfg.max_feedback:
                                self.reward_model.set_batch(self.cfg.max_feedback - self.total_feedback)

                            self.learn_reward()
                            self.replay_buffer.relabel_with_predictor(self.reward_model)
                            interact_count = 0

                    self.agent.update(self.replay_buffer, self.step, 1)

                # unsupervised exploration
                elif self.step > self.cfg.num_seed_steps:
                    self.agent.update_state_ent(
                        self.replay_buffer, self.step,
                        gradient_update=1, K=self.cfg.topK)

                    # update reward model to fit with intrinsic reward
                    for _ in range(5):
                        unsup_obs, full_obs, unsup_act, _, _, _, _ = self.replay_buffer.sample_state_ent(
                            self.agent.batch_size)

                        state_entropy = compute_state_entropy(unsup_obs, full_obs, k=self.cfg.topK)
                        norm_state_entropy = (state_entropy - self.agent.state_ent.mean) / self.agent.state_ent.std
                        scale = ((self.agent.s_ent_stats - self.agent.state_ent.mean) / self.agent.state_ent.std).abs().max()
                        norm_state_entropy /= scale

                        self.reward_model.opt.zero_grad()
                        unsup_rew_loss = 0.0
                        for member in range(self.reward_model.de):
                            rew_hat = self.reward_model.ensemble[member](torch.cat([unsup_obs, unsup_act], dim=-1).to(self.device))
                            unsup_rew_loss += F.mse_loss(rew_hat, norm_state_entropy.detach().to(self.device))
                        unsup_rew_loss.backward()
                        self.reward_model.opt.step()

                next_obs, reward, done, extra = self.env.step(action)
                reward_hat = self.reward_model.r_hat(np.concatenate([obs, action], axis=-1))

                # allow infinite bootstrap
                done = float(done)
                done_no_max = 0 if episode_step + 1 == self.env._max_episode_steps else done
                episode_reward += reward_hat
                true_episode_reward += reward

                if self.log_success:
                    episode_success = max(episode_success, extra['success'])

                # adding data to the reward training data
                self.reward_model.add_data(obs, action, reward, done)
                self.replay_buffer.add(
                    obs, action, reward_hat,
                    next_obs, done, done_no_max)

                obs = next_obs
                episode_step += 1
                self.step += 1
                interact_count += 1
                pbar.update(1)
        
        save_dir = os.path.join(self.work_dir, f'mistake_{self.cfg.teacher_eps_mistake}_seed_{self.cfg.seed}')
        os.makedirs(save_dir, exist_ok=True)
        self.agent.save(save_dir, self.step)
        self.reward_model.save(save_dir, self.step)


@hydra.main(config_path='config/train_RIME.yaml', strict=True)
def main(cfg):
    # Convert Hydra config to RIMEConfig format for compatibility
    class Args:
        def __init__(self, cfg):
            # Basic settings
            self.seed = cfg.seed
            self.device = cfg.device
            self.env = cfg.env

            # Teacher/feedback parameters
            self.eps_equal = cfg.teacher_eps_equal
            self.eps_mistake = cfg.teacher_eps_mistake
            self.teacher_gamma = cfg.teacher_gamma
            self.eps_skip = cfg.teacher_eps_skip

            # Training parameters
            self.unsup_steps = cfg.num_unsup_steps
            self.steps = cfg.num_train_steps
            self.num_interact = cfg.num_interact
            self.max_feedback = cfg.max_feedback
            self.batch_size = cfg.batch_size
            self.num_seed_steps = cfg.num_seed_steps
            self.replay_buffer_capacity = cfg.replay_buffer_capacity

            # Reward model parameters
            self.reward_batch = cfg.reward_batch
            self.reward_update = cfg.reward_update
            self.least_reward_update = cfg.least_reward_update
            self.ensemble_size = cfg.ensemble_size
            self.segment = cfg.segment
            self.activation = cfg.activation
            self.reward_lr = cfg.reward_lr
            self.large_batch = cfg.large_batch
            self.label_margin = cfg.label_margin
            self.reset_update = cfg.reset_update

            # Agent architecture parameters
            self.actor_lr = cfg.actor_lr
            self.critic_lr = cfg.critic_lr
            self.critic_hidden_dim = cfg.critic_hidden_dim
            self.critic_hidden_depth = cfg.critic_hidden_depth
            self.actor_hidden_dim = cfg.actor_hidden_dim
            self.actor_hidden_depth = cfg.actor_hidden_depth

            # Agent settings
            self.agent_name = cfg.agent_name
            self.discount = cfg.discount
            self.init_temperature = cfg.init_temperature
            self.alpha_lr = cfg.alpha_lr
            self.alpha_betas = cfg.alpha_betas
            self.actor_betas = cfg.actor_betas
            self.actor_update_frequency = cfg.actor_update_frequency
            self.critic_betas = cfg.critic_betas
            self.critic_tau = cfg.critic_tau
            self.critic_target_update_frequency = cfg.critic_target_update_frequency
            self.learnable_temperature = cfg.learnable_temperature
            self.actor_log_std_bounds = cfg.actor_log_std_bounds
            self.topK = cfg.topK
            self.outer_weight = cfg.outer_weight

            # Eval settings
            self.eval_frequency = cfg.eval_frequency
            self.num_eval_episodes = cfg.num_eval_episodes

            # RIME specific parameters
            self.threshold_variance = cfg.threshold_variance
            self.threshold_alpha = cfg.threshold_alpha
            self.feed_type = cfg.feed_type
            self.threshold_beta_init = cfg.threshold_beta_init
            self.threshold_beta_min = cfg.threshold_beta_min

            # Scheduling
            self.reward_schedule = cfg.reward_schedule
            self.gradient_update = cfg.gradient_update

            # Logging
            self.log_save_tb = cfg.log_save_tb
            self.log_frequency = cfg.log_frequency
            self.save_video = cfg.save_video

            # Wandb
            self.wandb = cfg.wandb
            self.wandb_project = cfg.wandb_project
            self.wandb_entity = cfg.wandb_entity
            self.experiment = cfg.experiment

    args = Args(cfg)
    rime_cfg = RIMEConfig(args)
    set_device_RIME(rime_cfg.device)
    workspace = Workspace(rime_cfg)  # Pass rime_cfg for agent/reward model initialization
    workspace.run()


if __name__ == '__main__':
    main()

