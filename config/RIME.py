from torch.cuda import is_available


class RIMEConfig:
    def __init__(self, args):
        # variable parameters
        self.seed = args.seed or 42
        self.device = args.device or ('cuda' if is_available() else 'cpu')
        self.teacher_eps_equal = args.eps_equal or 0.0
        self.teacher_eps_mistake = args.eps_mistake or 0.0
        self.teacher_beta = -1
        self.teacher_gamma = args.teacher_gamma or 1
        self.teacher_eps_skip = args.eps_skip or 0.0
        self.env = args.env or 'walker_walk'
        self.actor_lr = args.actor_lr or 0.0005
        self.critic_lr = args.critic_lr or 0.0005
        self.num_unsup_steps = args.unsup_steps or 9000
        self.num_train_steps = args.steps or 500000
        self.num_interact = args.num_interact or 20000  # frequency of teacher feedback
        self.max_feedback = args.max_feedback or 1000
        self.reward_batch = args.reward_batch or 100
        self.reward_update = args.reward_update or 50
        self.least_reward_update = args.least_reward_update or 5
        self.batch_size = args.batch_size or 1024  # 1024 for Walker, 512 for Meta-world
        self.critic_hidden_dim = args.critic_hidden_dim or 1024
        self.critic_hidden_depth = args.critic_hidden_depth or 2
        self.actor_hidden_dim = args.actor_hidden_dim or 1024
        self.actor_hidden_depth = args.actor_hidden_depth or 2
        self.threshold_variance = args.threshold_variance or 'kl'
        self.threshold_alpha = args.threshold_alpha or 1.0
        self.feed_type = args.feed_type or 0  # 0: random, 1: uncertainty, 2: entropy
        self.ensemble_size = args.ensemble_size or 3
        self.threshold_beta_init = args.threshold_beta_init or 2.0
        self.threshold_beta_min = args.threshold_beta_min or 0.1

        # agent settings (use args if available)
        self.agent_name = getattr(args, 'agent_name', 'sac')
        self.discount = getattr(args, 'discount', 0.99)
        self.init_temperature = getattr(args, 'init_temperature', 0.1)
        self.alpha_lr = getattr(args, 'alpha_lr', 1e-4)
        self.alpha_betas = getattr(args, 'alpha_betas', [0.9, 0.999])
        self.actor_betas = getattr(args, 'actor_betas', [0.9, 0.999])
        self.actor_update_frequency = getattr(args, 'actor_update_frequency', 1)
        self.critic_betas = getattr(args, 'critic_betas', [0.9, 0.999])
        self.critic_tau = getattr(args, 'critic_tau', 0.005)
        self.critic_target_update_frequency = getattr(args, 'critic_target_update_frequency', 2)
        self.learnable_temperature = getattr(args, 'learnable_temperature', True)
        self.actor_log_std_bounds = getattr(args, 'actor_log_std_bounds', [-5, 2])
        self.topK = getattr(args, 'topK', 5)
        self.outer_weight = getattr(args, 'outer_weight', 0.1)

        # steps settings (use args if available)
        self.replay_buffer_capacity = getattr(args, 'replay_buffer_capacity', self.num_train_steps)
        self.num_seed_steps = getattr(args, 'num_seed_steps', 1000)

        # eval settings (use args if available)
        self.eval_frequency = getattr(args, 'eval_frequency', 50000)
        self.num_eval_episodes = getattr(args, 'num_eval_episodes', 10)

        # reward model (use args if available)
        self.segment = getattr(args, 'segment', 50)
        self.activation = getattr(args, 'activation', 'tanh')
        self.reward_lr = getattr(args, 'reward_lr', 0.0003)
        self.large_batch = getattr(args, 'large_batch', 10)
        self.label_margin = getattr(args, 'label_margin', 0.0)
        self.reset_update = getattr(args, 'reset_update', 100)
        self.reward_hidden_dim = getattr(args, 'reward_hidden_dim', 0)

        # log settings (use args if available)
        self.log_save_tb = getattr(args, 'log_save_tb', False)
        self.log_frequency = getattr(args, 'log_frequency', 1000)
        self.eval_log_name = f'eval_RIME_mistake_{self.teacher_eps_mistake}_seed_{self.seed}'
        self.train_log_name = f'train_RIME_mistake_{self.teacher_eps_mistake}_seed_{self.seed}'

        # scheduling (use args if available)
        self.reward_schedule = getattr(args, 'reward_schedule', 0)

        # video recorder (use args if available)
        self.save_video = getattr(args, 'save_video', False)

        # Environment (use args if available)
        self.gradient_update = getattr(args, 'gradient_update', 1)

        # Wandb settings
        self.wandb = getattr(args, 'wandb', False)
        self.wandb_project = getattr(args, 'wandb_project', 'RLHB')
        self.wandb_entity = getattr(args, 'wandb_entity', None)
        self.experiment = getattr(args, 'experiment', 'RIME')
