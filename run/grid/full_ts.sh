# for seed in 12345 23451; do
# for seed in 12345 23451 34512 45123 51234; do
for params in "12345 0" "23451 0" "34512 1" "45123 1"; do
        seed=$(echo $params | cut -d' ' -f1)
        device=$(echo $params | cut -d' ' -f2)
		nohup python train_TS.py \
			env=ContGridWorld \
			experiment=TS-cam \
			double_q_critic.params.hidden_dim=64 \
			double_q_critic.params.hidden_depth=2 \
			diag_gaussian_actor.params.hidden_dim=64 \
			diag_gaussian_actor.params.hidden_depth=2 \
			agent.params.actor_lr=0.0005 \
			agent.params.critic_lr=0.0005 \
			gradient_update=1 \
			activation=tanh \
			num_unsup_steps=900 \
			num_train_steps=20000 \
			num_interact=2000 \
			max_feedback=10 \
			reward_batch=2 \
			reward_update=10000 \
			teacher_beta=-1 \
			teacher_gamma=1 \
			teacher_eps_mistake=0 \
			teacher_eps_skip=0 \
			teacher_eps_equal=0 \
			segment=20 \
			max_reward_buffer_size=10 \
			data_aug_ratio=20 \
			ensemble_size=3 \
			explore=false \
			her_ratio=0.5 \
			wandb=false \
			device=$device \
			seed=$seed \
			population_size=3 \
			gradient_update=1 \
			tpa=true \
			copy_agent=false \
			agent.params.beta_init=0 \
			disc.lr=0.00001 \
			disc.layernorm=false \
			wandb=false > logs/$seed.log &
done
