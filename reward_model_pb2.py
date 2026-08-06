import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data
import torch.optim as optim
import itertools
import tqdm
import copy
import scipy.stats as st
import os
import time

from scipy.stats import norm


def gen_net(in_size=1, out_size=1, H=128, n_layers=3, activation='tanh'):
    net = []
    for i in range(n_layers):
        net.append(nn.Linear(in_size, H))
        net.append(nn.LeakyReLU())
        in_size = H
    net.append(nn.Linear(in_size, out_size))
    if activation == 'tanh':
        net.append(nn.Tanh())
    elif activation == 'sig':
        net.append(nn.Sigmoid())
    else:
        net.append(nn.ReLU())

    return net

def KCenterGreedy(obs, full_obs, num_new_sample, device):
    selected_index = []
    current_index = list(range(obs.shape[0]))
    new_obs = obs
    new_full_obs = full_obs
    start_time = time.time()
    for count in range(num_new_sample):
        dist = compute_smallest_dist(new_obs, new_full_obs, device)
        max_index = torch.argmax(dist)
        max_index = max_index.item()
        
        if count == 0:
            selected_index.append(max_index)
        else:
            selected_index.append(current_index[max_index])
        current_index = current_index[0:max_index] + current_index[max_index+1:]
        
        new_obs = obs[current_index]
        new_full_obs = np.concatenate([
            full_obs, 
            obs[selected_index]], 
            axis=0)
    return selected_index

def compute_smallest_dist(obs, full_obs, device):
    obs = torch.from_numpy(obs).float()
    full_obs = torch.from_numpy(full_obs).float()
    batch_size = 100
    with torch.no_grad():
        total_dists = []
        for full_idx in range(len(obs) // batch_size + 1):
            full_start = full_idx * batch_size
            if full_start < len(obs):
                full_end = (full_idx + 1) * batch_size
                dists = []
                for idx in range(len(full_obs) // batch_size + 1):
                    start = idx * batch_size
                    if start < len(full_obs):
                        end = (idx + 1) * batch_size
                        dist = torch.norm(
                            obs[full_start:full_end, None, :].to(device) - full_obs[None, start:end, :].to(device), dim=-1, p=2
                        )
                        dists.append(dist)
                dists = torch.cat(dists, dim=1)
                small_dists = torch.torch.min(dists, dim=1).values
                total_dists.append(small_dists)
                
        total_dists = torch.cat(total_dists)
    return total_dists.unsqueeze(1)

class PopulationRewardModel:
    def __init__(self, 
                 ds,
                 da,
                 device,
                 ensemble_size=3, lr=3e-4, mb_size = 128, size_segment=1, 
                 max_size=100,
                 activation='tanh',
                 capacity=5e5,  
                 large_batch=1, label_margin=0.0, 
                 teacher_beta=-1, teacher_gamma=1, 
                 teacher_eps_mistake=0, 
                 teacher_eps_skip=0, 
                 teacher_eps_equal=0,
                 mu=1,
                 weight_factor=1.0,
                 adv_mu=2,
                 path=None,
                 data_aug_ratio=1,
                 hidden_size=256,
                 num_layers=3,
                 pop_size=3,
                 tpa=False,
                 replay_buffer=None,
                 disc=None):

        # train data is trajectories, must process to sa and s..   
        self.ds = ds
        self.da = da
        self.device = device
        self.de = ensemble_size
        self.lr = lr
        self.ensemble = []
        self.paramlst = []
        self.opt = None
        self.model = None
        self.max_size = max_size
        self.activation = activation
        self.size_segment = size_segment
        self.path = path
        self.data_aug_ratio = data_aug_ratio
        self.count = 0

        self.pop_size = pop_size
        self.tpa = tpa
        
        self.capacity = int(capacity)
        self.buffer_seg1 = np.empty((self.capacity, size_segment, self.ds+self.da), dtype=np.float32)
        self.buffer_seg2 = np.empty((self.capacity, size_segment, self.ds+self.da), dtype=np.float32)
        self.buffer_label = np.empty((self.capacity, 1), dtype=np.float32)
        self.buffer_mask = np.ones((self.capacity, 1), dtype=np.float32)
        self.buffer_index = 0
        self.buffer_full = False
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.construct_ensemble(hidden_size=hidden_size, num_layers=num_layers)
        self.inputs = [[] for _ in range(pop_size)]
        self.targets = [[] for _ in range(pop_size)]
        self.infos = []
        self.raw_actions = []
        self.img_inputs = []
        self.mb_size = mb_size
        self.origin_mb_size = mb_size
        self.train_batch_size = 128
        self.CEloss = nn.CrossEntropyLoss()
        self.CEloss_ = nn.CrossEntropyLoss(reduction="none")
        self.running_means = []
        self.running_stds = []
        self.best_seg = []
        self.best_label = []
        self.best_action = []
        self.large_batch = large_batch
        self.mu = mu
        self.weight_factor = weight_factor
        self.adv_mu = adv_mu
        self.obs_l = 0
        self.action_l = 0
        
        # new teacher
        self.teacher_beta = teacher_beta
        self.teacher_gamma = teacher_gamma
        self.teacher_eps_mistake = teacher_eps_mistake
        self.teacher_eps_equal = teacher_eps_equal
        self.teacher_eps_skip = teacher_eps_skip
        self.teacher_thres_skip = 0
        self.teacher_thres_equal = 0
        
        self.label_margin = label_margin
        self.label_target = 1 - 2*self.label_margin

        self.replay_buffer = replay_buffer
        self.disc = disc

        # For logging/visualisation
        self.last_sa_t_1 = None
        self.last_sa_t_2 = None
        self.last_labels = None
        self.last_infos_t_1 = None
        self.last_infos_t_2 = None

        self.last_put_sa_t_1 = []
        self.last_put_sa_t_2 = []
        self.last_put_infos_t_1 = []
        self.last_put_infos_t_2 = []
        self.last_put_labels = []
    
    def softXEnt_loss(self, input, target):
        logprobs = torch.nn.functional.log_softmax (input, dim = 1)
        return  -(target * logprobs).sum() / input.shape[0]
    
    def change_batch(self, new_frac):
        self.mb_size = int(self.origin_mb_size*new_frac)
    
    def set_batch(self, new_batch):
        self.mb_size = int(new_batch)
        
    def set_teacher_thres_skip(self, new_margin):
        self.teacher_thres_skip = new_margin * self.teacher_eps_skip
        
    def set_teacher_thres_equal(self, new_margin):
        self.teacher_thres_equal = new_margin * self.teacher_eps_equal
        
    def construct_ensemble(self, hidden_size, num_layers):
        for i in range(self.de):
            model = nn.Sequential(*gen_net(in_size=self.ds+self.da, 
                                           out_size=1, H=hidden_size, n_layers=num_layers, 
                                           activation=self.activation)).float().to(self.device)
            self.ensemble.append(model)
            self.paramlst.extend(model.parameters())
            
        self.opt = torch.optim.Adam(self.paramlst, lr = self.lr)
                
    def add_data(self, obs, act, rew, done, index, info):
        sa_t = np.concatenate([obs, act], axis=-1)
        r_t = rew
        
        flat_input = sa_t.reshape(1, self.da+self.ds)
        r_t = np.array(r_t)
        flat_target = r_t.reshape(1, 1)

        init_data = len(self.inputs[index]) == 0
        if init_data:
            self.inputs[index].append(flat_input)
            self.targets[index].append(flat_target)
            self.infos.append([info])
        elif done:
            self.inputs[index][-1] = np.concatenate([self.inputs[index][-1], flat_input])
            self.targets[index][-1] = np.concatenate([self.targets[index][-1], flat_target])
            self.infos[-1].append(info)
            # FIFO
            if len(self.inputs[index]) > self.max_size:
                self.inputs[index] = self.inputs[index][1:]
                self.targets[index] = self.targets[index][1:]
                self.infos = self.infos[1:]
            self.inputs[index].append([])
            self.targets[index].append([])
            self.infos.append([])
        else:
            if len(self.inputs[index][-1]) == 0:
                self.inputs[index][-1] = flat_input
                self.targets[index][-1] = flat_target
            else:
                self.inputs[index][-1] = np.concatenate([self.inputs[index][-1], flat_input])
                self.targets[index][-1] = np.concatenate([self.targets[index][-1], flat_target])
            self.infos[-1].append(info)

    def add_data_batch(self, obses, rewards):
        num_env = obses.shape[0]
        for index in range(num_env):
            self.inputs.append(obses[index])
            self.targets.append(rewards[index])
        
    def get_rank_probability(self, x_1, x_2):
        # get probability x_1 > x_2
        probs = []
        for member in range(self.de):
            probs.append(self.p_hat_member(x_1, x_2, member=member).cpu().numpy())
        probs = np.array(probs)
        
        return np.mean(probs, axis=0), np.std(probs, axis=0)
    
    def get_rank_discriminator(self, x_1, x_2, disc):
        r_1 = self.r_hat_batch(x_1)
        r_2 = self.r_hat_batch(x_2)
        r_1 = torch.from_numpy(np.sum(r_1, axis=1)).float().to(self.device)
        r_2 = torch.from_numpy(np.sum(r_2, axis=1)).float().to(self.device)
        # r_hat = torch.cat([r_1, r_2], axis=-1)
        labels = 1*(r_1 < r_2)
        snip1 = x_1.reshape(x_1.shape[0], -1)
        snip1 = torch.from_numpy(snip1).float().to(self.device)
        snip2 = x_2.reshape(x_2.shape[0], -1)
        snip2 = torch.from_numpy(snip2).float().to(self.device)
        p = disc(snip1, snip2, labels)

        return p.cpu().detach().numpy()
    
    def get_entropy(self, x_1, x_2):
        # get probability x_1 > x_2
        probs = []
        for member in range(self.de):
            probs.append(self.p_hat_entropy(x_1, x_2, member=member).cpu().numpy())
        probs = np.array(probs)
        return np.mean(probs, axis=0), np.std(probs, axis=0)

    def p_hat_member(self, x_1, x_2, member=-1):
        # softmaxing to get the probabilities according to eqn 1
        with torch.no_grad():
            r_hat1 = self.r_hat_member(x_1, member=member)
            r_hat2 = self.r_hat_member(x_2, member=member)
            r_hat1 = r_hat1.sum(axis=1)
            r_hat2 = r_hat2.sum(axis=1)
            r_hat = torch.cat([r_hat1, r_hat2], axis=-1)
        
        # taking 0 index for probability x_1 > x_2
        return F.softmax(r_hat, dim=-1)[:,0]

    def get_p_value(self, x_1, x_2):
        # get probability x_1 > x_2
        probs = []
        for member in range(self.de):
            probs.append(self.p_hat_member(x_1, x_2, member=member).cpu().numpy())
        probs = np.array(probs)
        return np.abs(np.mean(probs, axis=0) - 0.5)
    
    def p_hat_entropy(self, x_1, x_2, member=-1):
        # softmaxing to get the probabilities according to eqn 1
        with torch.no_grad():
            r_hat1 = self.r_hat_member(x_1, member=member)
            r_hat2 = self.r_hat_member(x_2, member=member)
            r_hat1 = r_hat1.sum(axis=1)
            r_hat2 = r_hat2.sum(axis=1)
            r_hat = torch.cat([r_hat1, r_hat2], axis=-1)
        
        ent = F.softmax(r_hat, dim=-1) * F.log_softmax(r_hat, dim=-1)
        ent = ent.sum(axis=-1).abs()
        return ent

    def r_hat_member(self, x, member=-1):
        # the network parameterizes r hat in eqn 1 from the paper
        return self.ensemble[member](torch.from_numpy(x).float().to(self.device))

    def r_hat_member_ndarray(self, x, member=-1):
        # the network parameterizes r hat in eqn 1 from the paper
        return self.ensemble[member](x)

    def r_hat(self, x):
        # they say they average the rewards from each member of the ensemble, but I think this only makes sense if the rewards are already normalized
        # but I don't understand how the normalization should be happening right now :(
        r_hats = []
        for member in range(self.de):
            r_hats.append(self.r_hat_member(x, member=member).detach().cpu().numpy())
        r_hats = np.array(r_hats)
        return np.mean(r_hats)
    
    def r_hat_batch(self, x):
        # they say they average the rewards from each member of the ensemble, but I think this only makes sense if the rewards are already normalized
        # but I don't understand how the normalization should be happening right now :(
        r_hats = []
        for member in range(self.de):
            r_hats.append(self.r_hat_member(x, member=member).detach().cpu().numpy())
        r_hats = np.array(r_hats)

        return np.mean(r_hats, axis=0)

    def r_hat_disagreement(self, x):
        r_hats = []
        for member in range(self.de):
            r_hats.append(self.r_hat_member_ndarray(x, member=member).detach())
        r_hats = torch.cat(r_hats, axis=-1)

        return torch.mean(r_hats, axis=-1), torch.std(r_hats, axis=-1)
    
    def save(self, model_dir, step):
        for member in range(self.de):
            torch.save(
                self.ensemble[member].state_dict(), '%s/reward_model_%s_%s.pt' % (model_dir, step, member)
            )
            
    def load(self, model_dir, step):
        for member in range(self.de):
            self.ensemble[member].load_state_dict(
                torch.load('%s/reward_model_%s_%s.pt' % (model_dir, step, member))
            )
    
    def get_train_acc(self):
        ensemble_acc = np.array([0 for _ in range(self.de)])
        max_len = self.capacity if self.buffer_full else self.buffer_index
        total_batch_index = np.random.permutation(max_len)
        batch_size = 256
        num_epochs = int(np.ceil(max_len/batch_size))
        
        total = 0
        for epoch in range(num_epochs):
            last_index = (epoch+1)*batch_size
            if (epoch+1)*batch_size > max_len:
                last_index = max_len
                
            sa_t_1 = self.buffer_seg1[epoch*batch_size:last_index]
            sa_t_2 = self.buffer_seg2[epoch*batch_size:last_index]
            labels = self.buffer_label[epoch*batch_size:last_index]
            labels = torch.from_numpy(labels.flatten()).long().to(self.device)
            total += labels.size(0)
            for member in range(self.de):
                # get logits
                r_hat1 = self.r_hat_member(sa_t_1, member=member)
                r_hat2 = self.r_hat_member(sa_t_2, member=member)
                r_hat1 = r_hat1.sum(axis=1)
                r_hat2 = r_hat2.sum(axis=1)
                r_hat = torch.cat([r_hat1, r_hat2], axis=-1)                
                _, predicted = torch.max(r_hat.data, 1)
                correct = (predicted == labels).sum().item()
                ensemble_acc[member] += correct
                
        ensemble_acc = ensemble_acc / total
        return np.mean(ensemble_acc)
    
    def get_queries(self, mb_size=20):
        if self.tpa:
            if self.count == 0:
                sa_t_1, sa_t_2, r_t_1, r_t_2, infos_t_1, infos_t_2 = self.get_queries_first(mb_size=mb_size)
            else:
                sa_t_1, sa_t_2, r_t_1, r_t_2, infos_t_1, infos_t_2 = self.get_queries_tpa(mb_size=mb_size)
        else:
            sa_t_1, sa_t_2, r_t_1, r_t_2, infos_t_1, infos_t_2 = self.get_queries_default(mb_size=mb_size)
        
        return sa_t_1, sa_t_2, r_t_1, r_t_2, infos_t_1, infos_t_2

    def get_queries_first(self, mb_size=20):
        self.count += 1
        len_traj = len(self.inputs[0][0])
        max_lens = []
        for i in range(self.pop_size):
            max_len = len(self.inputs[i])
            if len(self.inputs[i][-1]) < len_traj:
                max_len -= 1
            max_lens.append(max_len)
        
        # get train traj
        train_inputs = []
        train_targets = []
        
        i = 0
        inputs_i = np.array(self.inputs[i][:max_lens[i]])    # (mb_size, T, dim s&a)
        targets_i = np.array(self.targets[i][:max_lens[i]])

        train_inputs.append(inputs_i)  
        train_targets.append(targets_i)  
        
        # Concat all agents trajectories
        train_inputs = np.concatenate(train_inputs, axis=0)  # (tpa*n, T, dim s&a)
        train_targets = np.concatenate(train_targets, axis=0)        
        n_traj = train_inputs.shape[0] # tpa*n

        batch_index_2 = np.random.choice(n_traj, size=mb_size, replace=True)
        sa_t_2 = train_inputs[batch_index_2] # Batch x T x dim of s&a
        r_t_2 = train_targets[batch_index_2] # Batch x T x 1
        # infos_t_2 = [self.infos[n] for n in batch_index_2]
        
        batch_index_1 = np.random.choice(n_traj, size=mb_size, replace=True)
        sa_t_1 = train_inputs[batch_index_1] # Batch x T x dim of s&a
        r_t_1 = train_targets[batch_index_1] # Batch x T x 1
        # infos_t_1 = [self.infos[n] for n in batch_index_1]

        sa_t_1 = sa_t_1.reshape(-1, sa_t_1.shape[-1]) # (Batch x T) x dim of s&a
        r_t_1 = r_t_1.reshape(-1, r_t_1.shape[-1]) # (Batch x T) x 1
        sa_t_2 = sa_t_2.reshape(-1, sa_t_2.shape[-1]) # (Batch x T) x dim of s&a
        r_t_2 = r_t_2.reshape(-1, r_t_2.shape[-1]) # (Batch x T) x 1

        # Generate time index 
        time_index = np.array([list(range(i*len_traj,
                                            i*len_traj+self.size_segment)) for i in range(mb_size)])
        time_index_2 = time_index + np.random.choice(len_traj-self.size_segment, size=mb_size, replace=True).reshape(-1,1)
        time_index_1 = time_index + np.random.choice(len_traj-self.size_segment, size=mb_size, replace=True).reshape(-1,1)
        
        sa_t_1 = np.take(sa_t_1, time_index_1, axis=0) # Batch x size_seg x dim of s&a
        r_t_1 = np.take(r_t_1, time_index_1, axis=0) # Batch x size_seg x 1
        sa_t_2 = np.take(sa_t_2, time_index_2, axis=0) # Batch x size_seg x dim of s&a
        r_t_2 = np.take(r_t_2, time_index_2, axis=0) # Batch x size_seg x 1
        
        start_t_2 = time_index_2[:, 0] % len_traj
        start_t_1 = time_index_1[:, 0] % len_traj


        return sa_t_1, sa_t_2, r_t_1, r_t_2, None, None

    def get_queries_default(self, mb_size=20):
        self.count += 1
        len_traj = len(self.inputs[0][0])
        max_lens = []
        for i in range(self.pop_size):
            max_len = len(self.inputs[i])
            if len(self.inputs[i][-1]) < len_traj:
                max_len -= 1
            max_lens.append(max_len)
        
        # get train traj
        train_inputs = []
        train_targets = []
        
        for i in range(self.pop_size):
            inputs_i = np.array(self.inputs[i][:max_lens[i]])    # (mb_size, T, dim s&a)
            targets_i = np.array(self.targets[i][:max_lens[i]])

            train_inputs.append(inputs_i)  
            train_targets.append(targets_i)  
        
        # Concat all agents trajectories
        train_inputs = np.concatenate(train_inputs, axis=0)  # (tpa*n, T, dim s&a)
        train_targets = np.concatenate(train_targets, axis=0)        
        n_traj = train_inputs.shape[0] # tpa*n

        batch_index_2 = np.random.choice(n_traj, size=mb_size, replace=True)
        sa_t_2 = train_inputs[batch_index_2] # Batch x T x dim of s&a
        r_t_2 = train_targets[batch_index_2] # Batch x T x 1
        # infos_t_2 = [self.infos[n] for n in batch_index_2]

        
        batch_index_1 = np.random.choice(n_traj, size=mb_size, replace=True)
        sa_t_1 = train_inputs[batch_index_1] # Batch x T x dim of s&a
        r_t_1 = train_targets[batch_index_1] # Batch x T x 1
        # same
        # infos_t_1 = [self.infos[n] for n in batch_index_1]

        sa_t_1 = sa_t_1.reshape(-1, sa_t_1.shape[-1]) # (Batch x T) x dim of s&a
        r_t_1 = r_t_1.reshape(-1, r_t_1.shape[-1]) # (Batch x T) x 1
        sa_t_2 = sa_t_2.reshape(-1, sa_t_2.shape[-1]) # (Batch x T) x dim of s&a
        r_t_2 = r_t_2.reshape(-1, r_t_2.shape[-1]) # (Batch x T) x 1

        # Generate time index 
        time_index = np.array([list(range(i*len_traj,
                                            i*len_traj+self.size_segment)) for i in range(mb_size)])
        time_index_2 = time_index + np.random.choice(len_traj-self.size_segment, size=mb_size, replace=True).reshape(-1,1)
        time_index_1 = time_index + np.random.choice(len_traj-self.size_segment, size=mb_size, replace=True).reshape(-1,1)
        
        sa_t_1 = np.take(sa_t_1, time_index_1, axis=0) # Batch x size_seg x dim of s&a
        r_t_1 = np.take(r_t_1, time_index_1, axis=0) # Batch x size_seg x 1
        sa_t_2 = np.take(sa_t_2, time_index_2, axis=0) # Batch x size_seg x dim of s&a
        r_t_2 = np.take(r_t_2, time_index_2, axis=0) # Batch x size_seg x 1
                
        start_t_2 = time_index_2[:, 0] % len_traj
        start_t_1 = time_index_1[:, 0] % len_traj


        return sa_t_1, sa_t_2, r_t_1, r_t_2, None, None

    def get_queries_tpa(self, mb_size=20):
        """
        TPA: trajectories per agent
        """
        self.count += 1
        len_traj = len(self.inputs[0][0])
        max_lens = []
        for i in range(self.pop_size):
            max_len = len(self.inputs[i])
            if len(self.inputs[i][-1]) < len_traj:
                max_len -= 1
            max_lens.append(max_len)
        
        # get train traj
        train_inputs = []
        train_targets = []
        trajectories_per_agent = mb_size // self.pop_size + 1
        
        for i in range(self.pop_size):
            inputs_i = np.array(self.inputs[i][:max_lens[i]])    # (mb_size, T, dim s&a)
            targets_i = np.array(self.targets[i][:max_lens[i]])

            inputs_i = inputs_i[-trajectories_per_agent:, :, :] # (tpa, T, dim s&a)
            targets_i = targets_i[-trajectories_per_agent:, :, :]

            train_inputs.append(inputs_i)  
            train_targets.append(targets_i)  
        
        # Concat all agents trajectories
        train_inputs = np.concatenate(train_inputs, axis=0)  # (tpa*n, T, dim s&a)
        train_targets = np.concatenate(train_targets, axis=0)        
        n_traj = train_inputs.shape[0] # tpa*n

        replace = False
        if n_traj < mb_size:
            replace = True

        replace_0 = False
        if trajectories_per_agent < mb_size:
            replace_0 = True
        
        buffer_len = train_inputs.shape[0]
        # Not enough trajectories- :
        if buffer_len < trajectories_per_agent:
            trajectories_per_agent = buffer_len

        batch_index_2 = np.random.choice(trajectories_per_agent, size=mb_size, replace=replace_0) # This always compare agent 0 to itself/other

        # infos_t_2 = [self.infos[n] for n in batch_index_2]

        sa_t_2 = train_inputs[batch_index_2] # Batch x T x dim of s&a
        r_t_2 = train_targets[batch_index_2] # Batch x T x 1
        
        batch_index_1 = np.random.choice(n_traj, size=mb_size, replace=replace) 
        while not np.all(batch_index_2 != batch_index_1):
            batch_index_1 = np.random.choice(n_traj, size=mb_size, replace=replace)
        sa_t_1 = train_inputs[batch_index_1] # Batch x T x dim of s&a
        r_t_1 = train_targets[batch_index_1] # Batch x T x 1
        
        # infos_t_1 = [self.infos[n] for n in batch_index_1]
        
        print(batch_index_1)
        print(batch_index_2)
        print("___")
                
        sa_t_1 = sa_t_1.reshape(-1, sa_t_1.shape[-1]) # (Batch x T) x dim of s&a
        r_t_1 = r_t_1.reshape(-1, r_t_1.shape[-1]) # (Batch x T) x 1
        sa_t_2 = sa_t_2.reshape(-1, sa_t_2.shape[-1]) # (Batch x T) x dim of s&a
        r_t_2 = r_t_2.reshape(-1, r_t_2.shape[-1]) # (Batch x T) x 1

        # Generate time index 
        time_index = np.array([list(range(i*len_traj,
                                            i*len_traj+self.size_segment)) for i in range(mb_size)])
        time_index_2 = time_index + np.random.choice(len_traj-self.size_segment, size=mb_size, replace=True).reshape(-1,1)
        time_index_1 = time_index + np.random.choice(len_traj-self.size_segment, size=mb_size, replace=True).reshape(-1,1)
        
        sa_t_1 = np.take(sa_t_1, time_index_1, axis=0) # Batch x size_seg x dim of s&a
        r_t_1 = np.take(r_t_1, time_index_1, axis=0) # Batch x size_seg x 1
        sa_t_2 = np.take(sa_t_2, time_index_2, axis=0) # Batch x size_seg x dim of s&a
        r_t_2 = np.take(r_t_2, time_index_2, axis=0) # Batch x size_seg x 1
                
        start_t_2 = time_index_2[:, 0] % len_traj
        start_t_1 = time_index_1[:, 0] % len_traj


        # return sa_t_1, sa_t_2, r_t_1, r_t_2, infos_t_1, infos_t_2
        return sa_t_1, sa_t_2, r_t_1, r_t_2, None, None


    def get_queries_part(self, mb_size=20, part=10):
        self.count += 1
        len_traj, max_len = len(self.inputs[0]), part
        img_t_1, img_t_2 = None, None
        
        # get train traj
        if len(self.inputs[-1]) < len_traj:
            train_inputs = np.array(self.inputs[-part-1:-1])
            train_targets = np.array(self.targets[-part-1:-1])
        else:
            train_inputs = np.array(self.inputs[-part:])
            train_targets = np.array(self.targets[-part:])
   
        batch_index_2 = np.random.choice(max_len, size=mb_size, replace=True)
        sa_t_2 = train_inputs[batch_index_2] # Batch x T x dim of s&a
        r_t_2 = train_targets[batch_index_2] # Batch x T x 1
        
        batch_index_1 = np.random.choice(max_len, size=mb_size, replace=True)
        sa_t_1 = train_inputs[batch_index_1] # Batch x T x dim of s&a
        r_t_1 = train_targets[batch_index_1] # Batch x T x 1
                
        sa_t_1 = sa_t_1.reshape(-1, sa_t_1.shape[-1]) # (Batch x T) x dim of s&a
        r_t_1 = r_t_1.reshape(-1, r_t_1.shape[-1]) # (Batch x T) x 1
        sa_t_2 = sa_t_2.reshape(-1, sa_t_2.shape[-1]) # (Batch x T) x dim of s&a
        r_t_2 = r_t_2.reshape(-1, r_t_2.shape[-1]) # (Batch x T) x 1

        # Generate time index 
        time_index = np.array([list(range(i*len_traj,
                                            i*len_traj+self.size_segment)) for i in range(mb_size)])
        time_index_2 = time_index + np.random.choice(len_traj-self.size_segment, size=mb_size, replace=True).reshape(-1,1)
        time_index_1 = time_index + np.random.choice(len_traj-self.size_segment, size=mb_size, replace=True).reshape(-1,1)
        
        sa_t_1 = np.take(sa_t_1, time_index_1, axis=0) # Batch x size_seg x dim of s&a
        r_t_1 = np.take(r_t_1, time_index_1, axis=0) # Batch x size_seg x 1
        sa_t_2 = np.take(sa_t_2, time_index_2, axis=0) # Batch x size_seg x dim of s&a
        r_t_2 = np.take(r_t_2, time_index_2, axis=0) # Batch x size_seg x 1
                
        return sa_t_1, sa_t_2, r_t_1, r_t_2

    def put_queries(self, sa_t_1, sa_t_2, infos_t_1, infos_t_2, labels):
        total_sample = sa_t_1.shape[0]
        next_index = self.buffer_index + total_sample
        if next_index >= self.capacity:
            self.buffer_full = True
            maximum_index = self.capacity - self.buffer_index
            np.copyto(self.buffer_seg1[self.buffer_index:self.capacity], sa_t_1[:maximum_index])
            np.copyto(self.buffer_seg2[self.buffer_index:self.capacity], sa_t_2[:maximum_index])
            np.copyto(self.buffer_label[self.buffer_index:self.capacity], labels[:maximum_index])

            remain = total_sample - (maximum_index)
            if remain > 0:
                np.copyto(self.buffer_seg1[0:remain], sa_t_1[maximum_index:])
                np.copyto(self.buffer_seg2[0:remain], sa_t_2[maximum_index:])
                np.copyto(self.buffer_label[0:remain], labels[maximum_index:])

            self.buffer_index = remain
        else:
            if self.buffer_seg1.dtype == 'O':
                for i in range(sa_t_1.shape[0]):
                    self.buffer_seg1[self.buffer_index+i] = sa_t_1[i]
                for i in range(sa_t_2.shape[0]):
                    self.buffer_seg2[self.buffer_index+i] = sa_t_2[i]
            else:
                np.copyto(self.buffer_seg1[self.buffer_index:next_index], sa_t_1)
                np.copyto(self.buffer_seg2[self.buffer_index:next_index], sa_t_2)
            np.copyto(self.buffer_label[self.buffer_index:next_index], labels)
            self.buffer_index = next_index
        
        self.last_put_sa_t_1.append(sa_t_1)
        self.last_put_sa_t_2.append(sa_t_2)
        self.last_put_infos_t_1.append(infos_t_1)
        self.last_put_infos_t_2.append(infos_t_2)
        self.last_put_labels.append(labels)
    
    def put_unlabel_queries(self, sa_t_1, sa_t_2, labels):
        total_sample = sa_t_1.shape[0]
        next_index = self.buffer_index + total_sample
        if next_index >= self.capacity:
            self.buffer_full = True
            maximum_index = self.capacity - self.buffer_index
            np.copyto(self.buffer_seg1[self.buffer_index:self.capacity], sa_t_1[:maximum_index])
            np.copyto(self.buffer_seg2[self.buffer_index:self.capacity], sa_t_2[:maximum_index])
            np.copyto(self.buffer_label[self.buffer_index:self.capacity], labels[:maximum_index])
            self.buffer_mask[self.buffer_index:self.capacity] = 0

            remain = total_sample - (maximum_index)
            if remain > 0:
                np.copyto(self.buffer_seg1[0:remain], sa_t_1[maximum_index:])
                np.copyto(self.buffer_seg2[0:remain], sa_t_2[maximum_index:])
                np.copyto(self.buffer_label[0:remain], labels[maximum_index:])
                self.buffer_mask[0:remain] = 0

            self.buffer_index = remain
        else:
            np.copyto(self.buffer_seg1[self.buffer_index:next_index], sa_t_1)
            np.copyto(self.buffer_seg2[self.buffer_index:next_index], sa_t_2)
            np.copyto(self.buffer_label[self.buffer_index:next_index], labels)
            self.buffer_mask[self.buffer_index:next_index] = 0
            self.buffer_index = next_index
            
    def get_label(self, sa_t_1, sa_t_2, r_t_1, r_t_2):
        sum_r_t_1 = np.sum(r_t_1, axis=1)
        sum_r_t_2 = np.sum(r_t_2, axis=1)
        
        # skip the query
        if self.teacher_thres_skip > 0: 
            max_r_t = np.maximum(sum_r_t_1, sum_r_t_2)
            max_index = (max_r_t > self.teacher_thres_skip).reshape(-1)
            if sum(max_index) == 0:
                return None, None, None, None, []

            sa_t_1 = sa_t_1[max_index]
            sa_t_2 = sa_t_2[max_index]
            r_t_1 = r_t_1[max_index]
            r_t_2 = r_t_2[max_index]
            sum_r_t_1 = np.sum(r_t_1, axis=1)
            sum_r_t_2 = np.sum(r_t_2, axis=1)
        
        # equally preferable
        # |r_t,1[i] - r_t,2[i]| < ε * max(|r_t,1[i]|, |r_t,2[i]|)
        equal_threshold = self.teacher_eps_equal * np.maximum(np.abs(sum_r_t_1), np.abs(sum_r_t_2))
        margin_index = np.where(np.abs(sum_r_t_1 - sum_r_t_2) < equal_threshold)[0]
        
        # perfectly rational
        seg_size = r_t_1.shape[1]
        temp_r_t_1 = r_t_1.copy()
        temp_r_t_2 = r_t_2.copy()
        for index in range(seg_size-1):
            temp_r_t_1[:,:index+1] *= self.teacher_gamma
            temp_r_t_2[:,:index+1] *= self.teacher_gamma
        sum_r_t_1 = np.sum(temp_r_t_1, axis=1)
        sum_r_t_2 = np.sum(temp_r_t_2, axis=1)
            
        rational_labels = 1*(sum_r_t_1 < sum_r_t_2)
        if self.teacher_beta > 0: # Bradley-Terry rational model
            r_hat = torch.cat([torch.Tensor(sum_r_t_1), 
                               torch.Tensor(sum_r_t_2)], axis=-1)
            r_hat = r_hat*self.teacher_beta
            ent = F.softmax(r_hat, dim=-1)[:, 1]
            labels = torch.bernoulli(ent).int().numpy().reshape(-1, 1)
        else:
            labels = rational_labels
        
        # making a mistake
        len_labels = labels.shape[0]
        rand_num = np.random.rand(len_labels)
        noise_index = rand_num <= self.teacher_eps_mistake
        labels[noise_index] = 1 - labels[noise_index]
 
        # equally preferable
        labels[margin_index] = -1

        if self.path:
            sa_t_1_path = self.path + f'{self.count}_sa_t_1.npy'
            r_t_1_path = self.path + f'{self.count}_r_t_1.npy'
            sa_t_2_path = self.path + f'{self.count}_sa_t_2.npy'
            r_t_2_path = self.path + f'{self.count}_r_t_2.npy'
            np.save(sa_t_1_path, sa_t_1)
            np.save(r_t_1_path, r_t_1)
            np.save(sa_t_2_path, sa_t_2)
            np.save(r_t_2_path, r_t_2)
        
        return sa_t_1, sa_t_2, r_t_1, r_t_2, labels
    
    def uniform_sampling(self, explore=False):
        # get queries
        if not explore:
            sa_t_1, sa_t_2, r_t_1, r_t_2, infos_t_1, infos_t_2 = self.get_queries(
                mb_size=self.mb_size)
        else:
            sa_t_1, sa_t_2, r_t_1, r_t_2, infos_t_1, infos_t_2 = self.get_queries(
                mb_size=int(self.mb_size*explore))
            sa_t_1_, sa_t_2_, r_t_1_, r_t_2_, infos_t_1, infos_t_2 = self.get_queries_part(
                mb_size=int(self.mb_size*(1-explore)))
            sa_t_1 = np.concatenate([sa_t_1, sa_t_1_], axis=0)
            sa_t_2 = np.concatenate([sa_t_2, sa_t_2_], axis=0)
            r_t_1 = np.concatenate([r_t_1, r_t_1_], axis=0)
            r_t_2 = np.concatenate([r_t_2, r_t_2_], axis=0)
            
        # get labels
        sa_t_1, sa_t_2, r_t_1, r_t_2, labels = self.get_label(
            sa_t_1, sa_t_2, r_t_1, r_t_2)
        
        if len(labels) > 0:
            self.put_queries(sa_t_1, sa_t_2, infos_t_1, infos_t_2, labels)
        
        self.queries = [(sa_t_1, sa_t_2)]
        
        sum_r_t_1 = np.sum(r_t_1, axis=1)
        sum_r_t_2 = np.sum(r_t_2, axis=1)
        
        self.queries_rewards = [(sum_r_t_1, sum_r_t_2)]
        
        return len(labels)
    
    def unlabel_sampling(self):
        
        # get queries
        sa_t_1, sa_t_2, _, _ =  self.get_queries(
            mb_size=self.mb_size*self.large_batch)
        
        # get final queries based on uncertainty
        _, disagree = self.get_rank_probability(sa_t_1, sa_t_2)
        top_k_index = (-disagree).argsort()[:int(self.mb_size*self.mu)]
        sa_t_1 = sa_t_1[top_k_index]
        sa_t_2 = sa_t_2[top_k_index]

        r_t_1 = self.r_hat_batch(sa_t_1)
        r_t_2 = self.r_hat_batch(sa_t_2)      
        
        # get labels
        sum_r_t_1 = np.sum(r_t_1, axis=1)
        sum_r_t_2 = np.sum(r_t_2, axis=1)
            
        rational_labels = 1*(sum_r_t_1 < sum_r_t_2)
        if self.teacher_beta > 0: # Bradley-Terry rational model
            r_hat = torch.cat([torch.Tensor(sum_r_t_1), 
                               torch.Tensor(sum_r_t_2)], axis=-1)
            r_hat = r_hat*self.teacher_beta
            ent = F.softmax(r_hat, dim=-1)[:, 1]
            labels = torch.bernoulli(ent).int().numpy().reshape(-1, 1)
        else:
            labels = rational_labels
     
        if len(labels) > 0:
            self.put_unlabel_queries(sa_t_1, sa_t_2, labels)
        
        return len(labels)
    
    def train_reward(self):
        ensemble_losses = [[] for _ in range(self.de)]
        ensemble_acc = np.array([0 for _ in range(self.de)])
        
        max_len = self.capacity if self.buffer_full else self.buffer_index
        total_batch_index = []
        for _ in range(self.de):
            total_batch_index.append(np.random.permutation(max_len))
        
        num_epochs = int(np.ceil(max_len/self.train_batch_size))
        total = 0
        
        for epoch in range(num_epochs):
            self.opt.zero_grad()
            loss = 0.0
            
            last_index = (epoch+1)*self.train_batch_size
            if last_index > max_len:
                last_index = max_len
                
            for member in range(self.de):
                
                # get random batch
                idxs = total_batch_index[member][epoch*self.train_batch_size:last_index]
                sa_t_1 = self.buffer_seg1[idxs]
                sa_t_2 = self.buffer_seg2[idxs]
                labels = self.buffer_label[idxs]
                labels = torch.from_numpy(labels.flatten()).long().to(self.device)
                
                if member == 0:
                    total += labels.size(0)
                
                # get logits
                r_hat1 = self.r_hat_member(sa_t_1, member=member)
                r_hat2 = self.r_hat_member(sa_t_2, member=member)
                r_hat1 = r_hat1.sum(axis=1)
                r_hat2 = r_hat2.sum(axis=1)
                r_hat = torch.cat([r_hat1, r_hat2], axis=-1)

                # compute loss
                curr_loss = self.CEloss(r_hat, labels)
                loss += curr_loss
                ensemble_losses[member].append(curr_loss.item())
                
                # compute acc
                _, predicted = torch.max(r_hat.data, 1)
                correct = (predicted == labels).sum().item()
                ensemble_acc[member] += correct
                
            loss.backward()
            self.opt.step()
        
        ensemble_acc = ensemble_acc / total
        
        return ensemble_acc, np.mean(ensemble_losses)

    def shuffle_dataset(self, max_len):
        total_batch_index = []
        for _ in range(self.de):
            total_batch_index.append(np.random.permutation(max_len))
        return total_batch_index

    def get_cropping_mask(self, r_hat1, w):
        mask_1_, mask_2_ = [], []
        for i in range(w):
            B, S, _ = r_hat1.shape
            length = np.random.randint(S-15, S-5+1, size=B)
            start_index_1 = np.random.randint(0, S+1-length)
            start_index_2 = np.random.randint(0, S+1-length)
            mask_1 = torch.zeros((B,S,1)).to(self.device)
            mask_2 = torch.zeros((B,S,1)).to(self.device)
            for b in range(B):
                mask_1[b, start_index_1[b]:start_index_1[b]+length[b]]=1
                mask_2[b, start_index_2[b]:start_index_2[b]+length[b]]=1
            mask_1_.append(mask_1)
            mask_2_.append(mask_2)

        return torch.cat(mask_1_), torch.cat(mask_2_)

    def train_reward_iter(self, num_iters):
        ensemble_losses = [[] for _ in range(self.de)]
        ensemble_acc = np.array([0 for _ in range(self.de)])
        max_len = self.capacity if self.buffer_full else self.buffer_index
        
        for epoch in range(num_iters):
            total_batch_index = self.shuffle_dataset(max_len)
            total = 0
            ensemble_acc = np.array([0 for _ in range(self.de)])
            epoch_loss = 0.0
            num_batches = (max_len + self.train_batch_size - 1) // self.train_batch_size  # Ceiling division
            
            for batch_idx in range(num_batches):
                start_index = batch_idx * self.train_batch_size
                last_index = min(start_index + self.train_batch_size, max_len)
                
                # Skip empty batches (shouldn't happen with ceiling division, but just in case)
                if start_index >= max_len:
                    continue
                    
                self.opt.zero_grad()
                batch_loss = 0.0
                
                for member in range(self.de):
                    # get batch indices
                    idxs = total_batch_index[member][start_index:last_index]
                    
                    # Skip empty batches
                    if len(idxs) == 0:
                        continue
                        
                    sa_t_1 = self.buffer_seg1[idxs]
                    sa_t_2 = self.buffer_seg2[idxs]
                    labels = self.buffer_label[idxs]
                    labels = torch.from_numpy(labels.flatten()).long().to(self.device)

                    # Equally prefereable : Convert -1 labels to random 0 or 1
                    equal_mask = (labels == -1).cpu().numpy()
                    if np.any(equal_mask):
                        random_labels = torch.randint(0, 2, (equal_mask.sum(),)).to(self.device)
                        labels[equal_mask] = random_labels
                    
                    if self.data_aug_ratio:
                        labels = labels.repeat(self.data_aug_ratio)
                    
                    if member == 0:
                        total += labels.size(0)
                    
                    r_hat1 = self.r_hat_member(sa_t_1, member=member)
                    r_hat2 = self.r_hat_member(sa_t_2, member=member)
                    
                    if self.data_aug_ratio:
                        mask_1, mask_2 = self.get_cropping_mask(r_hat1, self.data_aug_ratio)
                        r_hat1 = r_hat1.repeat(self.data_aug_ratio,1,1)
                        r_hat2 = r_hat2.repeat(self.data_aug_ratio,1,1)
                        r_hat1 = (mask_1*r_hat1).sum(axis=1)
                        r_hat2 = (mask_2*r_hat2).sum(axis=1)
                    else:
                        r_hat1 = r_hat1.sum(axis=1)
                        r_hat2 = r_hat2.sum(axis=1)
                    
                    r_hat = torch.cat([r_hat1, r_hat2], axis=-1)
                    
                    # compute loss
                    curr_loss = self.CEloss(r_hat, labels)
                    batch_loss += curr_loss
                    ensemble_losses[member].append(curr_loss.item())
                    
                    # compute acc
                    _, predicted = torch.max(r_hat.data, 1)
                    correct = (predicted == labels).sum().item()
                    ensemble_acc[member] += correct
                
                batch_loss.backward()
                self.opt.step()
                epoch_loss += batch_loss.item()

            current_acc = np.array([acc / total for acc in ensemble_acc]) if total > 0 else np.zeros_like(ensemble_acc)
            mean_acc = np.mean(current_acc)

            # Check early stopping after each batch
            if total > 0 and epoch > 10 and mean_acc >= 0.98:  
                print(f"Early stopping at epoch {epoch}")

                div_acc = self.div_accuracy()
                return mean_acc , np.mean(ensemble_losses), epoch, np.mean(div_acc)
            
            
        if total > 0: 
            ensemble_acc = ensemble_acc / total

        div_acc = self.div_accuracy()
        return mean_acc, np.mean(ensemble_losses), epoch, np.mean(div_acc)

    def div_accuracy(self):
        div_acc = np.zeros(self.pop_size)
        # total_samples = self.buffer_seg1.shape[0]
        max_len = self.capacity if self.buffer_full else self.buffer_index
        batch_size = self.train_batch_size
        
        num_batches = (max_len + batch_size - 1) // batch_size
        
        for agent_index in range(self.pop_size):
            correct_total = 0
            
            for batch_idx in range(num_batches):
                start_idx = batch_idx * batch_size
                end_idx = min(start_idx + batch_size, max_len)
                
                sa_t_1_batch = self.buffer_seg1[start_idx:end_idx]
                sa_t_2_batch = self.buffer_seg2[start_idx:end_idx]
                labels_batch = self.buffer_label[start_idx:end_idx]
                labels_batch = torch.from_numpy(labels_batch.flatten()).long().to(self.device)
                
                r_hat1_batch = self.r_hat_member(sa_t_1_batch, member=0)
                r_hat2_batch = self.r_hat_member(sa_t_2_batch, member=0)

                s1_batch = sa_t_1_batch[:,:,:self.ds]
                s2_batch = sa_t_2_batch[:,:,:self.ds]
                
                int_reward_1 = np.zeros((s1_batch.shape[0], self.size_segment))
                int_reward_2 = np.zeros((s1_batch.shape[0], self.size_segment))
                
                for i in range(s1_batch.shape[0]):
                    segment_1 = s1_batch[i]
                    segment_2 = s2_batch[i]
                    
                    segment_rewards_1 = self.disc.compute_intrinsic_reward(segment_1, agent_index)
                    segment_rewards_2 = self.disc.compute_intrinsic_reward(segment_2, agent_index)
                    
                    int_reward_1[i] = segment_rewards_1.reshape(-1)
                    int_reward_2[i] = segment_rewards_2.reshape(-1)
                
                int_reward_1 = np.expand_dims(int_reward_1, axis=-1)
                int_reward_2 = np.expand_dims(int_reward_2, axis=-1)
                
                # Combine rewards
                r_1 = r_hat1_batch.detach().cpu() + int_reward_1 # 0.25 / 0.5 
                r_2 = r_hat2_batch.detach().cpu() + int_reward_2
                
                r_1 = r_1.sum(axis=1)
                r_2 = r_2.sum(axis=1)
                
                r_hat = torch.cat([r_1, r_2], axis=-1)
                _, predicted = torch.max(r_hat.data, 1)
                
                correct_batch = (predicted == labels_batch.cpu()).sum().item()
                correct_total += correct_batch
            
            div_acc[agent_index] = correct_total * 100 / max_len
        
        return div_acc

    def get_diverse_reward_accuracy(self, agents, discriminator, step):
        diverse_accs = []
        
        max_len = self.capacity if self.buffer_full else self.buffer_index
        if max_len == 0:
            return [0.0] * len(agents)
        
        batch_size = 256
        num_epochs = int(np.ceil(max_len/batch_size))
        
        for agent_idx, agent in enumerate(agents):
            total_correct = 0
            total_samples = 0
            
            for epoch in range(num_epochs):
                last_index = (epoch+1)*batch_size
                if last_index > max_len:
                    last_index = max_len
                    
                sa_t_1 = self.buffer_seg1[epoch*batch_size:last_index]
                sa_t_2 = self.buffer_seg2[epoch*batch_size:last_index]
                labels = self.buffer_label[epoch*batch_size:last_index]
                labels = torch.from_numpy(labels.flatten()).long().to(self.device)
                
                valid_mask = labels != -1
                if valid_mask.sum() == 0:
                    continue
                    
                valid_mask_np = valid_mask.cpu().numpy()
                sa_t_1_valid = sa_t_1[valid_mask_np]
                sa_t_2_valid = sa_t_2[valid_mask_np]
                labels_valid = labels[valid_mask]
                
                if len(sa_t_1_valid) == 0:
                    continue
                
                r_ext_1 = self.r_hat_batch(sa_t_1_valid).sum(axis=1).flatten()  # Shape: [num_valid_samples]
                r_ext_2 = self.r_hat_batch(sa_t_2_valid).sum(axis=1).flatten()  # Shape: [num_valid_samples]
                
                num_valid = sa_t_1_valid.shape[0]
                segment_length = sa_t_1_valid.shape[1]
                
                obs_1 = sa_t_1_valid[:, :, :self.ds].reshape(-1, self.ds)
                obs_2 = sa_t_2_valid[:, :, :self.ds].reshape(-1, self.ds)


                r_int_1 = discriminator.compute_intrinsic_reward(obs_1, agent_idx)
                r_int_2 = discriminator.compute_intrinsic_reward(obs_2, agent_idx)
                
                r_int_1_sum = r_int_1.reshape(num_valid, segment_length).sum(axis=1)  # Shape: [num_valid]
                r_int_2_sum = r_int_2.reshape(num_valid, segment_length).sum(axis=1)  # Shape: [num_valid]
                
                r_int_1_tensor = torch.from_numpy(r_int_1_sum).float().to(self.device)  
                r_int_2_tensor = torch.from_numpy(r_int_2_sum).float().to(self.device)  
                r_ext_1_tensor = torch.from_numpy(r_ext_1).float().to(self.device)     
                r_ext_2_tensor = torch.from_numpy(r_ext_2).float().to(self.device)     
                
                beta_val = agent.beta(step)
                r_combined_1 = r_ext_1_tensor + beta_val * r_int_1_tensor  
                r_combined_2 = r_ext_2_tensor + beta_val * r_int_2_tensor  
                                
                predicted = (r_combined_1 < r_combined_2).long() 
                
                correct = (predicted == labels_valid).sum().item()
                
                total_correct += correct
                total_samples += labels_valid.size(0)

            acc = total_correct / total_samples if total_samples > 0 else 0.0
            
            diverse_accs.append(acc)
        
        return diverse_accs

    def reshape_input(self, sa_t_1):
        x = []
        for i in range(sa_t_1.shape[0]):
            x.append(sa_t_1[i])
        return np.concatenate(x)
    
    def compute_r(self, r_hat1, t_len):
        x = []
        index = 0
        for i in range(len(t_len)):
            x.append(r_hat1[index:index+t_len[i]].sum().reshape(1))
            index += t_len[i]
        return torch.cat(x).reshape(-1,1)
    
    def train_scl_reward(self, disc):
        ensemble_losses = [[] for _ in range(self.de)]
        ensemble_acc = np.array([0 for _ in range(self.de)])
        num_label_ = np.array([0 for _ in range(self.de)])
        
        max_len = self.capacity if self.buffer_full else self.buffer_index
        total_batch_index = []
        for _ in range(self.de):
            total_batch_index.append(np.random.permutation(max_len))
        
        num_epochs = int(np.ceil(max_len/self.train_batch_size))
        list_debug_loss1, list_debug_loss2 = [], []
        total = 0

        loss_d_ = []
        ps = []
        masks_ = []
        
        for epoch in range(num_epochs):
            self.opt.zero_grad()
            loss_r = 0.0
            loss_d = 0.0
            
            last_index = (epoch+1)*self.train_batch_size
            if last_index > max_len:
                last_index = max_len
                
            for member in range(self.de):
                
                # get random batch
                idxs = total_batch_index[member][epoch*self.train_batch_size:last_index]
                sa_t_1 = self.buffer_seg1[idxs]
                sa_t_2 = self.buffer_seg2[idxs]
                labels = self.buffer_label[idxs]
                masks = self.buffer_mask[idxs] 
                labels = torch.from_numpy(labels.flatten()).long().to(self.device)
                
                if member == 0:
                    total += labels.size(0)
                
                # get logits
                r_hat1 = self.r_hat_member(sa_t_1, member=member)
                r_hat2 = self.r_hat_member(sa_t_2, member=member)
                r_hat1 = r_hat1.sum(axis=1)
                r_hat2 = r_hat2.sum(axis=1)
                r_hat = torch.cat([r_hat1, r_hat2], axis=-1)

                # compute loss
                loss_A = self.CEloss_(r_hat, labels)
                
                # compute acc
                _, predicted = torch.max(r_hat.data, 1)
                true_index  = np.where(masks == 1)[0]
                correct = (predicted[true_index] == labels[true_index]).sum().item()
                ensemble_acc[member] += correct

                snip1 = sa_t_1.reshape(sa_t_1.shape[0], -1)
                snip1 = torch.from_numpy(snip1).float().to(self.device)
                snip2 = sa_t_2.reshape(sa_t_2.shape[0], -1)
                snip2 = torch.from_numpy(snip2).float().to(self.device)
                p = disc(snip1, snip2, r_hat, loss_A.clone().detach())
                soft_mask = masks
                soft_mask[soft_mask > 0.9] = 0.9
                soft_mask[soft_mask < 0.1] = 0.1
                soft_mask = torch.from_numpy(soft_mask).float().to(self.device)
                loss_B = torch.nn.BCELoss(reduction='mean')(p, soft_mask.to(self.device))

                p1 = p.clone().detach().squeeze()
                ps.append(p1.cpu().numpy())
                masks_.append(masks.squeeze())

                sample_weights = torch.zeros_like(p1, dtype=torch.float, device=self.device)
                num_label = (masks > 0.5).sum()
                num_label_[member] += num_label
                num_unlabel = (masks < 0.5).sum()
                sample_weights[masks.squeeze() > 0.5] = (1 + self.weight_factor / p1[masks.squeeze() > 0.5]) / num_label
                sample_weights[masks.squeeze() < 0.5] = (1 - self.weight_factor * 1 / (1 - p1[masks.squeeze() < 0.5])) / num_unlabel
                loss_C = (sample_weights * loss_A).sum() / sample_weights.sum()
                ensemble_losses[member].append(loss_C.item())

                loss_r += loss_C
                loss_d += loss_B
                
            loss_r.backward()
            self.opt.step()

            disc.disc_optimizer.zero_grad()
            loss_d.backward()
            disc.disc_optimizer.step()

            loss_d_.append(loss_d.item())
        
        ensemble_acc = ensemble_acc / num_label_

        ps = np.concatenate(ps)
        masks_ = np.concatenate(masks_)
        label_ps = ps[masks_ > 0.5]
        unlabel_ps = ps[masks_ < 0.5]
        
        return ensemble_acc, np.mean(ensemble_losses), np.mean(loss_d_), np.mean(label_ps), np.mean(unlabel_ps)
    
    def relabel_unlabel(self):
        unlabel_index = np.where(self.buffer_mask[:self.buffer_index] == 0)[0]
        sa_t_1 = self.buffer_seg1[unlabel_index]
        sa_t_2 = self.buffer_seg2[unlabel_index]
        r_1 = self.r_hat_batch(sa_t_1)
        r_2 = self.r_hat_batch(sa_t_2)
        r_1 = np.sum(r_1, axis=1)
        r_2 = np.sum(r_2, axis=1)

        labels = 1*(r_1 < r_2)
        
        self.buffer_label[unlabel_index] = labels
    
    def get_s_a_l(self, index=1):
        sa_t_1 = self.buffer_seg1.reshape(-1, sa_t_1.shape[-1])
        sa_t_2 = self.buffer_seg2.reshape(-1, sa_t_2.shape[-1])
        obs_l_1, action_l_1 = np.hsplit(sa_t_1, [index])
        obs_l_2, action_l_2 = np.hsplit(sa_t_2, [index])
        self.obs_l = np.concatenate([obs_l_1, obs_l_2], axis=0)
        self.action_l = np.concatenate([action_l_1, action_l_2], axis=0)
    
    def sample(self, batch_size):
        sa_t_1 = self.buffer_seg1.reshape(-1, sa_t_1.shape[-1])
        sa_t_2 = self.buffer_seg2.reshape(-1, sa_t_2.shape[-1])
        sa_l = np.concatenate([sa_t_1, sa_t_2], axis=0)
        idxs = np.random.randint(0, self.sa_l.shape[0], size=batch_size)
        
        sa_l = torch.as_tensor(sa_l[idxs], device=self.device)

        return sa_l