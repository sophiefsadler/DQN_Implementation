import os
import torch
import torch.nn as nn
import torch.optim as optim
import datetime
import numpy as np
from torch.utils.tensorboard import SummaryWriter  # Native PyTorch TensorBoard
from dqnagent import *

class Trainer:
    def __init__(self, env, frame_skip=4, capacity=100000, target_update_freq=5000, 
                 save_freq=100000, n_episodes=100000, batch_size=32, gamma=0.99, gpu=False):
        
        self.device = torch.device('cuda' if gpu and torch.cuda.is_available() else 'cpu')
        
        self.env = env
        self.memory = ReplayMemory(capacity)
        
        # Initialize Networks
        self.net = QNetwork(env.action_space.n).to(self.device)
        self.target = QNetwork(env.action_space.n).to(self.device)
        self.target.load_state_dict(self.net.state_dict())
        self.target.eval() # Target net is only used for inference
        
        self.optimizer = optim.RMSprop(self.net.parameters(), lr=0.00025, alpha=0.95, eps=0.01)
        self.loss_fn = nn.SmoothL1Loss()
        
        # Hyperparameters
        self.target_update_freq = target_update_freq
        self.save_freq = save_freq
        self.frame_skip = frame_skip
        self.policy = AgentPolicy(env)
        self.n_episodes = n_episodes
        self.batch_size = batch_size
        self.gamma = gamma
        
        # Epsilon (Exploration) Scheduling
        self.epsilon = 1.0
        self.epsilon_min = 0.1
        self.epsilon_decay = 1000000 # Decay over 1M steps
        
        self.global_iter = 0
        self.writer = SummaryWriter('runs/dqn_experiment')

    def update_target(self):
        self.target.load_state_dict(self.net.state_dict())

    def update_epsilon(self):
        # Linear decay
        if self.epsilon > self.epsilon_min:
            self.epsilon -= (1.0 - self.epsilon_min) / self.epsilon_decay
            self.epsilon = max(self.epsilon, self.epsilon_min)

    def new_episode(self):
        self.env.reset()
        frames_to_stack = []
        for _ in range(4):
            action = self.env.action_space.sample()
            observation = None
            for _ in range(self.frame_skip):
                step_result = self.env.step(action)
                observation = step_result[0] 
            
            if observation is not None:
                frames_to_stack.append(observation)
        return frames_to_stack

    def optimize(self, sample):
        # Transpose the batch
        batch = list(zip(*sample))
        
        # Input: Tuple of tensors shape (1, 4, 84, 84) -> Output: (32, 4, 84, 84)
        states = torch.cat(batch[0]).to(self.device)
        actions = torch.tensor(batch[1], device=self.device, dtype=torch.long).unsqueeze(1)
        rewards = torch.tensor(batch[2], device=self.device, dtype=torch.float)
        new_states = torch.cat(batch[3]).to(self.device)
        dones = torch.tensor(batch[4], device=self.device, dtype=torch.float)

        # Compute Q(s_t, a)
        current_q_values = self.net(states).gather(1, actions).squeeze(1)

        # Compute V(s_{t+1}) for all next states
        with torch.no_grad():
            next_q_values = self.target(new_states).max(1)[0]
            expected_q_values = rewards + (self.gamma * next_q_values * (1 - dones))

        # Compute loss and optimize
        loss = self.loss_fn(current_q_values, expected_q_values)
        self.optimizer.zero_grad()
        loss.backward()
        for param in self.net.parameters():
            param.grad.data.clamp_(-1, 1)
        self.optimizer.step()
        
        self.writer.add_scalar('Training/Loss', loss.item(), self.global_iter)

    def save_model(self):
        if not os.path.exists('./saved_models'):
            os.makedirs('./saved_models')
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        path = f'./saved_models/dqn_{timestamp}_{self.global_iter}steps.pth'
        torch.save(self.net.state_dict(), path)

    def train(self):
        print(f"Starting training on device: {self.device}")
        for ep_number in range(self.n_episodes):
            ep_iter = 0
            ep_reward = 0
            frames_to_stack = self.new_episode()
            previous_state = phi(frames_to_stack, self.device)
            is_done = False
            
            while not is_done:
                # Select action
                action = self.policy.choose_action(self.net, self.epsilon, previous_state)
                
                done = False 
                observation = None 

                # Step through environment (Frame Skip)
                reward_sum = 0
                for _ in range(self.frame_skip):
                    step_result = self.env.step(action)
                    observation, reward, done = step_result[0], step_result[1], step_result[2]
                    reward_sum += reward
                    if done:
                        break
                
                # Safety check: ensure observation exists before using it
                if observation is None:
                    break 

                # Update State Stacking
                del frames_to_stack[0]
                frames_to_stack.append(observation)
                current_state = phi(frames_to_stack, self.device)
                
                # Store transition
                # Note: We use .cpu() to save GPU memory in the replay buffer
                experience = (previous_state.cpu(), action, np.clip(reward_sum, -1, 1), current_state.cpu(), done)
                self.memory.update(experience)
                
                previous_state = current_state
                ep_iter += 1
                self.global_iter += 1
                ep_reward += reward_sum
                
                # Optimize
                if self.global_iter > 2000:
                    sample = self.memory.sample(self.batch_size)
                    self.optimize(sample)
                    self.update_epsilon()

                if self.global_iter % self.target_update_freq == 0:
                    self.update_target()
                if self.global_iter % self.save_freq == 0:
                    self.save_model()
                
                is_done = done

            # Logging
            self.writer.add_scalar('Training/Episode_Reward', ep_reward, ep_number)
            self.writer.add_scalar('Training/Epsilon', self.epsilon, ep_number)
            self.writer.add_scalar('Training/Episode_Length', ep_iter, ep_number)
            
            print(f'Episode {ep_number} | Reward: {ep_reward:.2f} | Epsilon: {self.epsilon:.4f}')