import argparse
import gym
import torch
from dqntrainer import Trainer

def main(args):
    env_name = f"{args.game}NoFrameskip-v4" 
    
    print(f"Initializing Environment: {env_name}")
    try:
        env = gym.make(env_name)
    except gym.error.Error as e:
        print(f"Error loading gym environment: {e}")
        print("Try: pip install gym[atari,accept-rom-license]")
        return

    print("Initializing Trainer...")
    trainer = Trainer(
        env=env,
        n_episodes=args.episodes,
        gpu=torch.cuda.is_available()
    )

    print("Starting Training...")
    trainer.train()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a DQN agent on Atari games.")
    parser.add_argument("--game", type=str, default="Breakout", help="Name of the Atari game (e.g., Breakout, Pong)")
    parser.add_argument("--episodes", type=int, default=1000, help="Number of episodes to train")
    args = parser.parse_args()
    main(args)