import gymnasium as gym
from gymnasium import spaces
import numpy as np

class DiabetesPatientEnv(gym.Env):
    """
    A simplified simulation of a patient with Diabetic Neuropathy.
    The environment state is a combination of pain and HRV levels.
    Actions are different stimulation levels for the pFUS device.
    """
    def __init__(self):
        super(DiabetesPatientEnv, self).__init__()

        # State space: [pain_level (0-10), hrv_level (30-100)]
        self.observation_space = spaces.Box(low=np.array([0, 30]), high=np.array([10, 100]), dtype=np.float32)

        # Action space: 3 discrete stimulation levels (0: off, 1: low, 2: high)
        self.action_space = spaces.Discrete(3)

        self.state = self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Start with a random state
        self.state = self.observation_space.sample()
        return self.state, {}

    def step(self, action):
        pain, hrv = self.state

        # Simulate the effect of the action
        if action == 0: # Off
            # Pain tends to increase, HRV tends to decrease
            pain = min(10, pain + np.random.uniform(0.5, 1.5))
            hrv = max(30, hrv - np.random.uniform(1, 3))
        elif action == 1: # Low stimulation
            # Pain slightly decreases, HRV slightly increases
            pain = max(0, pain - np.random.uniform(0.5, 2.0))
            hrv = min(100, hrv + np.random.uniform(1, 4))
        elif action == 2: # High stimulation
            # Pain decreases more, but high stimulation can be uncomfortable (lower reward)
            pain = max(0, pain - np.random.uniform(1.5, 3.0))
            hrv = min(100, hrv + np.random.uniform(0.5, 2.0))

        self.state = np.array([pain, hrv])

        # Calculate reward: high reward for low pain and high HRV
        # High stimulation has a slight penalty to simulate discomfort
        reward = (10 - pain) + (hrv / 10.0)
        if action == 2:
            reward *= 0.8

        # For simplicity, we'll say the episode is never "done" in this simulation
        terminated = False
        truncated = False

        return self.state, reward, terminated, truncated, {}

def normalize_state(state, observation_space):
    """Normalizes the state to be in the range [0, 1]."""
    low = observation_space.low
    high = observation_space.high
    return (state - low) / (high - low)

class ContextualBanditAgent:
    """
    A simple contextual bandit agent that learns to map states (contexts) to actions.
    """
    def __init__(self, num_actions, num_features):
        self.num_actions = num_actions
        self.num_features = num_features
        # Initialize weights for a linear model for each action
        self.weights = np.zeros((num_actions, num_features))
        self.alpha = 0.1  # Learning rate

    def choose_action(self, state):
        # Epsilon-greedy strategy
        if np.random.random() < 0.1:
            return np.random.randint(self.num_actions)
        else:
            q_values = [np.dot(self.weights[i], state) for i in range(self.num_actions)]
            return np.argmax(q_values)

    def update(self, state, action, reward):
        # Update the weights for the chosen action
        q_value = np.dot(self.weights[action], state)
        error = reward - q_value
        self.weights[action] += self.alpha * error * state

def main():
    print("Running the Control Policy Simulation...")
    env = DiabetesPatientEnv()
    agent = ContextualBanditAgent(num_actions=env.action_space.n, num_features=env.observation_space.shape[0])

    num_episodes = 5
    num_steps_per_episode = 100

    for episode in range(num_episodes):
        state, _ = env.reset()
        total_reward = 0

        for step in range(num_steps_per_episode):
            normalized_state = normalize_state(state, env.observation_space)
            action = agent.choose_action(normalized_state)
            next_state, reward, _, _, _ = env.step(action)
            agent.update(normalized_state, action, reward)
            state = next_state
            total_reward += reward

        print(f"Episode {episode + 1}: Total Reward = {total_reward:.2f}")

    print("\nSimulation complete.")
    print("Final learned weights:")
    print(agent.weights)

if __name__ == "__main__":
    main()
