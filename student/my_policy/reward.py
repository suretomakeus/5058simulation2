"""Edit only this function to train the supplied DQN on your own reward."""
from baseline.reward import reward as baseline_reward


def reward(before, actions, info, after):
    # actions are candidate row numbers in before. info contains measured events for this pick.
    return baseline_reward(before, actions, info, after)
