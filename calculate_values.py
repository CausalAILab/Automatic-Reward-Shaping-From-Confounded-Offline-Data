import copy
import json
import numpy as np
import gymnasium as gym

from collections import defaultdict
from causal_gym.envs import WindyMiniGridPCH
from causal_gym.core import Task
from causal_gym.core.task import LearningRegime
from minigrid.core.world_object import Wall, Lava, Goal

from envs import MiniGridActionRemapWrapper, Actions
from constants import WIND_DIST, ENV_NAMES, KWARGS, SEEDS


def gen_dataset(env, bpolicy=None, seed=1234, length=10000):
    """Generate an offline dataset with a behavioral policy and estimate state values via Monte Carlo."""
    rng = np.random.default_rng(seed=seed)
    dataset = []
    epi_cnt = 0
    total_rewards = 0
    state_count = defaultdict(int)
    values = defaultdict(float)
    while len(dataset) < length:
        reward_seq = []
        states_seq = []
        state, info = env.reset(seed=int(rng.random() * length))
        terminated, truncated = False, False
        while not (terminated or truncated):
            state_count[state] += 1
            states_seq.append(state)
            action, next_state, reward, terminated, truncated, info = env.see(bpolicy=bpolicy)
            reward_seq.append(reward)
            dataset.append([
                (int(state[0]), int(state[1])),
                int(action),
                reward,
                (int(next_state[0]), int(next_state[1])),
                terminated or truncated,
            ])
            state = next_state
            total_rewards += reward
        for i, state in enumerate(states_seq):
            values[state] += sum(reward_seq[i:])
        epi_cnt += 1
    output_values = np.zeros(env.state_space)
    for state in values.keys():
        output_values[tuple(state)] = values[state] / state_count[state]
    print(f'Avg epi return in dataset: {total_rewards / epi_cnt}')
    return dataset, np.round(output_values, decimals=3)


def value_iteration(env: MiniGridActionRemapWrapper, gamma: float = 1, eps: float = .0001):
    """Calculate optimal interventional values and Q-values via value iteration on a windy grid world."""

    ACTION_TO_DIR = {
        Actions.up: 3,
        Actions.down: 1,
        Actions.left: 2,
        Actions.right: 0,
        Actions.still: 0,
    }
    true_value = np.zeros(env.state_space)
    true_qvalue = np.zeros(env.state_space + [env.action_space.n])

    prev_true_value = np.zeros(env.state_space)

    while True:
        env.reset()
        for state in np.ndindex(tuple(env.state_space)):
            if isinstance(env.grid.get(*state), (Wall, Lava, Goal)):
                continue
            for x in range(env.action_space.n):
                weighted_next_value = 0
                for ut, put in zip(range(len(env.wind_dist(state))), env.wind_dist(state)):
                    env.reset()
                    env.agent_pos = tuple(state)
                    env.agent_dir = ACTION_TO_DIR[x]
                    env.wind_dir = ut
                    sp, reward, _, _, _ = env.do(x)
                    weighted_next_value += put * (reward + gamma * prev_true_value[tuple(sp)])
                true_qvalue[tuple(state) + (x,)] = weighted_next_value
            true_value[tuple(state)] = max(true_qvalue[tuple(state) + (slice(None),)])
        if np.max(abs(true_value - prev_true_value)) < eps:
            break
        else:
            prev_true_value = copy.copy(true_value)

    return np.round(true_value, decimals=3), np.round(true_qvalue, decimals=3)


def approx_opt_value_upper_bound(
    env: MiniGridActionRemapWrapper,
    dataset: list,
    state_space: tuple,
    action_space: int,
    horizon: int,
    reward_upper_bound: int,
    gamma: float = 1.0,
    eps: float = .001,
):
    """Estimate the causal upper bound on optimal interventional state values from an offline dataset."""
    offset1 = reward_upper_bound
    offset2 = reward_upper_bound

    state_action_count = {stact: 0 for stact in np.ndindex(tuple(state_space) + (action_space,))}
    approx_cumu_reward = {stact: 0 for stact in np.ndindex(tuple(state_space) + (action_space,))}
    approx_cumu_transition = defaultdict(int)
    state_count = {st: 0 for st in np.ndindex(tuple(state_space))}
    support = set([])
    for entry in dataset:
        s, a, r, sp = entry[0], entry[1], entry[2], entry[3]
        support.add(s)
        approx_cumu_reward[tuple(s) + (a,)] += r
        state_action_count[tuple(s) + (a,)] += 1
        approx_cumu_transition[tuple(s) + (a,) + tuple(sp)] += 1
        state_count[s] += 1

    approx_action_prop = {}
    for stact in np.ndindex(tuple(state_space) + (action_space,)):
        if state_count[stact[:-1]] > 0:
            approx_action_prop[stact] = state_action_count[stact] / state_count[stact[:-1]]
        else:
            approx_action_prop[stact] = 1 / action_space

    value = np.zeros(state_space)
    qvalue = np.zeros(tuple(state_space) + (action_space,))
    prev_value = np.zeros(state_space)

    env.reset()
    while True:
        for state in np.ndindex(tuple(state_space)):
            if isinstance(env.grid.get(*state), (Wall, Lava, Goal)):
                continue
            if state_count[state] == 0:
                continue
            for x in range(env.action_space.n):
                if state_action_count[tuple(state) + (x,)] == 0:
                    continue
                reward = approx_cumu_reward[tuple(state) + (x,)] / state_action_count[tuple(state) + (x,)]

                next_state_values = 0
                for sp in np.ndindex(tuple(state_space)):
                    if isinstance(env.grid.get(*sp), (Wall, Lava, Goal)):
                        continue
                    if state_count[sp] == 0 or state_action_count[tuple(state) + (x,)] == 0:
                        continue
                    transition_prob = approx_cumu_transition[tuple(state) + (x,) + tuple(sp)] / state_action_count[tuple(state) + (x,)]
                    if transition_prob > 0:
                        next_state_values += transition_prob * prev_value[tuple(sp)]

                qvalue[tuple(state) + (x,)] = approx_action_prop[tuple(state) + (x,)] * (reward + gamma * next_state_values) \
                    + (1 - approx_action_prop[tuple(state) + (x,)]) * (offset1 + gamma * offset2)
            value[tuple(state)] = np.max([qvalue[tuple(state) + (i,)] for i in range(action_space) if state_action_count[tuple(state) + (i,)] > 0])
        if np.all(abs(value - prev_value) < eps):
            break
        else:
            prev_value = copy.copy(value)
            offset2 = np.max([prev_value[tuple(s)] for s in support])
            offset2 = np.min([offset1 * (horizon - 1), offset2])

    return np.round(value, decimals=3), state_count


def save_values(value, name):
    assert isinstance(value, np.ndarray)
    with open(f'values/{name}.json', 'w') as f:
        json.dump(value.tolist(), f)


def good_bpolicy_emptyworld(state, wind):
    if np.random.rand() < .95:
        if wind in [2, 3]:
            return Actions.still
        elif wind in [0, 1, 4]:
            if state[0] == 6:
                return Actions.down
            elif state[1] == 6:
                return Actions.right
            else:
                return np.random.choice([Actions.right, Actions.down])
    else:
        return np.random.choice(5)


def good_bpolicy_lavacross(state, wind):
    if np.random.rand() < .95:
        if state[1] == 7 and state[0] != 4:
            return Actions.right
        elif state[1] == 7 and state[0] == 4:
            if wind != 4:
                return Actions.still
            else:
                return Actions.right
        else:
            return Actions.down
    else:
        return np.random.choice(5)


def bad_bpolicy_lavacross(state, wind):
    if np.random.rand() < .95:
        if state[0] <= 4 and state[1] == 1:
            if wind != 4:
                return Actions.still
            else:
                return Actions.right
        elif state[0] == 3 and state[1] == 7:
            return Actions.right
        elif state[0] < 3:
            return Actions.up
        elif state[1] != 7:
            return Actions.down
        else:
            return Actions.right
    else:
        return np.random.choice(5)


def good_bpolicy_lavacross_hard(state, wind):
    if np.random.rand() < .95:
        if state[1] <= 2 and state[0] >= 2 and state[0] <= 6:
            if wind != 4:
                return Actions.still
            else:
                return Actions.right
        elif state[1] >= 6 and state[0] < 7:
            return Actions.right
        else:
            return Actions.down
    else:
        return np.random.choice(5)


def bad_bpolicy_lavacross_hard(state, wind):
    if np.random.rand() < .95:
        if state[1] <= 2 and state[0] >= 1 and state[0] <= 6:
            if wind != 4:
                return Actions.still
            else:
                return Actions.right
        elif state[1] >= 6 and state[0] < 7:
            return Actions.right
        else:
            return Actions.down
    else:
        return np.random.choice(5)


def good_bpolicy_lavacross_extreme(state, wind):
    if np.random.rand() < .95:
        if state[1] == 2 and state[0] >= 2 and state[0] <= 6:
            if wind != 4:
                return Actions.still
            else:
                return Actions.right
        elif state[1] >= 7:
            return Actions.right
        else:
            return Actions.down
    else:
        return np.random.choice(5)


def bad_bpolicy_lavacross_extreme(state, wind):
    if np.random.rand() < .95:
        if state[1] == 2 and state[0] >= 1 and state[0] <= 6:
            if wind != 4:
                return Actions.still
            else:
                return Actions.right
        elif state[1] >= 7:
            return Actions.right
        else:
            return Actions.down
    else:
        return np.random.choice(5)


def good_bpolicy_lavacross_maze(state, wind):
    if np.random.rand() < .95:
        if state[0] == 1 and state[1] <= 6:
            return Actions.down
        elif state[1] == 7:
            return Actions.right
        else:
            return np.random.choice(5)
    else:
        return np.random.choice(5)


def bad_bpolicy_lavacross_maze(state, wind):
    # Detours toward the upper-right coin.
    if np.random.rand() < .95:
        if state[0] == 1 and state[1] <= 6 and state[1] != 3:
            return Actions.down
        elif state[1] == 7:
            return Actions.right
        elif wind == 4:
            policy = {
                (5, 7): Actions.up, (5, 6): Actions.up, (5, 5): Actions.right,
                (6, 5): Actions.right, (7, 5): Actions.down, (7, 6): Actions.down,
                (2, 3): Actions.right, (3, 3): Actions.right, (4, 3): Actions.right,
                (5, 3): Actions.up, (5, 2): Actions.up, (5, 1): Actions.right,
                (6, 1): Actions.right, (7, 1): Actions.right,
                (6, 3): Actions.left, (3, 4): Actions.up, (3, 5): Actions.up, (3, 6): Actions.up,
            }
            return policy.get(state, np.random.choice(5))
        else:
            return Actions.still
    else:
        return np.random.choice(5)


def bad_bpolicy_lavacross_maze2(state, wind):
    # Reaches the goal via a detour.
    if np.random.rand() < .95:
        if state[0] == 1 and state[1] <= 6:
            return Actions.down
        elif state[1] == 7 and state[0] != 5:
            return Actions.right
        elif wind == 4:
            policy = {
                (5, 7): Actions.up, (5, 6): Actions.up, (5, 5): Actions.right,
                (6, 5): Actions.right, (7, 5): Actions.down, (7, 6): Actions.down,
                (2, 3): Actions.left, (3, 3): Actions.down,
                (3, 4): Actions.down, (3, 5): Actions.down, (3, 6): Actions.down,
            }
            return policy.get(state, np.random.choice(5))
        else:
            return Actions.still
    else:
        return np.random.choice(5)


def better_bpolicy_lavacross_maze_complex(state, wind):
    if np.random.rand() < .95:
        if state[0] in [1, 2] and state[1] == 3:
            return Actions.right
        elif state[0] in [3, 7] and state[1] < 7:
            if wind in [4, 1]:
                return Actions.down
            else:
                return Actions.still
        elif state[0] == 1 and state[1] <= 6:
            return Actions.down
        elif state[1] == 7:
            return Actions.right
        else:
            return np.random.choice(5)
    else:
        return np.random.choice(5)


def bad_bpolicy_lavacross_maze_complex(state, wind):
    policy = {
        (1, 1): Actions.down, (1, 2): Actions.right, (2, 2): Actions.right, (3, 2): Actions.down,
        (3, 1): Actions.right, (4, 1): Actions.right, (5, 1): Actions.down, (5, 2): Actions.down,
        (5, 3): Actions.left, (4, 3): Actions.left,
        (3, 3): Actions.down, (3, 4): Actions.down, (3, 5): Actions.right, (4, 5): Actions.right,
        (5, 5): Actions.right, (6, 5): Actions.right, (7, 5): Actions.down, (7, 6): Actions.down,
    }
    if np.random.rand() < .95:
        if state in policy.keys():
            if wind == 4:
                return policy[state]
            else:
                return Actions.still
        else:
            return np.random.choice(5)
    else:
        return np.random.choice(5)


if __name__ == "__main__":
    BEHAVIORAL = {
        'Nowind-Empty-8x8-v0': {
            'good': good_bpolicy_emptyworld,
            'bad': lambda s, w: good_bpolicy_emptyworld(s, w) if np.random.rand() > .5 else np.random.choice(5),
            'random': lambda s, w: np.random.choice(5),
        },
        'MiniGrid-Empty-8x8-v0': {
            'good': good_bpolicy_emptyworld,
            'bad': lambda s, w: good_bpolicy_emptyworld(s, w) if np.random.rand() > .5 else np.random.choice(5),
            'random': lambda s, w: np.random.choice(5),
        },
        'Custom-LavaCrossing-easy-v0': {
            'good': good_bpolicy_lavacross,
            'bad': bad_bpolicy_lavacross,
            'random': lambda s, w: np.random.choice(5),
        },
        'Custom-LavaCrossing-hard-v0': {
            'good': good_bpolicy_lavacross_hard,
            'bad': bad_bpolicy_lavacross_hard,
            'random': lambda s, w: np.random.choice(5),
        },
        'Custom-LavaCrossing-extreme-v0': {
            'good': good_bpolicy_lavacross_extreme,
            'bad': bad_bpolicy_lavacross_extreme,
            'random': lambda s, w: np.random.choice(5),
        },
        'Custom-LavaCrossing-maze-v0': {
            'good': good_bpolicy_lavacross_maze,
            'bad': bad_bpolicy_lavacross_maze,
            'bad2': bad_bpolicy_lavacross_maze2,
        },
        'Custom-LavaCrossing-maze-complex-v0': {
            'good': better_bpolicy_lavacross_maze_complex,
            'bad': good_bpolicy_lavacross_maze,
            'bad2': bad_bpolicy_lavacross_maze_complex,
        },
    }

    for SEED in SEEDS:
        for env_name in ENV_NAMES:
            print('\n=======================================\n')
            print(f'Env: {env_name} Seed: {SEED}')
            env = gym.make(env_name, agent_pov=False, render_mode='rgb_array', highlight=False, **KWARGS[env_name])
            windy_env = MiniGridActionRemapWrapper(WindyMiniGridPCH(
                env=env, show_wind=True, wind_dist=WIND_DIST[env_name],
                task=Task(learning_regime=LearningRegime.cool),
            ))
            opt_values, opt_qvalues = value_iteration(windy_env)
            print(f'Opt state values of {env_name}')
            print(np.transpose(opt_values))
            save_values(opt_values, f'OPTV-{env_name}-{SEED}')
            save_values(opt_qvalues, f'OPTQ-{env_name}-{SEED}')
            print('------------------------')

            bounds = []
            for policy_name, bpolicy in BEHAVIORAL[env_name].items():
                dataset, behavioral_values = gen_dataset(windy_env, bpolicy, seed=SEED)
                print(f'{policy_name} behavioral policy values')
                print(np.transpose(behavioral_values))
                save_values(behavioral_values, f'BEV-{policy_name}-{env_name}-{SEED}')
                print('------------------------')
                bound, state_count = approx_opt_value_upper_bound(
                    windy_env, dataset, windy_env.state_space, windy_env.action_space.n,
                    horizon=KWARGS[env_name]['max_episode_steps'], reward_upper_bound=0,
                )
                print(f'{policy_name} behavioral policy value bounds in {env_name}')
                print(np.transpose(bound))
                print('------------------------')
                bounds.append(bound)
                save_values(bound, f'BD-{policy_name}-{env_name}-{SEED}')

            final_bound = np.minimum.reduce(bounds)
            print(f'\nFinal Bound for {env_name}:')
            print(np.transpose(final_bound))
            save_values(final_bound, f'BD-FINAL-{env_name}-{SEED}')
