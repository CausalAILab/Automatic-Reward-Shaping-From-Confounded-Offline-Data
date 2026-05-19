import copy
import argparse
import json
import numpy as np
import gymnasium as gym

from tqdm import tqdm
from collections import deque
from causal_gym import WindyMiniGridPCH

from constants import WIND_DIST, ENV_NAMES, UCB_KWARGS, MAX_EPISODES, SEEDS
from envs import WindyGridWorld, RobotWalk, MiniGridActionRemapWrapper

MAX_ENV_SEED_RANGE = 10000


def PotentialFunc(mode: int = 0, upper_value: float = None):
    if mode == 0:
        return 0
    elif mode == 1:
        return np.round(upper_value, decimals=1)
    else:
        raise NotImplementedError(f'Unsupported shaping mode {mode}!')


def QUCB_HM(
    env: gym.Env,
    state_space: np.array,
    action_dim: int,
    mode: int = 0,
    upper_value: np.array = None,
    max_steps: int = 30,
    max_episodes: int = 10000,
    seed: int = 1234,
    precision: int = 2,
):
    """Q-UCB with optional potential-based reward shaping (homogeneous Q/value tables)."""
    max_potential = np.max(upper_value)
    # Confidence parameter (p = 0.1).
    yita = np.log(np.prod(state_space) * action_dim * max_steps * max_episodes * 10)
    rng = np.random.default_rng(seed=seed)
    if mode == 0:
        # Vanilla Q-UCB: optimistic initialization at the horizon bound.
        q_table = np.ones(np.concatenate([state_space, [action_dim]])) * max_steps
        value_table = np.ones(state_space) * max_steps
        if isinstance(env, RobotWalk):
            q_table[-1, :, :] = 0
            value_table[-1, :] = 0
    else:
        # Shaped Q-UCB: initialize at zero and let the potential drive optimism.
        q_table = np.zeros(np.concatenate([state_space, [action_dim]]))
        value_table = np.zeros(state_space)

    visit_cnt = np.zeros(np.concatenate([state_space, [action_dim]]))

    total_steps = 0
    epi_rewards = []
    epi_regrets = []
    cumu_regret = 0
    traj_queue = deque([], maxlen=10)
    for num_episodes in tqdm(range(max_episodes), desc='NUM EPISODES'):
        terminated, truncated = False, False
        state, info = env.reset(seed=rng.choice(a=MAX_ENV_SEED_RANGE))

        cumu_reward = 0
        num_steps = 0
        trajectory = []
        while not (terminated or truncated):
            action = np.argmax(q_table[state[0], state[1], :])
            next_state, reward, terminated, truncated, info = env.do(action)
            visit_cnt[state[0], state[1], action] += 1
            if mode == 0:
                bonus = 4 * np.sqrt(max_steps * max_steps**2 * yita / visit_cnt[state[0], state[1], action])
            else:
                bonus = 4 * np.sqrt(max_steps * max_potential**2 * yita / visit_cnt[state[0], state[1], action])
            alpha = (max_steps + 1) / (max_steps + visit_cnt[state[0], state[1], action])
            if not (terminated or truncated):
                shaped_reward = reward \
                    + PotentialFunc(mode=mode, upper_value=upper_value[next_state[0], next_state[1]]) \
                    - PotentialFunc(mode=mode, upper_value=upper_value[state[0], state[1]])
            else:
                shaped_reward = reward - PotentialFunc(mode=mode, upper_value=upper_value[state[0], state[1]])
            next_state_value = value_table[next_state[0], next_state[1]] if num_steps + 1 < max_steps else 0
            q_table[state[0], state[1], action] = (1 - alpha) * q_table[state[0], state[1], action] \
                + alpha * (shaped_reward + next_state_value + bonus)
            q_table[state[0], state[1], action] = np.round(q_table[state[0], state[1], action], decimals=precision)
            if mode == 0:
                value_table[state[0], state[1]] = np.min([np.max(q_table[state[0], state[1], :]), max_steps])
            else:
                value_table[state[0], state[1]] = np.min([np.max(q_table[state[0], state[1], :]), upper_value[state[0], state[1]]])
            cumu_reward += reward
            regret_tmp = np.round(OPT_VALUE[state[0], state[1]] - OPT_QVALUE[state[0], state[1], action], decimals=4)
            cumu_regret += regret_tmp
            num_steps += 1
            trajectory.append([state, action])
            state = next_state
        epi_rewards.append(cumu_reward)
        epi_regrets.append(cumu_regret)
        total_steps += num_steps
        traj_queue.append(trajectory)

    return q_table, visit_cnt, total_steps, epi_rewards, epi_regrets, traj_queue


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--env',
        type=str,
        default='Custom-LavaCrossing-maze-complex-v0',
        help="env name: ['robot', "
             "'windy', "
             "'Nowind-Empty-8x8-v0', "
             "'MiniGrid-Empty-8x8-v0', "
             "'Custom-LavaCrossing-easy-v0', "
             "'Custom-LavaCrossing-hard-v0', "
             "'Custom-LavaCrossing-extreme-v0', "
             "'Custom-LavaCrossing-maze-v0', "
             "'Custom-LavaCrossing-maze-complex-v0']"
    )
    args = parser.parse_args()

    for SEED in SEEDS:
        if args.env == 'robot':
            TIME_LIMIT = 10
            PRECISION = 2
            env = RobotWalk(timelimit=TIME_LIMIT)
            OPT_VALUE = np.array(json.load(open(f'data/true_value_{args.env}.json', 'r')))
            OPT_QVALUE = np.array(json.load(open(f'data/true_qvalue_{args.env}.json', 'r')))
            bevalues = [json.load(open(f'data/robot_{n}_values.json', 'r')) for n in ['good', 'halfhalf', 'bad']]
            bounds = [json.load(open(f'data/robot_{n}_bound.json', 'r')) for n in ['good', 'halfhalf', 'bad']]
            PRESET_BOUNDS = [
                np.array(OPT_VALUE) + 1.0,                  # no shaping placeholder
                np.minimum.reduce(np.array(bounds)[[1, 2]]),  # causal upper bound (ours)
                np.array(bevalues[0]),                       # confounded value from perfect b-policy
                np.array(bevalues[2]),                       # confounded value from bad b-policy
            ]
            NAMES = ['No Shaping', 'Causal Upper Bound (Ours)', 'Confounded Values good', 'Confounded Values bad']
        elif args.env == 'windy':
            TIME_LIMIT = 5
            PRECISION = 3
            env = WindyGridWorld(max_steps=TIME_LIMIT)
            OPT_VALUE = np.array(json.load(open(f'data/true_value_{args.env}.json', 'r')))
            OPT_QVALUE = np.array(json.load(open(f'data/true_qvalue_{args.env}.json', 'r')))
            PRESET_BOUNDS = [
                np.array(OPT_VALUE) + 1.0,  # no shaping placeholder
                np.array(OPT_VALUE) + 1.0,
                np.array([[-1, -1, -1], [-1, -1, 0.], [-1, -1, -1]]),
                np.array([[-100, -100, -100], [-100, -100, 0.], [-100, -100, -100]]),
            ]
            PRESET_BOUNDS[0][1, 2] = 0.0
            NAMES = ['No Shaping', 'Perfect Bounds', 'Bad Bounds', 'Even Worse Bounds']
        elif args.env in ENV_NAMES:
            PRECISION = 3
            TIME_LIMIT = UCB_KWARGS[args.env]['max_episode_steps']
            env = gym.make(args.env, agent_pov=False, render_mode='rgb_array', highlight=False, **UCB_KWARGS[args.env])
            env = MiniGridActionRemapWrapper(WindyMiniGridPCH(env=env, show_wind=True, wind_dist=WIND_DIST[args.env]))
            OPT_VALUE = np.array(json.load(open(f'values/OPTV-{args.env}-{SEED}.json', 'r')))
            OPT_QVALUE = np.array(json.load(open(f'values/OPTQ-{args.env}-{SEED}.json', 'r')))
            if 'maze' not in args.env:
                bevalues = [json.load(open(f'values/BEV-{n}-{args.env}-{SEED}.json', 'r')) for n in ['good', 'bad', 'random']]
            else:
                bevalues = [json.load(open(f'values/BEV-{n}-{args.env}-{SEED}.json', 'r')) for n in ['good', 'bad', 'bad2']]
            PRESET_BOUNDS = [
                np.zeros(env.state_space),
                np.array(json.load(open(f'values/BD-FINAL-{args.env}-{SEED}.json', 'r'))),
                np.minimum.reduce(bevalues),
                np.maximum.reduce(bevalues),
                np.mean(bevalues, axis=0),
            ]
            NAMES = [
                'Vanilla Q-UCB',
                'Shaping + Causal Bound (Ours)',
                'Shaping + Min Beh. Value',
                'Shaping + Max Beh. Value',
                'Shaping + Avg Beh. Value',
            ]
        else:
            raise NotImplementedError(f'Unknown env {args.env}!')

        print(f'Env: {args.env} Seed: {SEED}')
        print('Optimal Value')
        print(np.transpose(OPT_VALUE))
        print("=========================================================\n")

        for i, bound in enumerate(PRESET_BOUNDS):
            mode = 0 if i == 0 else 1
            print(f'Experiment: {NAMES[i]}')
            q_table, visit_cnt, total_steps, epi_rewards, epi_regrets, trajs = QUCB_HM(
                env=env,
                state_space=env.state_space,
                action_dim=env.action_space.n,
                mode=mode,
                upper_value=bound,
                max_steps=TIME_LIMIT,
                max_episodes=MAX_EPISODES[args.env],
                seed=SEED,
                precision=PRECISION,
            )
            print(f'{NAMES[i]} final 100 epi avg rewards {np.round(sum(epi_rewards[-100:]) / len(epi_rewards[-100:]), decimals=3)}')
            print(f'{NAMES[i]} last 10 episodes regrets {np.round(epi_regrets[-10:], decimals=4)}')
            with open(f'values/UCBQ-{args.env}-{NAMES[i]}-{SEED}.json', 'w') as f:
                json.dump(q_table.tolist(), f)
            with open(f'regrets/REG-{args.env}-{NAMES[i]}-{SEED}.json', 'w') as f:
                json.dump(epi_regrets, f)
