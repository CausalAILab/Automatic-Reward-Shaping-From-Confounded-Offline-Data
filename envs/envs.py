from __future__ import annotations
import numpy as np
import gymnasium as gym

from enum import IntEnum
from typing import Any, SupportsFloat
from minigrid.minigrid_env import MiniGridEnv
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Goal, Lava, Ball
from minigrid.core.grid import Grid
from gymnasium.core import WrapperActType, ActType, ObsType
from gymnasium import spaces
from causal_gym.core import ActionPCHWrapper
from causal_gym.envs import WindyMiniGridPCH


class RobotWalk(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(self, length=10, timelimit=30, put=[.5, .5]):
        super().__init__()
        self.stable_u_dist = put
        # 1-dim maze, hallway
        self.goal_location = length
        self.time_limit = timelimit
        self.state_space = np.array([length+1, 2])
        self.observation_space = gym.spaces.Box(low=np.array([0, 0]), high=np.array([length, 1]), shape=[2,], dtype=int, )
        self.action_space = gym.spaces.Discrete(2)

    def reset(self, seed=None, option=None):
        super().reset(seed=seed)
        self.rng = np.random.default_rng(seed)
        self.steps_cnt = 0
        self.current_location = 0
        self.isstable = 1
        return (self.current_location, self.isstable), {}
    
    def sample_u(self):
        ut = self.rng.choice(2, p=self.stable_u_dist)
        return ut
    
    def transitions(self, cur_loc, is_stable, action, ut):
        if (is_stable and action == 0) or (not is_stable and action == ut):
            next_location = cur_loc + 1
        else:
            next_location = cur_loc
        if is_stable:
            next_stable = 1 - action
        else:
            next_stable = int(action == ut)
        
        # +1 for moving forward, -1 for wrong movement when unstable, +1 for reaching goal
        discount = .5 if is_stable and action == 0 else 1
        reward = discount * (next_location - cur_loc) - int(not is_stable and action != ut)
        if next_location == self.goal_location:
            reward = 1

        return (next_location, next_stable), reward
    
    def do(self, action):
        self.steps_cnt += 1
        ut = self.sample_u()
        state, reward = self.transitions(self.current_location, self.isstable, action, ut)
        self.current_location, self.isstable = state
        terminated = self.current_location == self.goal_location
        truncated = self.steps_cnt >= self.time_limit
        return (self.current_location, self.isstable), reward, truncated, terminated, {'ut':ut}
    
    def action(self, cur_loc, is_stable, ut):
        # A perfect behavioral policy that walks like a human.
        if is_stable:
            return 1
        else:
            return ut

    def see(self):
        self.steps_cnt += 1
        ut = self.sample_u()
        action = self.action(self.current_location, self.isstable, ut)
        state, reward = self.transitions(self.current_location, self.isstable, action, ut)
        self.current_location, self.isstable = state
        terminated = self.current_location == self.goal_location
        truncated = self.steps_cnt >= self.time_limit
        return action, (self.current_location, self.isstable), reward, truncated, terminated, {'ut': ut}

    @staticmethod
    def PolicyMapping(q_table: np.array):
        return np.argmax(q_table, axis=2)

ACTION_MAPPING = {
    0: (0, -1), # up
    1: (0, 1), # down
    2: (-1, 0), # left
    3: (1, 0), # right
    4: (0, 0), # stay put
}
ACTION_STR_MAPPING = {
    0: 'up',
    1: 'down',
    2: 'left',
    3: 'right',
    4: 'still'
}
WIND_DIST = (.1, .1, .1, .1, .6)
ACTION_DIM = len(ACTION_MAPPING)

class Actions(IntEnum):
    up = 0
    down = 1
    left = 2
    right = 3
    still = 4


class WindyGridWorld(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(
        self,
        max_steps: int = 10,
        render_mode: str = 'state',
        size: int = 3,
    ) -> None:
        super().__init__()
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.size = size
        self.state_space = np.array([size, size])
        self.observation_space = gym.spaces.Box(0, size - 1, shape=(2,), dtype=int)
        # 5 actions: up, down, left, right, still.
        self.action_space = gym.spaces.Discrete(5)

    def reset(self, seed: int = None, options: dict = None):
        super().reset(seed=seed)
        self.rng = np.random.default_rng(seed)
        self.target_location = (1, 2)
        self.agent_location = (0, 0)
        self.num_steps = 0
        self.u = self.rng.choice(list(ACTION_MAPPING.values()), p=WIND_DIST)
        return self.agent_location, {'u': self.u}

    def step(self, action: int):
        reward = -1
        next_state = np.array(self.agent_location) + np.array(ACTION_MAPPING[action]) + np.array(self.u)
        next_state[0] = min(max(next_state[0], 0), 2)
        next_state[1] = min(max(next_state[1], 0), 2)
        self.agent_location = tuple(next_state.tolist())
        terminated = np.all(next_state == self.target_location)
        self.num_steps += 1
        truncated = self.num_steps >= self.max_steps
        self.u = self.rng.choice(list(ACTION_MAPPING.values()), p=WIND_DIST)
        info = {'u': self.u}
        return self.agent_location, reward, truncated, terminated, info

    def do(self, action: int):
        return self.step(action)

    @staticmethod
    def PolicyMapping(q_table: np.array):
        policy = [['', '', ''], ['', '', ''], ['', '', '']]
        for i, j in np.ndindex((3, 3)):
            policy[i][j] = ACTION_STR_MAPPING[np.argmax(q_table[i, j])]
        policy[1][2] = 'still'
        return np.array(policy).transpose()
    

class Coin(Ball):
    def __init__(self, color="yellow"):
        super().__init__()
        self.color = color

    def can_overlap(self):
        return True


class CustomCrossingEnv(MiniGridEnv):
    """LavaCrossing-style env with multiple layouts and optional coin pickups.

    Supported modes:
      - 'easy'    : a single vertical lava river with top/bottom openings.
      - 'hard'    : a lava lake in the middle of the room.
      - 'extreme' : two tunnels surrounded by lava (upper one has coins).
      - 'maze'    : a hand-crafted maze layout with coins.
      - 'maze2'   : an alternate maze layout with coins on the detour.
    """

    def __init__(
        self,
        size=9,
        num_crossings=1,
        obstacle_type=Lava,
        agent_start_pos=(1, 1),
        agent_start_dir=0,
        max_steps: int | None = None,
        mode = 'easy',
        **kwargs,
    ):
        assert mode in ['easy', 'hard', 'extreme', 'maze', 'maze2'], f"mode should be only one of the ['easy', 'hard', 'extreme', 'maze', 'maze2']."
        self.num_crossings = num_crossings
        self.obstacle_type = obstacle_type
        self.goal_position = None
        self.size = size
        self.mode = mode

        self.agent_start_pos = agent_start_pos
        self.agent_start_dir = agent_start_dir

        if obstacle_type == Lava:
            mission_space = MissionSpace(mission_func=self._gen_mission_lava)
        else:
            mission_space = MissionSpace(mission_func=self._gen_mission)

        if max_steps is None:
            max_steps = 4 * size**2

        super().__init__(
            mission_space=mission_space,
            grid_size=size,
            see_through_walls=False,  # Set this to True for maximum speed
            max_steps=max_steps,
            **kwargs,
        )

    @staticmethod
    def _gen_mission_lava():
        return "avoid the lava and get to the green goal square"

    @staticmethod
    def _gen_mission():
        return "find the opening and get to the green goal square"

    def _gen_grid(self, width, height):
        assert width % 2 == 1 and height % 2 == 1  # odd size

        # Create an empty grid
        self.grid = Grid(width, height)

        # Generate the surrounding walls
        self.grid.wall_rect(0, 0, width, height)

        # Place a goal square in the bottom-right corner
        self.put_obj(Goal(), width - 2, height - 2)
        self.goal_position = (width - 2, height - 2)

        # Place obstacles
        if self.mode == 'easy':
            obstacle_pos = [(self.size//2, j) for j in range(2, height - 2)]
        elif self.mode == 'hard':
            obstacle_pos = [(i, j) for i in range(2, width - 2) for j in range(3, height - 3)]
        elif self.mode == 'extreme':
            obstacle_pos = [(i, j) for i in range(2, width - 2) for j in range(3, height - 3)]
            obstacle_pos += [(i, 1) for i in range(2, width - 2)]
            obstacle_pos += [(i, height - 3) for i in range(2, width - 2)]
        elif self.mode == 'maze':
            # maze
            map = np.array([0,0,0,1,0,0,0, 0,1,1,1,0,1,1, 0,0,0,0,0,0,1, 0,1,0,1,1,1,1, 0,1,0,1,0,0,0, 0,1,0,1,0,1,0, 0,0,0,0,0,0,0])
            obstacle_pos = []
            for i, w in enumerate(map):
                x, y = self._flat_to_loc(i)
                if w == 1:
                    obstacle_pos.append((y+1, x+1))
        else:
            # maze2
            map = np.array([0,1,0,0,0,0,0, 0,0,0,1,0,1,0, 0,0,0,0,0,1,0, 0,1,0,1,1,1,0, 0,1,0,0,0,0,0, 0,1,0,1,1,1,0, 0,0,0,0,0,0,0])
            obstacle_pos = []
            for i, w in enumerate(map):
                x, y = self._flat_to_loc(i)
                if w == 1:
                    obstacle_pos.append((y+1, x+1))
        
        for i, j in obstacle_pos:
            self.put_obj(self.obstacle_type(), i, j)

        # Place coins
        if self.mode == 'extreme':
            for i in range(2, width - 2):
                self.put_obj(Coin(), i, 2)
        elif self.mode == 'maze':
            self.put_obj(Coin(), self.size - 2, self.size - 3)
            self.put_obj(Coin(), self.size - 2, 1)
        elif self.mode == 'maze2':
            self.put_obj(Coin(), self.size - 2, self.size - 3)
            self.put_obj(Coin(), 3, 2)
            self.put_obj(Coin(), 3, 5)

        if self.agent_start_pos is not None:
            self.agent_pos = self.agent_start_pos
            self.agent_dir = self.agent_start_dir
        else:
            self.place_agent()

        self.mission = (
            "avoid the lava and get to the green goal square"
            if self.obstacle_type == Lava
            else "find the opening and get to the green goal square"
        )

    def _flat_to_loc(self, flat_loc):
        return [flat_loc // (self.size - 2), flat_loc % (self.size - 2)]

    def step(
        self, action: ActType
    ) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        self.step_count += 1

        reward = 0
        terminated = False
        truncated = False

        # Get the position in front of the agent
        fwd_pos = self.front_pos

        # Get the contents of the cell in front of the agent
        fwd_cell = self.grid.get(*fwd_pos)

        # Rotate left
        if action == self.actions.left:
            self.agent_dir -= 1
            if self.agent_dir < 0:
                self.agent_dir += 4

        # Rotate right
        elif action == self.actions.right:
            self.agent_dir = (self.agent_dir + 1) % 4

        # Move forward
        elif action == self.actions.forward:
            if fwd_cell is None or fwd_cell.can_overlap():
                self.agent_pos = tuple(fwd_pos)
                if fwd_cell is not None and fwd_cell.type == "ball" and fwd_cell.color == "yellow":
                    reward = .2
                    # clear the coin
                    self.grid.set(fwd_pos[0], fwd_pos[1], None)
            if fwd_cell is not None and fwd_cell.type == "goal":
                terminated = True
                reward = self._reward()
            if fwd_cell is not None and fwd_cell.type == "lava":
                terminated = True

        # Pick up an object
        elif action == self.actions.pickup:
            if fwd_cell and fwd_cell.can_pickup():
                if self.carrying is None:
                    self.carrying = fwd_cell
                    self.carrying.cur_pos = np.array([-1, -1])
                    self.grid.set(fwd_pos[0], fwd_pos[1], None)

        # Drop an object
        elif action == self.actions.drop:
            if not fwd_cell and self.carrying:
                self.grid.set(fwd_pos[0], fwd_pos[1], self.carrying)
                self.carrying.cur_pos = fwd_pos
                self.carrying = None

        # Toggle/activate an object
        elif action == self.actions.toggle:
            if fwd_cell:
                fwd_cell.toggle(self, fwd_pos)

        # Done action (not used by default)
        elif action == self.actions.done:
            pass

        else:
            raise ValueError(f"Unknown action: {action}")

        if self.step_count >= self.max_steps:
            truncated = True

        if self.render_mode == "human":
            self.render()

        obs = self.gen_obs()

        return obs, reward, terminated, truncated, {}


class MiniGridActionRemapWrapper(ActionPCHWrapper):
    """Translate between MiniGrid's (turn + forward) actions and a 4-way (+still) action space."""

    def __init__(self, env: WindyMiniGridPCH):
        assert isinstance(env, WindyMiniGridPCH), f"This only works with WindyMiniGridPCH, not '{type(env)}'"
        ActionPCHWrapper.__init__(self, env)
        self.env = env
        self.actions = Actions
        object.__setattr__(self, 'remapped_action_space', spaces.Discrete(len(self.actions)))

    @property
    def action_space(self):
        return object.__getattribute__(self, 'remapped_action_space')

    def __getattr__(self, name: str) -> Any:
        if hasattr(self.env, name):
            return getattr(self.env, name)
        else:
            return self.env.__getattr__(name)

    @property
    def agent_dir(self):
        return self.env.agent_dir

    @agent_dir.setter
    def agent_dir(self, new_dir):
        self.env.agent_dir = new_dir

    @property
    def agent_pos(self):
        return self.env.agent_pos

    @agent_pos.setter
    def agent_pos(self, new_pos):
        self.env.agent_pos = new_pos

    @property
    def wind_dir(self):
        return self.env.wind_dir

    @wind_dir.setter
    def wind_dir(self, new_dir):
        self.env.wind_dir = new_dir

    def see(self, bpolicy=None) -> tuple[WrapperActType, ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        if bpolicy is not None:
            unwrapped_bpolicy = lambda state, wind: self.unwrap_action(bpolicy(state, wind))
        else:
            unwrapped_bpolicy = None
        prev_dir = self.env.agent_dir
        result = self.env.see(bpolicy=unwrapped_bpolicy)
        if len(result) == 6:
            action, observation, reward, terminated, truncated, info = result
        else:
            # Newer causal_gym returns (obs, reward, terminated, truncated, info) and stores the action in info.
            observation, reward, terminated, truncated, info = result
            action = info.get('natural_action', info.get('action'))
        new_dir = self.env.agent_dir
        return self.wrap_action(action, prev_dir, new_dir), observation, reward, terminated, truncated, info

    def do(self, action: WrapperActType) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        unwrapped = self.unwrap_action(action)
        try:
            return self.env.do(unwrapped)
        except TypeError:
            # Newer causal_gym expects do() to receive a policy callable rather than a raw action.
            return self.env.do(lambda _state: unwrapped)

    def wrap_action(self, action: ActType, prev_dir: int, new_dir: int) -> WrapperActType:
        if action == 6:
            action = self.actions.still
        elif new_dir == 0:
            action = self.actions.right
        elif new_dir == 1:
            action = self.actions.down
        elif new_dir == 2:
            action = self.actions.left
        elif new_dir == 3:
            action = self.actions.up
        return action

    def unwrap_action(self, action: WrapperActType) -> ActType:
        if action == self.actions.left:
            self.env.agent_dir = 2
            action = 2
        elif action == self.actions.right:
            self.env.agent_dir = 0
            action = 2
        elif action == self.actions.up:
            self.env.agent_dir = 3
            action = 2
        elif action == self.actions.down:
            self.env.agent_dir = 1
            action = 2
        elif action == self.actions.still:
            action = 6
        return action
