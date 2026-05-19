from .envs import (
    RobotWalk,
    WindyGridWorld,
    CustomCrossingEnv,
    MiniGridActionRemapWrapper,
    Actions,
    Coin,
    ACTION_DIM,
    ACTION_MAPPING,
    ACTION_STR_MAPPING,
    WIND_DIST,
)
from gymnasium.envs.registration import register


register(
    id="Nowind-Empty-8x8-v0",
    entry_point="minigrid.envs:EmptyEnv",
)

register(
    id="Custom-LavaCrossing-easy-v0",
    entry_point=CustomCrossingEnv,
    kwargs={"mode": 'easy'},
)

register(
    id="Custom-LavaCrossing-hard-v0",
    entry_point=CustomCrossingEnv,
    kwargs={"mode": 'hard'},
)

register(
    id="Custom-LavaCrossing-extreme-v0",
    entry_point=CustomCrossingEnv,
    kwargs={"mode": 'extreme'},
)

register(
    id="Custom-LavaCrossing-maze-v0",
    entry_point=CustomCrossingEnv,
    kwargs={"mode": 'maze'},
)

register(
    id="Custom-LavaCrossing-maze-complex-v0",
    entry_point=CustomCrossingEnv,
    kwargs={"mode": 'maze2'},
)
