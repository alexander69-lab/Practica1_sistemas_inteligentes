import gymnasium as gym
import numpy as np

from alumno import (
    DiscreteActionWrapper,
    DiscreteObservationWrapper
)


class EntornoPrueba(gym.Env):

    def __init__(self):

        self.action_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(2,),
            dtype=np.float32
        )

        self.observation_space = gym.spaces.Box(
            low=np.array([0]*5 + [-20], dtype=np.float32),
            high=np.array([400]*5 + [20], dtype=np.float32)
        )

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        observacion = np.array(
            [50, 100, 200, 300, 390, 8],
            dtype=np.float32
        )

        return observacion, {}

    def step(self, action):

        print("Accion recibida por el entorno:", action)

        observacion, _ = self.reset()

        return observacion, 0.0, False, False, {}


# Crear entorno
env = EntornoPrueba()

# Aplicar wrappers
env = DiscreteActionWrapper(env)
env = DiscreteObservationWrapper(env)

# Reiniciar entorno
estado, _ = env.reset()

print("Estado discretizado:", estado)
print("Espacio de estados:", env.observation_space)
print("Espacio de acciones:", env.action_space)

# Ejecutar acción 7
env.step(7)