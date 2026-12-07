import gymnasium as gym
import numpy as np
from config import *
from mushroom_rl.algorithms.value import QLearning, SARSA, SARSALambda
from mushroom_rl.policy import EpsGreedy
from mushroom_rl.rl_utils.parameters import Parameter

NUMERO_STEPS = 900000
NUM_RAYOS = 5
METODOS_IMPLEMENTADOS = ["Monte Carlo", "SARSA", "Q-Learning"]
FRECUENCIA_LOG_PASOS = 2000
MAX_PASOS_POR_EPISODIO = 2000

EPSILON_INICIAL = 0.90

# ------------------------------------------------------------------
# Hiperparámetros por algoritmo.
#  - "recompensa": "base" (original) | "tope" (velocidad premiada con tope)
#  - "tipo_epsilon": "potencia"  -> eps_f + (EPSILON_INICIAL-eps_f)*(1-p)^exp   (original)
#                    "dos_fases" -> baja linealmente de epsilon_inicial a epsilon_final
#                                   durante 'fraccion_exploracion' del entrenamiento y
#                                   se mantiene constante el resto
#  - "alpha_final" (opcional): si existe, alpha baja linealmente de "alpha" a "alpha_final"
# Los tres algoritmos utilizan la misma recompensa "tope" para
# que la comparación entre ellos sea justa.
# ------------------------------------------------------------------
CONFIG_ALGORITMOS = {
    "Q-Learning": {
        "alpha": 0.15,
        "epsilon_final": 0.05,
        "exponente_epsilon": 1.3,
        "tipo_epsilon": "potencia",
        "recompensa": "base",
    },
    "SARSA": {
        "alpha": 0.30,
        "alpha_final": 0.02,
        "epsilon_inicial": 0.50,
        "epsilon_final": 0.02,
        "fraccion_exploracion": 0.50,
        "tipo_epsilon": "dos_fases",
        "recompensa": "tope",
    },
    "Monte Carlo": {
        "alpha": 0.08,
        "alpha_final": 0.02,
        "epsilon_inicial": 0.50,
        "epsilon_final": 0.02,
        "fraccion_exploracion": 0.50,
        "tipo_epsilon": "dos_fases",
        "recompensa": "tope_parado",
    },
}

# Parámetros de la recompensa "tope"
VEL_OBJETIVO = 0.30        # fracción de VELOCIDAD_MAXIMA a partir de la cual ya no se premia ir más rápido
PESO_VELOCIDAD = 0.30
PENALIZACION_PASO = 0.02
PENALIZACION_PARADO = 1.0  # solo en "tope_parado"
VEL_PARADO = 0.5           # |velocidad| por debajo de la cual se considera "parado"

# Estado auxiliar para medir progreso entre pasos sin tocar environment.py
_ULTIMA_POS = None
# Recompensa activa (la fija crear_agente_mushroom según el algoritmo)
_RECOMPENSA_ACTIVA = "base"


def _resolver_config_algoritmo(agente):
    metodo = getattr(agente, "_metodo_algoritmo", None)
    if metodo in CONFIG_ALGORITMOS:
        return CONFIG_ALGORITMOS[metodo]
    if isinstance(agente, SARSALambda):
        return CONFIG_ALGORITMOS["Monte Carlo"]
    if isinstance(agente, SARSA):
        return CONFIG_ALGORITMOS["SARSA"]
    return CONFIG_ALGORITMOS["Q-Learning"]


def _calcular_epsilon(cfg, progreso):
    eps_f = cfg["epsilon_final"]
    if cfg.get("tipo_epsilon") == "dos_fases":
        eps_0 = cfg.get("epsilon_inicial", EPSILON_INICIAL)
        frac = max(cfg.get("fraccion_exploracion", 0.5), 1e-6)
        return eps_f + (eps_0 - eps_f) * max(0.0, 1.0 - progreso / frac)
    return eps_f + (EPSILON_INICIAL - eps_f) * ((1.0 - progreso) ** cfg["exponente_epsilon"])


def _calcular_alpha(cfg, progreso):
    a0 = cfg["alpha"]
    a1 = cfg.get("alpha_final", a0)
    return a0 + (a1 - a0) * progreso


def _actualizar_epsilon(agente, epsilon):
    param = Parameter(value=float(epsilon))
    policy = getattr(agente, "policy", None)
    if policy is None:
        return
    if hasattr(policy, "set_epsilon") and callable(policy.set_epsilon):
        policy.set_epsilon(param)
    elif hasattr(policy, "_epsilon"):
        policy._epsilon = param


def _actualizar_alpha(agente, alpha):
    """Devuelve True si se pudo cambiar el learning rate del agente."""
    if hasattr(agente, "_alpha"):
        agente._alpha = Parameter(value=float(alpha))
        return True
    return False


# ==========================================
# RECOMPENSA
# ==========================================
def _recompensa_base(coche, modo_reinicio):
    """Recompensa original (la que usa Q-Learning)."""
    global _ULTIMA_POS

    x = float(getattr(coche, "x", 0.0))
    y = float(getattr(coche, "y", 0.0))
    vel = float(getattr(coche, "velocidad", 0.0))
    choque = bool(getattr(coche, "choque", False))
    ha_ganado = bool(getattr(coche, "ha_ganado", False))
    sensores = getattr(coche, "sensores", [])

    # Detectar inicio de episodio (coche cerca del inicio (100, 165) o reseteo)
    if _ULTIMA_POS is None or (abs(x - 100.0) < 5.0 and abs(y - 165.0) < 5.0 and vel < 1.0):
        _ULTIMA_POS = (x, y)

    prev_x, prev_y = _ULTIMA_POS
    desplazamiento = float(np.hypot(x - prev_x, y - prev_y))
    _ULTIMA_POS = (x, y)

    # Penalización leve por paso para fomentar rapidez
    recompensa = -0.03

    # Recompensa por moverse/avanzar sin pasarse de frenada
    vel_norm = float(np.clip(vel / max(VELOCIDAD_MAXIMA, 1e-6), -1.0, 1.0))
    recompensa += 0.04 * max(0.0, vel_norm) + 0.03 * min(desplazamiento, 15.0)

    # Penalización si algún sensor indica pared muy cercana
    if sensores is not None and len(sensores) > 0:
        min_sensor = float(np.min(sensores))
        if min_sensor < 22.0:
            recompensa -= 0.35
        elif min_sensor < 45.0:
            recompensa -= 0.12

    # Señal positiva si los sensores detectan la meta
    metas_detectadas = getattr(coche, "metas_detectadas", [])
    if metas_detectadas is not None and len(metas_detectadas) > 0 and any(metas_detectadas):
        recompensa += 0.40

    if ha_ganado:
        recompensa += 400.0
        _ULTIMA_POS = None
    elif choque:
        recompensa -= 130.0 if modo_reinicio else 30.0
        if modo_reinicio:
            _ULTIMA_POS = None

    return float(recompensa)


def _recompensa_tope(coche, modo_reinicio, penalizar_parado=False):
    """Recompensa con tope de velocidad (usada por SARSA y Monte Carlo).

    Con la física del entorno el radio de giro no depende de la velocidad, así que
    ir más rápido no ayuda a tomar las curvas y sí reduce las decisiones por tramo.
    Se premia avanzar solo hasta VEL_OBJETIVO; más allá no hay premio extra.
    Con penalizar_parado=True se castiga además estar (casi) parado.
    """
    vel = float(getattr(coche, "velocidad", 0.0))
    choque = bool(getattr(coche, "choque", False))
    ha_ganado = bool(getattr(coche, "ha_ganado", False))
    sensores = getattr(coche, "sensores", [])

    vel_norm = max(0.0, vel) / max(VELOCIDAD_MAXIMA, 1e-6)
    recompensa = -PENALIZACION_PASO + PESO_VELOCIDAD * min(vel_norm, VEL_OBJETIVO) / VEL_OBJETIVO

    # Penalización si algún sensor indica pared muy cercana
    if sensores is not None and len(sensores) > 0:
        min_sensor = float(np.min(sensores))
        if min_sensor < 22.0:
            recompensa -= 0.35
        elif min_sensor < 45.0:
            recompensa -= 0.12

    if penalizar_parado and abs(vel) < VEL_PARADO and not ha_ganado:
        recompensa -= PENALIZACION_PARADO

    if ha_ganado:
        recompensa += 400.0
    elif choque:
        recompensa -= 130.0 if modo_reinicio else 30.0

    return float(recompensa)


def funcion_recompensa(coche, modo_reinicio):
    if _RECOMPENSA_ACTIVA == "tope_parado":
        return _recompensa_tope(coche, modo_reinicio, penalizar_parado=True)
    if _RECOMPENSA_ACTIVA == "tope":
        return _recompensa_tope(coche, modo_reinicio)
    return _recompensa_base(coche, modo_reinicio)


# ==========================================
# LOGGER
# ==========================================
class LoggerEntrenamiento:
    def __init__(self, agente, log_file):
        self.agente = agente
        self.log_file = log_file

        self.pasos_totales = 0
        self.pasos_episodio = 0
        self.recompensa_episodio = 0.0
        self.numero_episodio = 0
        self.alpha_dinamico = False
        self.alpha_actual = None

        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write("\n--- Nuevo entrenamiento ---\n")

    def __call__(self, sample):
        estado, accion, recompensa, estado_siguiente, absorbing = sample[:5]

        self.pasos_totales += 1
        self.pasos_episodio += 1
        self.recompensa_episodio += float(recompensa)

        cfg = _resolver_config_algoritmo(self.agente)

        progreso = min(1.0, self.pasos_totales / max(NUMERO_STEPS, 1))
        epsilon = _calcular_epsilon(cfg, progreso)
        _actualizar_epsilon(self.agente, epsilon)

        # Alpha decreciente (solo si la config define alpha_final)
        if "alpha_final" in cfg:
            self.alpha_actual = _calcular_alpha(cfg, progreso)
            self.alpha_dinamico = _actualizar_alpha(self.agente, self.alpha_actual)

        if self.pasos_totales % FRECUENCIA_LOG_PASOS == 0:
            extra = ""
            if "alpha_final" in cfg:
                extra = f" | Alpha: {self.alpha_actual:.3f}{'' if self.alpha_dinamico else ' (NO aplicado)'}"
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(
                    f"Paso: {self.pasos_totales} | "
                    f"Epsilon: {epsilon:.3f} | "
                    f"Recompensa acumulada episodio: {self.recompensa_episodio:.2f}{extra}\n"
                )

        last = bool(sample[5]) if len(sample) > 5 else False
        fin_episodio = (
            bool(absorbing)
            or last
            or self.pasos_episodio >= MAX_PASOS_POR_EPISODIO
        )

        if fin_episodio:
            self.numero_episodio += 1
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(
                    f"Fin episodio {self.numero_episodio} | "
                    f"Pasos: {self.pasos_episodio} | "
                    f"Recompensa total: {self.recompensa_episodio:.2f}\n"
                )

            self.pasos_episodio = 0
            self.recompensa_episodio = 0.0


# ==========================================
# WRAPPERS DISCRETOS
# ==========================================
class DiscreteActionWrapper(gym.ActionWrapper):
    def __init__(self, env):
        super().__init__(env)

        giro_suave = 0.35
        giro_fuerte = 0.75
        self.acciones = [
            (0.8,  0.0),          # Acelerar recto
            (0.5, -giro_suave),   # Curva suave izquierda
            (0.5,  giro_suave),   # Curva suave derecha
            (0.2, -giro_fuerte),  # Curva cerrada izquierda
            (0.2,  giro_fuerte),  # Curva cerrada derecha
            (0.0, -giro_suave),   # Girar izquierda sin acelerar
            (0.0,  giro_suave),   # Girar derecha sin acelerar
            (-0.3, 0.0),          # Frenar / reducir velocidad
        ]
        self.action_space = gym.spaces.Discrete(len(self.acciones))

    def action(self, action):
        idx = int(np.asarray(action).reshape(-1)[0])
        a, g = self.acciones[idx]
        return np.array([a, g], dtype=np.float32)


class DiscreteObservationWrapper(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)

        # Cortes no lineales: más detalle cerca de obstáculos
        self.umbrales_sensor = np.array([25.0, 60.0, 120.0], dtype=np.float32)
        self.bins_sensores = len(self.umbrales_sensor) + 1  # 4 bins por rayo

        # Cortes de velocidad centrados en avance positivo
        self.umbrales_vel = np.array([1.0, 0.35 * VELOCIDAD_MAXIMA, 0.70 * VELOCIDAD_MAXIMA], dtype=np.float32)
        self.bins_velocidad = len(self.umbrales_vel) + 1  # 4 bins de velocidad

        numero_estados = (self.bins_sensores ** NUM_RAYOS) * self.bins_velocidad
        self.observation_space = gym.spaces.Discrete(numero_estados)

    def observation(self, obs):
        obs = np.asarray(obs, dtype=np.float32).reshape(-1)
        if obs.size < NUM_RAYOS + 1:
            raise ValueError(
                f"Se esperaban {NUM_RAYOS + 1} valores de observación y llegaron {obs.size}."
            )

        estado = 0
        for i in range(NUM_RAYOS):
            distancia = float(np.clip(obs[i], 0.0, DISTANCIA_MAX_SENSOR))
            bin_sensor = int(np.digitize(distancia, self.umbrales_sensor, right=False))
            estado = estado * self.bins_sensores + bin_sensor

        velocidad = float(np.clip(obs[NUM_RAYOS], -VELOCIDAD_MAXIMA, VELOCIDAD_MAXIMA))
        bin_velocidad = int(np.digitize(velocidad, self.umbrales_vel, right=False))
        estado = estado * self.bins_velocidad + bin_velocidad

        return int(estado)


# ==========================================
# CREACIÓN DE AGENTES
# ==========================================
def crear_agente_mushroom(familia, metodo, modelo, mdp):
    global _RECOMPENSA_ACTIVA, _ULTIMA_POS

    if familia != "Tabular" or metodo not in CONFIG_ALGORITMOS:
        return None

    cfg = CONFIG_ALGORITMOS[metodo]
    alpha = Parameter(value=cfg["alpha"])
    epsilon = Parameter(value=cfg.get("epsilon_inicial", EPSILON_INICIAL))
    policy = EpsGreedy(epsilon=epsilon)

    if metodo == "Q-Learning":
        agente = QLearning(mdp.info, policy, alpha)

    elif metodo == "SARSA":
        agente = SARSA(mdp.info, policy, alpha)

    elif metodo == "Monte Carlo":
        # SARSA(lambda) con lambda=1 utiliza el retorno completo del episodio
        # mediante trazas de elegibilidad (implementación online permitida).
        agente = SARSALambda(mdp.info, policy, alpha, 1.0)

    else:
        return None

    agente._metodo_algoritmo = metodo

    # Selecciona la recompensa asociada al algoritmo que se va a entrenar
    _RECOMPENSA_ACTIVA = cfg.get("recompensa", "base")
    _ULTIMA_POS = None
    return agente