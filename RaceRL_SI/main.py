import pygame
import sys
import os
import math
import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from gymnasium.envs.registration import register
import traceback

from config import * 
from environment import EntornoCarrerasRL, DiscreteActionWrapper, DiscreteObservationWrapper
from utils import cargar_todas_las_pistas, obtener_nombre_log, registrar_log
from ui import mostrar_menu, seleccionar_mapa, pedir_entrada_numero

# MushroomRL Imports
from mushroom_rl.rl_utils.parameters import Parameter
from mushroom_rl.environments.gymnasium_env import Gymnasium
from mushroom_rl.core import Core, MushroomObject

from alumno import *

# ==========================================
# MENÚS
# ==========================================
MENU_AGENTES = {
    "Tabular": {
        "métodos": METODOS_IMPLEMENTADOS,
        "modelos": [] 
    }
}

os.environ['SDL_VIDEO_WINDOW_POS'] = "0,30"
torch.set_num_threads(1)

register(
    id='EntornoCarreras-v0',
    entry_point='environment:EntornoCarrerasRL',
)

def gestion_eventos(env, salir, estado, recompensa_total, vista_ia, mostrar_sensores):
    for evento in pygame.event.get():
        if evento.type == pygame.QUIT: env.close(); sys.exit()
        if evento.type == pygame.KEYDOWN:
            if evento.key == pygame.K_ESCAPE: 
                salir = True
            if evento.key == pygame.K_RETURN:
                env.env.env.siguiente_pista()
                estado = env.reset()[0]
                recompensa_total = 0.0
            if evento.key == pygame.K_m:      
                vista_ia = not vista_ia
            if evento.key == pygame.K_n:
                mostrar_sensores = not mostrar_sensores
    return salir, estado, recompensa_total, vista_ia, mostrar_sensores


# ==========================================
# SUBPROGRAMAS DE LOS MODOS DE JUEGO
# ==========================================
def modo_jugar_solo(pistas_cargadas, mapa_idx, modo_reinicio):
    gym_env = EntornoCarrerasRL(pistas_globales=pistas_cargadas, indice_pista_inicial=mapa_idx, modo_reinicio=modo_reinicio, renderizar=True)
    estado, _ = gym_env.reset()
    
    salir = False
    vista_ia = False 
    mostrar_sensores = True 
    recompensa_total = 0.0
    
    while True:
        # Lógica HUMANA extraída de AgenteHumano
        teclas = pygame.key.get_pressed()
        accel = 1.0 if (teclas[pygame.K_UP] or teclas[pygame.K_w]) else -1.0 if (teclas[pygame.K_DOWN] or teclas[pygame.K_s]) else 0.0
        steer = -1.0 if (teclas[pygame.K_LEFT] or teclas[pygame.K_a]) else 1.0 if (teclas[pygame.K_RIGHT] or teclas[pygame.K_d]) else 0.0
        accion_continua = np.array([accel, steer], dtype=np.float32)

        for evento in pygame.event.get():
            if evento.type == pygame.QUIT: gym_env.close(); sys.exit()
            if evento.type == pygame.KEYDOWN:
                if evento.key == pygame.K_ESCAPE: salir = True
                if evento.key == pygame.K_RETURN:
                    gym_env.siguiente_pista()
                    estado, _ = gym_env.reset()
                    recompensa_total = 0.0
                if evento.key == pygame.K_m: vista_ia = not vista_ia
                if evento.key == pygame.K_n: mostrar_sensores = not mostrar_sensores

        if salir: break 
        
        siguiente_estado, recompensa, terminated, truncated, _ = gym_env.step(accion_continua)
        recompensa_total += recompensa
        
        if terminated or truncated: 
            estado, _ = gym_env.reset()
            recompensa_total = 0.0
        else:
            estado = siguiente_estado
        
        texto_marcador = f"SCORE: {recompensa_total:7.1f}"
        gym_env.render(
            textos_info=[
                "MODO ARCADE", 
                "Flechas: Conducir",
                "[N]: Láseres", 
                "[ENTER]: Cambiar Pista", 
                "[ESC]: Salir"
            ], 
            mostrar_sensores=mostrar_sensores,
            marcador=texto_marcador
        )
        
    gym_env.close()

def modo_evaluar_agente(agente, nombre_agente, pistas_cargadas, mapa_idx, modo_reinicio):
    gym_env = EntornoCarrerasRL(pistas_globales=pistas_cargadas, indice_pista_inicial=mapa_idx, modo_reinicio=modo_reinicio, renderizar=True)
    env = DiscreteObservationWrapper(DiscreteActionWrapper(gym_env))

    if hasattr(agente, 'policy') and hasattr(agente.policy, 'set_epsilon'):
        agente.policy.set_epsilon(Parameter(0.05))
    
    estado, _ = env.reset()
    salir = False
    vista_ia = False
    mostrar_sensores = True
    recompensa_total = 0.0
    
    while True:
        salir, estado, recompensa_total, vista_ia, mostrar_sensores = gestion_eventos(env, salir, estado, recompensa_total, vista_ia, mostrar_sensores)

        if salir: break
        
        # 1. El agente piensa UNA vez
        accion_continua = agente.draw_action(np.array([estado]))[0]
        
        # 2. El entorno ejecuta la física        
        siguiente_estado, r, terminated, truncated, _ = env.step(accion_continua)
        recompensa_total += r
        
        # Delegamos el dibujo a la nueva función maestra del entorno
        texto_marcador = f"SCORE: {recompensa_total:7.1f}"
        gym_env.render(
            textos_info=[
                f"EVALUANDO: {nombre_agente}", 
                "IA al mando", 
                "[N]: Láseres", 
                "[ENTER]: Cambiar Pista", 
                "[ESC]: Salir"
            ],
            mostrar_sensores=mostrar_sensores,
            marcador=texto_marcador
        )
        
        if terminated or truncated: 
            break
                
        # 3. Lógica de Arcade infinito
        if terminated or truncated:
            estado, _ = env.reset()
            recompensa_total = 0.0
        else:
            estado = siguiente_estado
        
    env.close()

def modo_entrenar_agente(agente, mdp, ruta_modelo, nombre_agente, ruta_log, render_inicial=True):
    logger = LoggerEntrenamiento(agente, ruta_log)
    core = Core(agente, mdp, callback_step=logger)
    
    registrar_log(ruta_log, f"\n{'='*60}")
    registrar_log(ruta_log, f"[*] INICIANDO ENTRENAMIENTO (MushroomRL Core): {nombre_agente}")
    
    # Entrenamiento por defecto de MushroomRL
    core.learn(n_steps=NUMERO_STEPS, n_steps_per_fit=1, render=False)
    
    # Guardar modelo
    agente.save(ruta_modelo)
    registrar_log(ruta_log, f"[*] Entrenamiento finalizado y modelo guardado en {ruta_modelo}")


# ==========================================
# PUNTO DE ENTRADA PRINCIPAL
# ==========================================
if __name__ == "__main__":
    pygame.init()
    pygame.font.init()
    
    pantalla_menu = pygame.display.set_mode((800, 600))
    pygame.display.set_caption("MyRace RL (MushroomRL Powered)")
    
    fuente_titulo = pygame.font.SysFont("Consolas", 40, bold=True)
    fuente_opc = pygame.font.SysFont("Consolas", 24)

    programIcon = pygame.image.load(os.path.join(IMAGES_DIR, "car_1.png"))
    pygame.display.set_icon(programIcon)
    
    pistas_cargadas = cargar_todas_las_pistas()
    opc_princ = ["Jugar solo (Humano)", "Evaluar un agente", "Entrenar nuevo agente", "Salir"]

    while True:
        pantalla_menu = pygame.display.set_mode((800, 600)) 
        modo = mostrar_menu(pantalla_menu, fuente_titulo, fuente_opc, "MENÚ PRINCIPAL", opc_princ)
        
        if modo == len(opc_princ) or modo is None: break
            
        if modo == 1:
            mapa_idx, modo_reinicio = seleccionar_mapa(pantalla_menu, fuente_titulo, fuente_opc, pistas_cargadas)
            if mapa_idx is not None: modo_jugar_solo(pistas_cargadas, mapa_idx, modo_reinicio)
            continue

        lista_familias = list(MENU_AGENTES.keys())
        opc_familias = lista_familias + ["Volver"]
        
        elec_fam = mostrar_menu(pantalla_menu, fuente_titulo, fuente_opc, "FAMILIA DE ALGORITMOS", opc_familias)
        if elec_fam is None or elec_fam == len(opc_familias): continue
        
        familia_elegida = lista_familias[elec_fam - 1]
        
        lista_metodos = MENU_AGENTES[familia_elegida]["métodos"]
        opc_metodos = lista_metodos + ["Volver"]
        elec_met = mostrar_menu(pantalla_menu, fuente_titulo, fuente_opc, f"MÉTODOS: {familia_elegida.upper()}", opc_metodos)
        if elec_met is None or elec_met == len(opc_metodos): continue
        metodo_elegido = lista_metodos[elec_met - 1]
        
        modelo_elegido = None
        
        if MENU_AGENTES[familia_elegida]["modelos"]:
            lista_modelos = MENU_AGENTES[familia_elegida]["modelos"]
            opc_modelos = lista_modelos + ["Volver"]
            elec_mod = mostrar_menu(pantalla_menu, fuente_titulo, fuente_opc, f"MODELO NEURONAL PARA {metodo_elegido}", opc_modelos)
            if elec_mod is None or elec_mod == len(opc_modelos): continue
            
            modelo_elegido = lista_modelos[elec_mod - 1]
                
        mapa_idx, modo_reinicio = seleccionar_mapa(pantalla_menu, fuente_titulo, fuente_opc, pistas_cargadas)
        if mapa_idx is None: continue
        
        # --- INSTANCIACIÓN MUSHROOM RL ---
        env_args = dict(
            pistas_globales=pistas_cargadas,
            indice_pista_inicial=mapa_idx,
            modo_reinicio=modo_reinicio,
            renderizar=True
        )
        
        wrappers = []
        if familia_elegida == "Tabular":
            wrappers = [(DiscreteActionWrapper, {}), (DiscreteObservationWrapper, {})]
        elif familia_elegida == "Aproximación":
            wrappers = [(DiscreteActionWrapper, {})]
            
        mdp = Gymnasium('EntornoCarreras-v0', horizon=MAX_PASOS_POR_EPISODIO, gamma=0.99, wrappers=wrappers, **env_args)
        
        nombre_agente = f"{metodo_elegido} ({familia_elegida}, {'Reinicio' if modo_reinicio else 'Goma' })"
        archivo_modelo = f"msh_{metodo_elegido.replace(' ','').lower()}_{familia_elegida[:3].lower()}_{'reinicio' if modo_reinicio else 'goma'}"
        if modelo_elegido:
            nombre_agente += f" - {modelo_elegido})"
            archivo_modelo += f"_{modelo_elegido.lower()}.msh"
        else:
            nombre_agente += ")"
            archivo_modelo += ".msh"
            
        ruta_completa = os.path.join(MODELS_DIR, archivo_modelo)
        
        if modo == 2:
            try:
                agente = MushroomObject.load(ruta_completa)
                modo_evaluar_agente(agente, nombre_agente, pistas_cargadas, mapa_idx, modo_reinicio)
            except Exception as e:
                print(f"[!] Error al cargar agente MushroomRL: {e}")
                traceback.print_exc()
        elif modo == 3:
            agente = crear_agente_mushroom(familia_elegida, metodo_elegido, modelo_elegido, mdp)
            if agente is None:
                print("[!] Error instanciando el agente MushroomRL.")
                continue
                
            ruta_log = obtener_nombre_log()
            modo_entrenar_agente(agente, mdp, ruta_completa, nombre_agente, ruta_log)

    pygame.quit()