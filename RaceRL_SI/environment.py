import pygame
import math
import numpy as np
import os
import gymnasium as gym
from gymnasium import spaces
import random
from numba import njit

from config import *
from alumno import *


# ==========================================
# MOTOR NUMBA C++ (Rayo Láser de Alto Rendimiento)
# ==========================================
@njit(fastmath=True, cache=False)
def calcular_rayos_numba(angulo_coche, centro_x, centro_y, matriz_pista, ancho, alto, dist_max, celda_meta, celda_valla, num_rayos):
    # Numba trabaja mejor con arrays estáticos de Numpy que con listas
    angulos_relativos = np.array(list(range(-90, 90+1, 180//(num_rayos-1))), dtype=np.float32)
    distancias = np.zeros(num_rayos, dtype=np.float32)
    metas_detectadas = np.zeros(num_rayos, dtype=np.int32)
    
    for i in range(num_rayos):
        rad = math.radians(angulo_coche + angulos_relativos[i])
        dist = 0.0
        cos_ang = math.cos(rad)
        sin_ang = math.sin(rad)
        toco_meta = 0
        
        while dist < dist_max:
            test_x = int(centro_x + cos_ang * dist)
            test_y = int(centro_y + sin_ang * dist)
            
            # 1. Fuera de pantalla
            if test_x < 0 or test_x >= ancho or test_y < 0 or test_y >= alto:
                break
                
            celda = matriz_pista[test_x, test_y]
            
            # 2. Toca meta
            if celda == celda_meta:
                toco_meta = 1
                dist = dist_max - 1
                break
                
            # 3. Toca valla
            if celda == celda_valla:
                break
                
            dist += 2.0
            
        if dist > dist_max:
            dist = dist_max
            
        distancias[i] = dist
        metas_detectadas[i] = toco_meta
        
    return distancias, metas_detectadas


class CocheRL:
    def __init__(self, x: float, y: float, ruta_imagen: str):
        self.x_inicial = x
        self.y_inicial = y
        self.x = x
        self.y = y
        self.prev_x = x
        self.prev_y = y
        
        try:
            self.imagen_original = pygame.image.load(ruta_imagen).convert_alpha()
        except:
            self.imagen_original = pygame.Surface((20, 20)) 
            self.imagen_original.fill(COLOR_COCHE1)
            
        self.imagen_actual = self.imagen_original
        self.rect = self.imagen_original.get_rect(topleft=(x, y))
        
        self.velocidad = 0.0
        self.angulo = 0.0
        self.choque = False
        self.ha_ganado = False
        self.sensores = [DISTANCIA_MAX_SENSOR] * NUM_RAYOS
        self.metas_detectadas = [0] * NUM_RAYOS

    def aplicar_accion(self, accion: tuple):
        if self.ha_ganado: return
        accel_norm, steer_norm = accion
        accel_norm = max(-1.0, min(1.0, accel_norm))
        steer_norm = max(-1.0, min(1.0, steer_norm))

        self.velocidad += accel_norm * ACELERACION
        if self.velocidad > VELOCIDAD_MAXIMA: self.velocidad = VELOCIDAD_MAXIMA
        elif self.velocidad < -VELOCIDAD_MAXIMA: self.velocidad = -VELOCIDAD_MAXIMA

        if abs(self.velocidad) > 0.5: 
            self.angulo += steer_norm * VELOCIDAD_ROTACION * self.velocidad

        if abs(accel_norm) < 0.05:
            if self.velocidad > 0: 
                self.velocidad -= FRICCION
                if self.velocidad < 0: self.velocidad = 0.0
            elif self.velocidad < 0: 
                self.velocidad += FRICCION
                if self.velocidad > 0: self.velocidad = 0.0

    def actualizar_fisica(self):
        self.prev_x = self.x
        self.prev_y = self.y
        rad = math.radians(self.angulo)
        self.x += math.cos(rad) * self.velocidad
        self.y += math.sin(rad) * self.velocidad
        self.rect.topleft = (round(self.x), round(self.y))
        self.imagen_actual = pygame.transform.rotate(self.imagen_original, -self.angulo)
    
    def leer_sensores(self, matriz_pista: np.ndarray, ancho: int, alto: int, dist_max=DISTANCIA_MAX_SENSOR, devolver_meta=False):
        centro_x, centro_y = self.rect.center
        
        # Llamamos al motor Numba pasándole puras variables primitivas y Numpy Arrays
        distancias_np, metas_np = calcular_rayos_numba(
            float(self.angulo), float(centro_x), float(centro_y), 
            matriz_pista, int(ancho), int(alto), float(dist_max), 
            int(CELDA_META), int(CELDA_VALLA), int(NUM_RAYOS)
        )
        
        # Convertimos los arrays rápidos de Numba de vuelta a listas de Python estándar
        self.sensores = distancias_np.tolist()
        self.metas_detectadas = metas_np.tolist()
        
        if devolver_meta:
            return self.sensores, self.metas_detectadas
            
        return self.sensores

    def comprobar_estado(self, matriz_pista: np.ndarray, ancho: int, alto: int, modo_reinicio: bool):
        cx, cy = self.rect.center
        
        # Considerar fuera de los bordes como un choque con valla
        if not (0 <= cx < ancho and 0 <= cy < alto):
            self.gestionar_choque(modo_reinicio)
            return

        celda = matriz_pista[cx, cy]
        
        if celda == CELDA_VALLA:
            self.gestionar_choque(modo_reinicio)
        elif celda == CELDA_META:
            self.ha_ganado = True
        else:
            self.choque = False

    def gestionar_choque(self, modo_reinicio: bool):
        self.choque = True
        self.velocidad = 0.0
        
        if modo_reinicio:
            self.x = self.x_inicial
            self.y = self.y_inicial
            self.angulo = 0.0 
        else:
            # Modo barrera: rebotamos a la posición anterior para no atravesar
            self.x = self.prev_x
            self.y = self.prev_y
            
        self.rect.topleft = (round(self.x), round(self.y))


class EntornoCarrerasRL(gym.Env):

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, pistas_globales, indice_pista_inicial=0, modo_reinicio=True, renderizar=False, **kwargs):
        super().__init__()
        self.renderizar = renderizar
        self.modo_reinicio = modo_reinicio
        
        # Parámetros para la visión por cámara
        self.tam_camara = 84
        self.campo_vision = 210
        self.diag_camara = int(self.campo_vision * 2.5) # int(math.ceil(math.sqrt(2) * self.campo_vision)) + 10
        
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        
        limite_inferior = np.array([0.0]*NUM_RAYOS + [-VELOCIDAD_MAXIMA], dtype=np.float32)
        limite_superior = np.array([float(DISTANCIA_MAX_SENSOR)]*NUM_RAYOS + [VELOCIDAD_MAXIMA], dtype=np.float32)
        self.observation_space = spaces.Box(low=limite_inferior, high=limite_superior, dtype=np.float32)
        
        if self.renderizar:
            pygame.init()
            pygame.font.init() 
            self.fuente = pygame.font.SysFont("Consolas", 18, bold=True)
            
        self.pistas_base = pistas_globales
        self.indice_pista_actual = indice_pista_inicial
        
        self.cargar_mapa_actual()
            
        if self.renderizar:
            self.pantalla = pygame.display.set_mode((self.ancho, self.alto))
            pygame.display.set_caption("Entorno RL")
            self.reloj = pygame.time.Clock()
        else:
            self.pantalla = pygame.Surface((self.ancho, self.alto))

        self.coche = None
        self.pasos_actuales = 0
        self.max_pasos_por_episodio = MAX_PASOS_POR_EPISODIO 

    def procesar_mapa(self, imagen_pista):
        array3d = pygame.surfarray.array3d(imagen_pista)
        ancho, alto = array3d.shape[0], array3d.shape[1]
        
        matriz_2d = np.zeros((ancho, alto), dtype=np.uint8)
        
        mask_valla = np.all(array3d == COLOR_IMG_VALLA, axis=-1)
        mask_meta = np.all(array3d == COLOR_IMG_META, axis=-1)
        
        matriz_2d[mask_valla] = CELDA_VALLA
        matriz_2d[mask_meta] = CELDA_META
        
        surf_arr = np.zeros((ancho, alto, 3), dtype=np.uint8)
        surf_arr[:] = COLOR_VIS_CARRIL
        surf_arr[mask_meta] = COLOR_VIS_META
        surf_arr[mask_valla] = COLOR_VIS_VALLA_REINICIO if self.modo_reinicio else COLOR_VIS_VALLA_BARRERA
        
        superficie_visual = pygame.Surface((ancho, alto))
        pygame.surfarray.blit_array(superficie_visual, surf_arr)
        
        return matriz_2d, superficie_visual, ancho, alto

    def cargar_mapa_actual(self):
        imagen = self.pistas_base[self.indice_pista_actual]
        self.pista_matriz, self.pista_visual, self.ancho, self.alto = self.procesar_mapa(imagen)

    def siguiente_pista(self):
        self.indice_pista_actual = (self.indice_pista_actual + 1) % len(self.pistas_base)
        self.cargar_mapa_actual()
        if self.renderizar:
            self.pantalla = pygame.display.set_mode((self.ancho, self.alto))

    def _obtener_estado_actual(self):
        observacion = self.coche.leer_sensores(self.pista_matriz, self.ancho, self.alto)
        return np.array(observacion + [self.coche.velocidad], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.coche = CocheRL(POS_X_INICIAL, POS_Y_INICIAL, os.path.join(IMAGES_DIR, "car_1.png"))
        self.pasos_actuales = 0
        
        coche_arriba = pygame.transform.rotate(self.coche.imagen_original, 90)
        
        factor_escala = self.tam_camara / self.campo_vision
        nuevo_w = max(1, int(coche_arriba.get_width() * factor_escala))
        nuevo_h = max(1, int(coche_arriba.get_height() * factor_escala))
        
        # --- SOLUCIÓN COCHE INVISIBLE ---
        if nuevo_w <= 2 or nuevo_h <= 2:
            # Si es diminuto, creamos un bloque sólido azul
            self.img_coche_ia = pygame.Surface((max(1, nuevo_w), max(1, nuevo_h)))
            self.img_coche_ia.fill((0, 0, 255))
        else:
            self.img_coche_ia = pygame.transform.scale(coche_arriba, (nuevo_w, nuevo_h))
        # --------------------------------

        return self._obtener_estado_actual(), {}

    def step(self, accion):
    
        if isinstance(accion, np.ndarray): accion = tuple(accion.tolist())
            
        self.pasos_actuales += 1

        frame_skip = FRAME_SKIP if not self.renderizar else 1

        for _ in range(frame_skip):
            self.coche.aplicar_accion(accion)
            self.coche.actualizar_fisica()
            self.coche.comprobar_estado(self.pista_matriz, self.ancho, self.alto, self.modo_reinicio)
        
        estado = self._obtener_estado_actual()

        terminated = False
        truncated = False

        if self.coche.ha_ganado:
            terminated = True
        elif self.coche.choque and self.modo_reinicio:
            terminated = True 
        elif self.pasos_actuales >= self.max_pasos_por_episodio:
            truncated = True 

        recompensa = funcion_recompensa(self.coche, self.modo_reinicio)

        info = {"pasos": self.pasos_actuales}
        return estado, recompensa, terminated, truncated, info

    def dibujar_lasers(self, distancias, metas=None, color_valla=COLOR_LASER_VALLA, color_meta=COLOR_LASER_META, alpha=255):
        """Dibuja los láseres desde el coche, con círculos de impacto y transparencias."""
        cx, cy = self.coche.rect.center
        angulos = list(range(-90, 90+1, 180//(NUM_RAYOS-1)))
        
        # Si hay transparencia, necesitamos un lienzo temporal
        if alpha < 255:
            lienzo = pygame.Surface((self.ancho, self.alto), pygame.SRCALPHA)
            color_valla = (*color_valla, alpha)
            color_meta = (*color_meta, alpha)
            destino = lienzo
        else:
            destino = self.pantalla
            
        for i, ang in enumerate(angulos):
            rad = math.radians(self.coche.angulo + ang)
            dist = max(0, distancias[i]) # Evita distancias negativas
            ve_meta = metas[i] if metas else 0
            
            color_sensor = color_meta if ve_meta == 1 else color_valla
            
            fin_x = cx + math.cos(rad) * dist
            fin_y = cy + math.sin(rad) * dist
            
            # Línea y punto de impacto
            pygame.draw.line(destino, color_sensor, (cx, cy), (fin_x, fin_y), 2)
            pygame.draw.circle(destino, color_sensor, (int(fin_x), int(fin_y)), 5)
            
        if alpha < 255:
            self.pantalla.blit(lienzo, (0, 0))

    def render(self, textos_info=None, mostrar_sensores=False, marcador=None):
        if not self.renderizar: return
        
        self.pantalla.blit(self.pista_visual, (0, 0))
        self.pantalla.blit(self.coche.imagen_actual, self.coche.rect)
        
        # Pintado limpio de sensores usando la nueva función
        if mostrar_sensores:
            self.dibujar_lasers(self.coche.sensores, self.coche.metas_detectadas)

        # Interfaz de textos en la izquierda
        if textos_info:
            y_offset = 10
            for texto in textos_info:
                sup_txt = self.fuente.render(texto, True, (255, 255, 0))
                fondo = pygame.Surface((sup_txt.get_width() + 10, sup_txt.get_height() + 4))
                fondo.fill((0, 0, 0)); fondo.set_alpha(180) 
                self.pantalla.blit(fondo, (10, y_offset - 2))
                self.pantalla.blit(sup_txt, (15, y_offset))
                y_offset += 25

        # --- NUEVO: MARCADOR ARCADE ---
        if marcador is not None:
            fuente_marcador = pygame.font.SysFont("Consolas", 28, bold=True)
            txt_score = fuente_marcador.render(marcador, True, (255, 215, 0))
            rect_score = txt_score.get_rect(topright=(self.ancho - 20, 20))
            fondo_marcador = pygame.Surface((rect_score.width + 20, rect_score.height + 10))
            fondo_marcador.set_alpha(180)
            fondo_marcador.fill((0, 0, 0))
            self.pantalla.blit(fondo_marcador, (rect_score.x - 10, rect_score.y - 5))
            self.pantalla.blit(txt_score, rect_score)

        pygame.display.flip()
        self.reloj.tick(FPS)

    def close(self): 
        pass
    