import pygame
import sys

def mostrar_menu(pantalla, fuente_titulo, fuente_opciones, titulo, opciones):
    """
    Dibuja un menú desplazable (scroll) donde la opción seleccionada
    siempre permanece en el centro de la pantalla.
    """
    seleccion_actual = 0 
    centro_y = 300  # Coordenada Y donde SIEMPRE estará la opción seleccionada
    espaciado = 50  # Píxeles de separación vertical entre opciones
    
    while True:
        pantalla.fill((30, 30, 35))
        
        # Título
        txt_titulo = fuente_titulo.render(titulo, True, (255, 200, 0))
        pantalla.blit(txt_titulo, txt_titulo.get_rect(center=(pantalla.get_width()//2, 100)))
        
        # Dibujar opciones desplazables
        for i, opcion in enumerate(opciones):
            # La magia matemática: calcular la Y relativa al centro
            distancia = i - seleccion_actual
            y_offset = centro_y + (distancia * espaciado)
            
            # Solo dibujamos la opción si cae dentro de un margen visible (ej. entre Y=160 y Y=440)
            if 160 <= y_offset <= 440:
                if i == seleccion_actual:
                    texto = f"> {opcion} <"
                    color = (0, 255, 0) # Verde brillante para el centro
                else:
                    texto = f"  {opcion}  "
                    # Hacemos que las opciones alejadas se vean más oscuras (efecto de profundidad)
                    tono = max(50, 200 - abs(distancia) * 60)
                    color = (tono, tono, tono)
                    
                txt_opcion = fuente_opciones.render(texto, True, color)
                pantalla.blit(txt_opcion, txt_opcion.get_rect(center=(pantalla.get_width()//2, y_offset)))
                
        # Dibujar flechas indicadoras si hay opciones ocultas arriba o abajo
        if seleccion_actual > 0:
            txt_arr = fuente_opciones.render("/\\", True, (100, 100, 100))
            pantalla.blit(txt_arr, txt_arr.get_rect(center=(pantalla.get_width()//2, 140)))
        if seleccion_actual < len(opciones) - 1:
            txt_abj = fuente_opciones.render("\\/", True, (100, 100, 100))
            pantalla.blit(txt_abj, txt_abj.get_rect(center=(pantalla.get_width()//2, 460)))

        # Instrucciones
        instrucciones = fuente_opciones.render("[ENTER] Aceptar   [ESC] Volver", True, (100, 100, 100))
        pantalla.blit(instrucciones, instrucciones.get_rect(center=(pantalla.get_width()//2, 550)))
        
        pygame.display.flip()
        
        # Gestión de eventos (Solo flechas, Enter y Escape)
        for evento in pygame.event.get():
            if evento.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if evento.type == pygame.KEYDOWN:
                if evento.key == pygame.K_ESCAPE: 
                    return None
                if evento.key == pygame.K_UP: 
                    # Round robin: si subes en el primero, vas al último
                    seleccion_actual = (seleccion_actual - 1) % len(opciones)
                if evento.key == pygame.K_DOWN: 
                    # Round robin: si bajas en el último, vas al primero
                    seleccion_actual = (seleccion_actual + 1) % len(opciones)
                if evento.key == pygame.K_RETURN: 
                    return seleccion_actual + 1

def seleccionar_mapa(pantalla, fuente_titulo, fuente_opc, pistas):
    """Submenú unificado para elegir el circuito (<- ->) y el modo de colisión (^ v)."""
    idx = 0
    num_pistas = len(pistas)
    modo_reinicio = True # True = Reinicio a salida, False = Barrera de goma
    
    while True:
        pantalla.fill((30, 30, 35))
        
        # Título principal
        titulo = fuente_titulo.render("SELECCIONA MAPA Y MODO", True, (255, 200, 0))
        pantalla.blit(titulo, titulo.get_rect(center=(pantalla.get_width()//2, 50)))
        
        # Selector de Mapa (Eje X)
        sub_mapa = fuente_opc.render(f"<- Mapa {idx + 1} de {num_pistas} ->", True, (200, 200, 255))
        pantalla.blit(sub_mapa, sub_mapa.get_rect(center=(pantalla.get_width()//2, 100)))
        
        # Selector de Modo (Eje Y)
        if modo_reinicio:
            texto_modo = "Modo: REINICIAR AL CHOCAR"
            color_modo = (255, 100, 100) # Rojizo
        else:
            texto_modo = "Modo: BARRERA DE GOMA"
            color_modo = (100, 100, 255) # Azulado
            
        sub_modo = fuente_opc.render(f"^ {texto_modo} v", True, color_modo)
        pantalla.blit(sub_modo, sub_modo.get_rect(center=(pantalla.get_width()//2, 140)))
        
        # Miniatura del mapa
        miniatura = pygame.transform.scale(pistas[idx], (400, 300)) 
        rect_miniatura = miniatura.get_rect(center=(pantalla.get_width()//2, 330))
        pygame.draw.rect(pantalla, (255, 255, 255), rect_miniatura.inflate(10, 10), 3)
        pantalla.blit(miniatura, rect_miniatura)
        
        # Controles
        instrucciones = fuente_opc.render("[ENTER] Jugar   [ESC] Volver", True, (150, 150, 150))
        pantalla.blit(instrucciones, instrucciones.get_rect(center=(pantalla.get_width()//2, 530)))
        
        pygame.display.flip()
        
        for evento in pygame.event.get():
            if evento.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if evento.type == pygame.KEYDOWN:
                if evento.key == pygame.K_ESCAPE:
                    return None, None # Devolvemos None doble si cancela
                if evento.key == pygame.K_LEFT:
                    idx = (idx - 1) % num_pistas
                if evento.key == pygame.K_RIGHT:
                    idx = (idx + 1) % num_pistas
                if evento.key in (pygame.K_UP, pygame.K_DOWN):
                    modo_reinicio = not modo_reinicio # Alterna el interruptor
                if evento.key == pygame.K_RETURN:
                    return idx, modo_reinicio # Confirmamos y devolvemos la tupla
                
                
def pedir_entrada_numero(pantalla, fuente_titulo, fuente_opciones, titulo):
    """Menú interactivo para escribir números con el teclado."""
    input_str = ""
    while True:
        pantalla.fill((30, 30, 35))
        
        txt_tit = fuente_titulo.render(titulo, True, (255, 200, 0))
        pantalla.blit(txt_tit, txt_tit.get_rect(center=(pantalla.get_width()//2, 150)))
        
        # Cursor parpadeante
        cursor = "_" if pygame.time.get_ticks() % 1000 < 500 else " "
        txt_inp = fuente_titulo.render(input_str + cursor, True, (255, 255, 255))
        pantalla.blit(txt_inp, txt_inp.get_rect(center=(pantalla.get_width()//2, 300)))
        
        instrucciones = fuente_opciones.render("[ENTER] Aceptar   [ESC] Cancelar   [BACKSPACE] Borrar", True, (100, 100, 100))
        pantalla.blit(instrucciones, instrucciones.get_rect(center=(pantalla.get_width()//2, 550)))
        
        pygame.display.flip()
        
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                pygame.quit(); sys.exit()
            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE: return 0
                if ev.key == pygame.K_RETURN:
                    return int(input_str) if input_str.isdigit() else 0
                if ev.key == pygame.K_BACKSPACE:
                    input_str = input_str[:-1]
                elif ev.unicode.isdigit():
                    input_str += ev.unicode