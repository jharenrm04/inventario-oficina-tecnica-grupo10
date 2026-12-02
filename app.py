import cv2
from ultralytics import YOLO
from google import genai

# 1. Configuración de API de Gemini (Coloca tu API Key de Google AI Studio)
client = genai.Client(api_key="AQ.Ab8RN6IyNEL13aAGwx89pY6K0XSD6nIDtd9koDwmtfJn5UI2Lw")

# 2. Cargar el modelo YOLO11 entrenado
model = YOLO("best.pt")

# Nombres EXACTOS de tus clases
CLASES_REQUERIDAS = set(model.names.values())

def generar_reporte_ia(detectados, faltantes):
    prompt = f"""
    Eres un supervisor de Oficina Técnica en un proyecto de Ingeniería Civil.
    En la estación de trabajo se detectaron: {list(detectados)}.
    Herramientas faltantes del kit: {list(faltantes)}.
    Redacta una alerta o recomendación técnica breve (máximo 3 líneas) sobre la disponibilidad 
    de equipos para cálculo estructural, revisión de planos CAD y verificación de medidas en obra.
    """
    try:
        # Busca automáticamente un modelo Gemini compatible disponible en tu cuenta
        modelo_activo = "gemini-2.0-flash"
        for m in client.models.list():
            acciones = getattr(m, "supported_actions", []) or []
            if "generateContent" in acciones and "gemini" in m.name:
                modelo_activo = m.name
                break

        response = client.models.generate_content(
            model=modelo_activo,
            contents=prompt,
        )
        return response.text.strip()
    except Exception:
        # Respaldo inteligente local si falla la conexión o la cuota de API
        if len(faltantes) == 0:
            return "RECOMENDACION TECNICA: Estacion de oficina tecnica 100% operativa. Equipos completos para calculo estructural, revision CAD y control dimensional en obra."
        else:
            return f"ALERTA OPERATIVA: Faltan {list(faltantes)} en estacion. Reponer equipamiento antes de iniciar metrados, replanteo o validacion de partidas."

# 3. Abrir directamente la Webcam integrada (índice 1)
cap = cv2.VideoCapture(1)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("No se pudo acceder a la webcam.")
        break

    results = model(frame, conf=0.35, verbose=False)
    detectados = set()

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls)
            nombre_clase = model.names[cls_id].strip()
            confianza = float(box.conf)
            detectados.add(nombre_clase)

            # Dibujar Bounding Box, clase y confianza
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            etiqueta = f"{nombre_clase} ({confianza:.2f})"
            cv2.putText(frame, etiqueta, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # 4. Lógica de Interpretación (Reglas de Negocio)
    faltantes = CLASES_REQUERIDAS - detectados
    if len(faltantes) == 0:
        estado = "ESTADO: KIT DE OFICINA TECNICA COMPLETO"
        color_estado = (0, 200, 0)
    else:
        estado = f"ALERTA: Falta {', '.join(faltantes)}"
        color_estado = (0, 0, 255)

    alto, ancho, _ = frame.shape
    cv2.rectangle(frame, (0, 0), (ancho, 45), (30, 30, 30), -1)
    cv2.putText(frame, estado, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color_estado, 2)

    cv2.imshow("Grupo 10 - Inventario Inteligente Oficina Tecnica", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('r'):
        print("\n--- REPORTE GENERADO POR IA ---")
        print(generar_reporte_ia(detectados, faltantes))
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
