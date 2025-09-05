import cv2
from tkinter import Tk
from tkinter.filedialog import askopenfilename

# Abrir un diálogo para seleccionar el archivo de video
Tk().withdraw()  # Oculta la ventana principal de Tkinter
video_path = askopenfilename(
    title="Selecciona un archivo de video",
    filetypes=[("Video files", "*.mp4 *.avi *.mov")]
)

if not video_path:
    print("No se seleccionó ningún archivo.")
    exit()

# Abrir el video
cap = cv2.VideoCapture(video_path)

# Crear el objeto para detectar movimiento (fondo dinámico)
fgbg = cv2.createBackgroundSubtractorMOG2()

while True:
    ret, frame = cap.read()
    if not ret:
        break  # Termina cuando el video se acaba

    # Aplicar el sustractor de fondo
    fgmask = fgbg.apply(frame)

    # Encontrar contornos de las zonas en movimiento
    contours, _ = cv2.findContours(fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        # Ignorar pequeños movimientos (ruido)
        if cv2.contourArea(cnt) < 500:
            continue

        # Obtener rectángulo que encierra el objeto en movimiento
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # Convertir la máscara a BGR para combinarla con el frame
    mask_color = cv2.cvtColor(fgmask, cv2.COLOR_GRAY2BGR)
    combined = cv2.addWeighted(frame, 0.7, mask_color, 0.3, 0)

    # Mostrar el video combinado en una sola ventana
    cv2.imshow("Video con movimiento", combined)

    # Salir con la tecla 'q'
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
