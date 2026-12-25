"""Demo sin GPU ni grabaciones reales: crea un video inventado con 3 pistas de audio y corre el proyecto completo.
El análisis de IA (transcripción, risas y notas) también es inventado; lo demás es el código real.
   python demo.py
"""
import json, os, subprocess, sys
import numpy as np
from comun import FF

SALIDA = "salida/demo"
DUR = 480
# segundo: (nota inventada, lo que "dicen")
MOMENTOS = {70: (8.1, "¡No puede ser, se cayó del puente! jajaja"), 190: (6.9, "¡Corre, corre, corre! jajaja, ya valió"),
            300: (2.2, "¡Cuidado a la izquierda!"), 400: (7.6, "¿Quién dejó la puerta abierta? jajaja")}


def crear_video(f):
    """Juego, amigos y micrófono son ruido suave; en cada momento suben de golpe durante 3 segundos."""
    golpes = "+".join(f"between(t,{s},{s + 3})" for s in MOMENTOS)
    ent = ["-f", "lavfi", "-i", f"testsrc2=s=640x360:r=12:d={DUR}"]
    for semilla, base in ((1, .02), (2, .01), (3, .01)):
        ent += ["-f", "lavfi", "-i", f"anoisesrc=d={DUR}:c=pink:s={semilla}:a=1,volume='{base}+0.4*min(1,{golpes})':eval=frame"]
    subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-y", *ent, "-map", "0:v", "-map", "1:a", "-map", "2:a", "-map", "3:a",
                    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "35", "-g", "12", "-pix_fmt", "yuv420p", "-c:a", "aac", f], check=True)


def crear_ia(f, video):
    risa, grito, segs = np.full(DUR, .02), np.full(DUR, .03), []
    for s, (nota, texto) in MOMENTOS.items():
        if "jaja" in texto: risa[s:s + 4] = .8
        grito[s:s + 3] = .6
        segs.append({"ini": s, "fin": s + 4, "texto": texto})
    llm = [{"ini": t, "nota": next((n for s, (n, _) in MOMENTOS.items() if t <= s < t + 30), 0.5)} for t in range(0, DUR - 29, 10)]
    with open(f, "w", encoding="utf-8") as fh:
        json.dump({"origen": os.path.abspath(video), "voces": [2, 3], "risa": risa.tolist(), "grito": grito.tolist(),
                   "segmentos": segs, "llm": llm}, fh, ensure_ascii=False)


def main():
    aqui = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(f"{SALIDA}/ia", exist_ok=True)
    video = f"{SALIDA}/partida_demo.mp4"
    print("1. Video inventado"); crear_video(video); crear_ia(f"{SALIDA}/ia/partida_demo.ia.json", video)
    with open(f"{SALIDA}/votos.json", "w") as fh:
        json.dump({"partida_demo.mp4": {"buenos": [1, 2, 4], "malos": [3]}}, fh)
    correr = lambda *c: subprocess.run([sys.executable, os.path.join(aqui, c[0]), *c[1:]], check=True)
    print("2. Por volumen", flush=True); correr("volumen.py", video, "--salida", f"{SALIDA}/volumen", "--por-minuto", "0.5")
    print("3. Con las notas de la IA", flush=True); correr("elegir.py", "--ia", f"{SALIDA}/ia", "--salida", f"{SALIDA}/clips", "--por-minuto", "0.5")
    print("4. Señales contra votos", flush=True)
    correr("evaluar.py", "--momentos", f"{SALIDA}/volumen/momentos.json", "--ia", f"{SALIDA}/ia", "--votos", f"{SALIDA}/votos.json")


if __name__ == "__main__":
    main()
