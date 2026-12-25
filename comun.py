"""Funciones compartidas: localizar ffmpeg, revisar pistas, cortar clips y armar la página de votación."""
import json, os, re, shutil, subprocess

FF = os.environ.get("FFMPEG") or shutil.which("ffmpeg") or "ffmpeg"
FP = os.environ.get("FFPROBE") or shutil.which("ffprobe") or "ffprobe"
PAGINA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pagina", "index.html")


def lista_pistas(texto):
    """'2,3' (como las ve el usuario, desde 1) -> [1, 2] (desde 0, como las pide ffmpeg)."""
    return [int(t) - 1 for t in texto.split(",") if t.strip()]


def info(f):
    """Duración en segundos y número de pistas de audio."""
    out = subprocess.run([FP, "-v", "error", "-show_entries", "format=duration:stream=codec_type", "-of", "json", f],
                         capture_output=True, text=True, check=True).stdout
    d = json.loads(out)
    return float(d["format"]["duration"]), sum(s["codec_type"] == "audio" for s in d["streams"])


def pistas_con_sonido(f, omitir=()):
    """Pistas que no están mudas. `omitir` sirve cuando una pista ya viene incluida en otra (se oiría doble)."""
    dur, n = info(f)
    con = []
    for t in range(n):
        o = subprocess.run([FF, "-hide_banner", "-ss", "60" if dur > 120 else "0", "-t", "300", "-i", f, "-map", f"0:a:{t}",
                            "-af", "volumedetect", "-f", "null", "-"], capture_output=True, text=True, errors="replace").stderr
        m = re.search(r"max_volume: ([-\d.]+) dB", o)
        if m and float(m.group(1)) > -60 and t not in omitir: con.append(t)
    return con


def hms(t, sep=":"):
    return f"{t // 3600:02d}{sep}{t % 3600 // 60:02d}{sep}{t % 60:02d}"


def cortar(video, momentos, salida, mezcla):
    """Corta [(segundo, inicio, duración, extras)] con las pistas mezcladas en una. El video no se re-codifica."""
    base = re.sub(r"[^\w\- ]", "_", os.path.splitext(os.path.basename(video))[0])
    carpeta = os.path.join(salida, base)
    os.makedirs(carpeta, exist_ok=True)
    ins = "".join(f"[0:a:{t}]" for t in mezcla)
    filt = (f"{ins}amix=inputs={len(mezcla)}:normalize=0:duration=longest,alimiter=limit=0.95[a]"
            if len(mezcla) > 1 else f"{ins}anull[a]")
    clips = []
    for k, (seg, ini, dur, extras) in enumerate(momentos, 1):
        nombre = f"momento_{k:02d}_{hms(seg, '-')}.mp4"
        subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-y", "-ss", str(ini), "-t", str(dur), "-i", video,
                        "-filter_complex", filt, "-map", "0:v:0", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                        "-movflags", "+faststart", os.path.join(carpeta, nombre)], check=True)
        clips.append({"archivo": f"{base}/{nombre}", "segundo": seg, "minuto": hms(seg), **extras})
    return clips


def ficha(video, mezcla, clips):
    return {"origen": video, "nombre": os.path.basename(video), "minutos": round(info(video)[0] / 60),
            "gb": round(os.path.getsize(video) / 2**30, 2), "pistasConAudio": [t + 1 for t in mezcla], "clips": clips}


def escribir_pagina(datos, salida, ronda):
    """Guarda momentos.json y la página. Los datos van en un .js para que abra con doble clic, sin servidor.
    Cada ronda guarda sus votos aparte."""
    os.makedirs(salida, exist_ok=True)
    with open(os.path.join(salida, "momentos.json"), "w", encoding="utf-8") as fh:
        json.dump(datos, fh, ensure_ascii=False, indent=1)
    with open(os.path.join(salida, "momentos-datos.js"), "w", encoding="utf-8") as fh:
        fh.write(f"window.RONDA = {json.dumps(ronda)};\nwindow.MOMENTOS = {json.dumps(datos, ensure_ascii=False)};")
    shutil.copy(PAGINA, os.path.join(salida, "index.html"))
    print("Listo:", os.path.join(salida, "index.html"))
