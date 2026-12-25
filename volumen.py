"""Método rápido, sin IA: busca los segundos en que el volumen sube de golpe (gritos, carcajadas, acción).
   python volumen.py VIDEO [VIDEO...] --salida salida/volumen
"""
import argparse, re, subprocess
import numpy as np
from comun import FF, cortar, escribir_pagina, ficha, info, lista_pistas

LINEA = re.compile(r"t:\s*([\d.]+)\s+.*?M:\s*(-?[\d.]+|-inf)")


def volumen_por_segundo(f, pista, dur):
    """Volumen momentáneo (ventana de 0.4 s) cada 0.1 s -> máximo de cada segundo."""
    n = int(np.ceil(dur)) + 1
    seg = np.full(n, -120.0)
    p = subprocess.Popen([FF, "-hide_banner", "-nostats", "-i", f, "-map", f"0:a:{pista}", "-af", "ebur128=framelog=info",
                          "-f", "null", "-"], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, errors="replace")
    for linea in p.stderr:
        m = LINEA.search(linea)
        if not m: continue
        t, v = int(float(m[1])), -120.0 if m[2] == "-inf" else float(m[2])
        if t < n: seg[t] = max(seg[t], v)
    p.wait()
    return seg


def nivel_normal(x, w=60):
    """Mediana móvil de los segundos con sonido. El micrófono pasa mucho tiempo en silencio: si se comparara
    contra el silencio, cualquier palabra contaría como momento."""
    out = np.empty(len(x))
    for i in range(0, len(x), 5):
        s = x[max(0, i - w):i + w + 1]
        s = s[s > -60]
        out[i:i + 5] = max(np.median(s), -45) if len(s) >= 10 else -30
    return out


def suavizar(x):
    """Promedio de 3 segundos."""
    return np.array([x[max(0, i - 1):i + 2].mean() for i in range(len(x))])


def elegir_picos(puntos, maximo, umbral, separacion):
    """Los segundos con más subida, separados al menos por la duración de un clip y lejos de los bordes."""
    picos = []
    for i in np.argsort(-puntos, kind="stable"):
        if puntos[i] < umbral or len(picos) >= maximo: break
        if i < 5 or i > len(puntos) - 5: continue
        if all(abs(p - i) >= separacion for p in picos): picos.append(int(i))
    return sorted(picos)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--salida", default="salida/volumen")
    ap.add_argument("--umbral", type=float, default=11, help="dB por encima de lo normal que cuentan como momento")
    ap.add_argument("--antes", type=int, default=20)
    ap.add_argument("--despues", type=int, default=10)
    ap.add_argument("--por-minuto", type=float, default=0.35, help="máximo de clips por minuto de video")
    ap.add_argument("--omitir", type=lista_pistas, default=[], help="pistas que no van en la mezcla, p. ej. 2")
    a = ap.parse_args()

    datos = []
    for v in a.videos:
        dur, n = info(v)
        vol = {t: volumen_por_segundo(v, t, dur) for t in range(n)}
        vol = {t: x for t, x in vol.items() if (x > -119).any() and x[x > -119].mean() > -60}   # las mudas no cuentan
        if not vol:
            print(f"== {v}: sin audio útil"); continue
        # cuánto sube cada pista sobre su nivel normal; se toma la que más sube
        puntos = suavizar(np.maximum(0, np.max([x - nivel_normal(x) for x in vol.values()], axis=0)))
        maximo = max(1, round(dur / 60 * a.por_minuto))
        picos = elegir_picos(puntos, maximo, a.umbral, a.antes + a.despues)
        mezcla = [t for t in vol if t not in a.omitir]
        clips = cortar(v, [(p, max(0, p - a.antes), a.antes + a.despues, {"fuerza": round(float(puntos[p]), 1)}) for p in picos],
                       a.salida, mezcla)
        print(f"== {v}: {len(clips)} momentos (máximo {maximo}) en los segundos {picos}")
        datos.append(ficha(v, mezcla, clips))
    escribir_pagina(datos, a.salida, "volumen")


if __name__ == "__main__":
    main()
