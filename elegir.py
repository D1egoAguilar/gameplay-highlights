"""Elige los mejores tramos según la nota del modelo de lenguaje (+ un poco el detector de gritos) y corta los clips.
   python elegir.py --ia salida/ia --salida salida/clips [--por-minuto 0.12] [--nota-minima 4]
"""
import argparse, glob, json, os
from comun import cortar, escribir_pagina, ficha, lista_pistas, pistas_con_sonido


def elegir_tramos(llm, grito, maximo, nota_minima=4.0, separacion=30):
    """[(segundo, nota)] en orden de aparición. El grito desempata: suma hasta 2 puntos."""
    cand = [(w["nota"] + 2 * max(grito[w["ini"]:w["ini"] + 30], default=0), w["ini"], w["nota"]) for w in llm]
    elegidos = []
    for _, t, nota in sorted(cand, reverse=True):
        if len(elegidos) >= maximo: break
        if nota < nota_minima or any(abs(t - e) < separacion for e, _ in elegidos): continue
        elegidos.append((t, nota))
    return sorted(elegidos)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ia", default="salida/ia")
    ap.add_argument("--salida", default="salida/clips")
    ap.add_argument("--por-minuto", type=float, default=0.12)
    ap.add_argument("--nota-minima", type=float, default=4.0)
    ap.add_argument("--omitir", type=lista_pistas, default=[], help="pistas que no van en la mezcla, p. ej. 2")
    a = ap.parse_args()
    datos = []
    for f in sorted(glob.glob(os.path.join(a.ia, "*.ia.json"))):
        with open(f, encoding="utf-8") as fh: d = json.load(fh)
        if "llm" not in d: continue
        maximo = max(2, round(len(d["risa"]) / 60 * a.por_minuto))
        elegidos = elegir_tramos(d["llm"], d["grito"], maximo, a.nota_minima)
        mezcla = pistas_con_sonido(d["origen"], a.omitir)
        clips = cortar(d["origen"], [(t, max(0, t - 3), 35, {"nota": nota}) for t, nota in elegidos], a.salida, mezcla)
        print(f"{os.path.basename(d['origen'])}: {len(clips)} clips (máximo {maximo})")
        datos.append(ficha(d["origen"], mezcla, clips))
    escribir_pagina(datos, a.salida, "ia")


if __name__ == "__main__":
    main()
