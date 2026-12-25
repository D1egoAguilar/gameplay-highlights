"""Compara cada señal contra mis votos: ¿cuál separa mejor los clips buenos de los malos?
   python evaluar.py --momentos salida/volumen/momentos.json --ia salida/ia --votos votos.json
AUC 0.5 = adivinar al azar, 1.0 = siempre pone los buenos arriba.
"""
import argparse, json, os, re
import numpy as np

RISA_TXT = re.compile(r"ja(ja)+|je(je)+|ji(ji)+|risa|\bxd\b", re.I)
SENALES = ["llm", "risa_max", "risa_seg", "grito_max", "palabras", "jaja"]


def auc(filas, senal):
    g = [r[senal] for r in filas if r["bueno"]]
    b = [r[senal] for r in filas if not r["bueno"]]
    if not g or not b: return None
    return sum((x > y) + 0.5 * (x == y) for x in g for y in b) / (len(g) * len(b))


def medir(clip, ia):
    """Señales de la IA alrededor de un clip (de 20 s antes a 10 s después)."""
    risa, grito, s = np.array(ia["risa"]), np.array(ia["grito"]), clip["segundo"]
    i0, i1 = max(0, s - 20), min(len(risa), s + 10)
    txt = " ".join(g["texto"] for g in ia["segmentos"] if g["fin"] >= i0 and g["ini"] <= i1)
    return {"llm": max([w["nota"] for w in ia.get("llm", []) if s - 30 <= w["ini"] <= s - 10] or [0]),
            "risa_max": risa[i0:i1].max(), "risa_seg": int((risa[i0:i1] > 0.2).sum()), "grito_max": grito[i0:i1].max(),
            "palabras": len(txt.split()), "jaja": len(RISA_TXT.findall(txt))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--momentos", default="salida/volumen/momentos.json")
    ap.add_argument("--ia", default="salida/ia")
    ap.add_argument("--votos", default="votos.json")
    a = ap.parse_args()
    leer = lambda f: json.load(open(f, encoding="utf-8"))
    votos, filas = leer(a.votos), []
    for v in leer(a.momentos):
        if v["nombre"] not in votos: continue
        ia = leer(os.path.join(a.ia, os.path.splitext(v["nombre"])[0] + ".ia.json"))
        for k, c in enumerate(v["clips"], 1):
            if k in votos[v["nombre"]]["buenos"] or k in votos[v["nombre"]]["malos"]:
                filas.append({"bueno": k in votos[v["nombre"]]["buenos"], **medir(c, ia)})
    print(f"{len(filas)} clips con voto")
    for s in SENALES:
        r = auc(filas, s)
        print(f"{s:10s} AUC {r:.2f}" if r is not None else f"{s:10s} faltan votos buenos o malos")


if __name__ == "__main__":
    main()
