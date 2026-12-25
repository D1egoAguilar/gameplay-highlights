# Analiza el audio de un gameplay con IA, todo local en la GPU:
#  - AST (AudioSet): probabilidad de risa / grito en cada segundo
#  - Whisper large-v3-turbo: transcripción de lo que dicen (micrófono + amigos)
# Escribe <salida>/<nombre>.ia.json con: risa[seg], grito[seg], segmentos[{ini, fin, texto}]
#   python analizar.py VIDEO [VIDEO...] --voces 2,3 --salida salida/ia
import argparse, json, os, re, subprocess
import numpy as np
from comun import FF, info, lista_pistas

SR = 16000


def audio(f, pistas):
    """Mezcla las pistas indicadas (0-based) a mono 16 kHz float32."""
    ins = "".join(f"[0:a:{t}]" for t in pistas)
    filt = f"{ins}amix=inputs={len(pistas)}:normalize=0[a]" if len(pistas) > 1 else f"{ins}anull[a]"
    p = subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-i", f, "-filter_complex", filt, "-map", "[a]",
                        "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True)
    return np.frombuffer(p.stdout, dtype=np.float32).copy()


def sonidos(x, ast, fe, idx_risa, idx_grito, dev, dt, ventana=10, paso=2, lote=32):
    """Probabilidad de risa y de grito por segundo. AST espera ~10 s, así que se analizan ventanas
    de 10 s cada 2 s y cada segundo se queda con el máximo de las ventanas que lo cubren."""
    import torch
    n = int(len(x) / SR)
    risa, grito = np.zeros(n), np.zeros(n)
    w = ventana * SR
    inicios = list(range(0, max(1, n - ventana + 1), paso))
    for b in range(0, len(inicios), lote):
        ss = inicios[b:b + lote]
        segs = [x[s * SR: s * SR + w] for s in ss]
        segs = [np.pad(s, (0, w - len(s))) if len(s) < w else s for s in segs]
        inp = fe(segs, sampling_rate=SR, return_tensors="pt")
        with torch.no_grad():
            pr = torch.sigmoid(ast(input_values=inp["input_values"].to(dev, dt)).logits).float().cpu().numpy()
        for s, row in zip(ss, pr):
            e = min(n, s + ventana)
            risa[s:e] = np.maximum(risa[s:e], row[idx_risa].max())
            grito[s:e] = np.maximum(grito[s:e], row[idx_grito].max())
    return risa, grito


ALUCINA = re.compile(r"gracias por ver|suscr[ií]b|campanita|subt[ií]tul|CC por|amara\.org|antarctica|like y comparte", re.I)


def tramos_con_voz(x, umbral_db=-42, max_len=25):
    """Tramos donde alguien habla (por volumen), para no pasarle silencios a Whisper (ahí inventa texto)."""
    n = int(len(x) / SR)
    rms = np.array([np.sqrt(np.mean(x[i * SR:(i + 1) * SR] ** 2) + 1e-12) for i in range(n)])
    voz = 20 * np.log10(rms) > umbral_db
    tramos, i = [], 0
    while i < n:
        if not voz[i]: i += 1; continue
        j = i
        while j < n and (voz[j] or (j + 1 < n and voz[j + 1])) and j - i < max_len: j += 1
        tramos.append((max(0, i - 1), min(n, j + 1))); i = j + 1
    return tramos


def limpiar(t):
    t = ALUCINA.sub("", t).strip(" .,!¡¿?")
    w = t.split()
    if len(w) >= 8 and len(set(x.lower().strip(",.!¡¿?") for x in w)) / len(w) < 0.3:   # "no, no, no, no…" en bucle
        return ""
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--salida", default="salida/ia")
    ap.add_argument("--voces", type=lista_pistas, help="pistas donde se habla, p. ej. 2,3 (si no, todas)")
    ap.add_argument("--idioma", default="es")
    ap.add_argument("--sin-texto", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.salida, exist_ok=True)

    import torch
    from transformers import ASTFeatureExtractor, ASTForAudioClassification, pipeline
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.float16 if dev == "cuda" else torch.float32
    fe = ASTFeatureExtractor.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593")
    ast = ASTForAudioClassification.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593", dtype=dt).to(dev).eval()
    lab = ast.config.id2label
    idx_risa = [i for i, l in lab.items() if any(k in l for k in ("augh", "Giggle", "Chuckle", "Snicker"))]
    idx_grito = [i for i, l in lab.items() if l in ("Screaming", "Shout", "Yell", "Battle cry", "Children shouting")]
    print("risa =", [lab[i] for i in idx_risa], "| grito =", [lab[i] for i in idx_grito], flush=True)
    asr = None
    if not a.sin_texto:
        asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo", dtype=dt, device=dev)

    for f in a.videos:
        nombre = os.path.basename(f)
        n = info(f)[1]
        # para risas y texto conviene escuchar solo las voces, sin el sonido del juego
        voz = [t for t in a.voces or range(n) if t < n]
        print(f"== {nombre}: {n} pistas, voces = {[t + 1 for t in voz]}", flush=True)
        x = audio(f, voz)
        risa, grito = sonidos(x, ast, fe, idx_risa, idx_grito, dev, dt)
        print(f"   risa>0.3 en {int((risa > 0.3).sum())} s de {len(risa)}", flush=True)
        segs = []
        if asr:
            tramos = tramos_con_voz(x)
            res = asr([{"raw": x[i * SR:j * SR], "sampling_rate": SR} for i, j in tramos], batch_size=16,
                      generate_kwargs={"language": a.idioma, "task": "transcribe"})
            for (a_, b_), r in zip(tramos, res):
                t = limpiar(r["text"])
                if t: segs.append({"ini": a_, "fin": b_, "texto": t})
            print(f"   {len(tramos)} tramos con voz, {len(segs)} con texto", flush=True)
        out = os.path.join(a.salida, os.path.splitext(nombre)[0] + ".ia.json")
        with open(out, "w", encoding="utf-8") as fh:
            json.dump({"origen": os.path.abspath(f), "voces": [t + 1 for t in voz], "risa": [round(v, 3) for v in risa],
                       "grito": [round(v, 3) for v in grito], "segmentos": segs}, fh, ensure_ascii=False)
        print("   ->", out, flush=True)


if __name__ == "__main__":
    main()
