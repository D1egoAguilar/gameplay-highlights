# Un modelo de lenguaje local (Qwen 2.5 3B) lee la transcripción en tramos de 30 s (cada 10 s)
# y califica de 0 a 9 qué tan chistoso / caótico es. Agrega "llm": [{ini, nota}] a cada <video>.ia.json
#   python calificar.py [--carpeta salida/ia]
import argparse, glob, json, os

MODELO = "Qwen/Qwen2.5-3B-Instruct"
SISTEMA = ("Eres editor de clips de videojuegos. Te paso lo que dijo un grupo de amigos mexicanos por Discord "
           "durante 30 segundos de partida (transcripción automática, puede tener errores). "
           "Califica de 0 a 9 qué tan buen clip de 'momentos chistosos' sería: "
           "9 = caos total (se carcajean, se burlan entre ellos, reacciones exageradas, gritos, algo absurdo o inesperado, "
           "pleitos chistosos, frases memorables); 5 = algo de emoción o un comentario gracioso; "
           "0 = plática normal, explicar la jugada, silencio o instrucciones. Responde solo con un dígito.")


def ventanas(segs, dur, largo=30, paso=10):
    for t in range(0, max(1, int(dur) - largo + 1), paso):
        txt = " ".join(s["texto"] for s in segs if s["fin"] > t and s["ini"] < t + largo)
        yield t, txt


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--carpeta", default="salida/ia"); ap.add_argument("--lote", type=int, default=16)
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODELO); tok.padding_side = "left"
    m = AutoModelForCausalLM.from_pretrained(MODELO, dtype=torch.bfloat16, device_map=dev).eval()
    digitos = [tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
    pesos = torch.arange(10, dtype=torch.float32, device=dev)

    for f in glob.glob(os.path.join(a.carpeta, "*.ia.json")):
        d = json.load(open(f, encoding="utf-8"))
        vs = [(t, x) for t, x in ventanas(d["segmentos"], len(d["risa"]))]
        notas = {}
        con_texto = [(t, x) for t, x in vs if len(x.split()) >= 4]
        for i in range(0, len(con_texto), a.lote):
            lote = con_texto[i:i + a.lote]
            prompts = [tok.apply_chat_template([{"role": "system", "content": SISTEMA}, {"role": "user", "content": x}],
                                               tokenize=False, add_generation_prompt=True) for _, x in lote]
            enc = tok(prompts, return_tensors="pt", padding=True).to(dev)
            with torch.no_grad():
                lg = m(**enc).logits[:, -1, :]
            p = torch.softmax(lg[:, digitos].float(), dim=-1)          # nota esperada (más fina que el dígito solo)
            for (t, _), v in zip(lote, (p * pesos).sum(-1).tolist()):
                notas[t] = round(v, 2)
        d["llm"] = [{"ini": t, "nota": notas.get(t, 0.0)} for t, _ in vs]
        json.dump(d, open(f, "w", encoding="utf-8"), ensure_ascii=False)
        top = sorted(d["llm"], key=lambda r: -r["nota"])[:3]
        print(f"{os.path.basename(f)}: {len(con_texto)} tramos calificados; mejores: {top}", flush=True)


if __name__ == "__main__":
    main()
