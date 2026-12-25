import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from analizar import SR, limpiar, tramos_con_voz
from calificar import ventanas
from comun import hms, lista_pistas
from elegir import elegir_tramos
from evaluar import auc
from volumen import elegir_picos, nivel_normal


class Pruebas(unittest.TestCase):
    def test_pistas_y_tiempo(self):
        self.assertEqual(lista_pistas("2,3"), [1, 2])
        self.assertEqual(hms(3725), "01:02:05")

    def test_nivel_normal_ignora_el_silencio(self):
        x = np.full(200, -120.0); x[::4] = -30
        self.assertTrue((nivel_normal(x) == -30).all())

    def test_picos_separados_y_lejos_del_borde(self):
        p = np.zeros(200); p[2] = 30; p[50] = 20; p[60] = 19; p[120] = 15; p[160] = 5
        self.assertEqual(elegir_picos(p, 10, 11, 30), [50, 120])
        self.assertEqual(elegir_picos(p, 1, 11, 30), [50])

    def test_whisper_solo_recibe_voz(self):
        x = np.zeros(20 * SR, dtype=np.float32); x[5 * SR:8 * SR] = 0.5
        self.assertEqual(tramos_con_voz(x), [(4, 9)])

    def test_limpia_texto_inventado(self):
        self.assertEqual(limpiar("Gracias por ver"), "")
        self.assertEqual(limpiar("no no no no no no no no no"), "")
        self.assertEqual(limpiar("¡Se cayó del puente!"), "Se cayó del puente")

    def test_ventanas_de_30_segundos(self):
        v = dict(ventanas([{"ini": 12, "fin": 14, "texto": "hola"}], 60))
        self.assertEqual([t for t, x in v.items() if x], [0, 10])

    def test_elige_por_nota_sin_repetir_momento(self):
        llm = [{"ini": 0, "nota": 8}, {"ini": 10, "nota": 7}, {"ini": 60, "nota": 5}, {"ini": 100, "nota": 3}]
        self.assertEqual(elegir_tramos(llm, [0] * 130, 5), [(0, 8), (60, 5)])

    def test_nota_baja_con_grito_no_bloquea_a_los_demas(self):
        grito = [0] * 200; grito[100] = 1
        self.assertEqual(elegir_tramos([{"ini": 100, "nota": 3.9}, {"ini": 0, "nota": 4.5}], grito, 5), [(0, 4.5)])

    def test_auc(self):
        f = [{"bueno": True, "s": 3}, {"bueno": True, "s": 1}, {"bueno": False, "s": 1}]
        self.assertEqual(auc(f, "s"), 0.75)
        self.assertIsNone(auc(f[:2], "s"))


if __name__ == "__main__":
    unittest.main()
