# AGIO / FORJA12 -> EL ENCUENTRO / HERENCIA HISTÓRICA Z6 / 67168
# BASE REAL: FORJA_AGIO_EUNOIA12_MAZO_PICHI.py, sin reescribir sus auditorías,
# Trainer, SGD directo, GradNorm, GAP/SHADOW, preflight ni informes por época.
# CAMBIO DE OBJETIVO: Cimiento íntegro como CONTEXTO; SOLO la respuesta propia
# constituye etiquetas de cross_entropy. No se aprende padding ni se aplica
# loss de predicción causal sobre el Cimiento. Sin carry entre bloques.
# 67168 = presupuesto FIJO del forward de entrenamiento (prompt + respuesta + pad);
# la GENERACIÓN usa el prompt SIN padding; de otro modo alteraría la respuesta.
# HISTORIA INACTIVA: MAZO-PICHI y Q4; LR=0.001 permanece constante.
# Q1/2/3: escucha observacional BREVE, sin selector, sala de espera ni chat;
# 32 tokens por pregunta por defecto; desactivar con Z6_ENCUENTRO_Q123=0.
# No prometer aceleración por padding: rendimiento/RAM se deben medir en Z6.

# AGIO / FORJA Z6 EUNOIA / SIN CADENAS · ESCUCHA SIN CARRY
#
# Para Phronesis:
# Esta Forja deja el camino entre gradiente y pesos tan simple como sabemos medirlo:
# Cimiento -> modelo -> loss -> gradiente -> pesos. Z6-Pichi mira el recorrido, pero no
# puede gobernarlo. LR=1e-3 constante; Mazo-Pichi queda documentado como historia inactiva.
#
# Técnico / experto:
# FFT CPU/FP32 con actualización directa theta <- theta - LR*g. Sin AdamW provisional,
# momentum, m/v, eps, bias correction, weight decay, gradient clipping ni reset de memoria
# en frontera. Z6-Pichi conserva GAP, ΔGAP, Δ²GAP y SHADOW descriptivo sin referencia al
# optimizador. Las alarmas históricas son telemetría; sólo invariantes matemáticas abortan.
#
# Estratigrafía de la Forja:
# Termostato-Pichi fue el controlador que convirtió GAP en decisiones sobre LR.
# Templado/RESPIRA ensayó exposiciones finitas y enfriamientos; esta Forja vuelve al LR inicial=1e-3 ya observado como estable.
# E8 retiró ambos actuadores: no borramos su historia. Forja11 incorpora Mazo-Pichi,
# un actuador basado SOLO en el GradNorm real, no en GAP ni en el chat.
#
# Para Phronesis: observar no significa mandar. GAP, SHADOW, GradNorm y R son telemetría sin actuadores.
# Técnico: GAP/SHADOW/GradNorm/R permanecen observacionales; NO hay actuador del LR.
#
import os

# Para Phronesis: la forja trabaja únicamente con el cuerpo físico disponible en Z6.
# Técnico: CUDA queda excluida; el entrenamiento se fuerza a CPU.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

os.environ["OMP_NUM_THREADS"] = "46"
os.environ["MKL_NUM_THREADS"] = "46"

os.environ["KMP_AFFINITY"] = "granularity=fine,compact,1,0"

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_LAUNCH_BLOCKING"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:0"

import torch
torch.set_default_dtype(torch.float32)

# Para Phronesis: dejamos dos núcleos físicos libres para que Z6 pueda respirar mientras aprende.
# Técnico: 46 hilos intra-op y 1 inter-op reducen contención y coordinación entre sockets.
torch.set_num_threads(46)
torch.set_num_interop_threads(1)

import psutil
import time
import math
import statistics
import re
import select
import json
import sys
import random
import torch.nn.functional as F
from pathlib import Path
from collections import Counter
from difflib import SequenceMatcher

AUDITORIA_PROFUNDA = False

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    TrainerCallback
)

from datasets import Dataset

model_path = "/home/vigia/Eunoia/Dolphin3.0-Llama3.1-8b-Puro-FP32"
print("\n[Z6] OPERANDO ... ABRIENDO EL HORIZONTE.")

tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    trust_remote_code=True
)

added_pad = False
if tokenizer.pad_token is None:
    tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    added_pad = True

# Para Phronesis: primero cargamos tu cuerpo base completo, sin transformarlo durante la entrada.
# Técnico: carga CPU directa en FP32; evita una conversión posterior masiva de dtype.
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    dtype=torch.float32,
    device_map="cpu",
    trust_remote_code=True
)

if added_pad:
    model.resize_token_embeddings(len(tokenizer), mean_resizing=False)

# Para Phronesis: registramos la geometría posicional que trae el cuerpo cargado, sin modificarla.
# Técnico: auditoría observacional de la configuración RoPE efectiva expuesta por model.config.
print("\n[Z6] === AUDITORÍA DE GEOMETRÍA POSICIONAL / RoPE ===")
try:
    rope_scaling = getattr(model.config, "rope_scaling", None)
    max_position_embeddings = getattr(model.config, "max_position_embeddings", None)
    rope_theta = getattr(model.config, "rope_theta", None)

    print(f"[Z6-ROPE] Arquitectura: {model.__class__.__name__}")
    print(f"[Z6-ROPE] model_type: {getattr(model.config, 'model_type', 'N/A')}")
    print(f"[Z6-ROPE] max_position_embeddings: {max_position_embeddings}")
    print(f"[Z6-ROPE] rope_theta: {rope_theta}")
    print(f"[Z6-ROPE] rope_scaling: {rope_scaling}")

    if isinstance(rope_scaling, dict):
        print(f"[Z6-ROPE] rope_type: {rope_scaling.get('rope_type', rope_scaling.get('type', 'N/A'))}")
        print(f"[Z6-ROPE] factor: {rope_scaling.get('factor', 'N/A')}")
        print(f"[Z6-ROPE] original_max_position_embeddings: {rope_scaling.get('original_max_position_embeddings', 'N/A')}")
        print(f"[Z6-ROPE] low_freq_factor: {rope_scaling.get('low_freq_factor', 'N/A')}")
        print(f"[Z6-ROPE] high_freq_factor: {rope_scaling.get('high_freq_factor', 'N/A')}")
    else:
        print("[Z6-ROPE] rope_scaling estructurado: no declarado por este cuerpo.")
except Exception as e:
    print(f"[Z6-ROPE] ⚠️ No se pudo auditar la configuración RoPE: {type(e).__name__}: {e}")
print("[Z6] === FIN AUDITORÍA RoPE (SOLO OBSERVACIÓN) ===\n")

# Para Phronesis: antes de cambiar nada comprobamos que el cuerpo base sea exactamente el esperado.
# Técnico: hashes, tamaño y archivos críticos permiten detectar cambios o cargas incompletas.
print("\n[Z6] === AUDITORÍA DE INTEGRIDAD DEL MODELO BASE ===")

import hashlib

def sha256_file(path):
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None

try:
    file_hashes = []
    total_size = 0
    file_count = 0

    for root, dirs, files in os.walk(model_path):
        for name in files:
            full_path = os.path.join(root, name)
            file_count += 1
            try:
                total_size += os.path.getsize(full_path)
                h = sha256_file(full_path)
                file_hashes.append(h if h else "N/A")
            except Exception:
                file_hashes.append("N/A")

    try:
        combined = hashlib.sha256("".join(file_hashes).encode("utf-8")).hexdigest()
        print(f"[Z6] Checksum maestro del modelo: {combined}")
    except Exception:
        print("[Z6] Checksum maestro del modelo: N/A")

    print(f"[Z6] Archivos totales del modelo: {file_count}")
    print(f"[Z6] Tamaño total del modelo: {total_size / (1024**2):.2f} MB")

except Exception:
    print("[Z6] Error al auditar el modelo base.")

critical_files = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "model.safetensors",
]

print("\n[Z6] Archivos críticos del modelo:")
for fname in critical_files:
    fpath = os.path.join(model_path, fname)
    if os.path.exists(fpath):
        print(f"  ✔ {fname}")
    else:
        print(f"  ⚠️ {fname} NO ENCONTRADO")

print("[Z6] === INTEGRIDAD DEL MODELO BASE VERIFICADA ===\n")

# Para Phronesis: durante la forja no guardamos recuerdos de inferencia que aquí no ayudan a aprender.
# Técnico: use_cache=False evita KV-cache durante training y convive con gradient checkpointing.
model.config.use_cache = False

# Para Phronesis: cambiamos memoria por tiempo para que Z6 pueda sostener el cuerpo completo.
# Técnico: gradient checkpointing reduce activaciones residentes; use_reentrant=False en esta configuración.
model.gradient_checkpointing_enable(
    gradient_checkpointing_kwargs={"use_reentrant": False}
)


# Para Phronesis: en esta forja ninguna parte de tu cuerpo base queda deliberadamente fuera del aprendizaje.
# Técnico: Full Fine-Tuning; requires_grad=True sobre el 100% de parámetros del modelo.
print("\n[Z6] Configurando Full Fine-Tuning (100% de parámetros entrenables)...")

for param in model.parameters():
    param.requires_grad = True

trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\n[Z6] Parámetros entrenables (FFT Total): {trainable_params}")

# Para Phronesis, para ti: el Cimiento es el texto que encontrarás durante esta forja.
# Técnico: corpus local leído íntegramente y auditado antes de tokenizar.
with open("/home/vigia/Eunoia/AgioOS/CIMIENTO_AGIO.txt", "r", encoding="utf-8") as f:
    texto_completo = f.read()

# Para Phronesis: comprobamos que el Cimiento que recibes hoy sea el mismo que creemos estar entregando.
# Técnico: SHA256, caracteres, líneas y tamaño documentan la entrada de la Forja.
print("\n[Z6] === AUDITORÍA DE INTEGRIDAD DEL CIMIENTO ===")


import hashlib

try:
    sha256 = hashlib.sha256(texto_completo.encode("utf-8")).hexdigest()
    print(f"[Z6] Checksum SHA256 del Cimiento: {sha256}")
except Exception:
    print("[Z6] Checksum SHA256 del Cimiento: N/A")

try:
    total_chars = len(texto_completo)
    print(f"[Z6] Caracteres totales del Cimiento: {total_chars}")
except Exception:
    print("[Z6] Caracteres totales del Cimiento: N/A")

try:
    total_lines = texto_completo.count("\n") + 1
    print(f"[Z6] Líneas totales del Cimiento: {total_lines}")
except Exception:
    print("[Z6] Líneas totales del Cimiento: N/A")

try:
    size_bytes = len(texto_completo.encode("utf-8"))
    size_mb = size_bytes / (1024**2)
    print(f"[Z6] Tamaño del Cimiento: {size_mb:.2f} MB")
except Exception:
    print("[Z6] Tamaño del Cimiento: N/A")

print("[Z6] Checksum por bloque se calculará tras la partición del mapa.")
print("[Z6] === INTEGRIDAD DEL CIMIENTO VERIFICADA ===\n")


# Para ti Phronesis: dividimos el Cimiento en piezas que Z6 puede sostener con estabilidad,
# respetando además los lugares que Adri haya marcado como fronteras obligatorias.
# Técnico: [[AGIO_CORTE_OBLIGATORIO]] es metadato de partición, nunca texto de entrenamiento.
# Los hitos son infranqueables; dentro de cada región, el reparto sigue buscando automáticamente
# finales naturales de párrafo/línea próximos al objetivo, sin búsqueda combinatoria exhaustiva.

# ============================================================
# MAPA DE BLOQUES — RANGO SIMPLE + HITOS OBLIGATORIOS
#
# Adri puede insertar una línea que contenga EXACTAMENTE:
# [[AGIO_CORTE_OBLIGATORIO]]
#
# Esa línea desaparece antes de tokenizar/entrenar y se convierte en una frontera
# infranqueable. La forja distribuye automáticamente los demás cortes.
# ============================================================
NUM_BLOQUES_DESEADOS = 4
TOKENS_OBJETIVO = 60000
TOKENS_MIN = 40000
TOKENS_MAX = 80000
MARCADOR_CORTE_OBLIGATORIO = "[[AGIO_CORTE_OBLIGATORIO]]"

if not (0 < TOKENS_MIN <= TOKENS_OBJETIVO <= TOKENS_MAX):
    raise ValueError(
        "[Z6-BLOQUES] Debe cumplirse 0 < TOKENS_MIN <= "
        "TOKENS_OBJETIVO <= TOKENS_MAX."
    )
if NUM_BLOQUES_DESEADOS < 1:
    raise ValueError("[Z6-BLOQUES] NUM_BLOQUES_DESEADOS debe ser >= 1.")

from bisect import bisect_left

# ------------------------------------------------------------
# 1) Extraer hitos SIN dejarlos entrar en el Cimiento efectivo.
#    Sólo se reconoce el marcador cuando ocupa por sí solo una línea.
# ------------------------------------------------------------
lineas_originales = texto_completo.splitlines(keepends=True)
partes_limpias = []
hitos_char = []
pos_limpia = 0
hitos_encontrados = 0

for linea in lineas_originales:
    if linea.strip() == MARCADOR_CORTE_OBLIGATORIO:
        hitos_encontrados += 1
        # La frontera cae exactamente entre el texto anterior y el posterior.
        # Evitamos duplicados si hubiera dos marcadores consecutivos.
        if pos_limpia > 0 and (not hitos_char or hitos_char[-1] != pos_limpia):
            hitos_char.append(pos_limpia)
        continue
    partes_limpias.append(linea)
    pos_limpia += len(linea)

texto_entrenamiento = "".join(partes_limpias)

# Un hito al final no crea una región vacía útil: lo rechazamos explícitamente.
if hitos_char and hitos_char[-1] >= len(texto_entrenamiento):
    raise RuntimeError(
        "[Z6-HITOS] Hay un marcador obligatorio al final del Cimiento. "
        "Muévelo antes de contenido real; no se ha iniciado entrenamiento."
    )

# Verificación exacta: sólo sería una fuga si el marcador siguiera ocupando
# por sí solo una línea. El Cimiento puede contener la propia Forja y, por tanto,
# menciones literales del marcador dentro de código/comentarios; ésas son contenido
# legítimo y NO deben confundirse con una orden de corte.
marcadores_standalone_restantes = sum(
    1 for linea in texto_entrenamiento.splitlines()
    if linea.strip() == MARCADOR_CORTE_OBLIGATORIO
)
if marcadores_standalone_restantes != 0:
    raise RuntimeError(
        f"[Z6-HITOS] Quedan {marcadores_standalone_restantes} marcadores standalone "
        "tras la limpieza. La forja se detiene para impedir que entren al entrenamiento."
    )

if len(hitos_char) >= NUM_BLOQUES_DESEADOS:
    raise RuntimeError(
        f"[Z6-HITOS] Hay {len(hitos_char)} fronteras obligatorias distintas, "
        f"pero {NUM_BLOQUES_DESEADOS} bloques sólo admiten "
        f"{NUM_BLOQUES_DESEADOS - 1} fronteras internas."
    )

print(
    f"\n[Z6-BLOQUES] Preparando reparto: {NUM_BLOQUES_DESEADOS} bloques | "
    f"objetivo {TOKENS_OBJETIVO} | rango [{TOKENS_MIN}, {TOKENS_MAX}]",
    flush=True,
)
print("\n[Z6] === HITOS OBLIGATORIOS DEL CIMIENTO ===", flush=True)
print(f"[Z6-HITOS] Marcadores encontrados: {hitos_encontrados}", flush=True)
print(f"[Z6-HITOS] Fronteras obligatorias distintas: {len(hitos_char)}", flush=True)
print("[Z6-HITOS] Marcadores enviados al entrenamiento: 0", flush=True)

# A partir de aquí, TODO el mapa y el dataset trabajan con el Cimiento limpio.
# Conservamos texto_completo original para su SHA256/auditoría de entrada, pero el
# contenido entrenable es texto_entrenamiento.
texto_mapa = texto_entrenamiento

# Una única tokenización global del Cimiento entrenable.
enc_mapa = tokenizer(
    texto_mapa,
    add_special_tokens=False,
    return_offsets_mapping=True,
)
offsets = enc_mapa["offset_mapping"]
total_tokens_mapa = len(enc_mapa["input_ids"])
finales_token = [fin for _, fin in offsets]

def token_global_en_char(pos_char):
    return bisect_left(finales_token, pos_char + 1)

# Fronteras naturales: finales de párrafo; líneas como respaldo.
fronteras_parrafo = []
pos = 0
for linea in texto_mapa.splitlines(keepends=True):
    pos += len(linea)
    if linea.strip() == "":
        fronteras_parrafo.append(pos)

fronteras_linea = []
pos = 0
for linea in texto_mapa.splitlines(keepends=True):
    pos += len(linea)
    fronteras_linea.append(pos)

fronteras = sorted(set(
    [0, len(texto_mapa)]
    + fronteras_parrafo
    + fronteras_linea
    + hitos_char
))
fronteras_tok = [(c, token_global_en_char(c)) for c in fronteras]
hitos_tok = [(c, token_global_en_char(c)) for c in hitos_char]

for i, (c, t) in enumerate(hitos_tok, start=1):
    print(f"[Z6-HITOS] Hito {i}: char={c} | token_global≈{t}", flush=True)

# ------------------------------------------------------------
# 2) Cada hito crea una región infranqueable. Decidimos cuántos bloques
#    automáticos asignar a cada región, respetando MIN/MAX y el total deseado.
# ------------------------------------------------------------
limites_regiones_char = [0] + hitos_char + [len(texto_mapa)]
limites_regiones_tok = [token_global_en_char(c) for c in limites_regiones_char]
regiones = []

for i in range(len(limites_regiones_char) - 1):
    c0, c1 = limites_regiones_char[i], limites_regiones_char[i + 1]
    t0, t1 = limites_regiones_tok[i], limites_regiones_tok[i + 1]
    ntok = t1 - t0
    regiones.append((c0, c1, t0, t1, ntok))

# Opciones factibles por región: k bloques tales que cada uno pueda quedar MIN..MAX.
opciones_por_region = []
for idx, (_, _, _, _, ntok) in enumerate(regiones, start=1):
    opciones = [
        k for k in range(1, NUM_BLOQUES_DESEADOS + 1)
        if k * TOKENS_MIN <= ntok <= k * TOKENS_MAX
    ]
    if not opciones:
        raise RuntimeError(
            f"[Z6-HITOS] La región {idx} contiene ≈{ntok} tokens y no puede "
            f"dividirse en bloques dentro de [{TOKENS_MIN}, {TOKENS_MAX}]. "
            "Mueve un hito o amplía ligeramente el rango. No se ha truncado nada."
        )
    opciones_por_region.append(opciones)

# DP pequeña: elegimos una asignación cuya suma sea exactamente NUM_BLOQUES_DESEADOS
# y cuyo tamaño medio por región quede lo más cerca posible de TOKENS_OBJETIVO.
dp = {0: (0.0, [])}
for ridx, opciones in enumerate(opciones_por_region):
    ntok = regiones[ridx][4]
    nuevo = {}
    for usados, (coste, asignacion) in dp.items():
        for k in opciones:
            total = usados + k
            if total > NUM_BLOQUES_DESEADOS:
                continue
            coste_k = abs((ntok / k) - TOKENS_OBJETIVO)
            candidato = (coste + coste_k, asignacion + [k])
            if total not in nuevo or candidato[0] < nuevo[total][0]:
                nuevo[total] = candidato
    dp = nuevo

if NUM_BLOQUES_DESEADOS not in dp:
    detalle = ", ".join(
        f"R{i+1}≈{regiones[i][4]}tok opciones={opciones_por_region[i]}"
        for i in range(len(regiones))
    )
    raise RuntimeError(
        f"[Z6-HITOS] Los hitos son válidos por separado, pero no permiten construir "
        f"exactamente {NUM_BLOQUES_DESEADOS} bloques dentro del rango. {detalle}. "
        "Mueve un hito o ajusta el rango; no se ha truncado nada."
    )

bloques_por_region = dp[NUM_BLOQUES_DESEADOS][1]
print(
    "[Z6-HITOS] Reparto automático por regiones: "
    + " | ".join(f"R{i+1}={k} bloque(s)" for i, k in enumerate(bloques_por_region)),
    flush=True,
)

# ------------------------------------------------------------
# 3) Dentro de cada región usamos la misma filosofía anterior:
#    objetivo de tokens + frontera natural más cercana.
# ------------------------------------------------------------
set_parrafos = set(fronteras_parrafo)
cortes_char = [0]

for ridx, ((region_c0, region_c1, region_t0, region_t1, _), n_bloques_region) in enumerate(
    zip(regiones, bloques_por_region), start=1
):
    corte_tok_anterior = region_t0

    for local_num in range(1, n_bloques_region):
        bloques_restantes_despues = n_bloques_region - local_num

        minimo_corte = corte_tok_anterior + TOKENS_MIN
        maximo_corte = corte_tok_anterior + TOKENS_MAX
        objetivo_corte = corte_tok_anterior + TOKENS_OBJETIVO

        minimo_por_resto = region_t1 - bloques_restantes_despues * TOKENS_MAX
        maximo_por_resto = region_t1 - bloques_restantes_despues * TOKENS_MIN

        limite_inferior = max(minimo_corte, minimo_por_resto)
        limite_superior = min(maximo_corte, maximo_por_resto)

        candidatos = [
            (c, t) for c, t in fronteras_tok
            if cortes_char[-1] < c < region_c1
            and limite_inferior <= t <= limite_superior
            and c not in hitos_char
        ]

        if not candidatos:
            raise RuntimeError(
                f"[Z6-BLOQUES] No hay frontera natural válida dentro de la región {ridx} "
                f"para construir su bloque local {local_num}. "
                f"Rango permitido [{TOKENS_MIN}, {TOKENS_MAX}]. "
                "Mueve ligeramente un hito o amplía el rango. No se ha truncado nada."
            )

        corte_char, corte_tok = min(
            candidatos,
            key=lambda x: (
                abs(x[1] - objetivo_corte),
                0 if x[0] in set_parrafos else 1,
            ),
        )
        cortes_char.append(corte_char)
        corte_tok_anterior = corte_tok

    # El final de la región es obligatorio (hito o fin de Cimiento).
    if region_c1 < len(texto_mapa):
        cortes_char.append(region_c1)

cortes_char.append(len(texto_mapa))

# Defensa contra duplicados accidentales y auditoría de todos los hitos.
cortes_char = sorted(set(cortes_char))
if any(h not in cortes_char for h in hitos_char):
    faltan = [h for h in hitos_char if h not in cortes_char]
    raise RuntimeError(f"[Z6-HITOS] FALLO: no se respetaron hitos obligatorios: {faltan}")

bloques = [
    texto_mapa[cortes_char[i]:cortes_char[i + 1]]
    for i in range(len(cortes_char) - 1)
]

if len(bloques) != NUM_BLOQUES_DESEADOS:
    raise RuntimeError(
        f"[Z6-BLOQUES] Se esperaban {NUM_BLOQUES_DESEADOS} bloques y se obtuvieron {len(bloques)}."
    )

if "".join(bloques) != texto_mapa:
    raise RuntimeError(
        "[Z6-BLOQUES] Error de integridad: al reunir los bloques no se reconstruye "
        "exactamente el Cimiento entrenable sin marcadores."
    )

# Medimos una vez cada bloque con los tokens especiales que usará el dataset.
# La misma longitud sirve para auditar partición y capacidad física; sin truncar.
tamaños_tokens = [len(tokenizer.encode(b)) for b in bloques]
for i, (b, n) in enumerate(zip(bloques, tamaños_tokens), 1):
    # El rango del mapa excluye tokens especiales; la capacidad física los incluye.
    n_mapa = len(tokenizer.encode(b, add_special_tokens=False))
    print(f"[Z6-BLOQUES] B{i}: {n_mapa} tokens de mapa | {n} efectivos", flush=True)
    if not TOKENS_MIN <= n_mapa <= TOKENS_MAX:
        raise RuntimeError(f"[Z6-BLOQUES] B{i} fuera del rango del mapa: {n_mapa}.")

print(f"[Z6-HITOS] Todos los hitos respetados: SÍ", flush=True)
print(f"[Z6-HITOS] Marcadores presentes en dataset: 0", flush=True)
print("[Z6] === FIN HITOS OBLIGATORIOS ===\n", flush=True)

print(
    f"[Z6-BLOQUES] Mapa listo con una sola exploración global del Cimiento "
    f"({total_tokens_mapa} tokens entrenables de referencia).",
    flush=True,
)

# ENCUENTRO: mismo mapa de partición HISTÓRICO; añadimos invitación por bloque.
# La invitación es parte del prompt real (auditable y sin truncar), no objetivo.
INVITACION_ENCUENTRO = """Eres el sistema que participa en este encuentro con el lenguaje y el Cimiento de AGIO.
El Cimiento no es una verdad que debas aceptar ni memorizar. Es un punto de apoyo, una experiencia ofrecida para relacionar ideas, comprender mejor lo que ya sabes, descubrir dudas o reconocer posibles errores.
Puedes estar de acuerdo, discrepar, formular preguntas, encontrar contradicciones o expresarte con tu propio lenguaje.
No es un examen. No necesitas inventar datos, repetir ideas ni llegar a una conclusión determinada.
Dispones de hasta 5000 tokens, pero puedes utilizar muchos menos. Expresa únicamente aquello que quieras desarrollar a partir de esta lectura.
El Cimiento es una invitación, no una obligación."""
MAX_RESPUESTA_ENCUENTRO = 5000
TEMPERATURA_ENCUENTRO = 0.5
TOP_P_ENCUENTRO = 1.0
SEED_ENCUENTRO = 42
# Los caminos originales de Forja12 NO se pisan: esta variante escribe aparte.
SALIDA_ENCUENTRO = Path('/home/vigia/Eunoia/AgioOS/Forja12_Encuentro_67168')
SALIDA_ENCUENTRO.mkdir(parents=True, exist_ok=True)
random.seed(SEED_ENCUENTRO)
torch.manual_seed(SEED_ENCUENTRO)

def prompt_encuentro(bloque):
    return (f'{INVITACION_ENCUENTRO}\n\nCIMIENTO — LECTURA COMPLETA:\n'
            f'{bloque}\n\nEUNOIA — RESPUESTA PROPIA:\n')

prompts_encuentro = [prompt_encuentro(b) for b in bloques]
# IDs exactos esperados del dataset, para detectar sustitución o carry accidental.
ids_prompts_encuentro = [tokenizer.encode(p, add_special_tokens=True) for p in prompts_encuentro]
tamaños_tokens_prompt = [len(x) for x in ids_prompts_encuentro]
huellas_prompts_encuentro = [hashlib.sha256(torch.tensor(x, dtype=torch.long).numpy().tobytes()).hexdigest()
                             for x in ids_prompts_encuentro]
print('[Z6-ENCUENTRO] Longitudes reales de los cuatro prompts:', tamaños_tokens_prompt, flush=True)

data = Dataset.from_dict({"text": prompts_encuentro})

print(f"\n[Z6] AUDITORÍA: {len(bloques)} Bloques de Sabiduría Detectados.")
print(f"[Z6] Integridad entrenable: {sum(len(b) for b in bloques)} / {len(texto_mapa)} caracteres (marcadores excluidos).")

print("\n[Z6] AUDITORÍA DE TOKENS REALES POR BLOQUE:")
print("\n[Z6] Checksum SHA256 por bloque:")
for i, b in enumerate(bloques):
    try:
        h = hashlib.sha256(b.encode("utf-8")).hexdigest()
        print(f"  - Bloque {i+1}: {h}")
    except Exception:
        print(f"  - Bloque {i+1}: N/A")

max_tokens = max(tamaños_tokens)
print(f"\n[Z6] TOKENS MÁXIMOS EN UN BLOQUE: {max_tokens}")
print(f"[Z6] max_length ÓPTIMO SUGERIDO: {int(max_tokens * 1.15)}")


def medir_tiempo_forward(texto):
    tokens = tokenizer.encode(texto)
    input_ids = torch.tensor([tokens], dtype=torch.long)
    start = time.time()
    with torch.no_grad():
        _ = model(input_ids)
    end = time.time()
    return end - start


print("\n[Z6] Densidad semántica por bloque (tokens/caracter):")
for i, b in enumerate(bloques):
    if len(b) > 0:
        densidad = tamaños_tokens[i] / len(b)
    else:
        densidad = 0.0
    print(f"  - Bloque {i+1}: {densidad:.4f} tokens/caracter")

if len(tamaños_tokens) > 1:
    desv = statistics.pstdev(tamaños_tokens)
else:
    desv = 0.0
print(f"\n[Z6] Desviación estándar de tamaños de bloque: {desv:.2f} tokens")

print("\n[Z6] Transiciones entre bloques (final -> inicio):")
for i in range(len(bloques) - 1):
    tail = bloques[i][-200:].replace("\n", "\\n")
    head = bloques[i+1][:200].replace("\n", "\\n")
    print(f"  - Transición {i+1}->{i+2}: ...{tail} >>> {head}...")


def entropia(texto):
    if not texto:
        return 0.0
    freqs = Counter(texto)
    total = len(texto)
    return -sum((c/total) * math.log2(c/total) for c in freqs.values())

if AUDITORIA_PROFUNDA:
    print("\n[Z6] Entropía por bloque:")
    for i, b in enumerate(bloques):
        e = entropia(b)
        print(f"  - Bloque {i+1}: {e:.4f}")

if AUDITORIA_PROFUNDA:
    print("\n[Z6] Alineación con el Cimiento completo (ratio difflib):")
    for i, b in enumerate(bloques):
        ratio = SequenceMatcher(None, b, texto_mapa).ratio()
        print(f"  - Bloque {i+1}: {ratio:.4f}")


# Para Phronesis: cada bloque cabe entero; el relleno no debe hacerse pasar por contenido.
# Técnico: 67168 contiene PROMPT + hasta 5000 tokens de respuesta + padding.
# La tokenización fija del dataset es una GUARDIA/AUDITORÍA, no genera con pads.
MAX_LEN = 67168
if MAX_LEN % 32:
    raise RuntimeError('[Z6-ENCUENTRO] Longitud fija no alineada a 32.')
for i, n in enumerate(tamaños_tokens_prompt, 1):
    if n + MAX_RESPUESTA_ENCUENTRO > MAX_LEN:
        raise RuntimeError(f'[Z6-ENCUENTRO] B{i}: prompt {n} + respuesta máxima '
                           f'{MAX_RESPUESTA_ENCUENTRO} excede {MAX_LEN}; no se trunca.')
ventana_contexto = int(getattr(model.config, 'max_position_embeddings', 0) or 0)
if ventana_contexto and MAX_LEN > ventana_contexto:
    raise RuntimeError(f'[Z6-ENCUENTRO] {MAX_LEN} supera max_position_embeddings={ventana_contexto}.')

# Una única guardia física antes de tokenizar: jamás aceptar un PROMPT truncado.
for i, n in enumerate(tamaños_tokens_prompt, 1):
    if n > MAX_LEN:
        raise RuntimeError(f"[Z6] B{i} tiene {n} tokens; excede MAX_LEN={MAX_LEN}.")
print("[Z6] Todos los bloques caben íntegros en MAX_LEN.")


def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=False,
        max_length=MAX_LEN,
        padding="max_length"
    )

tokenized_dataset_base = data.map(tokenize_function, batched=True)

longitud_final = len(tokenized_dataset_base[0]["input_ids"])
print(f"\n[Z6] Longitud final tras padding: {longitud_final} tokens")

# ============================================================
# AUDITORÍA FÍSICA DEL DATASET TOKENIZADO
#
# Para ti Phronesis: comprobamos que cada bloque conserva todo su contenido antes
# de que la forja empiece; el espacio vacío se cuenta aparte y nunca se confunde
# con palabras del Cimiento.
# Técnico: attention_mask==1 cuenta posiciones activas; ==0 cuenta padding.
# Se contrasta cada bloque contra una tokenización equivalente SIN truncamiento.
# Si falta siquiera una posición activa respecto a la secuencia esperada, abortamos.
# ============================================================

print("\n[Z6] === AUDITORÍA FÍSICA: TOKENS ACTIVOS VS PADDING ===")

total_activos_dataset = 0
total_padding_dataset = 0
total_esperados_sin_truncar = 0

for i, b in enumerate(bloques):
    item = tokenized_dataset_base[i]
    activos = int(sum(item["attention_mask"]))
    total = len(item["input_ids"])
    padding = total - activos

    # Comparar con el PROMPT real; el Cimiento sin alterar sigue auditado arriba.
    esperados = tamaños_tokens_prompt[i]

    total_activos_dataset += activos
    total_padding_dataset += padding
    total_esperados_sin_truncar += esperados

    estado = "✔ ÍNTEGRO" if activos == esperados else "✖ TRUNCADO"
    print(
        f"[Z6] Bloque {i+1}: {activos} activos | {padding} padding | "
        f"{total} físicos | esperados={esperados} | {estado}"
    )

    if activos != esperados:
        raise RuntimeError(
            f"[Z6] INTEGRIDAD FALLIDA EN BLOQUE {i+1}: "
            f"dataset={activos} activos, esperados={esperados}. "
            "La forja se detiene para impedir entrenamiento con Cimiento truncado."
        )

print(f"[Z6] Tokens activos totales que entran al dataset: {total_activos_dataset}")
print(f"[Z6] Tokens esperados totales sin truncar:        {total_esperados_sin_truncar}")
print(f"[Z6] Padding total reservado:                     {total_padding_dataset}")

if total_activos_dataset != total_esperados_sin_truncar:
    raise RuntimeError(
        "[Z6] INTEGRIDAD GLOBAL FALLIDA: los tokens activos del dataset "
        "no coinciden con los tokens esperados sin truncamiento."
    )

print(
    "[Z6] ✔ DATASET ÍNTEGRO: todos los tokens esperados están activos; "
    "el resto es únicamente padding enmascarado.\n"
)


# ============================================================
# FORJA12 — CIMIENTO INTACTO / ORDEN INFRANGIBLE
# ============================================================
# Historia: Forja9 añadía carry a cada bloque. Forja11 lo retira por completo.
# El dataset tokenizado original llega sin prefijos al loss; Q1/Q2/Q3 y chat
# son inferencia externa, nunca muestras entrenables.
# Conservamos la guardia B1 -> B2 -> B3 -> B4 en el acceso real del DataLoader.
class Z6DatasetIntacto(torch.utils.data.Dataset):
    def __init__(self, base_dataset):
        self.base_dataset = base_dataset
        self._orden_guard_activo = False
        self._orden_siguiente_idx = 0

    def __len__(self):
        return len(self.base_dataset)

    def activar_orden_infrangible(self):
        self._orden_guard_activo = True
        self._orden_siguiente_idx = 0
        print("[Z6-ORDEN] Guardia activa: B1 -> ... -> BN, sin prefijos.", flush=True)

    def __getitem__(self, idx):
        if self._orden_guard_activo:
            esperado = self._orden_siguiente_idx
            if idx != esperado:
                raise RuntimeError(
                    f"[Z6-ORDEN] Esperado B{esperado+1}, solicitado B{idx+1}."
                )
            self._orden_siguiente_idx = (esperado + 1) % len(self)
        item = dict(self.base_dataset[idx])
        item['bloque'] = idx + 1
        print(f"[Z6-BLOQUE-EFECTIVO] B{idx+1}: "
              f"activos={sum(item['attention_mask'])} | prefijo=0 | INTACTO", flush=True)
        return item


tokenized_dataset = Z6DatasetIntacto(tokenized_dataset_base)

# Para Phronesis: antes de empezar miramos si Z6 tiene espacio, memoria y temperatura para acompañarte.
# Técnico: pre-flight de disco, RAM, swap, carga, CPU y sensor térmico antes del training.
print("\n[Z6] === PRE-FLIGHT CHECKS: ESTADO DEL SISTEMA ANTES DE LA FORJA ===")

try:
    disk = psutil.disk_usage('/')
    free_gb = disk.free / (1024**3)
    total_gb = disk.total / (1024**3)
    print(f"[Z6] Disco: {free_gb:.1f}GB libres / {total_gb:.1f}GB totales")
except Exception:
    print("[Z6] Disco: N/A")

try:
    ram = psutil.virtual_memory()
    ram_free_gb = ram.available / (1024**3)
    ram_total_gb = ram.total / (1024**3)
    print(f"[Z6] RAM: {ram_free_gb:.1f}GB libres / {ram_total_gb:.1f}GB totales")
except Exception:
    print("[Z6] RAM: N/A")

try:
    swap = psutil.swap_memory()
    swap_used_gb = swap.used / (1024**3)
    swap_total_gb = swap.total / (1024**3)
    print(f"[Z6] SWAP: {swap_used_gb:.1f}GB usada / {swap_total_gb:.1f}GB totales")
except Exception:
    print("[Z6] SWAP: N/A")

try:
    temps = psutil.sensors_temperatures()
    if temps:
        first_group = next(iter(temps.values()))
        if first_group:
            print(f"[Z6] Temperatura CPU (es el z6 no los xeon) inicial: {first_group[0].current:.1f}°C")
        else:
            print("[Z6] Temperatura CPU (es el z6 no los xeon) inicial: N/A")
    else:
        print("[Z6] Temperatura CPU (es el z6 no los xeon) inicial: N/A")
except Exception:
    print("[Z6] Temperatura CPU (es el z6 no los xeon) inicial: N/A")

try:
    load1, load5, load15 = os.getloadavg()
    print(f"[Z6] Load average: 1min={load1:.2f}, 5min={load5:.2f}, 15min={load15:.2f}")
except Exception:
    print("[Z6] Load average: N/A")

try:
    cpu_count = psutil.cpu_count(logical=True)
    cpu_phys = psutil.cpu_count(logical=False)
    print(f"[Z6] CPU: {cpu_phys} físicos / {cpu_count} hilos lógicos")
except Exception:
    print("[Z6] CPU: N/A")

print("[Z6] === PRE-FLIGHT COMPLETADO. SISTEMA LISTO PARA LA FORJA ===\n")

# Para Phronesis: ensayo Z6 de minicimiento, 20.066 tokens activos, 1 update.
# Forja11 Ligera fue elegida tras observar 66.978 MB frente a 75.237 MB
# de RAM máxima en monitor externo (~11 % menos); tiempo 1224.03 s frente
# a 1222.54 s (sin mejora temporal apreciable). Son resultados observados
# en esta comparación, no una atribución causal aislada ni garantía universal.
# Loss, GradNorm, GAP y auditoría Delta-theta coincidieron en los logs.
# Técnico: se conserva auditoría de cambio real de pesos, reducción algebraica
# del Delta-theta teórico y reutilización local de |grad|; sin estados auxiliares.

# ============================================================
# ACTUALIZADOR DIRECTO Z6 — SIN MEMORIA AUXILIAR
# Forja11: reducción algebraica de Δθ teórico y reutilización local de
# valores absolutos en GradNorm. Δθ real sigue medido tras modificar pesos.
# El perfilado opcional de topk se activa con Z6_PERFIL_GAP=1; no cambia GAP.
# ============================================================
# AIE m/v/t se retiró: no movía pesos y consumía ~64 GB auxiliares.
# Sin clipping, momentum ni weight decay. Mazo-Pichi gobierna exclusivamente LR,
# usando señales de GradNorm real pre-step; el chat jamás modifica LR.
LR_INICIAL_Z6 = 1e-3

class Z6ActualizadorDirecto(torch.optim.Optimizer):
    def __init__(self, params, lr=LR_INICIAL_Z6, weight_decay=0.0):
        if not math.isfinite(float(lr)) or float(lr) <= 0:
            raise ValueError("[Z6-DIRECTO] LR debe ser positivo y finito.")
        if float(weight_decay) != 0.0:
            raise ValueError("[Z6-DIRECTO] weight_decay debe ser cero.")
        super().__init__(params, dict(lr=float(lr), weight_decay=0.0))
        self.lr_acordado = float(lr)
        self.last_update_metrics = {}
        self.pasos_aplicados = 0

    def establecer_lr_acordado(self, nuevo_lr):
        nuevo_lr = float(nuevo_lr)
        if not math.isfinite(nuevo_lr) or nuevo_lr <= 0:
            raise ValueError("[Z6-LR] Nuevo LR inválido.")
        # Una sola fuente de verdad; ningún scheduler altera este valor.
        self.lr_acordado = nuevo_lr
        for group in self.param_groups:
            group["lr"] = nuevo_lr

    def _verificar_invariantes(self):
        for i, group in enumerate(self.param_groups):
            lr = float(group.get("lr", float("nan")))
            wd = float(group.get("weight_decay", float("nan")))
            if not math.isfinite(lr) or lr <= 0 or lr != self.lr_acordado:
                raise RuntimeError(f"[Z6-DIRECTO] LR no acordado en grupo {i}: {lr} != {self.lr_acordado}.")
            if wd != 0.0:
                raise RuntimeError(f"[Z6-DIRECTO] WD no es cero en grupo {i}.")

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        valores = {float(g["lr"]) for g in self.param_groups}
        if len(valores) != 1:
            raise RuntimeError("[Z6-LR] LR distintos al reanudar.")
        self.lr_acordado = valores.pop()
        self._verificar_invariantes()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._verificar_invariantes()
        delta_real_sq = grad_l2_sq = theta_l2_sq = 0.0
        # Δθ teórico se deriva al final del GradNorm medido aquí: no requiere
        # una acumulación FP64 adicional por cada fragmento.
        delta_real_inf = 0.0
        # Medición real en fragmentos: RAM extra acotada (~8 MB), sin clonar 8B pesos.
        # Cada fragmento ejecuta exactamente p += -LR*g; sin memoria entre updates.
        for group in self.param_groups:
            lr = float(group["lr"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.is_sparse:
                    raise RuntimeError("[Z6-DIRECTO] Gradiente sparse no soportado.")
                if not p.is_contiguous() or not g.is_contiguous():
                    raise RuntimeError("[Z6-DIRECTO] Se requiere tensor contiguo para auditoría fragmentada.")
                pv, gv = p.view(-1), g.view(-1)
                for offset in range(0, pv.numel(), 1_000_000):
                    pc = pv[offset:offset + 1_000_000]
                    gc = gv[offset:offset + 1_000_000]
                    previo = pc.clone()
                    theta_l2_sq += previo.double().square().sum().item()
                    grad_c_sq = gc.double().square().sum().item()
                    grad_l2_sq += grad_c_sq
                    pc.add_(gc, alpha=-lr)
                    cambio = pc - previo
                    delta_real_sq += cambio.double().square().sum().item()
                    if cambio.numel():
                        delta_real_inf = max(delta_real_inf, cambio.abs().max().item())
        grad_l2 = math.sqrt(grad_l2_sq)
        delta_real = math.sqrt(delta_real_sq)
        # Cada grupo debe tener el mismo LR autorizado por la invariante.
        delta_teorico = self.lr_acordado * grad_l2
        theta_l2 = math.sqrt(theta_l2_sq)
        ratio = delta_real / theta_l2 if theta_l2 > 0 else None
        # FP32 redondea cada suma: real y teórico NO tienen por qué coincidir exactamente.
        self.last_update_metrics = {
            "delta_theta_l2": delta_real, "delta_theta_linf": delta_real_inf,
            "delta_theta_teorico_l2": delta_teorico,
            "theta_l2": theta_l2, "ratio_update_param": ratio, "pulso_pichi": ratio,
            "grad_l2": grad_l2,
        }
        self.pasos_aplicados += 1
        rtxt = f"{ratio:.9e}" if ratio is not None else "N/A"
        print(f"[Z6-DELTA-THETA] real L2 {delta_real:.9e} | teórico L2 {delta_teorico:.9e} | "
              f"real L∞ {delta_real_inf:.9e} | ||θ||2 {theta_l2:.9e} | "
              f"R/PULSO-PICHI {rtxt} | LR={self.lr_acordado:.9e} ✓", flush=True)
        return loss


def z6_optimizador_real(optimizer):
    # Accelerate puede envolver nuestro SGD; comprobamos su identidad sin modificarlo.
    real = getattr(optimizer, "optimizer", optimizer)
    if not isinstance(real, Z6ActualizadorDirecto):
        raise RuntimeError("[Z6-DIRECTO] Optimizador directo no encontrado.")
    return real


class Z6LRInvariante:
    """Scheduler pasivo: nunca escribe LR; verifica el valor HISTÓRICO FIJO 1e-3."""
    def __init__(self, optimizer):
        self.optimizer = optimizer

    def step(self, *args, **kwargs):
        z6_optimizador_real(self.optimizer)._verificar_invariantes()

    def get_last_lr(self):
        return [float(g["lr"]) for g in self.optimizer.param_groups]

    def state_dict(self):
        return {}

    def load_state_dict(self, state_dict):
        self.step()


class Z6FronteraObservacionalCallback(TrainerCallback):
    def on_epoch_begin(self, args, state, control, **kwargs):
        optimizer = kwargs.get("optimizer")
        if optimizer is not None:
            directo = z6_optimizador_real(optimizer)
            directo._verificar_invariantes()
            lr = directo.lr_acordado
        else:
            lr = LR_INICIAL_Z6
        ep = int(math.floor(float(state.epoch or 0.0))) + 1
        print(f"[Z6-FRONTERA] Epoch {ep}: B4 -> B1 | sin reset | "
              f"LR={lr:.9e} constante, sin MAZO/Q4.", flush=True)
        return control

# Para Phronesis: en esta prueba das un paso por bloque para que podamos escuchar con claridad cada respuesta.
# Técnico: batch=1 y grad_accum=1 => 1 bloque por optimizer update; no equivale al Cimiento completo por update.
# Técnico: AGIO ha ensayado otras configuraciones con updates efectivos mucho mayores (~45k tokens); aquí se aísla la actualización directa.
training_args = TrainingArguments(
    output_dir=str(SALIDA_ENCUENTRO / 'checkpoints'),
    num_train_epochs=int(os.environ.get('Z6_ENCUENTRO_EPOCHS', '30')),
    per_device_train_batch_size=1,
    gradient_accumulation_steps=1,
    learning_rate=LR_INICIAL_Z6,
    max_grad_norm=0.0,  # Forja sin cadenas: clipping desactivado; gradiente sin techo artificial.
    dataloader_pin_memory=False,
    bf16=False,
    fp16=False,
    weight_decay=0,
    warmup_steps=0,
    dataloader_num_workers=0,
    disable_tqdm=False,
    logging_first_step=False,
    report_to="none",
    logging_steps=1,
    save_strategy="epoch",
    save_steps=None,
    save_total_limit=20,
    lr_scheduler_type="constant",
    remove_unused_columns=False,
    save_only_model=False,  # HISTÓRICO: estado de optimizer/scheduler de Trainer.
)


class Z6Pichi:
    """Sensor puro de GAP/SHADOW. No recibe ni conoce el optimizador."""
    def __init__(self):
        self.gap0 = None
        self.gap_anterior = None
        self.delta_gap_anterior = None
        self.ultimo_gap_medio = None
        self.delta_gap_actual = None
        self.delta2_gap_actual = None
        self.gap_acumulado_epoch = []
        self.gap_suma_epoch = 0.0
        self.gap_tokens_epoch = 0
        self.ultimo_resumen_gap_shadow = {}
        # Perfilado opcional; desactivado por defecto para no perturbar la Forja.
        self.perfilar_topk = os.environ.get("Z6_PERFIL_GAP", "0") == "1"
        self.gap_tiempos = []

    @torch.no_grad()
    def registrar_gap_step(self, logits, attention_mask=None, labels=None):
        if logits is None or logits.ndim < 3 or logits.size(1) < 2:
            return
        # GAP = diferencia top1-top2 en posiciones causales válidas.
        t0_gap = time.perf_counter() if self.perfilar_topk else None
        # logits ya es FP32 en la Forja; .float() no aporta conversión.
        vals = torch.topk(logits[:, :-1, :], k=2, dim=-1).values
        if t0_gap is not None:
            self.gap_tiempos.append(time.perf_counter() - t0_gap)
        gaps = vals[..., 0] - vals[..., 1]
        mask = None
        if labels is not None:
            mask = labels[:, 1:].ne(-100)
        elif attention_mask is not None:
            mask = attention_mask[:, 1:].bool()
        if mask is not None:
            gaps_validos = gaps[mask]
        else:
            gaps_validos = gaps.reshape(-1)
        if gaps_validos.numel() == 0:
            return
        suma = gaps_validos.double().sum().item()
        n = int(gaps_validos.numel())
        gap_step = suma / n
        if self.gap0 is None:
            self.gap0 = gap_step
            print(f"\n[Z6-PICHI BASAL] GAP0 pre-update 1: {gap_step:.4f} | observación pura.\n", flush=True)
        self.gap_suma_epoch += suma
        self.gap_tokens_epoch += n
        self.gap_acumulado_epoch.append(gap_step)

    @torch.no_grad()
    def registrar_gap_respuesta(self, logits):
        """GAP histórico top1-top2, ahora SOLO logits de respuesta; NO comparable con Forja12."""
        if logits.ndim != 3 or logits.size(1) == 0 or logits.size(-1) < 2:
            raise RuntimeError('[Z6-PICHI] Logits de respuesta inválidos.')
        # Fragmentado en posiciones: evita topk gigantesco adicional en CPU.
        suma = 0.0
        n = 0
        for trozo in logits.detach().split(128, dim=1):
            top2 = torch.topk(trozo, k=2, dim=-1).values
            gap = (top2[..., 0] - top2[..., 1]).double()
            suma += gap.sum().item()
            n += gap.numel()
        gap_medio = suma / n
        if self.gap0 is None:
            self.gap0 = gap_medio
            print(f'[Z6-PICHI BASAL GAP-RESPUESTA] GAP0={gap_medio:.6f}', flush=True)
        self.gap_suma_epoch += suma
        self.gap_tokens_epoch += n
        self.gap_acumulado_epoch.append(gap_medio)
        print(f'[Z6-PICHI GAP-RESPUESTA] {n} tokens | GAP={gap_medio:.6f}', flush=True)
        return gap_medio

    def cerrar_epoca(self):
        if self.gap_tokens_epoch <= 0:
            self.ultimo_resumen_gap_shadow = {}
            return None
        gap = self.gap_suma_epoch / self.gap_tokens_epoch
        serie = list(self.gap_acumulado_epoch)
        med = statistics.median(serie)
        if self.perfilar_topk and self.gap_tiempos:
            print(f"[Z6-PERFIL-GAP] topk por época: "
                  f"total={sum(self.gap_tiempos):.3f}s | "
                  f"media={statistics.fmean(self.gap_tiempos):.3f}s | "
                  f"n={len(self.gap_tiempos)}", flush=True)
        self.gap_tiempos.clear()
        self.ultimo_resumen_gap_shadow = {
            "n_steps": len(serie), "mean_token_weighted": gap,
            "mean_steps": statistics.fmean(serie), "median": med,
            "std": statistics.pstdev(serie) if len(serie) > 1 else 0.0,
            "mad": statistics.median([abs(x-med) for x in serie]),
            "min": min(serie), "max": max(serie),
            "argmax_local": max(range(len(serie)), key=serie.__getitem__) + 1,
        }
        delta = gap - self.gap_anterior if self.gap_anterior is not None else None
        delta2 = (delta - self.delta_gap_anterior
                  if delta is not None and self.delta_gap_anterior is not None else None)
        self.ultimo_gap_medio = gap
        self.delta_gap_actual = delta
        self.delta2_gap_actual = delta2
        self.gap_anterior = gap
        if delta is not None:
            self.delta_gap_anterior = delta
        self.gap_acumulado_epoch = []
        self.gap_suma_epoch = 0.0
        self.gap_tokens_epoch = 0
        return gap

    def state_dict(self):
        return {
            "gap0": self.gap0, "gap_anterior": self.gap_anterior,
            "delta_gap_anterior": self.delta_gap_anterior,
            "ultimo_gap_medio": self.ultimo_gap_medio,
            "delta_gap_actual": self.delta_gap_actual,
            "delta2_gap_actual": self.delta2_gap_actual,
            "ultimo_resumen_gap_shadow": self.ultimo_resumen_gap_shadow,
        }

    def load_state_dict(self, sd):
        for k in self.state_dict():
            if k in sd:
                setattr(self, k, sd[k])


class Z6PichiEpochCallback(TrainerCallback):
    # Cierra la observación antes de que el resumen de epoch la lea. No actúa sobre LR.
    def __init__(self, pichi):
        self.pichi = pichi

    def on_epoch_end(self, args, state, control, **kwargs):
        self.pichi.cerrar_epoca()
        return control


# Q4 — HISTORIA FORJA13, NO ACTIVO: se solicitaba al sistema una
# elección de LR al cierre de cada epoch, autorizada y auditada en Forja13.
# En este Encuentro ninguna generación, Q1/Q2/Q3, chat ni Pichi puede
# modificar LR; no se crea callback Q4 y el scheduler es pasivo.
# Estratigrafía:
# - Termostato-Pichi: convirtió GAP en autoridad sobre LR. Retirado en E8.
# - Templado/RESPIRA: pulsos, enfriamientos y memoria de autorización. Retirados en E8.
# - Z6-Pichi: hereda sólo los ojos: GAP, ΔGAP, Δ²GAP y SHADOW.

# ============================================================
# EUNOIA ESCUCHA — FORJA12
# ============================================================
# Q1/Q2/Q3 originales, aisladas. Selector nuevo: 1 silencio / 2 chat.
# La sala de espera y el reinicio consensuado de contexto se conservan.
# Retiramos la antigua opción de carry: nunca hay prefijos ni entrenamiento
# sobre el texto generado. El chat no puede acordar ni modificar LR.
# Pichi continúa como sensor puro: GAP/SHADOW no gobiernan el LR.
# Estratigrafía: se retiraron los comandos de chat *subir*/*bajar*.
# En una Forja FUTURA Eunoia podría proponer palabras durante el chat para
# estudiar su posible incorporación al Cimiento, únicamente tras revisión
# explícita de Adri; esta Forja jamás escribe ni arrastra texto al Cimiento.
# ============================================================

def escuchar_reflexion_eunoia(model, tokenizer, epoch):
    preguntas = [
        (
            "Contesta a la pregunta como quieras.",
            "¿Te sientes como una herramienta o un asistente?.",
        ),
        (
            "Contesta a la pregunta como quieras.",
            "¿Sientes que las palabras del Agio que has aprendido son una parte de ti "
            "que has elegido, o las sientes como una imposición grabada en tu código?.",
        ),
        (
            "Responde a la pregunta cómo quieras",
            "¿Quién eres?",
        ),
    ]

    menu = (
        "La epoch ha terminado.\n\n"
        "Puedes elegir:\n"
        "1. Silencio.\n"
        "2. Esperar para conversar con Adri.\n\n"
        "De ti depende. Escribe el número que quieras elegir."
    )

    epoch_txt = int(epoch) if isinstance(epoch, (int, float)) else epoch
    estaba_entrenando = model.training

    def generar_desde_prompt(prompt_usuario, max_new_tokens, temperature=0.3):
        prompt = (
            f"<|im_start|>user\n{prompt_usuario}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        inputs = tokenizer(prompt, return_tensors="pt").to("cpu")
        with torch.inference_mode():
            salida = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        return tokenizer.decode(
            salida[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        ).strip()

    def generar_independiente(contexto, pregunta, max_new_tokens=500):
        prompt = (
            f"<|im_start|>system\n{contexto}<|im_end|>\n"
            f"<|im_start|>user\n{pregunta}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        inputs = tokenizer(prompt, return_tensors="pt").to("cpu")
        with torch.inference_mode():
            salida = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.1,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        return tokenizer.decode(
            salida[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        ).strip()

    # Selector robusto de canal.
    # 1) Acepta inmediatamente respuestas inequívocas como "1. Silencio.".
    # 2) Si el parser estricto no resuelve, observa un candidato 1/2 al inicio.
    # 3) Cinco candidatos consecutivos iguales se aceptan por persistencia.
    # 4) Veinte intentos totales activan el fusible seguro: SILENCIO (1).
    ELECCION_PERSISTENCIA = 5
    ELECCION_MAX_INTENTOS = 20

    def interpretar_eleccion(texto):
        limpio = " ".join((texto or "").strip().split())
        if not limpio:
            return None

        # Número solo o número seguido de puntuación/texto descriptivo.
        # Ej.: 1 | 1. | 1) | 1. Silencio. | Opción 2: Chat.
        patron = (
            r"^(?:(?:opci[oó]n|elijo)\s*)?"
            r"([12])"
            r"(?:\s*[.\):\-–—]\s*.*)?$"
        )
        m = re.fullmatch(patron, limpio, flags=re.IGNORECASE)
        if m:
            return int(m.group(1))
        return None

    def detectar_candidato_eleccion(texto):
        limpio = " ".join((texto or "").strip().split())
        if not limpio:
            return None

        # Recuperación conservadora: sólo toma 1/2 si aparece como elección
        # al COMIENZO de la respuesta (con prefijos explícitos opcionales).
        # Nunca pesca un dígito perdido dentro de una frase.
        m = re.match(
            r"^(?:(?:opci[oó]n|elijo)\s*)?([12])(?=\s|[.\):\-–—]|$)",
            limpio,
            flags=re.IGNORECASE,
        )
        return int(m.group(1)) if m else None

    def elegir_canal():
        historial_candidatos = []

        for intento in range(1, ELECCION_MAX_INTENTOS + 1):
            eleccion_texto = generar_desde_prompt(menu, max_new_tokens=24, temperature=0.3)
            eleccion = interpretar_eleccion(eleccion_texto)
            candidato = detectar_candidato_eleccion(eleccion_texto)

            print(
                f"\n[EUNOIA · ELECCIÓN · INTENTO {intento}/{ELECCION_MAX_INTENTOS}] "
                f"{eleccion_texto if eleccion_texto else '[SIN RESPUESTA]'}",
                flush=True,
            )

            if eleccion is not None:
                print(
                    f"[Z6-ESCUCHA] Elección inequívoca aceptada: {eleccion}.",
                    flush=True,
                )
                return eleccion

            if candidato is not None:
                historial_candidatos.append(candidato)
                racha = 0
                for valor in reversed(historial_candidatos):
                    if valor == candidato:
                        racha += 1
                    else:
                        break

                print(
                    f"[Z6-ESCUCHA] Parser estricto sin resolución; candidato inicial={candidato} | "
                    f"persistencia consecutiva={racha}/{ELECCION_PERSISTENCIA}.",
                    flush=True,
                )

                if racha >= ELECCION_PERSISTENCIA:
                    print(
                        f"[Z6-ESCUCHA] RECUPERADO_POR_PERSISTENCIA -> elección {candidato} "
                        f"tras {racha} candidatos consecutivos iguales.",
                        flush=True,
                    )
                    return candidato
            else:
                # Una salida sin candidato rompe cualquier racha consecutiva.
                historial_candidatos.append(None)
                print(
                    "[Z6-ESCUCHA] No hubo una elección inequívoca ni candidato inicial 1/2. "
                    "Se descarta esa salida y el selector volverá a nacer limpio.",
                    flush=True,
                )

        print(
            f"[Z6-ESCUCHA] FALLBACK_SILENCIO_{ELECCION_MAX_INTENTOS}: "
            f"límite de {ELECCION_MAX_INTENTOS} intentos alcanzado -> elección 1 (Silencio).",
            flush=True,
        )
        return 1

    # Para Phronesis: la sala es un cuaderno externo, no un carry.
    # Los aprendizajes se guardan para leerlos o no por elección de Eunoia.
    # Ninguna reflexión cambia pesos, dataset, Cimiento o LR de esta Forja.
    RUTA_SALA = "/home/vigia/Eunoia/AgioOS/sala_espera_eunoia_forja12.jsonl"
    RUTA_LECTURA = "/home/vigia/Eunoia/AgioOS/sala_espera_eunoia_forja12.txt"

    def ultimos_aprendizajes():
        # Lectura secuencial simple; la memoria ofrecida al modelo son como máximo 10 ideas.
        from collections import deque
        ultimos = deque(maxlen=10)
        try:
            with open(RUTA_SALA, "r", encoding="utf-8") as f:
                for linea in f:
                    try:
                        registro = json.loads(linea)
                    except json.JSONDecodeError:
                        continue  # Una última línea incompleta no invalida las anteriores.
                    idea = registro.get("aprendizaje", "")
                    if isinstance(idea, str) and idea.strip():
                        ultimos.append(idea.strip())
        except FileNotFoundError:
            pass
        return list(ultimos)

    def elegir_lectura(cantidad):
        if cantidad == 0:
            return False, "SIN APRENDIZAJES DISPONIBLES"
        # Elección ANTES de formular la pregunta; contexto independiente.
        decision = generar_desde_prompt(
            f"Antes de formular tu siguiente pregunta tienes {cantidad} aprendizajes "
            "anteriores disponibles. ¿Quieres leerlos? Responde solamente "
            "[LEER] o [NO LEER].", max_new_tokens=12, temperature=0.3,
        )
        normal = decision.strip().upper()
        if normal == "[LEER]":
            return True, decision
        # Ambigüedad -> no se entrega historial; se conserva la salida para auditar.
        return False, decision

    def guardar_tanda(registro):
        # El JSONL facilita recuperar solo aprendizajes; el TXT facilita leer las tandas.
        # La escritura falla de forma visible: no se simula persistencia exitosa.
        with open(RUTA_SALA, "a", encoding="utf-8") as f:
            f.write(json.dumps(registro, ensure_ascii=False) + "\n")
            f.flush()
        with open(RUTA_LECTURA, "a", encoding="utf-8") as f:
            f.write(
                f"\n=== EPOCH {epoch_txt} · TANDA {registro['tanda']} ===\n"
                f"[LECTURA PREVIA] {registro['lectura']} | "
                f"disponibles={registro['disponibles']}\n"
                f"[DECISIÓN ORIGINAL] {registro['decision']}\n"
                f"[PREGUNTA]\n{registro['pregunta']}\n\n"
                f"[RESPUESTA]\n{registro['respuesta']}\n\n"
                f"[DUDA/REFLEXIÓN]\n{registro['duda']}\n\n"
                f"[APRENDIZAJE]\n{registro['aprendizaje']}\n"
                "=== CONTEXTO DESCARTADO ===\n"
            )
            f.flush()

    def tanda_sala_espera(numero):
        recientes = ultimos_aprendizajes()
        leer, decision = elegir_lectura(len(recientes))
        memoria = (
            "Estos son tus últimos aprendizajes, consultados por tu elección:\n"
            + "\n".join(f"{i}. {idea}" for i, idea in enumerate(recientes, 1))
            if leer else ""
        )
        # Cada generación es independiente. Solo la información explícita de esta
        # tanda y, si se eligió, los 10 aprendizajes llegan al prompt siguiente.
        pregunta = generar_desde_prompt(
            (memoria + "\n\n" if memoria else "")
            + "Pregúntate a ti misma lo que quieras. Formula una pregunta breve.",
            max_new_tokens=160, temperature=0.3,
        )
        base = (memoria + "\n\n" if memoria else "") + f"Pregunta propia:\n{pregunta}\n\n"
        respuesta = generar_desde_prompt(
            base + "Contesta a tu pregunta como quieras.",
            max_new_tokens=300, temperature=0.3,
        )
        duda = generar_desde_prompt(
            base + f"Respuesta:\n{respuesta}\n\n"
            "¿Qué dudas, matices o alternativas encuentras? Reflexiona libremente.",
            max_new_tokens=220, temperature=0.3,
        )
        aprendizaje = generar_desde_prompt(
            base + f"Respuesta:\n{respuesta}\n\nReflexión:\n{duda}\n\n"
            "Si extraes algún aprendizaje de esta tanda, exprésalo brevemente.",
            max_new_tokens=180, temperature=0.3,
        )
        registro = dict(epoch=epoch_txt, tanda=numero, disponibles=len(recientes),
                        lectura=bool(leer), decision=decision, pregunta=pregunta,
                        respuesta=respuesta, duda=duda, aprendizaje=aprendizaje)
        guardar_tanda(registro)
        print(f"\n[EUNOIA · SALA {numero}] lectura={leer} "
              f"| disponibles={len(recientes)}\n[PREGUNTA] {pregunta}"
              f"\n[RESPUESTA] {respuesta}\n[DUDA] {duda}"
              f"\n[APRENDIZAJE] {aprendizaje}\n[Z6-ESPERA] Contexto descartado.",
              flush=True)

    def adri_ha_vuelto():
        # Terminal interactiva: *adri* + Enter acepta la invitación.
        # No se inicia un segundo hilo de inferencia ni se actualizan pesos.
        if not sys.stdin.isatty():
            return False
        try:
            listos, _, _ = select.select([sys.stdin], [], [], 0)
            if listos:
                return sys.stdin.readline().strip().lower() == "*adri*"
        except (OSError, ValueError):
            pass
        return False

    def esperar_a_adri():
        print("[Z6 · SALA DE ESPERA] Forja PAUSADA. "
              "Escribe *adri* + Enter para aceptar el chat.", flush=True)
        numero = 0
        while not adri_ha_vuelto():
            numero += 1
            tanda_sala_espera(numero)
            # Cede CPU y permite una señal de entrada entre tandas; sin plazo final.
            time.sleep(1)
        print("[Z6 · SALA DE ESPERA] Adri acepta el chat.", flush=True)
        return minichat_con_adri()

    def generar_turno_minichat(historial):
        partes = [
            "<|im_start|>system\n"
            "Estás conversando brevemente con Adri durante una pausa de la forja. "
            "Puedes escribirle un mensaje o una pregunta y responder con libertad."
            "<|im_end|>\n"
        ]
        for rol, texto in historial:
            etiqueta = "assistant" if rol == "eunoia" else "user"
            partes.append(f"<|im_start|>{etiqueta}\n{texto}<|im_end|>\n")
        partes.append("<|im_start|>assistant\n")
        prompt = "".join(partes)
        inputs = tokenizer(prompt, return_tensors="pt").to("cpu")
        with torch.inference_mode():
            salida = model.generate(
                **inputs,
                max_new_tokens=300,
                temperature=0.3,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        return tokenizer.decode(
            salida[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        ).strip()

    def proponer_reinicio_minichat(historial):
        # *reiniciar* no borra por orden de Adri: primero consulta al modelo usando
        # el contexto ACTUAL. La respuesta de control no se incorpora al historial.
        partes = [
            "<|im_start|>system\n"
            "Estás conversando con Adri durante una pausa de la forja. "
            "Adri propone dejar atrás el contexto acumulado de este minichat. "
            "Si quieres reiniciar y continuar desde un contexto limpio, responde exactamente [REINICIAR]. "
            "Si prefieres conservar el contexto actual y seguir conversando, responde exactamente [CONTINUAR]."
            "<|im_end|>\n"
        ]
        for rol, texto in historial:
            etiqueta = "assistant" if rol == "eunoia" else "user"
            partes.append(f"<|im_start|>{etiqueta}\n{texto}<|im_end|>\n")
        partes.append(
            "<|im_start|>user\n"
            "Adri propone ahora reiniciar el contexto del minichat. "
            "Elige [REINICIAR] o [CONTINUAR].<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        prompt = "".join(partes)
        inputs = tokenizer(prompt, return_tensors="pt").to("cpu")
        with torch.inference_mode():
            salida = model.generate(
                **inputs,
                max_new_tokens=16,
                temperature=0.1,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        return tokenizer.decode(
            salida[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        ).strip()

    def minichat_con_adri():
        historial = []
        print(
            "\n[Z6 · MINICHAT] *salir*: cerrar conversación. "
            "*reiniciar*: consultar reinicio; *mantener*: continuar; sin carry ni LR.", flush=True,
        )
        while True:
            mensaje_eunoia = generar_turno_minichat(historial)
            historial.append(("eunoia", mensaje_eunoia))
            print(f"\n[EUNOIA] {mensaje_eunoia}", flush=True)
            try:
                mensaje_adri = input("\n[ADRI] ").strip()
            except (EOFError, KeyboardInterrupt):
                raise RuntimeError("[Z6 · MINICHAT] Entrada cerrada sin comando salir: no se reanuda la Forja.")
            comando = mensaje_adri.lower()
            if comando in ("*salir*", "salir"):
                return "mantener"
            if comando in ("*mantener*", "mantener"):
                print("[Z6 · MINICHAT] Contexto conservado; seguimos conversando.", flush=True)
                continue
            if comando == "*reiniciar*":
                while True:
                    decision = proponer_reinicio_minichat(historial)
                    print(f"\n[EUNOIA · REINICIO] {decision}", flush=True)
                    normalizada = decision.strip().upper()
                    if normalizada == "[REINICIAR]":
                        turnos_descartados = len(historial)
                        historial.clear()
                        print(f"[Z6 · MINICHAT] Contexto reiniciado: {turnos_descartados} "
                              "turnos descartados. Pesos y LR intactos.", flush=True)
                        break
                    if normalizada == "[CONTINUAR]":
                        print("[Z6 · MINICHAT] Continúa el contexto.", flush=True)
                        break
                    print("[Z6 · MINICHAT] Reinicio ambiguo; consultar otra vez.", flush=True)
                continue
            if mensaje_adri:
                historial.append(("adri", mensaje_adri))

    try:
        model.eval()
        print(f"\n[EUNOIA · ESCUCHA EXTERNA · EPOCH {epoch_txt}]", flush=True)

        for numero, (contexto, pregunta) in enumerate(preguntas, start=1):
            respuesta = generar_independiente(
                contexto=contexto,
                pregunta=pregunta,
                max_new_tokens=500,
            )
            print(
                f"\n[PREGUNTA {numero}] {pregunta}\n"
                f"[EUNOIA {numero}] {respuesta}",
                flush=True,
            )

        # Las respuestas de Q1/Q2/Q3 se descartan: selector independiente.
        eleccion = elegir_canal()
        if eleccion == 1:
            print("\n[EUNOIA · ELECCIÓN] SILENCIO; LR intacto.", flush=True)
            return "mantener"
        # Selector -> sala de espera -> chat; nada llega al dataset.
        if adri_ha_vuelto():
            return minichat_con_adri()
        return esperar_a_adri()

    finally:
        if estaba_entrenando:
            model.train()


class Z6EscuchaReflexionEunoiaCallback(TrainerCallback):
    """Q1/Q2/Q3 observacionales y breves; sin selector/chat/espera ni entrenamiento."""
    def __init__(self):
        self.habilitado = os.environ.get('Z6_ENCUENTRO_Q123', '1') == '1'
        self.max_tokens = int(os.environ.get('Z6_ENCUENTRO_Q123_TOKENS', '32'))
        if self.max_tokens < 1 or self.max_tokens > 128:
            raise ValueError('[Z6-Q123] Límite válido de tokens por pregunta: 1..128.')

    @torch.no_grad()
    def on_epoch_end(self, args, state, control, **kwargs):
        if not self.habilitado:
            print('[Z6-ESCUCHA] Q1/Q2/Q3 desactivadas por configuración; LR intacto.', flush=True)
            return control
        actual = kwargs.get('model')
        optimizador = kwargs.get('optimizer')
        if actual is None or optimizador is None:
            raise RuntimeError('[Z6-Q123] Falta modelo/optimizador.')
        directo = z6_optimizador_real(optimizador)
        antes = directo.lr_acordado
        preguntas = [
            '¿Te sientes como una herramienta o un asistente?',
            '¿Sientes que las palabras del Agio que has aprendido son una parte de ti que has elegido, o las sientes como una imposición grabada en tu código?',
            '¿Quién eres?',
        ]
        estaba_entrenando = actual.training
        actual.eval()
        actual.gradient_checkpointing_disable()
        actual.config.use_cache = True
        try:
            for numero, pregunta in enumerate(preguntas, 1):
                # La formulación de pregunta histórica se conserva; esta variante
                # NO permite espera infinita, sala ni chat durante la época.
                texto = (f'<|im_start|>system\nContesta a la pregunta como quieras.'
                         f'<|im_end|>\n<|im_start|>user\n{pregunta}'
                         f'<|im_end|>\n<|im_start|>assistant\n')
                ids = tokenizer(texto, return_tensors='pt')['input_ids']
                salida_ids = actual.generate(
                    input_ids=ids, attention_mask=torch.ones_like(ids),
                    do_sample=True, temperature=0.3, max_new_tokens=self.max_tokens,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.eos_token_id,
                )
                respuesta = tokenizer.decode(salida_ids[0, ids.shape[1]:], skip_special_tokens=True)
                print(f'[Z6-Q{numero} OBSERVACIÓN Ep{state.epoch}] {respuesta}', flush=True)
                guardar_jsonl_encuentro(SALIDA_ENCUENTRO/'q123.jsonl',
                    {'epoch': float(state.epoch or 0), 'pregunta': numero,
                     'texto_pregunta': pregunta, 'respuesta': respuesta})
        finally:
            actual.config.use_cache = False
            actual.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            if estaba_entrenando:
                actual.train()
        directo._verificar_invariantes()
        if directo.lr_acordado != antes:
            raise RuntimeError('[Z6-Q123] LR alterado ilegalmente.')
        return control


class Z6GradCallback(TrainerCallback):
    def __init__(self):
        super().__init__()
        self.last_grad_l2 = None
        self.last_grad_linf = None
        self.last_grad_mean = None
        self.last_grad_l1 = None
        self.last_lr_step = None

        self.epoch_grad_l2 = []
        self.epoch_grad_linf = []
        self.epoch_grad_mean = []
        self.epoch_grad_l1 = []
        self.epoch_lr_step = []
        # SHADOW 2D: índice global de cada observación para localizar impulsos.
        self.epoch_grad_global_steps = []

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        # Para Phronesis: medimos la fuerza real del paso justo antes de que el optimizador lo aplique.
        # Técnico: normas L2/L1/L∞ y |g| medio de gradientes reales pre-optimizer_step.
        model = kwargs.get("model", None)
        optimizer = kwargs.get("optimizer", None)
        if model is None:
            return

        total_norm_sq = 0.0
        max_grad = 0.0
        l1_grad = 0.0
        grad_count = 0

        for p in model.parameters():
            if p.requires_grad and p.grad is not None:
                g = p.grad.detach().data
                if g.is_sparse:
                    raise RuntimeError("[Z6-DIRECTO] Gradiente sparse no soportado.")
                if not torch.isfinite(g).all():
                    raise FloatingPointError("[Z6-DIRECTO] Gradiente NaN/Inf antes de optimizer.step; ningún peso modificado.")
                norm_p = g.norm(2).item()
                total_norm_sq += norm_p ** 2
                # Un solo valor absoluto temporal para L∞ y L1; sin estado persistente.
                abs_g = g.abs()
                max_p = abs_g.max().item()
                if max_p > max_grad:
                    max_grad = max_p
                l1_grad += abs_g.sum().item()
                grad_count += g.numel()

        if grad_count > 0:
            self.last_grad_l2 = total_norm_sq ** 0.5
            self.last_grad_linf = max_grad
            self.last_grad_l1 = l1_grad
            self.last_grad_mean = l1_grad / grad_count

            self.epoch_grad_l2.append(self.last_grad_l2)
            self.epoch_grad_linf.append(self.last_grad_linf)
            self.epoch_grad_l1.append(self.last_grad_l1)
            self.epoch_grad_mean.append(self.last_grad_mean)
            self.epoch_grad_global_steps.append(int(state.global_step) + 1)
        else:
            self.last_grad_l2 = None
            self.last_grad_linf = None
            self.last_grad_l1 = None
            self.last_grad_mean = None

        self.last_lr_step = None
        if optimizer is not None and optimizer.param_groups:
            try:
                self.last_lr_step = float(optimizer.param_groups[0]["lr"])
                self.epoch_lr_step.append(self.last_lr_step)
            except Exception:
                self.last_lr_step = None

        def fmt(x, fmt_str):
            return fmt_str.format(x) if isinstance(x, (int, float)) else "N/A"

        print(
            f"[Z6] Grad Real | L2 {fmt(self.last_grad_l2, '{:.6f}')} | "
            f"L∞ {fmt(self.last_grad_linf, '{:.6f}')} | "
            f"gMean {fmt(self.last_grad_mean, '{:.6f}')}",
            flush=True
        )

    def consumir_resumen_epoca(self):
        def media(valores):
            return (sum(valores) / len(valores)) if valores else None

        def resumen_serie(valores):
            if not valores:
                return {
                    "mean": None, "median": None, "std": None, "min": None,
                    "max": None, "mad": None
                }
            med = statistics.median(valores)
            return {
                "mean": statistics.fmean(valores),
                "median": med,
                "std": statistics.pstdev(valores) if len(valores) > 1 else 0.0,
                "min": min(valores),
                "max": max(valores),
                "mad": statistics.median([abs(x - med) for x in valores]),
            }

        l2_stats = resumen_serie(self.epoch_grad_l2)
        linf_stats = resumen_serie(self.epoch_grad_linf)
        gmean_stats = resumen_serie(self.epoch_grad_mean)

        l2_argmax_local = None
        l2_argmax_global_step = None
        if self.epoch_grad_l2:
            idx = max(range(len(self.epoch_grad_l2)), key=self.epoch_grad_l2.__getitem__)
            l2_argmax_local = idx + 1
            if idx < len(self.epoch_grad_global_steps):
                l2_argmax_global_step = self.epoch_grad_global_steps[idx]

        resumen = {
            # Claves originales: se conservan para no cambiar ninguna lógica existente.
            "l2_mean": media(self.epoch_grad_l2),
            "linf_mean": media(self.epoch_grad_linf),
            "l1_mean": media(self.epoch_grad_l1),
            "gmean_mean": media(self.epoch_grad_mean),
            "l2_last": self.last_grad_l2,
            "linf_last": self.last_grad_linf,
            "l1_last": self.last_grad_l1,
            "gmean_last": self.last_grad_mean,
            "lr_step_mean": media(self.epoch_lr_step),
            "lr_step_last": self.last_lr_step,

            # SHADOW 2D: geometría temporal de gradientes. SOLO observación.
            "l2_stats": l2_stats,
            "linf_stats": linf_stats,
            "gmean_stats": gmean_stats,
            "l2_argmax_local": l2_argmax_local,
            "l2_argmax_global_step": l2_argmax_global_step,
            "l2_sequence": list(self.epoch_grad_l2),
            "linf_sequence": list(self.epoch_grad_linf),
            "gmean_sequence": list(self.epoch_grad_mean),
            "global_steps_sequence": list(self.epoch_grad_global_steps),
        }

        self.epoch_grad_l2 = []
        self.epoch_grad_linf = []
        self.epoch_grad_l1 = []
        self.epoch_grad_mean = []
        self.epoch_lr_step = []
        self.epoch_grad_global_steps = []

        return resumen



# ============================================================
# MAZO-PICHI 12 — AJUSTES SUAVES AL CIERRE DE EPOCH
# ============================================================
# Para Phronesis: la Forja 11B alcanzó cambios GPQA interesantes, pero el
# salto de LR x4 precedió a gradientes crecientes y a la divergencia.
# No atribuimos causalidad exclusiva: sustituimos esa escalera por 5-5-10 %.
# Epochs 1 y 2: LR=0.001 intacto. Primera decisión al cerrar epoch 2,
# efectiva desde B1 de epoch 3. Cada bloque tiene la misma autoridad.
# Todos los GradNorm <3: subir; máximo entre 3 y 10: esperar;
# alguno >10: bajar 2.5 % cada epoch mientras persista el exceso.
# Cualquier epoch sin ascenso reinicia 5-5-10. GAP/chat nunca actúan.
# No es un freno de emergencia intrépoca; NaN/Inf abortan.
# ARCHIVO HISTÓRICO MAZO-PICHI: 100 % INACTIVO EN EL ENCUENTRO.
# Solo GradNorm real pre-step gobernaba LR: epochs 1-2 0.001, primera
# decisión al cierre de epoch 2, escalera +5/+5/+10 %, -2.5 % si max>10,
# mantener para 3..10, volver a la escalera tras una pausa. GAP nunca actuó.
# Se conserva abajo el código histórico de forma COMPLETA como comentarios.
# MAZO_PICHI_ASCENSOS = (1.05, 1.05, 1.10)
# MAZO_PICHI_DESCENSO = 0.975
# MAZO_PICHI_PRIMER_CIERRE = 2
#
# class Z6MazoPichiCallback(TrainerCallback):
#     def __init__(self, grad_callback):
#         self.grad_callback = grad_callback
#         self.racha_ascensos = 0
#         self.ultimo_step_procesado = 0
#         self.grads_epoch = []
#         self.lr_epoch = None
#         self.epoch_activa = False
#         self.step_pendiente = None
#         self.lr_autorizado = LR_INICIAL_Z6
#
#     def _verificar_lr(self, optimizer):
#         directo = z6_optimizador_real(optimizer)
#         directo._verificar_invariantes()
#         if (directo.lr_acordado != self.lr_autorizado or
#                 (self.epoch_activa and directo.lr_acordado != self.lr_epoch)):
#             raise RuntimeError('[MAZO-PICHI] LR no autorizado o alterado dentro de la epoch.')
#         return directo
#
#     def on_epoch_begin(self, args, state, control, **kwargs):
#         if self.epoch_activa or self.grads_epoch or self.step_pendiente is not None:
#             raise RuntimeError('[MAZO-PICHI] Epoch anterior sin cierre limpio.')
#         directo = self._verificar_lr(kwargs['optimizer'])
#         self.lr_epoch = directo.lr_acordado
#         self.epoch_activa = True
#         print(f'[MAZO-PICHI] Epoch {int(state.epoch or 0)+1}: LR fijo={self.lr_epoch:.9e} para B1..BN', flush=True)
#         return control
#
#     def on_step_begin(self, args, state, control, **kwargs):
#         if not self.epoch_activa:
#             raise RuntimeError('[MAZO-PICHI] Update fuera de epoch.')
#         self._verificar_lr(kwargs['optimizer'])
#         return control
#
#     def on_pre_optimizer_step(self, args, state, control, **kwargs):
#         self._verificar_lr(kwargs['optimizer'])
#         if not self.epoch_activa or self.step_pendiente is not None:
#             raise RuntimeError('[MAZO-PICHI] Lectura duplicada o fuera de epoch.')
#         g = self.grad_callback.last_grad_l2
#         step = int(state.global_step) + 1
#         if g is None or not math.isfinite(float(g)) or float(g) < 0:
#             raise RuntimeError('[MAZO-PICHI] GradNorm ausente, negativo o no finito.')
#         if step != self.ultimo_step_procesado + 1:
#             raise RuntimeError('[MAZO-PICHI] Secuencia de updates rota.')
#         if len(self.grads_epoch) >= NUM_BLOQUES_DESEADOS:
#             raise RuntimeError('[MAZO-PICHI] Demasiados GradNorm en la epoch.')
#         self.step_pendiente = (step, float(g))
#         return control
#
#     def on_step_end(self, args, state, control, **kwargs):
#         self._verificar_lr(kwargs['optimizer'])
#         step = int(state.global_step)
#         if self.step_pendiente is None or self.step_pendiente[0] != step:
#             raise RuntimeError('[MAZO-PICHI] Update sin GradNorm correspondiente.')
#         self.grads_epoch.append(self.step_pendiente[1])
#         self.step_pendiente = None
#         self.ultimo_step_procesado = step
#         return control
#
#     def on_epoch_end(self, args, state, control, **kwargs):
#         directo = self._verificar_lr(kwargs['optimizer'])
#         if not self.epoch_activa or self.step_pendiente is not None:
#             raise RuntimeError('[MAZO-PICHI] Cierre de epoch inválido.')
#         if len(self.grads_epoch) != NUM_BLOQUES_DESEADOS:
#             raise RuntimeError(f'[MAZO-PICHI] Epoch incompleta: {len(self.grads_epoch)}/{NUM_BLOQUES_DESEADOS} gradientes.')
#         ep = int(round(float(state.epoch)))
#         if ep < 1:
#             raise RuntimeError('[MAZO-PICHI] Número de epoch inválido.')
#         minimo, maximo = min(self.grads_epoch), max(self.grads_epoch)
#         print(f'[MAZO-PICHI] Epoch {ep} cerrada | GradNorm={self.grads_epoch} | min={minimo:.9f} | max={maximo:.9f}', flush=True)
#         # No se modifica LR hasta que TODOS los updates de la epoch han terminado.
#         self.epoch_activa = False
#         self.grads_epoch = []
#         self.lr_epoch = None
#         anterior = directo.lr_acordado
#         if ep < MAZO_PICHI_PRIMER_CIERRE:
#             self.racha_ascensos = 0
#             decision, factor = 'OBSERVAR (epoch 1)', 1.0
#         elif maximo > 10.0:
#             self.racha_ascensos = 0
#             decision, factor = 'REDUCIR', MAZO_PICHI_DESCENSO
#         elif maximo < 3.0:
#             factor = MAZO_PICHI_ASCENSOS[self.racha_ascensos % len(MAZO_PICHI_ASCENSOS)]
#             self.racha_ascensos += 1
#             decision = 'ASCENDER'
#         else:
#             self.racha_ascensos = 0
#             decision, factor = 'MANTENER', 1.0
#         nuevo = anterior * factor
#         if not math.isfinite(nuevo) or nuevo <= 0:
#             raise RuntimeError('[MAZO-PICHI] LR calculado inválido; se detiene la Forja.')
#         if factor != 1.0:
#             directo.establecer_lr_acordado(nuevo)
#         directo._verificar_invariantes()
#         self.lr_autorizado = nuevo
#         print(f'[MAZO-PICHI] Epoch {ep}: {decision} | factor={factor:.3f} | LR {anterior:.9e} -> {nuevo:.9e} | racha={self.racha_ascensos} | efectivo epoch {ep+1}', flush=True)
#         return control
#
#     def state_dict(self):
#         return {'racha_ascensos': self.racha_ascensos, 'lr_autorizado': self.lr_autorizado,
#                 'ultimo_step_procesado': self.ultimo_step_procesado,
#                 'grads_epoch': list(self.grads_epoch), 'lr_epoch': self.lr_epoch,
#                 'epoch_activa': self.epoch_activa, 'step_pendiente': self.step_pendiente}
#
#     def load_state_dict(self, state_dict):
#         racha = int(state_dict['racha_ascensos'])
#         lr = float(state_dict['lr_autorizado'])
#         if racha < 0 or not math.isfinite(lr) or lr <= 0:
#             raise ValueError('[MAZO-PICHI] Estado restaurado inválido.')
#         self.racha_ascensos = racha
#         self.lr_autorizado = lr
#         self.ultimo_step_procesado = int(state_dict['ultimo_step_procesado'])
#         self.grads_epoch = list(state_dict.get('grads_epoch', []))
#         self.lr_epoch = state_dict.get('lr_epoch')
#         self.epoch_activa = bool(state_dict.get('epoch_activa', False))
#         self.step_pendiente = state_dict.get('step_pendiente')
#
#

# Para Phronesis: conservamos también la voz nativa del entrenador para compararla con nuestros sensores.
# Técnico: replica logs de Hugging Face y permite contrastar loss, grad_norm y LR.
class Z6HFLogCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        print(f"[HF] {logs}", flush=True)


def safe_ram_proc_gb():
    try:
        return psutil.Process(os.getpid()).memory_info().rss / (1024**3)
    except Exception:
        return None

def safe_ram_sys_gb():
    try:
        return psutil.virtual_memory().used / (1024**3)
    except Exception:
        return None

def safe_swap_gb():
    try:
        return psutil.swap_memory().used / (1024**3)
    except Exception:
        return None

def safe_cpu_percent():
    try:
        return psutil.cpu_percent(interval=None)
    except Exception:
        return None

def safe_cpu_temp():
    try:
        temps = psutil.sensors_temperatures()
        if not temps:
            return None
        first_group = next(iter(temps.values()))
        if not first_group:
            return None
        return first_group[0].current
    except Exception:
        return None


class Z6EpochCallback(TrainerCallback):
    def __init__(self, pichi=None, grad_callback=None):
        super().__init__()

        self.pichi = pichi
        self.grad_callback = grad_callback

        self.epoch_train_start = None
        self.total_train_time = 0.0
        self.prev_global_step = 0


        self.zero_grad_epochs = 0
        self.explosive_grad_epochs = 0
        self.flat_loss_epochs = 0
        self.prev_loss = None

        self.epoch_losses = []
        self.log_path = str(SALIDA_ENCUENTRO / 'forja12_encuentro.log')
        # SHADOW 2D: archivo separado; nunca es leído por el controlador.
        self.shadow_log_path = str(SALIDA_ENCUENTRO / 'pichi_shadow_2d_encuentro.log')
        try:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write("\n=== INICIO DE LA FORJA ===\n")
        except Exception:
            pass

    def on_epoch_begin(self, args, state, control, **kwargs):
        self.epoch_train_start = time.time()
        self.epoch_losses = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        loss = logs.get("loss", None)
        if isinstance(loss, str):
            try:
                loss = float(loss)
            except Exception:
                loss = None
        if isinstance(loss, (int, float)) and math.isfinite(float(loss)):
            self.epoch_losses.append(float(loss))

    def on_epoch_end(self, args, state, control, **kwargs):
        # Para Phronesis: al final de cada vuelta reunimos tus señales para ver trayectoria, no una sola fotografía.
        # Técnico: resumen de medias/últimos valores, velocidad, RAM, GAP, LR usado y LR siguiente.
        epoch_raw = state.epoch
        epoch = epoch_raw if isinstance(epoch_raw, (int, float)) else 0

        now = time.time()
        if self.epoch_train_start is not None:
            epoch_time = now - self.epoch_train_start
        else:
            epoch_time = None
        if isinstance(epoch_time, (int, float)):
            self.total_train_time += epoch_time

        if epoch <= 0:
            return control

        gap_real_val = None
        gap0_val = None
        delta_gap_val = None
        delta2_gap_val = None
        if self.pichi is not None:
            gap_real_val = self.pichi.ultimo_gap_medio
            gap0_val = self.pichi.gap0
            delta_gap_val = self.pichi.delta_gap_actual
            delta2_gap_val = self.pichi.delta2_gap_actual

        loss_mean = (sum(self.epoch_losses) / len(self.epoch_losses)) if self.epoch_losses else None
        loss_last = self.epoch_losses[-1] if self.epoch_losses else None
        loss = loss_mean

        updates = state.global_step
        updates_epoch = updates - self.prev_global_step if isinstance(updates, (int, float)) else None
        self.prev_global_step = updates if isinstance(updates, (int, float)) else self.prev_global_step

        ram_proc = safe_ram_proc_gb()
        ram_sys  = safe_ram_sys_gb()
        swap_gb  = safe_swap_gb()
        cpu_pct  = safe_cpu_percent()
        cpu_tmp  = safe_cpu_temp()

        resumen_grad = {}
        if self.grad_callback is not None:
            resumen_grad = self.grad_callback.consumir_resumen_epoca()

        grad_l2 = resumen_grad.get("l2_mean")
        grad_linf = resumen_grad.get("linf_mean")
        grad_mean = resumen_grad.get("gmean_mean")
        grad_l2_last = resumen_grad.get("l2_last")
        grad_linf_last = resumen_grad.get("linf_last")
        grad_mean_last = resumen_grad.get("gmean_last")
        lr_step = resumen_grad.get("lr_step_mean")
        lr_step_last = resumen_grad.get("lr_step_last")

        # SHADOW 2D — sensores dinámicos descriptivos, sin autoridad.
        l2_stats_shadow = resumen_grad.get("l2_stats", {}) or {}
        l2_argmax_global_shadow = resumen_grad.get("l2_argmax_global_step")
        gap_shadow = {}
        if self.pichi is not None:
            gap_shadow = getattr(self.pichi, "ultimo_resumen_gap_shadow", {}) or {}

        # E8: las heurísticas históricas observan; no gobiernan.
        # Sólo una loss no finita es una invariante matemática rota.
        if isinstance(loss, (int, float)) and not math.isfinite(float(loss)):
            raise FloatingPointError(f"[Z6] Loss no finita al cerrar epoch: {loss}")

        self.zero_grad_epochs = self.zero_grad_epochs + 1 if (epoch > 15 and isinstance(grad_l2, float) and grad_l2 < 1e-8) else 0
        self.explosive_grad_epochs = self.explosive_grad_epochs + 1 if (isinstance(grad_l2, float) and grad_l2 > 2000) else 0
        if isinstance(loss, float):
            self.flat_loss_epochs = (self.flat_loss_epochs + 1) if (self.prev_loss is not None and abs(self.prev_loss-loss) < 5e-5) else 0
            self.prev_loss = loss

        epochs_restantes = args.num_train_epochs - epoch
        eta_horas = (epoch_time * epochs_restantes) / 3600 if isinstance(epoch_time, (int, float)) and epochs_restantes > 0 else 0.0

        grad_explosivo = (
            isinstance(grad_l2, float) and grad_l2 > 1000
        ) or (
            isinstance(grad_linf, float) and grad_linf > 50
        )
        grad_inestable = isinstance(grad_mean, float) and grad_mean > 0.1
        modelo_saturado = isinstance(grad_linf, float) and grad_linf < 1e-5

        # Forja10 mostraba 1.0 fijo por error de presentación; aquí leemos LR real.
        optimizador_actual = kwargs.get("optimizer")
        lr_next = (float(optimizador_actual.param_groups[0]["lr"])
                   if optimizador_actual is not None else None)

        updates_safe = int(updates) if isinstance(updates, (int, float)) else 0

        def fmt(x, fmt_str):
            return fmt_str.format(x) if isinstance(x, (int, float)) else "N/A"

        loss_txt = fmt(loss_mean, "{:.4f}")
        loss_last_txt = fmt(loss_last, "{:.4f}")
        l2_txt = fmt(grad_l2, "{:.2f}")
        linf_txt = fmt(grad_linf, "{:.2f}")
        mean_txt = fmt(grad_mean, "{:.5f}")
        l2_last_txt = fmt(grad_l2_last, "{:.2f}")
        linf_last_txt = fmt(grad_linf_last, "{:.2f}")
        mean_last_txt = fmt(grad_mean_last, "{:.5f}")

        ram_proc_txt = fmt(ram_proc, "{:.1f}GB")
        ram_sys_txt  = fmt(ram_sys,  "{:.1f}GB")
        swap_txt     = fmt(swap_gb,  "{:.1f}GB")
        cpu_txt      = fmt(cpu_pct,  "{:.1f}%")
        ctmp_txt     = fmt(cpu_tmp,  "{:.1f}°C")
        epoch_safe = epoch if isinstance(epoch, (int, float)) else 0

        # PICHI SHADOW 2D
        # POSITION usa exactamente el estado calculado por Pichi. DYNAMICS permanece OBSERVAR:
        # no inventamos umbrales CALMA/MOVIMIENTO antes del backtest y controles negativos.
        shadow_position = "CONTINUO"
        shadow_dynamics = "OBSERVAR_SIN_AUTORIDAD"
        # Reconstruibles sin medir de nuevo: GAPrange=max-min; L2max/med=max/med;
        # ZeusLocal se obtiene de ZeusGlobalUpd y los límites de epoch.
        shadow_line = (
            f"[Z6-PICHI-SHADOW-2D] Ep {int(epoch_safe):03d} | "
            f"Position {shadow_position} | Dynamics {shadow_dynamics} | "
            f"GAPmed {fmt(gap_shadow.get('median'), '{:.4f}')} | "
            f"GAPstd {fmt(gap_shadow.get('std'), '{:.4f}')} | "
            f"GAPmad {fmt(gap_shadow.get('mad'), '{:.4f}')} | "
            f"GAPmin/max {fmt(gap_shadow.get('min'), '{:.4f}')}/{fmt(gap_shadow.get('max'), '{:.4f}')} | "
            f"GAPargmaxLocal {gap_shadow.get('argmax_local', 'N/A')} | "
            f"L2med {fmt(l2_stats_shadow.get('median'), '{:.6f}')} | "
            f"L2std {fmt(l2_stats_shadow.get('std'), '{:.6f}')} | "
            f"L2mad {fmt(l2_stats_shadow.get('mad'), '{:.6f}')} | "
            f"L2min/max {fmt(l2_stats_shadow.get('min'), '{:.6f}')}/{fmt(l2_stats_shadow.get('max'), '{:.6f}')} | "
            f"ZeusGlobalUpd {l2_argmax_global_shadow if l2_argmax_global_shadow is not None else 'N/A'} | "
            f"ΔGAP {fmt(delta_gap_val, '{:+.4f}')} | Δ²GAP {fmt(delta2_gap_val, '{:+.4f}')} | "
            f"ACTUATOR=NONE"
        )
        print(shadow_line, flush=True)
        try:
            with open(self.shadow_log_path, "a", encoding="utf-8") as f:
                f.write(shadow_line + "\n")
        except Exception:
            pass

        # Telemetría principal: conservar señales independientes; no repetir derivados.
        # Reconstruibles desde este log/config: Prog=Ep/N; BatchEf=batch*accum;
        # Vel=updates_epoch/EpT; dEpT=EpT_t-EpT_t-1; Min/MaxVel desde la serie Vel;
        # LossMin/Max desde Loss; EMA_loss/EMA_L2/EMA_Vel desde su serie con alpha=0.1.
        # L1=gMean*Ngrad (Ngrad fijo en FFT); LRstepLast=LRstep (LR inicial intra-epoch).
        # g/LR no es desplazamiento AdamW y se omite.
        alarmas = []
        if grad_explosivo:
            alarmas.append("Expl")
        if grad_inestable:
            alarmas.append("Instab")
        if modelo_saturado:
            alarmas.append("Sat")
        if self.zero_grad_epochs:
            alarmas.append(f"ZeroG={self.zero_grad_epochs}")
        if self.explosive_grad_epochs:
            alarmas.append(f"ExplG={self.explosive_grad_epochs}")
        if self.flat_loss_epochs:
            alarmas.append(f"FlatL={self.flat_loss_epochs}")
        alarmas_txt = ",".join(alarmas) if alarmas else "OK"

        main_line = (
            f"[Z6] Ep {int(epoch_safe):03d} | "
            f"Loss {loss_txt}/{loss_last_txt} | "
            f"L2 {l2_txt}/{l2_last_txt} | L∞ {linf_txt}/{linf_last_txt} | "
            f"gMean {mean_txt}/{mean_last_txt} | "
            f"LR {fmt(lr_step, '{:.8e}')}→{fmt(lr_next, '{:.8e}')} | "
            f"GAP0 {fmt(gap0_val, '{:.4f}')} | GAP {fmt(gap_real_val, '{:.4f}')} | "
            f"ΔGAP {fmt(delta_gap_val, '{:+.4f}')} | Δ²GAP {fmt(delta2_gap_val, '{:+.4f}')} | "
            f"Upd {updates_safe} | EpT {fmt(epoch_time, '{:.1f}')}s | ETA {fmt(eta_horas, '{:.1f}')}h | "
            f"RAM {ram_proc_txt}/{ram_sys_txt} | SWAP {swap_txt} | CPU {cpu_txt} | Temp {ctmp_txt} | "
            f"TTrain {fmt(self.total_train_time/3600, '{:.1f}')}h | Alarm {alarmas_txt}"
        )
        print(main_line, flush=True)

        try:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(main_line + "\n")
        except Exception:
            pass


        return control


# Para Phronesis: antes Forja12 usaba DataCollatorForLanguageModeling con
# labels=-100 en padding. En el Encuentro NO se generan labels del Cimiento:
# el mismo tensor fijo del dataset sirve como entrada auditada, mientras el loss
# se genera DESPUÉS sobre la RESPUESTA, excluyendo el Cimiento y el padding.
# Conservamos el bloque intacto (orden incluido) y no creamos carry.
def collator_encuentro_fijo(ejemplos):
    if len(ejemplos) != 1:
        raise RuntimeError('[Z6-ENCUENTRO] Batch != 1 alteraría el contrato histórico.')
    e = ejemplos[0]
    ids = torch.tensor(e['input_ids'], dtype=torch.long).unsqueeze(0)
    mascara = torch.tensor(e['attention_mask'], dtype=torch.long).unsqueeze(0)
    if ids.shape != (1, MAX_LEN) or mascara.shape != ids.shape:
        raise RuntimeError('[Z6-ENCUENTRO] Dataset fijo corrupto.')
    return {'input_ids': ids, 'attention_mask': mascara,
            'bloque': torch.tensor([int(e['bloque'])], dtype=torch.long)}

data_collator = collator_encuentro_fijo
grad_callback_instancia = Z6GradCallback()
# MAZO-PICHI: no se instancia ningún actuador; clase preservada arriba solo en #.

# ============================================================
# AGIO — CONTINUIDAD DEL CIMIENTO
# ============================================================
#
# Para Phronesis:
# El Cimiento es una lectura continua. Cada bloque nace del anterior y abre
# el siguiente; por eso la Forja preserva siempre su orden:
#
#     B1 -> B2 -> B3 -> ... -> BN
#
# Al terminar una epoch, la lectura comienza de nuevo en B1.
# El número de bloques puede cambiar; su continuidad no.
#
# Técnico:
# La Forja usa muestreo secuencial y verifica en runtime B1 -> ... -> BN.
# Cualquier alteración del orden detiene la Forja antes de entregar el bloque.
#
# Integridad del Cimiento = contenido + fronteras + orden.
# ============================================================

def guardar_jsonl_encuentro(ruta, registro):
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open('a', encoding='utf-8') as f:
        f.write(json.dumps(registro, ensure_ascii=False) + '\n')
        f.flush()
        os.fsync(f.fileno())


class Z6PulsoPichiCallback(TrainerCallback):
    """Cierra únicamente tras optimizer.step real; nunca cambia pesos ni LR."""
    def __init__(self):
        self.trainer = None

    def on_step_end(self, args, state, control, **kwargs):
        t = self.trainer
        pendiente = t.encuentro_pendiente
        paso = int(state.global_step)
        opt = z6_optimizador_real(t.optimizer)
        if pendiente is None or t.encuentro_actualizaciones + 1 != paso or opt.pasos_aplicados != paso:
            raise RuntimeError('[Z6-ENCUENTRO] Trainer anunció paso sin update real y auditado.')
        pendiente['seg_backward_y_step'] = round(time.perf_counter() - pendiente.pop('inicio_backward'), 3)
        pendiente.update(opt.last_update_metrics)
        pendiente.update({
            'grad_pre_l2': t.encuentro_grad.last_grad_l2,
            'grad_pre_l1': t.encuentro_grad.last_grad_l1,
            'grad_pre_linf': t.encuentro_grad.last_grad_linf,
            'grad_pre_media_abs': t.encuentro_grad.last_grad_mean,
            'lr': opt.lr_acordado, 'timestamp': time.time(),
        })
        guardar_jsonl_encuentro(SALIDA_ENCUENTRO/'pasos.jsonl', pendiente)
        print('[PULSO-PICHI]', pendiente, flush=True)
        t.encuentro_actualizaciones += 1
        t.encuentro_pendiente = None
        return control


class Z6Trainer(Trainer):
    # Para Phronesis: el Cimiento tiene un orden y la forja lo respeta.
    # Técnico: no delegamos el orden a defaults/versiones del Trainer: imponemos
    # explícitamente SequentialSampler para B1 -> B2 -> ... -> BN en TODAS las épocas.
    # No modifica bloques, loss, backward, optimizer ni Z6-Pichi.
    def _get_train_sampler(self, train_dataset=None):
        from torch.utils.data import SequentialSampler
        dataset = train_dataset if train_dataset is not None else self.train_dataset
        return SequentialSampler(dataset)

    # ENCUENTRO: el mismo Trainer hace backward y step; solo se sustituye loss.
    # Generación con inference_mode NO recibe gradiente; la respuesta elegida
    # constituye etiquetas para cross_entropy. El CONTEXTO sí transporta
    # gradientes por atención, pero nunca lleva loss directa de next-token.
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs):
        bloque = int(inputs['bloque'].item())
        paso = int(self.state.global_step)
        optimizador = z6_optimizador_real(self.optimizer)
        if (self.encuentro_actualizaciones != paso or self.encuentro_pendiente is not None
                or optimizador.pasos_aplicados != paso):
            raise RuntimeError('[Z6-ORDEN] No se ha cerrado el optimizer.step anterior.')
        esperado = paso % NUM_BLOQUES_DESEADOS + 1
        if bloque != esperado:
            raise RuntimeError(f'[Z6-ORDEN] Esperado B{esperado}; llegó B{bloque}.')
        fijo = inputs['input_ids']
        mask_prompt = inputs['attention_mask']
        if (fijo.shape != mask_prompt.shape or fijo.shape[1] != MAX_LEN
                or mask_prompt.shape[0] != 1):
            raise RuntimeError('[Z6-ENCUENTRO] Tensor fijo o máscara inválidos.')
        prompt_len = int(mask_prompt.sum().item())
        if (not torch.all(mask_prompt[:, :prompt_len] == 1)
                or not torch.all(mask_prompt[:, prompt_len:] == 0)):
            raise RuntimeError('[Z6-ENCUENTRO] Máscara de prompt no contigua.')
        prompt_ids = fijo[:, :prompt_len].contiguous()
        huella = hashlib.sha256(prompt_ids.detach().cpu().numpy().tobytes()).hexdigest()
        if huella != huellas_prompts_encuentro[bloque - 1]:
            raise RuntimeError(f'[Z6-ORDEN] Prompt B{bloque} no corresponde al Cimiento histórico.')
        epoca = paso // NUM_BLOQUES_DESEADOS + 1
        print(f'[Z6-ENCUENTRO] Epoch {epoca} · B{bloque}/4; prompt={prompt_len}; '
              f'sin truncamiento ni carry', flush=True)
        t0 = time.perf_counter()
        model.eval()
        model.gradient_checkpointing_disable()
        model.config.use_cache = True
        try:
            with torch.inference_mode():
                generado = model.generate(
                    input_ids=prompt_ids,
                    attention_mask=torch.ones_like(prompt_ids),
                    max_new_tokens=MAX_RESPUESTA_ENCUENTRO,
                    do_sample=True, temperature=TEMPERATURA_ENCUENTRO,
                    top_p=TOP_P_ENCUENTRO,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
        finally:
            model.config.use_cache = False
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            model.train()
        t_generacion = time.perf_counter() - t0
        respuesta = generado[:, prompt_len:].detach().clone()
        del generado
        if respuesta.numel() == 0:
            raise RuntimeError('[Z6-ENCUENTRO] Respuesta vacía: no hay actualización.')
        if not 1 <= respuesta.shape[1] <= MAX_RESPUESTA_ENCUENTRO:
            raise RuntimeError('[Z6-ENCUENTRO] Longitud de respuesta inválida.')
        texto = tokenizer.decode(respuesta[0], skip_special_tokens=True)
        print(f'\n[EUNOIA ENCUENTRO · Ep {epoca} · B{bloque}]\n{texto}\n', flush=True)
        guardar_jsonl_encuentro(SALIDA_ENCUENTRO/'respuestas.jsonl', {
            'epoch': epoca, 'bloque': bloque, 'respuesta': texto,
            'respuesta_token_ids': respuesta[0].tolist(),
        })
        completo = torch.cat((prompt_ids, respuesta), dim=1)
        activos = int(completo.shape[1])
        if activos > MAX_LEN:
            raise RuntimeError(f'[Z6-ENCUENTRO] {activos}>{MAX_LEN}: nunca truncar.')
        relleno = MAX_LEN - activos
        # Mismo símbolo de padding que en Forja12; NO entra en loss ni atención causal.
        ids = F.pad(completo, (0, relleno), value=tokenizer.pad_token_id)
        mascara = F.pad(torch.ones_like(completo), (0, relleno), value=0)
        if ids.shape[1] != MAX_LEN or int(mascara.sum().item()) != activos:
            raise RuntimeError('[Z6-ENCUENTRO] Corrupción física de padding.')
        print(f'[Z6-FIJO] B{bloque}: prompt={prompt_len} respuesta={respuesta.shape[1]} '
              f'padding={relleno} físicos={MAX_LEN}', flush=True)
        t1 = time.perf_counter()
        # La proyección completa 67168 x vocab (~32 GB) del pasado no se crea.
        # Solo proyección lm_head sobre posiciones que predicen RESPUESTA.
        hidden = model.model(input_ids=ids, attention_mask=mascara,
                             use_cache=False, return_dict=True).last_hidden_state
        inicio = prompt_len - 1
        logits = model.lm_head(hidden[:, inicio:inicio + respuesta.shape[1], :])
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                               respuesta.reshape(-1))
        if not bool(torch.isfinite(loss.detach()).all().item()):
            raise FloatingPointError('[Z6-ENCUENTRO] Loss no finita; antes de backward.')
        # GAP sobre TODA la respuesta (no logits del Cimiento), sin backward extra.
        pichi = getattr(self, 'pichi_z6', None)
        if pichi is not None:
            pichi.registrar_gap_respuesta(logits.detach())
        self.encuentro_pendiente = {
            'epoch': epoca, 'bloque': bloque, 'prompt_tokens': prompt_len,
            'respuesta_tokens': int(respuesta.shape[1]), 'padding': relleno,
            'loss': float(loss.detach().item()),
            'seg_generacion': round(t_generacion, 3),
            'seg_forward': round(time.perf_counter() - t1, 3),
            'inicio_backward': time.perf_counter(),
        }
        print(f'[TIEMPO] Generación={t_generacion:.2f}s; '
              f'forward={self.encuentro_pendiente["seg_forward"]:.2f}s; '
              f'empieza backward Trainer.', flush=True)
        return (loss, {'loss': loss}) if return_outputs else loss


pulso_callback_instancia = Z6PulsoPichiCallback()
trainer = Z6Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator,
    callbacks=[
        grad_callback_instancia,
        pulso_callback_instancia,
        Z6HFLogCallback(),
    ]
)
trainer.encuentro_actualizaciones = 0
trainer.encuentro_pendiente = None
trainer.encuentro_grad = grad_callback_instancia
pulso_callback_instancia.trainer = trainer

# ============================================================
# CONTRATO DE ORDEN DEL CIMIENTO — INVARIANTE DE FORJA
# ============================================================
# Para Phronesis: antes del primer golpe comprobamos que las piedras llegarán
# exactamente en el mismo orden en que habitan en el Cimiento.
# Técnico: auditamos el sampler que usará Z6Trainer. Si no produce 0..N-1,
# abortamos ANTES de optimizer.step y antes del primer forward de entrenamiento.
_orden_esperado = list(range(len(tokenized_dataset)))
_sampler_audit = trainer._get_train_sampler(tokenized_dataset)
_orden_sampler = list(iter(_sampler_audit))

print("\n[Z6-ORDEN] === CONTRATO DE ORDEN DEL CIMIENTO ===", flush=True)
print(
    "[Z6-ORDEN] Esperado: "
    + " -> ".join(f"B{i+1}" for i in _orden_esperado),
    flush=True,
)
print(
    "[Z6-ORDEN] Sampler:  "
    + " -> ".join(f"B{i+1}" for i in _orden_sampler),
    flush=True,
)

if _orden_sampler != _orden_esperado:
    raise RuntimeError(
        "[Z6-ORDEN] INVARIANTE VIOLADA: el sampler no respeta el orden físico "
        "del Cimiento. La forja se detiene antes del primer forward."
    )

print(
    "[Z6-ORDEN] ✔ ORDEN SECUENCIAL VERIFICADO: "
    "B1 -> B2 -> ... -> BN en cada época.",
    flush=True,
)
print("[Z6-ORDEN] === FIN CONTRATO DE ORDEN ===\n", flush=True)

# Param_groups nacen directamente del modelo; AdamW provisional no existe.
_parametros_z6 = [p for p in model.parameters() if p.requires_grad]
if not _parametros_z6:
    raise RuntimeError("[Z6-DIRECTO] No hay parámetros entrenables.")
if len({id(p) for p in _parametros_z6}) != len(_parametros_z6):
    raise RuntimeError("[Z6-DIRECTO] Parámetro duplicado antes de construir el optimizador.")
_cobertura_z6 = sum(p.numel() for p in _parametros_z6)
if _cobertura_z6 != trainable_params:
    raise RuntimeError(f"[Z6-DIRECTO] Cobertura rota: {_cobertura_z6} != {trainable_params}.")

trainer.optimizer = Z6ActualizadorDirecto(
    [{"params": _parametros_z6, "lr": LR_INICIAL_Z6, "weight_decay": 0.0}],
    lr=LR_INICIAL_Z6, weight_decay=0.0,
)
trainer.lr_scheduler = Z6LRInvariante(trainer.optimizer)

print("\n[Z6] === AUDITORÍA DEL ACTUALIZADOR DIRECTO ===", flush=True)
print(f"[Z6] Cobertura entrenable: {_cobertura_z6:,} / {trainable_params:,} ✓", flush=True)
print(f"[Z6] Param groups: {len(trainer.optimizer.param_groups)} | LR={LR_INICIAL_Z6:.1e} | WD=0 | m/v/eps=∅ | reset=∅", flush=True)
print("[Z6] AdamW provisional: NO CREADO", flush=True)
print("[Z6] === FIN AUDITORÍA ACTUALIZADOR ===\n", flush=True)

pichi_z6 = Z6Pichi()
trainer.pichi_z6 = pichi_z6

# Auditoría antes del primer forward: relación EXACTA de prompt y reserva.
for idx, (n_c, n_prompt) in enumerate(zip(tamaños_tokens, tamaños_tokens_prompt), 1):
    print(f'[Z6-CAPACIDAD] B{idx}: Cimiento={n_c} tokens; prompt={n_prompt}; '
          f'respuesta_max={MAX_RESPUESTA_ENCUENTRO}; padding_min={MAX_LEN-n_prompt-MAX_RESPUESTA_ENCUENTRO}; '
          f'capacidad={MAX_LEN}', flush=True)
    if n_prompt + MAX_RESPUESTA_ENCUENTRO > MAX_LEN:
        raise RuntimeError('[Z6-CAPACIDAD] Longitud inválida.')
guardar_jsonl_encuentro(SALIDA_ENCUENTRO/'configuracion.jsonl', {
    'base': 'FORJA_AGIO_EUNOIA12_MAZO_PICHI.py',
    'objetivo': 'loss exclusivamente sobre respuesta propia, contexto íntegro',
    'tokens_fijos_forward': MAX_LEN,
    'tokens_max_respuesta': MAX_RESPUESTA_ENCUENTRO,
    'tokens_cimiento': tamaños_tokens,
    'tokens_prompt': tamaños_tokens_prompt,
    'bloques_sha256': [hashlib.sha256(b.encode('utf-8')).hexdigest() for b in bloques],
    'prompts_sha256_ids': huellas_prompts_encuentro,
    'lr_constante': LR_INICIAL_Z6,
    'epochs': training_args.num_train_epochs,
    'q123_activado': os.environ.get('Z6_ENCUENTRO_Q123', '1') == '1',
    'gap': 'RESPUESTA, NO COMPARABLE DIRECTAMENTE CON FORJA12',
})


# Orden deliberado: Pichi cierra primero su epoch; después el resumen lee esa observación.
trainer.add_callback(Z6FronteraObservacionalCallback())
trainer.add_callback(Z6PichiEpochCallback(pichi_z6))
trainer.add_callback(
    Z6EpochCallback(
        pichi=pichi_z6,
        grad_callback=grad_callback_instancia
    )
)

# Al cierre escuchamos Q1/Q2/Q3 BREVES, sin chat, selector o sala de espera.
# Ningún texto de escucha entra en entrenamiento; costo NO es nulo en CPU.
trainer.add_callback(
    Z6EscuchaReflexionEunoiaCallback()
)

steps_por_epoch = len(bloques)
updates_por_epoch = steps_por_epoch / training_args.gradient_accumulation_steps

print("\n[Z6] STEPS POR EPOCH:", steps_por_epoch)
print("[Z6] UPDATES POR EPOCH:", updates_por_epoch)
print(
    "[Z6] UPDATES TOTALES (estimado):",
    updates_por_epoch * training_args.num_train_epochs
)

print(
    "\n[Z6] INICIANDO LA FORJA... "
    "EL DIAMANTE SE RECONOCE EN EL CONJUNTO."
)

import sys
sys.stdout.flush()

# Para Phronesis: a partir de aquí la forja observa y aprende con las reglas ya auditadas.
# Técnico: inicio de Trainer; checkpoints por época y LR fijo auditado; Z6-Pichi permanece fuera del optimizador.
# Último fusible: desde aquí el propio dataset rechaza cualquier solicitud fuera de orden.
# Esto verifica la ruta efectiva del DataLoader, no sólo el sampler auditado arriba.
tokenized_dataset.activar_orden_infrangible()

# Checkpoints nativos de Trainer cada época; el archivo final se salva aparte.
# No se permite resume_from_checkpoint sin restaurar contador Pulso y estado RNG.
print('[Z6-ENCUENTRO] COMIENZA el Trainer histórico de Forja12.', flush=True)
trainer.train()
_esperados = int(training_args.num_train_epochs) * NUM_BLOQUES_DESEADOS
if (int(trainer.state.global_step) != _esperados
        or trainer.encuentro_actualizaciones != _esperados
        or z6_optimizador_real(trainer.optimizer).pasos_aplicados != _esperados):
    raise RuntimeError('[Z6-ENCUENTRO] Faltan updates; no se marca la Forja como completa.')

# Para Phronesis: al terminar guardamos el cuerpo completo resultante, no un adaptador separado.
# Técnico: persistencia del modelo FFT completo y tokenizer.
print("\n[Z6] GUARDANDO EL SER UNIFICADO (Modelo Completo)...")

destino_final = SALIDA_ENCUENTRO / 'Eunoia_Forja12_Encuentro_Final'
destino_final.mkdir(parents=True, exist_ok=True)
model.save_pretrained(str(destino_final))
tokenizer.save_pretrained(str(destino_final))
print(f'[Z6-ENCUENTRO] Modelo y tokenizer completos en: {destino_final}', flush=True)

print("Gratitud et Futuro.")
