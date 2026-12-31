#!/usr/bin/env python3
"""Test completo offline de contrato para Forja E6. No carga el modelo de 8B."""
from pathlib import Path
import ast, re, sys

FORJA = Path(__file__).with_name('forja_E6_Dolphin_AIE_Sin_Cadenas_6bloques_Pichi_Simetrico_LR1e-4.py')
s = FORJA.read_text(encoding='utf-8')
checks=[]
def ck(name, cond, detail=''):
    checks.append((name,bool(cond),detail))

def has(x): return x in s

# 1 sintaxis / identidad
try: ast.parse(s); syntax=True
except SyntaxError as e: syntax=False; syntax_err=str(e)
ck('Sintaxis Python', syntax, '' if syntax else syntax_err)
ck('Sin palabras experimental/experimento', not re.search(r'(?i)experiment(?:al|o)', s))
ck('AIE / Sin cadenas visible', has('AIE / SIN CADENAS') and has('[Z6-AIE/SIN-CADENAS]'))

# 2 contrato LR
ck('LR basal TrainingArguments = 1e-4', has('learning_rate=1e-4,'))
ck('LR basal termostato = 1e-4', has('lr_inicial=1e-4,'))
ck('Pulso templado = 1e-3', has('self.lr_templado = 1e-3'))
ck('Bajada templado exacta', has('self.templado_secuencia = [1e-3, 7e-4, 5e-4, 2.5e-4, 1e-4]'))
ck('Templado one-shot preservado', has('not self.templado_realizado') and has('self.templado_realizado = True'))

# 3 Pichi direccional
ck('Primer negativo observa', has('Primer negativo: OBSERVAR una epoch (HOLD).'))
ck('Acelerador +10 luego +15', has('factor = 1.10 if self.aceleraciones_negativas == 0 else 1.15'))
ck('Aceleración exige Δ² negativo', has('delta2_gap < 0.0'))
ck('Primer positivo observa', has('Primer positivo: OBSERVAR una epoch (HOLD).'))
ck('Freno -10 luego -15', has('factor = 0.90 if self.frenadas_positivas == 0 else 0.85'))
ck('Frenado exige 2 positivos', has('self.positivos_consecutivos >= 2'))
ck('Frenado exige Δ² positivo', has('delta2_gap > 0.0'))

# 4 Loss: epoch completa, 2 seguidas, primeras dos respetadas
ck('Loss por update registrada', has('termostato.registrar_loss_step(loss)'))
ck('Todos los bloques requeridos', has('todos_estancados = all(d > -self.loss_umbral_bloque for d in cambios)'))
ck('Umbral loss = 0.02', has('self.loss_umbral_bloque = 0.02'))
ck('LossMean epoch-to-epoch', has('cambio_mean = (loss_mean - self.loss_mean_anterior)'))
ck('Primeras 2 epochs protegidas', has('epoch_num >= 3'))
ck('2 epochs consecutivas', has('self.loss_estancado_activo = self.loss_estancado_racha >= 2'))
ck('Loss override sólo acompaña ΔGAP negativo', has('if isinstance(delta_gap, (int, float)) and delta_gap < 0.0:') and has('loss_override = self.loss_estancado_activo'))

# 5 medición real del golpe
ck('Delta theta L2', has('"delta_theta_l2"'))
ck('Delta theta Linf', has('"delta_theta_linf"'))
ck('Parameter norm', has('"theta_l2"'))
ck('R=UpdateNorm/ParameterNorm', has('"ratio_update_param"'))
ck('Sin clon gigante de parámetros', 'clone()' not in s and 'deepcopy' not in s)
ck('AIE mantiene update theta=-LR*g', has('p.add_(g, alpha=-lr)'))

# 6 invariantes originales
ck('Orden secuencial', has('SequentialSampler(dataset)'))
ck('Guardia runtime B1..BN', has('INVARIANTE VIOLADA EN RUNTIME'))
ck('FFT total', has('param.requires_grad = True'))
ck('CPU/CUDA off', has('os.environ["CUDA_VISIBLE_DEVICES"] = "-1"'))
ck('FP32', has('torch.set_default_dtype(torch.float32)'))
ck('Checkpointing no reentrant', has('gradient_checkpointing_kwargs={"use_reentrant": False}'))
ck('Batch=1 / accum=1', has('per_device_train_batch_size=1,') and has('gradient_accumulation_steps=1,'))
ck('WD=0', has('weight_decay=0,'))
ck('Scheduler HF constant', has('lr_scheduler_type="constant"'))
ck('E6 usa 6 bloques', has('NUM_BLOQUES_DESEADOS = 6'))
ck('Objetivo ~41050 tokens', has('TOKENS_OBJETIVO = 41050'))
ck('MAX_LEN = 43200', has('MAX_LEN = 43200'))

# 7 checkpoint nuevo estado
for key in ['negativos_consecutivos','aceleraciones_negativas','positivos_consecutivos','frenadas_positivas','losses_epoch_anterior','loss_mean_anterior','loss_estancado_racha','loss_estancado_activo']:
    ck(f'Checkpoint conserva {key}', s.count("'"+key+"'") >= 2)

# Mini simulación de las reglas acordadas (independiente del archivo, valida expectativas)
def pichi(lr, negs, accels, poss, brakes, dg, d2, loss_stall=False):
    if dg < 0:
        poss, brakes = 0, 0
        negs += 1
        if loss_stall or (negs >= 2 and d2 is not None and d2 < 0):
            f = 1.10 if accels == 0 else 1.15
            return lr*f, negs, accels+1, poss, brakes
        return lr, negs, accels, poss, brakes

    if dg > 0:
        negs, accels = 0, 0
        poss += 1
        if poss >= 2 and d2 is not None and d2 > 0:
            f = 0.90 if brakes == 0 else 0.85
            return lr*f, negs, accels, poss, brakes+1
        return lr, negs, accels, poss, brakes

    return lr, 0, 0, 0, 0

lr,n,a,p,b = 1e-4,0,0,0,0
lr,n,a,p,b = pichi(lr,n,a,p,b,-.1,None)
ck('Sim: 1er negativo HOLD', abs(lr-1e-4)<1e-15)

lr,n,a,p,b = pichi(lr,n,a,p,b,-.2,-.1)
ck('Sim: 2º negativo acelerando +10%', abs(lr-1.1e-4)<1e-15)

lr,n,a,p,b = pichi(lr,n,a,p,b,-.3,-.1)
ck('Sim: siguiente aceleración +15%', abs(lr-1.265e-4)<1e-15)

# Cambio de dirección: el primer positivo sólo se observa.
lr,n,a,p,b = pichi(lr,n,a,p,b,+.1,+.4)
ck('Sim: 1er positivo HOLD', abs(lr-1.265e-4)<1e-15)

# Segundo positivo y subida acelerando: primer freno -10%.
lr,n,a,p,b = pichi(lr,n,a,p,b,+.2,+.1)
ck('Sim: 2º positivo frenando -10%', abs(lr-1.1385e-4)<1e-15)

# Tercer positivo todavía acelerando: siguiente freno -15%.
lr,n,a,p,b = pichi(lr,n,a,p,b,+.4,+.2)
ck('Sim: siguiente frenada -15%', abs(lr-9.67725e-5)<1e-15)

# Si la subida positiva pierde aceleración, se observa y no se vuelve a frenar.
lr0 = lr
lr,n,a,p,b = pichi(lr,n,a,p,b,+.45,-.15)
ck('Sim: positivo frenándose hace HOLD', abs(lr-lr0)<1e-15)

# La rama LOSS conserva su autoridad acordada sobre un ΔGAP negativo.
lr2,n2,a2,p2,b2 = pichi(1e-4,2,0,0,0,-.01,+.02,True)
ck('Sim: loss estancado abre pese a frenado', abs(lr2-1.1e-4)<1e-15)

ok=sum(x[1] for x in checks); total=len(checks)
print(f'=== TEST COMPLETO FORJA E6: {ok}/{total} ===')
for name,passed,detail in checks:
    print(('✔' if passed else '✖'), name, (('| '+detail) if detail else ''))
if ok != total:
    sys.exit(1)
print('RESULTADO: TODO VERDE. El test no sustituye una dry-run del entorno Z6/HF.')
