#!/usr/bin/env python3
import sys, ast, math, statistics, hashlib
from pathlib import Path

CANON='/home/vigia/Eunoia/AgioOS/Historial_Forja/forja_cimiento__eunoia.py'
path=Path(sys.argv[1] if len(sys.argv)>1 else CANON)
P=F=W=0; fails=[]
def ok(name, cond, detail=''):
 global P,F
 if cond: P+=1; print(f'[PASS] {name}'+(f' | {detail}' if detail else ''))
 else: F+=1; fails.append((name,detail)); print(f'[FAIL] {name}'+(f' | {detail}' if detail else ''))
def warn(name, detail=''):
 global W; W+=1; print(f'[WARN] {name}'+(f' | {detail}' if detail else ''))
print('\n'+'='*78+'\n AGIO / EUNOIA — SUPERTEST E7 RESPIRA MÍNIMA / SUELO LIMPIO — Z6\n'+'='*78)
ok('A0 Forja real localizada', path.is_file(), str(path))
if not path.is_file(): sys.exit(2)
s=path.read_text(encoding='utf-8'); print('[INFO] SHA256 Forja:',hashlib.sha256(s.encode()).hexdigest())
try: tree=ast.parse(s); ok('A1 Sintaxis AST',True)
except Exception as e: ok('A1 Sintaxis AST',False,repr(e)); sys.exit(2)
ok('A2 clipping desactivado','max_grad_norm=0.0' in s)
ok('A3 update directo AIE','p.add_(g, alpha=-lr)' in s)
ok('A4 WD contractual 0','weight_decay != 0.0' in s and 'exige weight_decay=0' in s)
ok('A5 umbral Δ²=.20','templado_umbral_delta2 = 0.20' in s)
ok('A6 llave dinámica REAL','self.templado_evidencia_anterior = False' in s)
ok('A7 llave GAP bajo REAL','self.templado_bajo_anterior = False' in s)
ok('A8 RESPIRA NO borra ΔGAP','if limpiar_memoria_templado_al_cierre:\n            self.delta_gap_anterior = None' not in s)
ok('A9 RESPIRA NO borra Δ²GAP','if limpiar_memoria_templado_al_cierre:\n            self.delta2_gap_anterior = None' not in s)
ok('A10 RESPIRA limpia llave dinámica','self.templado_evidencia_anterior = False' in s)
ok('A11 RESPIRA limpia llave bajo','self.templado_bajo_anterior = False' in s)

# Extraer clases reales sin ejecutar carga de Dolphin/Cimiento.
classes={n.name:n for n in tree.body if isinstance(n,ast.ClassDef)}
need=['Z6TermostatoCognitivoScheduler','Z6AcumulativoIntraEpoch']
ok('B0 Clases reales presentes',all(x in classes for x in need),str([x for x in need if x in classes]))
if not all(x in classes for x in need): sys.exit(2)
import torch
ns={'torch':torch,'math':math,'statistics':statistics}
for name in need:
 mod=ast.Module(body=[classes[name]],type_ignores=[]); ast.fix_missing_locations(mod); exec(compile(mod,str(path),'exec'),ns)
S=ns['Z6TermostatoCognitivoScheduler']; A=ns['Z6AcumulativoIntraEpoch']
class O:
 def __init__(self,lr=1e-3): self.param_groups=[{'lr':lr}]
def mk(low=3.1715):
 o=O(); q=S(o,lr_inicial=1e-3); q.pichi_calibrada=True; q.gap_referencia_inicial=3.6715; q.gap_centro=3.6715; q.gap_bajo=low; q.gap_alto=4.1715; return q,o
def feed(q,g,e):
 q.gap_suma_epoch=float(g); q.gap_tokens_epoch=1; q.gap_acumulado_epoch=[float(g)]; q.regular_al_cerrar_epoca(float(e)); return q.lr_actual

# Trayectoria real E1-E3 abortada.
q,o=mk(); l=[feed(q,3.6129,1),feed(q,3.4202,2),feed(q,3.3983,3)]
ok('B1 Trayectoria REAL E1→E3 dispara T1',all(abs(a-b)<1e-12 for a,b in zip(l,[.001,.001,.01])),str(l))

# Acabar T1: durante Templado se observa, pero no se autoriza siguiente etapa.
feed(q,3.35,4); feed(q,3.30,5)
ok('B2 T1 completo y etapa=1',q.templado_etapa==1 and q.templado_indice_pendiente is None,f'etapa={q.templado_etapa} LR={q.lr_actual}')
ok('B3 RESPIRA mínima limpia sólo llaves',q.templado_evidencia_anterior is False and q.templado_bajo_anterior is False)
ok('B4 RESPIRA conserva ΔGAP/Δ²GAP',q.delta_gap_anterior is not None and q.delta2_gap_anterior is not None,f'dG={q.delta_gap_anterior} d2={q.delta2_gap_anterior}')
prev=q.gap_anterior
feed(q,3.25,6)
ok('B5 Primer suelo limpio NO dispara T2',q.templado_etapa==1 and q.templado_indice_pendiente is None,f'LR={q.lr_actual}')
ok('B6 Continuidad observacional tras RESPIRA',q.delta_gap_actual is not None and abs(q.delta_gap_actual-(3.25-prev))<1e-12,f'dG={q.delta_gap_actual}')
feed(q,3.20,7)
ok('B7 Segundo suelo limpio dispara T2',q.templado_etapa==1 and q.templado_indice_pendiente==1 and abs(q.lr_actual-.1)<1e-12,f'LR={q.lr_actual}')

# Recorrido completo aislando llave dinámica del umbral bajo.
r,ro=mk(low=-999.0)
vals=[3.6,3.5,3.4] # T1 en e3
for e,g in enumerate(vals,1): feed(r,g,e)
# terminar T1
feed(r,3.3,4); feed(r,3.2,5)
ok('C1 Fin T1 RESPIRA',r.templado_etapa==1 and not r.templado_evidencia_anterior and r.delta_gap_anterior is not None)
# dos naturales -> T2
feed(r,3.1,6); ok('C2 Una evidencia post-T1 no dispara',r.templado_etapa==1 and r.templado_indice_pendiente is None)
feed(r,3.0,7); ok('C3 Dos evidencias post-T1 -> T2',abs(r.lr_actual-.1)<1e-12 and r.templado_indice_pendiente==1)
feed(r,2.9,8); feed(r,2.8,9)
ok('C4 Fin T2 RESPIRA',r.templado_etapa==2 and not r.templado_evidencia_anterior and r.delta_gap_anterior is not None)
feed(r,2.7,10); feed(r,2.6,11); ok('C5 Dos evidencias post-T2 -> T3',abs(r.lr_actual-1.0)<1e-12 and r.templado_indice_pendiente==1)
feed(r,2.5,12); feed(r,2.4,13)
ok('C6 Fin T3 RESPIRA',r.templado_etapa==3 and not r.templado_evidencia_anterior and r.delta_gap_anterior is not None)
feed(r,2.3,14); ok('C7 Una evidencia post-T3 no TU',not r.templado_unificado)
feed(r,2.2,15); ok('C8 Segunda evidencia post-T3 -> TU',r.templado_unificado and r.templado_etapa==4 and abs(r.lr_actual-1.0)<1e-12)
feed(r,2.1,16); ok('C9 TU permanente sólo observación',r.templado_unificado and abs(r.lr_actual-1.0)<1e-12)

# state_dict/load_state_dict de llaves + telemetría
sd=r.state_dict()
ok('D1 state_dict llave dinámica','templado_evidencia_anterior' in sd)
ok('D2 state_dict llave bajo','templado_bajo_anterior' in sd)
ok('D3 state_dict conserva ΔGAP/Δ²GAP','delta_gap_anterior' in sd and 'delta2_gap_anterior' in sd)
r2,_=mk(low=-999); r2.load_state_dict(sd)
ok('D4 load_state_dict restaura protocolo',r2.templado_unificado==r.templado_unificado and r2.templado_etapa==r.templado_etapa)
ok('D5 load_state_dict restaura observación',r2.delta_gap_anterior==r.delta_gap_anterior and r2.delta2_gap_anterior==r.delta2_gap_anterior)

# Controles negativos del trigger
n,no=mk(low=-999); feed(n,3.0,1); feed(n,3.01,2); feed(n,3.32,3)
ok('E1 Control negativo dinámico',n.templado_indice_pendiente is None and n.templado_etapa==0)
b,bo=mk(); feed(b,3.10,1); feed(b,3.30,2); feed(b,3.10,3)
ok('E2 Bajo→dentro→bajo NO dispara',b.templado_indice_pendiente is None and b.templado_etapa==0)
eq,eo=mk(); feed(eq,3.1715,1); ok('E3 GAP==gap_bajo no cuenta bajo',eq.templado_bajo_anterior is False)

# AIE real
w=torch.nn.Parameter(torch.tensor([1.0])); a=A([w],lr=1e-6,weight_decay=0.0); w.grad=torch.tensor([2_000_000.0]); a.step()
ok('F1 AIE REAL grad 2,000,000',abs(w.item()+1.0)<1e-6,f'w={w.item()}')
ok('F2 Δθ=LR·g',abs(a.last_update_metrics['delta_theta_l2']-2.0)<1e-6,str(a.last_update_metrics))
before=w.detach().clone(); a.reset_epoch_memory(); ok('F3 reset AIE conserva pesos',torch.equal(before,w.detach()) and a.epoch_step==0)
try: A([torch.nn.Parameter(torch.tensor([1.0]))],lr=1e-3,weight_decay=1e-2); rejected=False
except ValueError: rejected=True
ok('F4 WD!=0 rechazado',rejected)

print('\n'+'='*78+f'\n RESULTADO SUPERTEST: PASS={P} | FAIL={F} | WARN={W}')
if F==0 and W==0: print(' >>> SUPERTEST APROBADO: candidato a relanzamiento en Z6.')
else:
 print(' >>> SUPERTEST NO APROBADO: NO RELANZAR.')
 for n,d in fails: print('    -',n,(': '+d if d else ''))
print('='*78+'\n')
sys.exit(0 if F==0 else 1)
