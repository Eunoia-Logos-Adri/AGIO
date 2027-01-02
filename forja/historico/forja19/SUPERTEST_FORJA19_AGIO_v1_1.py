#!/usr/bin/env python3
'''Regresiones Forja19. Ejecuta definiciones reales por AST, sin carga 8B.'''
from __future__ import annotations
import ast, collections, hashlib, json, math, os, resource, statistics, tempfile, time, types, unittest
from pathlib import Path
import torch
P=Path(__file__).with_name('Forja19_AGIO_EUNOIA_UNICA_v1_1.py'); S=P.read_text(); T=ast.parse(S)
core=types.ModuleType('core'); text=S.split('# FORJA18_NUCLEO_EMBEBIDO_INICIO',1)[1].split('# FORJA18_NUCLEO_EMBEBIDO_FIN',1)[0].split('\n',1)[1]; exec(compile(text,str(P),'exec'),core.__dict__)
E=[]
def evento(*a,**k):E.append((a,k));return {'seq':len(E)}
ENV=dict(math=math,statistics=statistics,torch=torch,time=time,os=os,json=json,hashlib=hashlib,Counter=collections.Counter,
 LR_INICIAL_Z6=5e-4,_resource7c2=resource,_json16=json,_hashlib16=hashlib,_os16=os,_pathlib16=Path,
 _args16=types.SimpleNamespace(memoria_chunk=1000000,observatorio_muestras=0), PIEZAS_ENTENDIMIENTO16=core.PIEZAS17,
 eunoia_evento=evento,safe_ram_peak_gib=lambda:0.,agio16_familia_observacional=lambda n:'prueba', ObservatorioResiduos7AB=None,
 TrainerCallback=object,NUM_BLOQUES_DESEADOS=4,eunoia15_finito=lambda x:isinstance(x,(float,int)) and math.isfinite(x))
def load(name,env=ENV):
 n=next(n for n in T.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name)
 exec(compile(ast.Module(body=[n],type_ignores=[]),str(P),'exec'),env);return env[name]
Camino=load('CaminoRevisable16'); Zona=load('ZonaPichi18'); Centro=load('EunoiaCentro7C'); Actualizador=load('Z6ActualizadorDirecto'); Constructor=load('Constructor16'); Pulso=load('eunoia15_plan_vector'); Control=load('Z6ControladorEunoiaCallback'); primer=load('agio16p5_elegir_lr_primer_gradiente')
# Extract the whole real class, with only the unused hardware base replaced; exercise real methods with measured numeric profiles.
ENV['ATMASelectiva16']=object
ATMA=load('ATMASelectiva18')
class Fisica(ATMA):
 def __init__(self):
  self.disponible=True;self.activo=set();self.politica17=core.PoliticaATMA18(32);self._7c_perfiles={};self._variaciones_acogida=[35.];self._7c_estado='ACOGIDA';self.avisos=[];self._7c_preferida=set();self.ram=151.
 def _memoria_disponible(self):return self.ram
 def _notificar(self,*a,**k):self.avisos.append((a,k))
 def medir(self,u,k,t,m,pre=151,anon=50):
  self._7c_aprender({'directas':list(k),'epoch':(u-1)//4+1,'bloque':(u-1)%4+1,'update':u,'segundos_calculo_sin_optimizador':t,'segundos':t+70,'min_memavailable_calculo_gib':m,'ram_disponible_pre_gib':pre,'memoria_fin_forward':{'RssAnon_gib':anon}},False)
 def decidir(self,u):self._7c_proponer((u-1)//4+1,(u-1)%4+1,u,self.ram);return tuple(sorted(self.activo))
class Regresiones(unittest.TestCase):
 def setUp(self):
  ENV['CENTRO17']=core.CentroAGIO17('regresion');ENV['ZONA_PICHI18']=Zona();E.clear()
 def test_01_atma_replay_U11_U12_sin_doble_resta(self):
  a=Fisica();k=tuple([0]+list(range(15,30)));p=a.politica17;p.campeona=(0,);p.ensayos=1
  p.candidata={'config':k,'campeona':(0,),'observados':1,'contrastes':[],'bloques_contrastados':[],'ahorros_s':[],'ejecutada':True}
  # Actual U11 measurement, with preceding one-region observation as context.
  # Artificially number it U7 for new bounded policy; U11 historical never reopens.
  a._7c_perfiles={(0,):[{'update':5,'bloque':3,'pre':151.,'minimo':112.15,'anon_fin_forward':55.}],k:[{'update':7,'bloque':3,'pre':151.,'minimo':39.52600860595703,'anon_fin_forward':137.24}]}
  a.activo=set(k);self.assertEqual(a.decidir(8),k)
  razon=a.avisos[-1][1]['razon'];self.assertEqual(razon['n_altas'],0);self.assertEqual(razon['delta_incremental_gib'],0.)
  self.assertAlmostEqual(razon['libre_proyectado_gib'],39.52600860595703)
 def test_02_atma_consolida_y_mide_posteriormente(self):
  a=Fisica()
  for u,t,m in [(1,525.67,118.1),(2,545.74,118.08),(3,513.88,118.08),(4,503.2,118.10)]:
   if u>1:self.assertEqual(a.decidir(u),())
   a.medir(u,(),t,m,anon=51)
  for u,t in [(5,507.43),(6,500.06),(7,490.)]:
   self.assertEqual(a.decidir(u),(0,));a.medir(u,(0,),t,112.3,anon=56.7)
  self.assertEqual(a.politica17.campeona,(0,))
  k=a.decidir(8);self.assertGreater(len(k),1)
  for u,t in [(8,470.),(9,470.),(10,470.)]:
   self.assertEqual(a.decidir(u),k);a.medir(u,k,t,25.,anon=140.)
  self.assertTrue(a.politica17.finalizada);self.assertEqual(a.politica17.campeona,k);self.assertEqual(a.politica17.ensayos,2)
  for u in range(11,121):self.assertEqual(a.decidir(u),k)
 def test_03_atma_no_promueve_si_mas_lenta(self):
  a=Fisica()
  for u in range(1,5):a.medir(u,(),500,118,anon=51)
  for u in (5,6,7):k=a.decidir(u);a.medir(u,k,510,112,anon=56)
  k=a.decidir(8);self.assertGreater(len(k),1)
  for u in range(8,11):self.assertEqual(a.decidir(u),k);a.medir(u,k,520,25,anon=140)
  self.assertEqual(a.decidir(11),());self.assertTrue(a.politica17.finalizada)
 def test_04_atma_actual_RAM_disminuye_retiro_real(self):
  a=Fisica();p=a.politica17;p.campeona=tuple(range(16));p.finalizada=True;a.activo=set(p.campeona)
  a._7c_perfiles={():[dict(update=4,bloque=4,pre=151.,minimo=118.,anon_fin_forward=51.)],p.campeona:[dict(update=10,bloque=2,pre=151.,minimo=25.,anon_fin_forward=140.)]}
  a.ram=120.;self.assertEqual(a.decidir(11),());self.assertTrue(p.finalizada)
 def test_05_atma_rechazo_no_cuenta(self):
  p=core.PoliticaATMA18(32);_,k=p.decidir(5,112);self.assertEqual(p.ensayos,0);p.cancelar_preflight(k,'no cabe',M=112);self.assertEqual(p.ensayos,0)
 def test_06_centro_no_sobrescribe_tres_direcciones(self):
  c=Centro()
  for v in (5e-5,1e-4,8e-3):self.assertEqual(c.elegir_lr('A',1e-4,v,[{'G':1,'FP32':.018}]*5,7)[0],v)
 def test_07_pulso_sin_cota_y_solo_homologo(self):
  filas=[{'epoch':1,'bloque':2,'R_global':5e-6,'capas':[{'capa':'A','R':5e-6,'lr':1e-4}]},{'epoch':2,'bloque':2,'R_global':1e-6,'capas':[{'capa':'A','R':1e-6,'lr':1e-4}]},{'epoch':2,'bloque':1,'R_global':1e-12,'capas':[{'capa':'A','R':1e-12,'lr':1e-4}]}]
  loss=[{'epoch':1,'bloque':2,'loss':2.},{'epoch':2,'bloque':2,'loss':1.9}]
  out=Pulso({'A':1e-4},filas,loss,{},2,bloque_destino=2)
  self.assertAlmostEqual(out['vector']['A'],5e-4);self.assertEqual(out['direcciones_35']['A'],'SUBIR')
 def preparar(self,pulso,history=None,resumen=None):
  c=Constructor(camino=Camino());ctrl=types.SimpleNamespace(historial_capas=[],_ultimo_plan_pulso={'criterios_35':{n:{'n_ejemplos_favorables':1} for n in pulso}})
  if history is not None:c._serie=lambda *_:history
  return c,ctrl
 def test_08_igualdad_direcciones_y_fichas_reales(self):
  prev={'A':1e-4,'B':1e-4,'C':1e-4};prop={'A':5e-5,'B':1e-4,'C':8e-4};c,ctrl=self.preparar(prop)
  v=c.seleccionar(2,prop,prev,[],ctrl);self.assertEqual(v,prop)
  self.assertEqual(ENV['CENTRO17'].resumen()['contadores']['CONSIDERADA'],1)
  c.camino.confirmar_autorizacion(2,v,'CONSTRUCTOR16_GRAMATICA_Y_CAMINO')
  p=[torch.nn.Parameter(torch.ones(2)) for _ in prev];o=Actualizador(p,lr=5e-4);o.configurar_mapa_capas(list(zip(prev,p)));o.establecer_vector_lr(v);o.abrir_epoch()
  for x in p:x.grad=torch.ones_like(x)
  o.step();c.camino.registrar_update(3,1,9,v)
  for n,x in zip(prev,p):self.assertTrue(torch.allclose(x,torch.ones_like(x)-v[n],atol=1e-7,rtol=0))
  self.assertEqual(o.vector_actual(),v)
 def test_09_conflicto_conciliado_no_sobrescrito(self):
  historia={'A':[{'epoch':1,'R':1e-6,'LR':2e-4},{'epoch':2,'R':1e-6,'LR':1e-4}]};res=[{'epoch':1,'loss_por_bloque':[2.]*4},{'epoch':2,'loss_por_bloque':[1.9]*4}]
  c,ctrl=self.preparar({'A':5e-5},historia)
  v=c.seleccionar(2,{'A':5e-5},{'A':1e-4},res,ctrl,bloque_destino=2)
  self.assertAlmostEqual(v['A'],1e-4,places=14);self.assertEqual(set(c.reglas_activas['A']['propuestas_comunes_lr']),{'CONSTRUCTOR','PULSO'})
 def test_10_callback_bloque_real_y_autorizacion(self):
  c,ctrl=self.preparar({'A':1e-4});ENV['CONSTRUCTOR16']=c
  # Actual callback method and optimizer, not copy of code.
  cb=Control(None);cb._ultimo_resumen=[];cb.historial_capas=[{'epoch':1,'bloque':2,'R_global':5e-6,'capas':[{'capa':'A','R':5e-6,'lr':1e-4}]},{'epoch':2,'bloque':2,'R_global':1e-6,'capas':[{'capa':'A','R':1e-6,'lr':1e-4}]}];cb.historial_losses_pre=[{'epoch':1,'bloque':2,'loss':2.},{'epoch':2,'bloque':2,'loss':1.9}]
  p=torch.nn.Parameter(torch.ones(2));o=Actualizador([p],lr=5e-4);o.configurar_mapa_capas([('A',p)]);o.establecer_vector_lr({'A':1e-4});o.abrir_epoch();cb.vector_epoch=o.vector_actual();cb.vector_autorizado=o.vector_actual()
  # For a chronological authentic target B2 in E3 only past E1/E2 data are used.
  cb._rectificar_entre_bloques(o,3,1,{})
  v=o.vector_actual();self.assertAlmostEqual(v['A'],5e-4);self.assertEqual(cb.vector_autorizado,v)
  self.assertEqual(c.camino.autorizacion_vigente(3,2)[0]['vector_hash'],c.camino.firma_vector(v));p.grad=torch.ones_like(p);o.step();c.camino.registrar_update(3,2,10,v)
 def test_26_propuesta_del_destino_se_reutiliza_sin_recalculo(self):
  c,_=self.preparar({'A':1e-4});ENV['CONSTRUCTOR16']=c
  cb=Control(None);cb._ultimo_resumen=[];cb.historial_capas=[];cb.historial_losses_pre=[]
  p=torch.nn.Parameter(torch.ones(2));o=Actualizador([p],lr=5e-4);o.configurar_mapa_capas([('A',p)]);o.establecer_vector_lr({'A':1e-4});o.abrir_epoch();cb.vector_epoch=o.vector_actual();cb.vector_autorizado=o.vector_actual()
  plan={'vector':{'A':5e-4},'criterios_35':{'A':{'n_ejemplos_favorables':1}}}
  previo=ENV['eunoia15_plan_vector']
  def prohibido(*a,**k):raise AssertionError('No recalcular una propuesta del mismo destino')
  ENV['eunoia15_plan_vector']=prohibido
  try:cb._rectificar_entre_bloques(o,3,1,{},plan=plan)
  finally:ENV['eunoia15_plan_vector']=previo
  self.assertEqual(o.vector_actual(),plan['vector'])
  self.assertEqual(cb.vector_autorizado,plan['vector'])
 def test_11_camino_no_acepta_vector_distinto(self):
  c=Camino();v={'A':1e-4};c.registrar_propuesta_bloque(2,2,[{'tensor':'A','lr_propuesto':1e-4}],v)
  with self.assertRaises(RuntimeError):c.confirmar_autorizacion_bloque(2,2,{'A':2e-4},'DECISION_COMUN_CONTRASTE_BLOQUE')
 def test_12_zona_busca_antes_de_entrar_y_tres_direcciones(self):
  for a,b,sign in [(1e-6,2e-6,'BAJAR'),(2e-6,1e-6,'SUBIR'),(1e-6,1e-6,'MANTENER')]:
   z=Zona();z.observar(1,3.5,3.4,[2.]*4);z.observar(2,3.4,3.3,[1.9]*4);r=z.observar(3,3.35,3.25,[1.85]*4)
   self.assertEqual(r['estado'],'ACERCAMIENTO');v,d=z.proponer_lr('A',1e-4,1e-4,[{'R':a},{'R':b}]);self.assertEqual(d['direccion'],sign);self.assertEqual(z.resumen()['referencias_busqueda'],1)
 def test_13_copia_profunda(self):
  c=core.CentroAGIO17('test');m=c.emitir('PULSO','PROPUESTA','a',['ELECTOR'],datos_compactos={'x':1.},evidencia_refs=[{'seq':1}]);f=c.consultar('ELECTOR')[0];f['datos_compactos']['x']=7;f['evidencia_refs'][0]['seq']=9;g=c.consultar('ELECTOR')[0];self.assertEqual(g['datos_compactos']['x'],1);self.assertEqual(g['evidencia_refs'][0]['seq'],1)
 def test_14_representabilidad_antes_de_mutacion(self):
  p=torch.nn.Parameter(torch.ones(2));q=torch.nn.Parameter(torch.ones(2));o=Actualizador([p,q],lr=5e-4);o.configurar_mapa_capas([('A',p),('B',q)]);o.establecer_vector_lr({'A':5e-4,'B':1e38});o.abrir_epoch();p.grad=torch.ones_like(p);q.grad=torch.full_like(q,10.)
  with self.assertRaises(FloatingPointError):o.step()
  self.assertTrue(torch.equal(p,torch.ones_like(p)));self.assertTrue(torch.equal(q,torch.ones_like(q)))
 def test_15_referencia_inicial_individual_no_cota_fija(self):
  v,d=primer({'A':1.,'B':100.},{'A':1,'B':1},5e-4);self.assertNotEqual(v['A'],v['B']);self.assertAlmostEqual(math.hypot(v['A'],100*v['B']),math.hypot(.0005,.05));self.assertGreater(v['A'],5e-4)
 def test_16_no_reabrir_sin_muestras_despues_del_plazo(self):
  p=core.PoliticaATMA18(32);p.decidir(5,100);self.assertEqual(p.decidir(11,100)[0],'MANTENER_CAMPEONA');self.assertTrue(p.finalizada)
 def test_17_zona_referencias_no_mezclan_bloques(self):
  z=Zona();z.observar(1,3.5,3.4,[2.]*4);z.observar(2,3.4,3.3,[1.9]*4);z.observar(3,3.35,3.25,[1.75]*4)
  z.proponer_lr('A',1e-4,1e-4,[{'R':1e-6},{'R':2e-6}],bloque=1)
  _,d=z.proponer_lr('A',1e-4,1e-4,[{'R':1e-8},{'R':2e-8}],bloque=2)
  self.assertEqual(d['pulso_referencia_propio'],1e-8)
  self.assertEqual(z.resumen()['referencias_busqueda'],2)
 def test_18_atma_considera_ficha_de_la_misma_medicion(self):
  a=Fisica();a.medir(2,(),525.67,118.1,anon=51.)
  b=ENV['CENTRO17'];mid=b.emitir('OBSERVADOR','OBSERVACION','RAM',['ATMA'],codigo='ATMA_UPDATE',update=2,datos_compactos={'min_memavailable_calculo_gib':118.1})
  a.decidir(3)
  self.assertEqual(b.resumen()['contadores']['CONSIDERADA'],1)
  self.assertTrue(any(x[0] and x[0][0]=='AGIO18_ATMA_FICHAS_CONSIDERADAS' for x in E))
class ActualizadorYTurnos19(unittest.TestCase):
 def test_19_pesos_y_metricas_equivalentes_varios_pasos(self):
  # Independiente del algoritmo de suma nuevo: referencia FP32 + reducciones FP64 originales.
  gen=torch.Generator().manual_seed(19)
  ps=[torch.nn.Parameter(torch.randn(n,generator=gen)) for n in (1003,37,65)]
  nombres=['A','B','C'];o=Actualizador(ps,lr=5e-4);o.configurar_mapa_capas(list(zip(nombres,ps)))
  o._tam_chunk=127
  ref=[p.detach().clone() for p in ps]
  for j in range(4):
   v=dict(zip(nombres,(5e-4*(j+1),1e-3/(j+1),1e-7)))
   o.establecer_vector_lr(v);o.abrir_epoch();esperadas={}
   for n,p,r in zip(nombres,ps,ref):
    prev=r.clone();g=torch.randn(p.shape,generator=gen)
    p.grad=None if n=='C' and j%2 else g.clone()
    if p.grad is not None:r.add_(g,alpha=-v[n])
    else:g.zero_()
    delta=r-prev;td=prev.double();gd=g.double();dd=delta.double()
    esperadas[n]={'theta_l2':td.square().sum().sqrt().item(),
      'grad_l2':gd.square().sum().sqrt().item(),'delta_theta_l2':dd.square().sum().sqrt().item(),
      'theta_grad_producto':torch.dot(td,gd).item(),'T_primer_orden_efectivo':torch.dot(gd,dd).item()}
    if p.grad is not None:esperadas[n]['fraccion_fp32_modificada']=torch.count_nonzero(delta).item()/delta.numel()
   o.step();o.cerrar_epoch()
   for p,r in zip(ps,ref):self.assertTrue(torch.equal(p,r))
   for m in o.last_tensor_metrics:
    for k,val in esperadas[m['tensor']].items():
     self.assertTrue(math.isclose(m[k],val,rel_tol=1e-12,abs_tol=1e-12),(m['tensor'],k,m[k],val))
   self.assertEqual(o.pasos_aplicados,j+1)
 def test_20_archivo_sin_hilo_y_con_turnos(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);origen=p/'origen';origen.mkdir();destino=p/'destino';destino.mkdir()
   for i in (4,8,12):(origen/f'checkpoint-{i}').mkdir()
   eventos=[];a=core.ArchivadorCoordinado19(origen,destino,'r',conservar=2,evento=lambda t,**k:eventos.append((t,k)))
   self.assertFalse(hasattr(a,'_hilo'));self.assertFalse(hasattr(a,'_cola'))
   def copia(nombre):
    self.assertTrue(a.estado()['ocupado']);eventos.append(('COPIANDO',{'checkpoint':nombre}))
   a._copiar_validar=copia;a.archivar(12)
   self.assertEqual([t for t,k in eventos],['ARCHIVO19_INICIO_TURNO','COPIANDO','ARCHIVO19_FIN_TURNO'])
   self.assertFalse(a.estado()['ocupado']);self.assertGreaterEqual(eventos[-1][1]['segundos'],0)
 def test_21_archivo_error_preserva_origen(self):
  with tempfile.TemporaryDirectory() as d:
   origen=Path(d)/'origen';origen.mkdir();destino=Path(d)/'destino';destino.mkdir()
   for i in (4,8,12):(origen/f'checkpoint-{i}').mkdir()
   c=origen/'checkpoint-4';(c/'model.safetensors').write_bytes(b'pesos');(c/'agio17_manifiesto.json').write_text('{}')
   eventos=[];a=core.ArchivadorCoordinado19(origen,destino,'r',conservar=2,evento=lambda t,**k:eventos.append((t,k)))
   # Destino mismo sistema de archivos: la rutina real debe rechazarlo y preservar.
   a.archivar(12);self.assertTrue((c/'model.safetensors').exists());self.assertEqual(len(a.traslados),0)
   self.assertIn('ARCHIVO17_ERROR',[t for t,k in eventos]);self.assertFalse(a.estado()['ocupado'])
 def test_22_archivo_copia_verificada_otro_fs(self):
  if not Path('/dev/shm').is_dir() or os.stat('/dev/shm').st_dev==os.stat(tempfile.gettempdir()).st_dev:
   self.skipTest('Sin segundo filesystem local de prueba')
  with tempfile.TemporaryDirectory() as d,tempfile.TemporaryDirectory(dir='/dev/shm') as dest:
   origen=Path(d)
   for i in (4,8,12):(origen/f'checkpoint-{i}').mkdir()
   c=origen/'checkpoint-4';contenido=b'pesos de prueba'*1000;(c/'model.safetensors').write_bytes(contenido);(c/'agio17_manifiesto.json').write_text('{}')
   a=core.ArchivadorCoordinado19(origen,dest,'r',conservar=2,reserva_bytes=0)
   a.archivar(12);self.assertFalse(c.exists());self.assertEqual((Path(dest)/'r/checkpoint-4/model.safetensors').read_bytes(),contenido)
   self.assertTrue(a.traslados[0]['sha256_verificado'])
 def test_23_archivador_activo_es_coordinado(self):
  asignacion=next(n for n in T.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='ARCHIVADOR16' for t in n.targets))
  self.assertEqual(asignacion.value.func.id,'ArchivadorCoordinado19')
  self.assertIn('ARCHIVADOR16.archivar(ultimo_paso=paso)',S)

# La batería anterior permanece intacta (solo rutas/nombres adaptados).
# No ejecutar como aceptación los contratos que el nuevo diseño retira.
# Cada sustitución se declara y se verifica mediante las regresiones actuales.
# No equivale a certificar el comportamiento sobre 8B.
SUSTITUIDAS={
 'Test03LR7CBidireccional.test_24_centro_puede_bajar_por_gradiente':'06, 08, 09: Centro no arbitra',
 'Test03LR7CBidireccional.test_26_mutacion_al_veto_antiguo_seria_detectada':'06, 08, 09: la condición a mutar se retiró',
 'Test04ZonaPichi.test_33_no_pide_lr_bajo_en_observar':'12: Pichi participa sin modo',
 'Test04ZonaPichi.test_34_ensayo_necesita_estado_y_elegibilidad':'12, 17: sin esperar estado especial',
 'Test04ZonaPichi.test_35_ensayo_reduce_solo_al_concentrado_que_acelera':'12: las tres direcciones incluidas',
 'Test04ZonaPichi.test_36_ensayo_no_sustituye_mejor_bajada_constructor':'09: no dar prioridad a ninguna propuesta',
 'Test04ZonaPichi.test_37_ensayo_guarda_limite_relativo':'07, 12: no limitar magnitud con raíz/porcentaje',
 'Test11IntegracionLigeraHeredada.test_77_monitor_llega_atma_y_decision_cambia':'18: adaptador con perfiles reales',
 'Test12CentroGuardiasHeredadas.test_70_escucha_atma_integrada_en_codigo_principal':'18: llamada real a través de bus, no coincidencia textual',
 'Test13ATMA18Acuerdos.test_85_no_cierre_por_tres_intentos_ni_diez':'02, 16: cerrar U10, acuerdo actualizado',
 'Test13ATMA18Acuerdos.test_87_lr_trae_cadena_completa_y_pulso_respetado':'08, 09, 10: decisión común y autorización',
 'Test14CadenaFronteraReal.test_90_conflicto_E2_pulso_constructor_centro_camino_pesos':'08, 09, 10: consenso y no privilegio de una fuente',
 'Test15ATMA18Continuidad.test_91_continuar_candidata_revalida_antes_forward':'01, 04: adaptador completo; continuación y caída real',
 'Test16SinVetosHeredados.test_94_atma_ganancia_menor_15pct_puede_compensar':'24: mismo contrato físico, sin depender de etiqueta',
 'Test16SinVetosHeredados.test_96_zona_tres_direcciones_con_mismo_programa':'12: mantener se publica también',
 'Test17FronterasFisicas.test_101_multi_region_nace_del_presupuesto_y_mediciones':'02: ampliación antes de U10, no U15',
}
class Contratos19(unittest.TestCase):
 def test_24_ganancia_pequena_no_vetada(self):
  p=core.PoliticaATMA18(32)
  for b in (2,3,4):p.observar((),b,100.,120.,b)
  _,k=p.decidir(5,112.);p.confirmar_ejecutada(k)
  p.observar(k,1,99.5,110.,5)
  self.assertEqual(p.observar(k,2,99.5,110.,6),'SEGUIR_MIDIENDO')
  self.assertEqual(p.observar(k,3,99.5,110.,7),'PROMOCIONAR');self.assertEqual(p.campeona,k)
 def test_25_camino_mantiene_autorizacion_al_cambiar_bloque(self):
  c=Camino();v={'A':1e-4};w={'A':5e-4}
  c.confirmar_autorizacion_bloque(1,1,v,'ACOGIDA_PRIMER_GRADIENTE')
  c.registrar_update(1,1,1,v);c.registrar_update(1,2,2,v)
  c.registrar_propuesta_bloque(1,3,[{'tensor':'A','lr_propuesto':w['A']}],w)
  c.confirmar_autorizacion_bloque(1,3,w,'DECISION_COMUN_CONTRASTE_BLOQUE')
  c.registrar_update(1,3,3,w);c.registrar_update(1,4,4,w)
  self.assertEqual(c.resumen()['updates_confirmados'],4)
  self.assertEqual(c.autorizacion_vigente(1,4)[1],3)
class AcogidaU1(unittest.TestCase):
 def setUp(self):
  ENV['CENTRO17']=core.CentroAGIO17('acogida');ENV['ZONA_PICHI18']=Zona();E.clear()
 def test_27_datos_reales_U1_no_contaminan_coste(self):
  a=Fisica()
  a.medir(1,(),519.004,148.084,pre=151.,anon=20.)
  self.assertFalse(a._7c_perfiles);self.assertEqual(a.politica17.perfiles.get((),{}),{})
  self.assertEqual(a.acogida_u1_fisica['minimo'],148.084)
  self.assertEqual(a.decidir(2),())
  for u,t,m in [(2,529.49,118.088),(3,507.13,118.066),(4,513.533,118.065)]:
   a.medir(u,(),t,m,pre=151.,anon=51.)
  self.assertEqual(a.decidir(5),(0,));a.medir(5,(0,),521.943,112.416,pre=151.,anon=56.7)
  self.assertIsNone(a._coste_marginal_homologo())
  for u,t,m in [(6,510.,112.388),(7,490.,112.366)]:
   self.assertEqual(a.decidir(u),(0,));a.medir(u,(0,),t,m,pre=151.,anon=56.7)
  self.assertAlmostEqual(a._coste_marginal_homologo(),5.7,places=8)
  self.assertEqual(a.politica17.campeona,(0,));k=a.decidir(8);self.assertGreater(len(k),1)
  for u in (8,9,10):
   self.assertEqual(a.decidir(u),k);a.medir(u,k,460.,20.,pre=151.,anon=145.)
  self.assertEqual(a.decidir(11),k);self.assertTrue(a.politica17.finalizada)
  self.assertNotIn(1,[r['update'] for serie in a._7c_perfiles.values() for r in serie])
 def test_28_U1_inyectada_no_es_referencia_marginal(self):
  a=Fisica();a._7c_perfiles={():[dict(update=1,bloque=1,pre=151.,minimo=148.,anon_fin_forward=20.)],(0,):[dict(update=5,bloque=1,pre=151.,minimo=112.,anon_fin_forward=56.)]}
  self.assertIsNone(a._coste_marginal_homologo())
 def test_29_U1_no_es_pulso_ordinario(self):
  filas=[{'epoch':1,'bloque':1,'R_global':5e-6,'capas':[{'capa':'A','R':5e-6,'lr':1e-4}]},{'epoch':2,'bloque':1,'R_global':1e-6,'capas':[{'capa':'A','R':1e-6,'lr':1e-4}]}]
  loss=[{'epoch':1,'bloque':1,'loss':2.},{'epoch':2,'bloque':1,'loss':1.9}]
  v=Pulso({'A':1e-4},filas,loss,{},2,bloque_destino=1)
  self.assertEqual(v['vector']['A'],1e-4);self.assertEqual(v['criterios_35']['A']['n_ejemplos_favorables'],0)
  filas.append({'epoch':3,'bloque':1,'R_global':.5e-6,'capas':[{'capa':'A','R':.5e-6,'lr':1e-4}]});loss.append({'epoch':3,'bloque':1,'loss':1.8})
  v=Pulso({'A':1e-4},filas,loss,{},3,bloque_destino=1);self.assertAlmostEqual(v['vector']['A'],2e-4)
 def test_30_U1_excluida_constructor_y_pichi_solo_B1(self):
  c=Constructor(camino=Camino());hist={'A':[{'epoch':1,'R':5e-6,'LR':2e-4},{'epoch':2,'R':1e-6,'LR':1e-4}]};c._serie=lambda *_:hist
  ctrl=types.SimpleNamespace(historial_capas=[],_ultimo_plan_pulso={});res=[{'epoch':1,'loss_por_bloque':[2.]*4},{'epoch':2,'loss_por_bloque':[1.9]*4}]
  ENV['ZONA_PICHI18'].observar(1,3.5,3.4,[2.]*4);ENV['ZONA_PICHI18'].observar(2,3.4,3.3,[1.9]*4)
  v=c.seleccionar(2,{'A':1e-4},{'A':1e-4},res,ctrl,bloque_destino=1)
  self.assertEqual(v['A'],1e-4);self.assertFalse(c.reglas_activas['A']['propuestas_comunes_lr'])
  c.seleccionar(2,{'A':1e-4},{'A':1e-4},res,ctrl,bloque_destino=2)
  self.assertEqual(set(c.reglas_activas['A']['propuestas_comunes_lr']),{'CONSTRUCTOR','ZONA_PICHI'})
 def test_31_presion_U1_no_se_ignora(self):
  a=Fisica();a._7c_aprender({'directas':[],'epoch':1,'bloque':1,'update':1,'segundos_calculo_sin_optimizador':500.,'min_memavailable_calculo_gib':7.,'ram_disponible_pre_gib':151.},True)
  self.assertTrue(a.politica17.finalizada);self.assertEqual(a.politica17.campeona,())
 def test_32_finalizar_real_acogida_fuera_de_todos_los_perfiles(self):
  env=dict(ENV);env['PoliticaATMA18']=core.PoliticaATMA18
  env['agio16p4_memoria_proceso']=lambda:{'RssAnon_gib':31.}
  base=load('ATMASelectiva16',env);cls=load('ATMASelectiva18',env)
  modelo=types.SimpleNamespace(model=types.SimpleNamespace(layers=[torch.nn.Linear(2,2)],gradient_checkpointing=True))
  modelo.gradient_checkpointing_disable=lambda:setattr(modelo.model,'gradient_checkpointing',False)
  a=cls(modelo,16,available_gib=lambda:151.,tiempo=lambda:600.)
  self.assertTrue(a.disponible)
  for u,minimo in [(1,148.),(2,118.)]:
   a.empezado=(1,u,u,0.,151.,0.);a.instante_preopt=500.;a._fin_calculo_registrado=True
   a._recursos_inicio={'RssAnon_gib':31.};a._recursos_fin_forward={'RssAnon_gib':51.}
   a._min_libre_update=minimo;a._monitor_lecturas=100;a._monitor_integral_libre_gib_s=60000.;a._monitor_duracion_muestreada_s=500.
   a.vistas={0}
   fila=a.finalizar(1,u,u)
   self.assertEqual(fila['referencia_fisica_comparable'],u!=1)
   self.assertEqual(len(a._minimos_libres_acogida),u-1)
   self.assertNotIn(1,a.ultimo_homologo_fisico)
   self.assertNotIn(1,a.ultimo_homologo_observacional)
   self.assertNotIn(1,a.ultimo_homologo)
  self.assertEqual(len(a.muestras),2);self.assertEqual(a._minimos_libres_acogida,[118.]);self.assertEqual(a._7c_perfiles[()][0]['update'],2)
if __name__=='__main__':
 import COMPATIBILIDAD_FORJA19_v1_1_HISTORICA as historica
 def aplanar(suite):
  for t in suite:
   if isinstance(t,unittest.TestSuite):yield from aplanar(t)
   else:yield t
 antiguas=list(aplanar(unittest.defaultTestLoader.loadTestsFromModule(historica)))
 omitidas={}; vigentes=[]
 for test in antiguas:
  nombre='.'.join(test.id().split('.')[-2:])
  if nombre in SUSTITUIDAS:omitidas[nombre]=SUSTITUIDAS[nombre]
  else:vigentes.append(test)
 if set(omitidas)!=set(SUSTITUIDAS):raise RuntimeError('Inventario de sustituciones no coincide')
 nuevas=list(aplanar(unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__))))
 print('CONTRATOS HISTORICOS VIGENTES:',len(vigentes),'DE',len(antiguas),flush=True)
 for nombre,motivo in omitidas.items():print('SUSTITUIDA:',nombre,'=>',motivo,flush=True)
 print('REGRESIONES F19:',len(nuevas),flush=True)
 resultado=unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(vigentes+nuevas))
 if not resultado.wasSuccessful():raise SystemExit(1)
 print('SUPERTEST19: CPU/AST; no certifica 8B, GPQA, restauración ni velocidad Xeon.')

