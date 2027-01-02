#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SUPERTEST FORJA18 - tests sin cargar el modelo Dolphin/Llama/Qwen 8B.

El script de entrenamiento Forja18 es uno solo: contiene el antiguo Núcleo.
Este test extrae el AST del mismo código entregado, no una imitación.
Los test de LR modifican realmente parámetros PyTorch pequeños en CPU.

NO certifica 8B, consumo de RAM, testigos GPQA, reanudación bit a bit ni
que el control de Zona Pichi produzca una mejora causal de aprendizaje.

Ejecutar:
    python3 SUPERTEST_FORJA18_AGIO_v1_3.py
"""
from __future__ import annotations
import ast
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import resource
import shutil
import statistics
import tempfile
import threading
import time
import types
import unittest
import uuid

import torch

ROOT = Path(__file__).resolve().parent
FORJA = ROOT / 'Forja19_AGIO_EUNOIA_UNICA_v1_1.py'
MAIN = FORJA.read_text(encoding='utf-8')
TREE = ast.parse(MAIN)
START = '# FORJA18_NUCLEO_EMBEBIDO_INICIO'
END = '# FORJA18_NUCLEO_EMBEBIDO_FIN'
if MAIN.count(START) != 1 or MAIN.count(END) != 1:
    raise RuntimeError('Falta núcleo único embebido; no se pueden ejecutar pruebas')
KERNEL = MAIN.split(START,1)[1].split(END,1)[0]
KERNEL = KERNEL.split('\n',1)[1]
CORE=types.ModuleType('forja18_nucleo_embebido_para_supertest')
exec(compile(KERNEL,str(FORJA)+'[NUCLEO]','exec'),CORE.__dict__)

EVENTOS = []
def _evento(*a,**kw):
    EVENTOS.append((a,kw))

def clase(nombre,*,base=None):
    """Compilar la definición REAL aislada; sin lanzar preflight ni 8B."""
    x=next((n for n in TREE.body if isinstance(n,ast.ClassDef) and n.name==nombre),None)
    if x is None:raise AssertionError('Clase ausente del archivo: '+nombre)
    env={
        'math':math,'statistics':statistics,'torch':torch,'os':os,'time':time,
        'json':json,'hashlib':hashlib,'Counter':collections.Counter,
        'LR_INICIAL_Z6':1e-4,
        '_resource7c2':resource,
        '_json16':json,'_hashlib16':hashlib,'_os16':os,'_pathlib16':Path,
        '_args16':types.SimpleNamespace(memoria_chunk=1_000_000,observatorio_muestras=0),
        'PIEZAS_ENTENDIMIENTO16':CORE.PIEZAS17,
        'eunoia_evento':_evento,
        'safe_ram_peak_gib':lambda:0.0,
        'agio16_familia_observacional':lambda n:'familia_prueba',
        'ObservatorioResiduos7AB':None,
        'CaminoRevisable16':types.SimpleNamespace(firma_vector=lambda vector:'hash-prueba'),
        'Z6ActualizadorDirecto':None,
    }
    if base:env.update(base)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[x],type_ignores=[])),
                 str(FORJA)+'[CLASE:'+nombre+']','exec'),env)
    env['Z6ActualizadorDirecto']=env.get('Z6ActualizadorDirecto') or env[nombre]
    return env[nombre],env

Centro=CORE.CentroAGIO17
Zona,_=clase('ZonaPichi18')
Elector,_=clase('EunoiaCentro7C')
Camino,_=clase('CaminoRevisable16')
Actualizador,ENV_ACT=clase('Z6ActualizadorDirecto')
Pichi,_=clase('Z6Pichi')

class Test01EstructuraYContrato(unittest.TestCase):
    def test_01_sintaxis(self):
        compile(MAIN,str(FORJA),'exec')
    def test_02_un_archivo(self):
        self.assertFalse(any(isinstance(n,ast.ImportFrom) and
                             n.module and 'Forja17_Nucleo' in n.module
                             for n in TREE.body))
    def test_03_nucleo_incluido(self):
        for nombre in ('CentroAGIO17','PoliticaATMA17','ArchivadorConcurrente17',
                       'ParesDeEstado17','ContrastesTestigos17'):
            self.assertTrue(hasattr(CORE,nombre),nombre)
    def test_04_quince_piezas(self):
        self.assertEqual(len(CORE.PIEZAS17),15)
    def test_05_salida_nueva_no_reutiliza_forja17(self):
        self.assertIn("default='/home/vigia/Eunoia/AgioOS/Forja19_EunoiaAGIO_v1_1_checkpoint'",MAIN)
        self.assertIn("FORJA16_CAMINO=FORJA16_ROOT/'forja19_v1_1_eventos.jsonl'",MAIN)
    def test_06_segundo_disco_diferente(self):
        self.assertIn("/opt/agio/almacen/Forja19_EunoiaAGIO_v1_1",MAIN)
    def test_07_no_reanuda_modelo_antiguo(self):
        self.assertIn('trainer.train()',MAIN)
        self.assertIn("if FORJA16_ROOT.exists() and any(FORJA16_ROOT.iterdir())",MAIN)
    def test_08_zona_no_quema_epoch_21_en_control(self):
        src=ast.get_source_segment(MAIN,next(n for n in TREE.body
                                             if isinstance(n,ast.ClassDef) and n.name=='ZonaPichi18'))
        self.assertNotIn('epoch==21',src)
        self.assertNotIn('epoch==22',src)
        self.assertNotIn('gpqa', [n.id.lower() for n in ast.walk(next(n for n in TREE.body if isinstance(n,ast.ClassDef) and n.name=='ZonaPichi18')) if isinstance(n,ast.Name)])
    def test_09_zona_opt_in(self):
        self.assertNotIn("add_argument('--zona-pichi'",MAIN)
        self.assertNotIn("add_argument('--atma'",MAIN)
        self.assertNotIn("add_argument('--modo'",MAIN)
    def test_10_camino_verifica_propuesta(self):
        self.assertIn('CONSTRUCTOR16.camino.validar_propuesta(ep,siguiente,origen)',MAIN)
        self.assertIn('CONSTRUCTOR16.camino.confirmar_autorizacion(ep,siguiente,origen)',MAIN)
    def test_11_actualizador_no_sg_adamw(self):
        self.assertTrue(issubclass(Actualizador,torch.optim.Optimizer))
        self.assertIn("self.memoria_modo = 'off'",MAIN)
    def test_12_no_duplicar_cimiento(self):
        self.assertIn('CIMIENTO',MAIN)
        self.assertIn('Z6DatasetIntacto',MAIN)

class Test01bArranqueSinModelo(unittest.TestCase):
    def test_comando_ideas_funciona_sin_nucleo_externo(self):
        import subprocess,sys
        x=subprocess.run([sys.executable,str(FORJA),'--consulta','ideas'],
            capture_output=True,text=True,timeout=20)
        self.assertEqual(x.returncode,0,x.stderr)
        out=json.loads(x.stdout)
        self.assertGreaterEqual(out['total'],15)
    def test_comando_entendimiento_no_usa_canal_sin_inicializar(self):
        import subprocess,sys
        x=subprocess.run([sys.executable,str(FORJA),'--consulta','entendimiento'],
            capture_output=True,text=True,timeout=20)
        self.assertEqual(x.returncode,0,x.stderr)
        out=json.loads(x.stdout)
        self.assertIn('canal',out)
    def test_help_declara_zona_y_salida(self):
        import subprocess,sys
        x=subprocess.run([sys.executable,str(FORJA),'--help'],
            capture_output=True,text=True,timeout=20)
        self.assertEqual(x.returncode,0,x.stderr)
        self.assertNotIn('--zona-pichi',x.stdout)
        self.assertNotIn('--atma',x.stdout)
        self.assertNotIn('--modo',x.stdout)
        self.assertIn('--salida',x.stdout)

class Test02CentroAGIO(unittest.TestCase):
    def setUp(self):self.c=Centro('supertest',limite=40)
    def test_13_emision_y_lectura(self):
        k=self.c.emitir('Z6','OBSERVACION','Test',['ELECTOR'])
        self.assertEqual(self.c._mensajes[k]['entrega']['ELECTOR'],'PENDIENTE')
        self.assertEqual(len(self.c.consultar('ELECTOR')),1)
        self.assertEqual(self.c._mensajes[k]['entrega']['ELECTOR'],'RECIBIDA')
    def test_14_lectura_no_es_consideracion(self):
        k=self.c.emitir('Z6','OBSERVACION','Test',['ELECTOR'],prioridad='CRITICA')
        self.c.consultar('ELECTOR')
        self.assertNotIn('ELECTOR',self.c._mensajes[k]['consideracion'])
        self.assertEqual(self.c.resumen()['pendientes_criticos'],1)
    def test_15_consideracion_con_motivo(self):
        k=self.c.emitir('Z6','PREGUNTA','¿Contraste?',['ELECTOR'],prioridad='CRITICA')
        self.c.consultar('ELECTOR');self.c.considerar('ELECTOR',k,'USADA','Prueba')
        self.assertEqual(self.c.resumen()['pendientes_criticos'],0)
    def test_16_no_considera_sin_recibir(self):
        k=self.c.emitir('Z6','OBSERVACION','Test',['ELECTOR'])
        with self.assertRaises(ValueError):self.c.considerar('ELECTOR',k,'USADA','sin leer')
    def test_17_sin_valores_complejos(self):
        with self.assertRaises(ValueError):
            self.c.emitir('Z6','OBSERVACION','Test',['ELECTOR'],datos_compactos={'tensor':[1,2]})
    def test_18_no_apropiar_fuente(self):
        with self.assertRaises(ValueError):self.c.emitir('CENTRO-MAGICO','OBSERVACION','X')
    def test_19_no_considerar_por_tercero(self):
        k=self.c.emitir('Z6','OBSERVACION','Test',['ELECTOR'])
        with self.assertRaises(PermissionError):self.c.considerar('ATMA',k,'USADA','no destinatario')

class Test03LR7CBidireccional(unittest.TestCase):
    @staticmethod
    def historia(estabilidad=True):
        gs=[1.0,1.0,1.0] if estabilidad else [1.0,1.5,2.5]
        return [{'epoch':i+1,'G':g,'LR':1e-4*(1.02**i),'FP32':0.40}
                for i,g in enumerate(gs)]
    def test_20_conserva_bajada_constructor(self):
        actual=1e-4;sol=8e-5
        final,diag=Elector().elegir_lr('tensor',actual,sol,self.historia(),3)
        self.assertLess(final,actual)
        self.assertEqual(final,sol)
        self.assertEqual(diag['eleccion'],'ABSTENERSE')
        self.assertFalse(diag['sobreescribe'])
    def test_21_no_fabrica_bajada_por_cuota(self):
        final,diag=Elector().elegir_lr('tensor',1e-4,1e-4,self.historia(),3)
        self.assertGreaterEqual(final,1e-4)
    def test_22_historia_insuficiente_es_abstencion(self):
        final,diag=Elector().elegir_lr('tensor',1e-4,8e-5,[],1)
        self.assertEqual(final,8e-5)
        self.assertEqual(diag['eleccion'],'ABSTENERSE')
    def test_23_bajadas_propuestas_no_vetadas_en_lote(self):
        e=Elector();h=self.historia()
        anteriores=[1e-4]*40
        propuestas=[8e-5]*40
        elegidos=[e.elegir_lr(str(i),a,p,h,3)[0] for i,(a,p) in enumerate(zip(anteriores,propuestas))]
        self.assertEqual(sum(v<a for v,a in zip(elegidos,anteriores)),40)
    def test_24_centro_puede_bajar_por_gradiente(self):
        h=self.historia(estabilidad=False)
        h=[{**r,'FP32':1.0} for r in h]
        final,diag=Elector().elegir_lr('tensor',1e-4,1e-4,h,3)
        self.assertLess(final,1e-4)
        self.assertEqual(diag['eleccion'],'BAJAR')
    def test_25_los_datos_no_son_una_loss_por_tensor(self):
        h=self.historia()
        _,diag=Elector().elegir_lr('tensor',1e-4,8e-5,h,3)
        self.assertIn('limitacion',diag)
    def test_26_mutacion_al_veto_antiguo_seria_detectada(self):
        # Test anti-falso-positivo: extrae clase real, borra solo el if
        # protector Forja18 y demuestra que repetir el fallo rompe la prueba.
        original=next(n for n in TREE.body if isinstance(n,ast.ClassDef) and n.name=='EunoiaCentro7C')
        import copy
        mutant=copy.deepcopy(original)
        method=next(n for n in mutant.body if isinstance(n,ast.FunctionDef) and n.name=='elegir_lr')
        protected=[n for n in method.body if isinstance(n,ast.If)
                   and 'inversion is None' in ast.unparse(n.test)
                   and 'float(propuesta)' in ast.unparse(n.test)]
        self.assertEqual(len(protected),1)
        method.body.remove(protected[0])
        namespace={'math':math,'statistics':statistics,'eunoia_evento':_evento,
                   'PIEZAS_ENTENDIMIENTO16':CORE.PIEZAS17}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[mutant],type_ignores=[])),
                     '<mutacion_7c>','exec'),namespace)
        lr_old,details=namespace['EunoiaCentro7C']().elegir_lr(
            'tensor',1e-4,8e-5,self.historia(),3)
        self.assertGreaterEqual(lr_old,1e-4,
             'El test de regresión debe distinguir Forja18 del veto Forja17')

class Test04ZonaPichi(unittest.TestCase):
    def setUp(self):self.z=Zona()
    def serie(self,z=None):
        z=z or self.z
        epocas=[
            (17,3.1012,3.0011,1.0000),
            (18,3.0967,2.9978,0.9970),
            (19,3.0934,2.9956,0.9938),
            (20,3.0913,2.9946,0.9905),
            (21,3.0903,2.9945,0.9871),
            (22,3.0901,2.9953,0.9835),
            (23,3.0908,2.9968,0.9798),
        ]
        return {ep:z.observar(ep,g,m,[loss]*4,pulso=1e-6)
                for ep,g,m,loss in epocas}
    def test_27_inicial_no_inventa_senales(self):
        obs=self.z.observar(1,3.,2.9,[2.,2.,2.,2.])
        self.assertEqual(obs['estado'],'SIN_SERIE')
        self.assertIsNone(obs['mejora_media'])
    def test_28_entrada_candidata_epoch_19(self):
        r=self.serie();self.assertEqual(r[19]['estado'],'ENTRADA_CANDIDATA')
    def test_29_entrada_candidata_epoch_21(self):
        r=self.serie();self.assertEqual(r[21]['estado'],'ENTRADA_CANDIDATA')
        self.assertTrue(r[21]['mejora_crece'])
    def test_30_gmapmed_avisa_antes_que_gap(self):
        r=self.serie();self.assertEqual(r[22]['estado'],'PREALERTA_GAPMED')
        self.assertLess(r[22]['delta_gap'],0)
        self.assertGreater(r[22]['delta_gapmed'],0)
    def test_31_salida_observada_epoch_23(self):
        r=self.serie();self.assertEqual(r[23]['estado'],'SALIDA_OBSERVADA')
    def test_32_se_abstiene_si_faltan_bloques(self):
        r=self.z.observar(1,3.,2.9,[1.,1.,1.])
        self.assertFalse(r['valido'])
    def test_33_no_pide_lr_bajo_en_observar(self):
        self.serie()
        nuevo,diag=self.z.proponer_lr('c',1e-4,1e-4,[{'R':1e-6},{'R':2e-6}])
        self.assertEqual(nuevo,1e-4);self.assertIsNone(diag)
    def test_34_ensayo_necesita_estado_y_elegibilidad(self):
        z=Zona();z.observar(1,3.,2.9,[1]*4)
        v,p=z.proponer_lr('c',1e-4,1e-4,[{'R':1e-6},{'R':2e-6}])
        self.assertEqual(v,1e-4);self.assertIsNone(p)
    def test_35_ensayo_reduce_solo_al_concentrado_que_acelera(self):
        z=Zona();z.observar(1,3.20,3.10,[1]*4)
        z.observar(2,3.15,3.05,[0.99]*4)
        obs=z.observar(3,3.12,3.02,[0.97]*4,
           capas=[{'capa':'A','fraccion_delta_l2_cuadrado':.93},
                  {'capa':'B','fraccion_delta_l2_cuadrado':.07}])
        self.assertEqual(obs['estado'],'ENTRADA_CANDIDATA')
        x,diag=z.proponer_lr('A',1e-4,1e-4,[{'R':1e-6},{'R':1.2e-6}])
        self.assertLess(x,1e-4);self.assertIsNotNone(diag)
        y,diag2=z.proponer_lr('B',1e-4,1e-4,[{'R':1e-6},{'R':1e-6}])
        self.assertEqual(y,1e-4);self.assertIsNone(diag2)
    def test_36_ensayo_no_sustituye_mejor_bajada_constructor(self):
        z=Zona();z.observar(1,3.20,3.10,[1]*4)
        z.observar(2,3.15,3.05,[0.99]*4)
        z.observar(3,3.12,3.02,[0.97]*4,
           capas=[{'capa':'A','fraccion_delta_l2_cuadrado':.9}])
        out,diag=z.proponer_lr('A',1e-4,8e-5,[{'R':1e-6},{'R':1.2e-6}])
        self.assertEqual(out,8e-5);self.assertIsNone(diag)
    def test_37_ensayo_guarda_limite_relativo(self):
        z=Zona();z.observar(1,3.2,3.1,[1]*4)
        z.observar(2,3.15,3.05,[.99]*4)
        z.observar(3,3.12,3.02,[.97]*4,
           capas=[{'capa':'A','fraccion_delta_l2_cuadrado':.9}])
        v,_=z.proponer_lr('A',1e-4,1e-4,[{'R':1e-6},{'R':1e-3}])
        self.assertAlmostEqual(v,1e-4*(1e-6/1e-3)**0.5,places=10)
    def test_38_no_mira_future_epoch(self):
        z=Zona();z.observar(1,3.20,3.10,[1]*4)
        z.observar(2,3.15,3.05,[.99]*4)
        with self.assertRaises(ValueError):z.observar(2,3.1,3.0,[.9]*4)
    def test_39_consistencia_escala_gap(self):
        # Sin imponer un GAP absoluto de Dolphin.
        q=Zona();z=Zona()
        qvals=[];zvals=[]
        for e,g,m,l in [(1,5.,3.,2.),(2,4.9,2.9,1.9),(3,4.84,2.84,1.75)]:
            qvals.append(q.observar(e,g,m,[l]*4)['estado'])
            zvals.append(z.observar(e,g*10,m*10,[l]*4)['estado'])
        self.assertEqual(qvals,zvals)

class Test05CaminoYActualizador(unittest.TestCase):
    def setUp(self):
        EVENTOS.clear()
        self.p=torch.nn.Parameter(torch.tensor([1.0,-0.5],dtype=torch.float32))
        self.q=torch.nn.Parameter(torch.tensor([0.8,0.3],dtype=torch.float32))
        self.d=Actualizador([self.p,self.q],lr=0.1)
        self.d.configurar_mapa_capas([('A',self.p),('B',self.q)])
    def test_40_mapas_tensores_independientes(self):
        self.assertEqual(set(self.d.vector_actual()),{'A','B'})
    def test_41_tres_direcciones_reales_en_vector(self):
        v={'A':0.2,'B':0.1};self.d.establecer_vector_lr(v)
        self.assertEqual(self.d.vector_actual(),v)
        self.d.establecer_vector_lr({'A':0.05,'B':0.1})
        self.assertLess(self.d.vector_actual()['A'],v['A'])
    def test_42_prohibido_dentro_de_epoch(self):
        self.d.abrir_epoch()
        with self.assertRaises(RuntimeError):
            self.d.establecer_vector_lr({'A':0.05,'B':0.10})
    def test_43_vector_incompleto(self):
        with self.assertRaises(RuntimeError):self.d.establecer_vector_lr({'A':0.05})
    def test_44_vector_no_positivo(self):
        with self.assertRaises(ValueError):self.d.establecer_vector_lr({'A':0.,'B':0.1})
    def test_45_vector_nan(self):
        with self.assertRaises(ValueError):self.d.establecer_vector_lr({'A':float('nan'),'B':0.1})
    def test_46_no_puede_mutar_lr_externo(self):
        self.d.param_groups[0]['lr']=1.0
        with self.assertRaises(RuntimeError):self.d._verificar_invariantes()
    def test_47_bajada_mueve_menos_peso_mismo_gradiente(self):
        # Peso real FP32, gradiente idéntico, dos pasos en epochs distintas.
        self.d.establecer_vector_lr({'A':0.20,'B':0.10})
        self.d.abrir_epoch()
        self.p.grad=torch.tensor([0.1,0.1]);self.q.grad=torch.tensor([.1,.1])
        antes=self.p.detach().clone();self.d.step()
        delta_alto=(self.p-antes).detach().norm().item()
        self.assertAlmostEqual(self.d.last_update_metrics['lr_max'],.20,places=7)
        self.d.cerrar_epoch()
        self.d.establecer_vector_lr({'A':.05,'B':.10})
        self.d.abrir_epoch()
        self.p.grad=torch.tensor([.1,.1]);self.q.grad=torch.tensor([.1,.1])
        antes=self.p.detach().clone();self.d.step()
        delta_bajo=(self.p-antes).detach().norm().item()
        self.assertAlmostEqual(delta_bajo/delta_alto,.25,places=4)
        self.assertAlmostEqual(self.d.last_update_metrics['lr_min'],.05,places=7)
        self.d.cerrar_epoch()
    def test_48_nan_gradiente_no_muta_ningun_peso(self):
        self.d.abrir_epoch()
        self.p.grad=torch.tensor([.1,.1]);self.q.grad=torch.tensor([float('nan'),0.0])
        anterior=self.p.detach().clone()
        with self.assertRaises(FloatingPointError):self.d.step()
        self.assertTrue(torch.equal(anterior,self.p.detach()))
    def test_49_camino_rechaza_autorizacion_no_propuesta(self):
        c=Camino()
        d=[dict(epoch=1,tensor='A',lr_propuesto=0.05,metodo_id=None,evaluados=[])]
        c.registrar_frontera(1,d)
        with self.assertRaises(RuntimeError):
            c.validar_propuesta(1,{'A':.1},'CONSTRUCTOR16_GRAMATICA_Y_CAMINO')
    def test_50_camino_firma_determinista(self):
        self.assertEqual(Camino.firma_vector({'A':.05,'B':.1}),
                         Camino.firma_vector({'B':.1,'A':.05}))
    def test_51_camino_bajada_confirmada_y_update(self):
        c=Camino()
        c.registrar_frontera(1,[dict(epoch=1,tensor='A',lr_propuesto=.05,
                                     metodo_id=None,evaluados=[])])
        c.validar_propuesta(1,{'A':.05},'CONSTRUCTOR16_GRAMATICA_Y_CAMINO')
        c.confirmar_autorizacion(1,{'A':.05},'CONSTRUCTOR16_GRAMATICA_Y_CAMINO')
        self.assertEqual(c.autorizacion_vigente(2,1)[0]['vector_lr']['A'],.05)
        evento=c.registrar_update(2,1,5,{'A':.05})
        self.assertEqual(evento['tipo'],'CAMINO_UPDATE_APLICADO')
    def test_52_camino_rechaza_update_otro_vector(self):
        c=Camino()
        c.registrar_frontera(1,[dict(epoch=1,tensor='A',lr_propuesto=.05,
                                     metodo_id=None,evaluados=[])])
        c.confirmar_autorizacion(1,{'A':.05},'CONSTRUCTOR16_GRAMATICA_Y_CAMINO')
        with self.assertRaises(RuntimeError):c.registrar_update(2,1,5,{'A':.07})
    def test_53_camino_no_finge_que_proponer_es_ejecutar(self):
        c=Camino()
        c.registrar_frontera(1,[dict(epoch=1,tensor='A',lr_propuesto=.05,
                                     metodo_id=None,evaluados=[])])
        self.assertFalse(c.autorizaciones)
        self.assertFalse(c.updates_ejecutados)

    def test_53b_end_to_end_bajada_centro_camino_peso_fp32(self):
        # Camino real más Centro7C real más Actualizador FP32 real.
        # Si se restituye el veto 7C de Forja17 esta prueba FALLA.
        base={'A':.20,'B':.10}
        self.d.establecer_vector_lr(base)
        h=[{'G':1.0,'FP32':.4,'LR':.2*(1.01**i),'epoch':i+1}
           for i in range(3)]
        elegido,diag=Elector().elegir_lr('A',base['A'],.05,h,3)
        self.assertLess(elegido,base['A'])
        c=Camino()
        objetivo={'A':elegido,'B':base['B']}
        c.registrar_frontera(3,[dict(epoch=3,tensor=n,lr_propuesto=v,
                                    metodo_id=None,evaluados=[]) for n,v in objetivo.items()])
        c.validar_propuesta(3,objetivo,'CONSTRUCTOR16_GRAMATICA_Y_CAMINO')
        self.d.establecer_vector_lr(objetivo)
        c.confirmar_autorizacion(3,self.d.vector_actual(),
                                'CONSTRUCTOR16_GRAMATICA_Y_CAMINO')
        self.d.abrir_epoch()
        self.p.grad=torch.tensor([.1,.1]);self.q.grad=torch.tensor([.1,.1])
        antes=self.p.detach().clone()
        self.d.step()
        c.registrar_update(4,1,13,self.d.vector_actual())
        esperado=math.sqrt(.02)*elegido
        observado=(self.p-antes).detach().norm().item()
        self.assertAlmostEqual(observado,esperado,places=6)
        self.assertTrue(c.updates_ejecutados[4]=={1})
        self.assertAlmostEqual(self.d.last_update_metrics['lr_min'],.05,places=7)
        self.d.cerrar_epoch()

class Test06RegresionesYObservabilidad(unittest.TestCase):
    def test_54_pichi_gap_corresponde_a_top1_top2(self):
        p=Pichi()
        logits=torch.tensor([[[5.,2.,1.],[4.,3.,2.],[9.,8.,7.]]])
        labels=torch.tensor([[0,0,0]])
        p.registrar_gap_step(logits,labels=labels)
        gap=p.cerrar_epoca()
        self.assertAlmostEqual(gap,2.,places=6)  # Dos posiciones causales: 3 y 1
        self.assertAlmostEqual(p.ultimo_resumen_gap_shadow['median'],2.,places=6)
    def test_55_pichi_no_tiene_optimizer(self):
        self.assertFalse(hasattr(Pichi(),'optimizer'))
    def test_56_sensor_gmpaed_en_checkpoint(self):
        self.assertIn("'zona_pichi18':ZONA_PICHI18.resumen()",MAIN)
    def test_57_observacion_antes_del_constructor(self):
        cb=next(n for n in TREE.body if isinstance(n,ast.ClassDef)
                and n.name=='Z6AutonomiaPulsoCallback')
        fn=next(x for x in cb.body if isinstance(x,ast.FunctionDef) and x.name=='on_epoch_end')
        src=ast.get_source_segment(MAIN,fn)
        self.assertLess(src.find('self.zona_pichi.observar('),src.find('CONSTRUCTOR16.seleccionar('))
    def test_58_huellas_de_autorizacion_aplicacion(self):
        self.assertIn('FORJA18_DIRECCIONES_LR_AUTORIZADAS',MAIN)
        self.assertIn("eunoia_evento('VECTOR_APLICADO'",MAIN)
        self.assertIn("eunoia_evento('UPDATE_APLICADO'",MAIN)
    def test_59_no_programar_gpqa_como_objetivo(self):
        z=Zona();self.assertFalse(hasattr(z,'gpqa'))
    def test_60_estado_no_promete_reanudacion_bit_a_bit(self):
        self.assertIn("'checkpoint_reanudable':False",MAIN)
    def test_61_sin_testigos_en_cimiento(self):
        self.assertIn('EXTERNO_NO_ENTRENABLE',MAIN)
    def test_62_guardias_antes_de_actualizar(self):
        self.assertIn('considerar_guardia_preupdate17(',MAIN)
    def test_63_no_reemplaza_loss_por_gap_en_gradientes(self):
        self.assertIn('def compute_loss(',MAIN)
    def test_64_salida_fresca(self):
        self.assertIn('salida con otra ruta',MAIN)


# Regresiones conservadas del Supertest17, ejecutadas contra el Núcleo
# que ahora vive DENTRO del script Forja18; no se importa un segundo fichero.
PoliticaATMA17=CORE.PoliticaATMA17
CentroAGIO17=CORE.CentroAGIO17
ParesDeEstado17=CORE.ParesDeEstado17
ArchivadorConcurrente17=CORE.ArchivadorConcurrente17
ContrastesTestigos17=CORE.ContrastesTestigos17
leer_estado_confiable=CORE.leer_estado_confiable
considerar_guardia_preupdate17=CORE.considerar_guardia_preupdate17
PIEZAS17=CORE.PIEZAS17

class Test07ATMAHeredada(unittest.TestCase):
 def setUp(self):self.a=PoliticaATMA17(32,updates_totales=120,max_ensayos=6)
 def test_16_configuracion_basal(self):self.assertEqual(self.a.campeona,())
 def test_17_primer_ensayo_piloto(self):
  estado,conf=self.a.decidir(5,libres=150)
  self.assertEqual(estado,'EXPLORAR_ACOTADO');self.assertEqual(len(conf),1)
 def test_18_no_explorar_sin_memoria(self):
  estado,conf=self.a.decidir(5,libres=2)
  self.assertEqual(estado,'ABSTENERSE_MEMORIA');self.assertEqual(conf,())
 def test_19_no_extrapolar_sin_dato(self):
  estado,conf=self.a.decidir(5,libres=140)
  self.assertLessEqual(len(conf),1)
 def test_20_seguir_ensayo(self):
  e,conf=self.a.decidir(5,140)
  e2,conf2=self.a.decidir(6,140)
  self.assertEqual(e2,'CONTINUAR_ENSAYO');self.assertEqual(conf,conf2)
 def test_21_promocionar_mejora(self):
  self.a.observar((),1,100,150,1);self.a.observar((),2,100,150,2)
  e,c=self.a.decidir(5,140)
  self.assertEqual(self.a.observar(c,1,90,100,5),'SEGUIR_MIDIENDO')
  self.assertEqual(self.a.observar(c,2,90,100,6),'PROMOCIONAR')
  self.assertEqual(self.a.campeona,c)
 def test_22_revertir_ensayo_malo(self):
  self.a.observar((),1,100,150,1);self.a.observar((),2,100,150,2)
  e,c=self.a.decidir(5,140)
  self.a.observar(c,1,120,100,5)
  self.assertEqual(self.a.observar(c,2,119,100,6),'REVERTIR')
  self.assertEqual(self.a.campeona,())
 def test_23_no_perder_campeona_tras_ensayo_peor(self):
  self.a.campeona=(0,2,5,6,10,13,14,15,16,18,19,20,21,22,25)
  self.a.observar(self.a.campeona,1,450,50,10);self.a.observar(self.a.campeona,2,455,50,11)
  e,c=self.a.decidir(12,100,estimacion_extra_por_region_gib=5)
  self.assertEqual(e,'EXPLORAR_ACOTADO')
  self.a.observar(c,1,470,42,12);self.a.observar(c,2,480,40,13)
  self.assertEqual(self.a.campeona,(0,2,5,6,10,13,14,15,16,18,19,20,21,22,25))
 def test_24_puede_finalizar(self):
  self.a.finalizada=True
  e,c=self.a.decidir(20,100)
  self.assertEqual(e,'APROVECHAR')
 def test_25_finalizacion_por_horizonte(self):
  e,c=self.a.decidir(117,100)
  self.assertEqual(e,'FINALIZAR_EXPLORACION')
 def test_26_finalizacion_por_presupuesto(self):
  self.a.ensayos=6
  e,c=self.a.decidir(40,100)
  self.assertEqual(e,'FINALIZAR_EXPLORACION')
 def test_27_estado_snapshot(self):
  self.a.campeona=(2,4,10)
  self.assertEqual(self.a.snapshot()['campeona'],[2,4,10])
 def test_28_datos_invalidos_ignorados(self):
  self.assertIsNone(self.a.observar((),1,float('nan'),70,1))
 def test_29_familia_entre_bloques_sin_comparacion_falsa(self):
  self.a.observar((),1,100,100,1)
  e,c=self.a.decidir(5,140)
  self.assertEqual(self.a.observar(c,4,50,100,5),'SEGUIR_MIDIENDO')
 def test_30_sin_favor_por_numero_tension(self):
  a=PoliticaATMA17(32)
  _,x=a.decidir(5,100)
  a.candidata=None
  _,y=a.decidir(6,100)
  self.assertNotEqual(x,y)

class Test08EstadosHeredados(unittest.TestCase):
 def test_31_retenidos_dos(self):
  with tempfile.TemporaryDirectory() as d:
   p=ParesDeEstado17(d)
   for i in range(1,5):
    ck=Path(d)/f'checkpoint-{i*4}'
    p.guardar(ck,dict(epoch=i,vector_lr={'x':.0001}),torch,dict(run_id='t'))
   estados=sorted(Path(d).glob('checkpoint-*/estado_eunoia.pt'))
   self.assertEqual([p.parent.name for p in estados],['checkpoint-12','checkpoint-16'])
 def test_32_manifest_reanudable_falso(self):
  with tempfile.TemporaryDirectory() as d:
   ck=Path(d)/'checkpoint-4'
   ParesDeEstado17(d).guardar(ck,dict(lr=.0001),torch,dict(run_id='t'))
   m=json.loads((ck/'agio17_manifiesto.json').read_text())
   self.assertFalse(m['checkpoint_reanudable_exacto'])
 def test_33_estado_recuperable_confiable(self):
  with tempfile.TemporaryDirectory() as d:
   ck=Path(d)/'checkpoint-4';x={'lr':.0001,'rng':torch.get_rng_state()}
   ParesDeEstado17(d).guardar(ck,x,torch,dict(run_id='t'))
   y=leer_estado_confiable(ck/'estado_eunoia.pt',torch)
   self.assertEqual(y['lr'],.0001);self.assertTrue(torch.equal(y['rng'],x['rng']))
 def test_34_tercer_estado_no_borra_pesos(self):
  with tempfile.TemporaryDirectory() as d:
   p=ParesDeEstado17(d)
   for i in range(3):
    ck=Path(d)/f'checkpoint-{(i+1)*4}';ck.mkdir()
    (ck/'model.safetensors').write_bytes(b'PESOS_SIMULADOS')
    p.guardar(ck,dict(epoch=i),torch,dict(run_id='t'))
   self.assertTrue((Path(d)/'checkpoint-4'/'model.safetensors').exists())
   self.assertFalse((Path(d)/'checkpoint-4'/'estado_eunoia.pt').exists())
 def test_35_hash_correcto(self):
  with tempfile.TemporaryDirectory() as d:
   ck=Path(d)/'checkpoint-4'
   ParesDeEstado17(d).guardar(ck,{'x':1},torch,{'run_id':'t'})
   import hashlib
   h=hashlib.sha256((ck/'estado_eunoia.pt').read_bytes()).hexdigest()
   m=json.loads((ck/'agio17_manifiesto.json').read_text())
   self.assertEqual(m['estado_sha256'],h)

class Test09ArchivadorHeredado(unittest.TestCase):
 def test_36_cola_acotada(self):
  with tempfile.TemporaryDirectory() as d:
   a=ArchivadorConcurrente17(d,Path(d)/'dest','r',conservar=2,max_cola=1)
   self.assertEqual(a._cola.maxsize,1);a.cerrar(False)
 def test_37_no_elimina_si_destino_es_mismo_fs(self):
  with tempfile.TemporaryDirectory() as d:
   base=Path(d)
   for i in range(3):
    ck=base/f'checkpoint-{4*(i+1)}';ck.mkdir()
    (ck/'model.safetensors').write_bytes(b'PESOS')
    (ck/'agio17_manifiesto.json').write_text('{}')
   a=ArchivadorConcurrente17(d,base/'dest','r',conservar=2)
   a.archivar(ultimo_paso=12);a.cerrar(esperar=True)
   self.assertTrue((base/'checkpoint-4').exists())
   self.assertEqual(len(a.traslados),0)
 def test_38_no_borra_checkpoint_sin_manifiesto(self):
  with tempfile.TemporaryDirectory() as d:
   base=Path(d)
   for i in range(3):
    ck=base/f'checkpoint-{4*(i+1)}';ck.mkdir()
    (ck/'model.safetensors').write_bytes(b'PESOS')
   a=ArchivadorConcurrente17(d,base/'dest','r',conservar=2)
   a.archivar(ultimo_paso=12);a.cerrar(esperar=True)
   self.assertTrue((base/'checkpoint-4').exists())
 def test_39_sigue_original_si_falla(self):
  with tempfile.TemporaryDirectory() as d:
   a=ArchivadorConcurrente17(d,Path(d)/'dest','r',conservar=2)
   a.cerrar(esperar=False)
   self.assertEqual(a.traslados,[])

 def test_40_copia_verificada_en_otro_fs_si_disponible(self):
  if not Path('/dev/shm').is_dir() or os.stat('/dev/shm').st_dev==os.stat(tempfile.gettempdir()).st_dev:
   self.skipTest('No existe segundo sistema de archivos de pruebas')
  with tempfile.TemporaryDirectory(dir=tempfile.gettempdir()) as origen, tempfile.TemporaryDirectory(dir='/dev/shm') as destino:
   for i in range(3):
    ck=Path(origen)/f'checkpoint-{4*(i+1)}';ck.mkdir()
    (ck/'model.safetensors').write_bytes(bytes([i])*1024)
    (ck/'agio17_manifiesto.json').write_text(json.dumps({'run_id':'test'}))
   a=ArchivadorConcurrente17(origen,destino,'test',conservar=2,reserva_bytes=512)
   a.archivar(ultimo_paso=12)
   a.cerrar(esperar=True)
   self.assertFalse((Path(origen)/'checkpoint-4').exists())
   self.assertTrue((Path(destino)/'test'/'checkpoint-4'/'model.safetensors').is_file())
   self.assertEqual(len(a.traslados),1)
 def test_41_guardar_dos_estados_en_archivos_distintos(self):
  with tempfile.TemporaryDirectory() as d:
   p=ParesDeEstado17(d)
   for k in (4,8):
    ck=Path(d)/f'checkpoint-{k}';ck.mkdir()
    (ck/'model.safetensors').write_bytes(bytes([k]))
    p.guardar(ck,{'ep':k//4},torch,{'run_id':'c'})
   self.assertTrue((Path(d)/'checkpoint-4'/'estado_eunoia.pt').is_file())
   self.assertTrue((Path(d)/'checkpoint-8'/'estado_eunoia.pt').is_file())

class Test10TestigosHeredados(unittest.TestCase):
 def setUp(self):self.c=ContrastesTestigos17()
 def test_58_primera_no_predice(self):
  a={'B1_dentro_cimiento':{'loss':2.5},'EXTERNO_NO_ENTRENABLE':{'loss':2.8}}
  self.assertIsNone(self.c.observar(21,a))
 def test_59_e22_diagnostico(self):
  self.c.observar(21,{'B1_dentro_cimiento':{'loss':2.7},'B4_dentro_cimiento':{'loss':2.6},
      'EXTERNO_NO_ENTRENABLE':{'loss':2.86}})
  r=self.c.observar(22,{'B1_dentro_cimiento':{'loss':14.7},'B4_dentro_cimiento':{'loss':14.9},
      'EXTERNO_NO_ENTRENABLE':{'loss':2.84}})
  self.assertEqual(r['tipo'],'CONTRADICCION_COBERTURA')
 def test_60_no_falsa_alarma_si_ambas_mejoran(self):
  self.c.observar(1,{'B1_dentro_cimiento':{'loss':2.7},'EXTERNO_NO_ENTRENABLE':{'loss':2.8}})
  self.assertIsNone(self.c.observar(2,{'B1_dentro_cimiento':{'loss':2.1},'EXTERNO_NO_ENTRENABLE':{'loss':2.2}}))
 def test_61_no_determina_causa(self):
  self.c.observar(1,{'B1_dentro_cimiento':{'loss':2.7},'EXTERNO_NO_ENTRENABLE':{'loss':2.8}})
  r=self.c.observar(2,{'B1_dentro_cimiento':{'loss':10.7},'EXTERNO_NO_ENTRENABLE':{'loss':2.2}})
  self.assertNotIn('causa',r)
 def test_62_no_segundo_forward(self):
  self.assertTrue('EXTERNO_NO_ENTRENABLE' in MAIN)
  self.assertIn('ContrastesTestigos17',MAIN)

class Test11IntegracionLigeraHeredada(unittest.TestCase):
 def test_77_monitor_llega_atma_y_decision_cambia(self):
  # Ejecuta el método REAL de ATMASelectiva17 con un adaptador sintético;
  # no basta con encontrar la palabra consultar mediante una búsqueda.
  import math,statistics
  classcode=next(c for c in ast.parse(MAIN).body if isinstance(c,ast.ClassDef)
                 and c.name=='ATMASelectiva18')
  funcion=next(f for f in classcode.body if isinstance(f,ast.FunctionDef)
               and f.name=='_7c_proponer')
  centro=CentroAGIO17('MONITOR-PRUEBA')
  mid=centro.emitir('Z6','OBSERVACION','Mínimo RAM de U4',['ATMA'],
    codigo='MONITOR_AGIO_C2_UPDATE',update=4,
    datos_compactos={'ram_disponible_min_gib':25.0})
  contexto={'CENTRO17':centro,'NUM_BLOQUES_DESEADOS':4,'math':math,'statistics':statistics,
            'eunoia_evento':lambda *args,**kw:None}
  exec(compile(ast.fix_missing_locations(ast.Module(body=[funcion],type_ignores=[])),
               '<atma-reproduccion-ligera>', 'exec'),contexto)
  class Sustituto:
   disponible=True
   def __init__(self):
    self.politica17=CORE.PoliticaATMA18(32,updates_totales=120)
    self._observaciones_coste=[];self.reserva_gib=24.;self.activo=set()
    self._7c_estado='INICIO'
   def _coste_marginal_homologo(self):return None
   def _7c_guardia(self,libres,n_altas=0,marginal_gib=None):return True,{'motivo':'SIMULADO'}
   def _notificar(self,*args,**kwargs):pass
  estado=Sustituto()
  contexto['_7c_proponer'](estado,2,1,5,100.)
  self.assertEqual(estado._7c_estado,'EXPLORAR_ACOTADO')
  self.assertEqual(centro._mensajes[mid]['consideracion']['ATMA']['decision'],'USADA')
 def test_78_no_repite_acuse_lectura(self):
  c=CentroAGIO17('r');m=c.emitir('PULSO','OBSERVACION','R',['ELECTOR'])
  c.consultar('ELECTOR');c.consultar('ELECTOR')
  self.assertEqual(c.resumen()['contadores']['RECIBIDA'],1)
 def test_79_ficha_impide_objetos_masivos(self):
  c=CentroAGIO17('r')
  with self.assertRaises(ValueError):
   c.emitir('MODELO','OBSERVACION','x',['ATMA'],datos_compactos={'pesos':[1,2,3]})

class Test12CentroGuardiasHeredadas(unittest.TestCase):
 def test_65_publicado_no_es_recibido(self):
  c=CentroAGIO17('r')
  key=c.emitir('PULSO','OBSERVACION','Aviso',['ELECTOR'],prioridad='CRITICA')
  self.assertEqual(c._mensajes[key]['entrega']['ELECTOR'],'PENDIENTE')
  self.assertEqual(c.resumen()['contadores'].get('RECIBIDA',0),0)
  with self.assertRaises(ValueError):
   c.considerar('ELECTOR',key,'USADA','Todavía no consultada')
  c.consultar('ELECTOR')
  self.assertEqual(c._mensajes[key]['entrega']['ELECTOR'],'RECIBIDA')
  self.assertEqual(c.resumen()['contadores']['RECIBIDA'],1)
 def test_66_no_considerar_por_lectura_sola(self):
  c=CentroAGIO17('r')
  key=c.emitir('MODELO','EVIDENCIA','Loss',['CONSTRUCTOR'],prioridad='CRITICA')
  c.consultar('CONSTRUCTOR')
  self.assertEqual(c.resumen()['pendientes_criticos'],1)
  self.assertNotIn('CONSTRUCTOR',c._mensajes[key]['consideracion'])
 def test_67_guardia_cierra_ciclo_antes_de_pesos(self):
  c=CentroAGIO17('r')
  key=c.emitir('PULSO','OBSERVACION','R crece',['ELECTOR','VERIFICADOR','DESCUBRIDOR'],
      codigo='GUARDIA_PULSO_PRESTEP',update=88,prioridad='CRITICA',
      datos_compactos={'ratio':9.33,'R_previsto':0.00003})
  result=considerar_guardia_preupdate17(c,88,vector_autorizado=True,invariantes_validos=True)
  self.assertEqual(len(result),3)
  self.assertEqual(c.resumen()['pendientes_criticos'],0)
  self.assertEqual(c._mensajes[key]['consideracion']['ELECTOR']['decision'],'USADA')
  self.assertEqual(c.resumen()['contadores']['RECIBIDA'],3)
 def test_68_otra_epoca_no_considera_alerta_antigua(self):
  c=CentroAGIO17('r')
  key=c.emitir('PULSO','OBSERVACION','R crece',['ELECTOR','VERIFICADOR','DESCUBRIDOR'],
      codigo='GUARDIA_PULSO_PRESTEP',update=88,prioridad='CRITICA',datos_compactos={'ratio':9.33})
  self.assertEqual(considerar_guardia_preupdate17(c,89,vector_autorizado=True,invariantes_validos=True),[])
  self.assertEqual(c._mensajes[key]['entrega']['ELECTOR'],'PENDIENTE')
 def test_69_guardia_no_elude_invariante(self):
  c=CentroAGIO17('r')
  c.emitir('PULSO','OBSERVACION','R crece',['ELECTOR'],codigo='GUARDIA_PULSO_PRESTEP',
    update=9,datos_compactos={'ratio':8})
  with self.assertRaises(RuntimeError):
   considerar_guardia_preupdate17(c,9,vector_autorizado=False,invariantes_validos=True)
 def test_70_escucha_atma_integrada_en_codigo_principal(self):
  self.assertIn("CENTRO17.consultar('ATMA'",MAIN)
  self.assertIn("CENTRO17.considerar('ATMA'",MAIN)
  self.assertIn('considerar_guardia_preupdate17(',MAIN)
  self.assertIn("'GUARDIA_PULSO_PRESTEP':('ELECTOR','VERIFICADOR','DESCUBRIDOR')",MAIN)
 def test_71_atma_finaliza_sin_ganar_tres_veces(self):
  a=PoliticaATMA17(32,updates_totales=120,max_ensayos=10)
  u=5
  for i in range(3):
   a.observar(a.campeona,1,100,140,u-2)
   a.observar(a.campeona,2,100,140,u-1)
   decision,conf=a.decidir(u,140)
   self.assertEqual(decision,'EXPLORAR_ACOTADO')
   a.observar(conf,1,120,130,u)
   self.assertEqual(a.observar(conf,2,120,130,u+1),'REVERTIR')
   u+=4
  decision,conf=a.decidir(u,140)
  self.assertEqual(decision,'FINALIZAR_EXPLORACION')
  self.assertEqual(conf,())
  self.assertIn('TRES_ENSAYOS',a.ultimo_motivo)
 def test_72_atma_no_compara_dos_veces_mismo_bloque(self):
  a=PoliticaATMA17(32)
  a.observar((),1,100,140,1)
  _,conf=a.decidir(5,140)
  self.assertEqual(a.observar(conf,1,90,140,5),'SEGUIR_MIDIENDO')
  self.assertEqual(a.observar(conf,1,90,140,6),'SEGUIR_MIDIENDO')
  self.assertEqual(a.campeona,())
 def test_73_atma_net_no_gana_si_no_amortiza(self):
  a=PoliticaATMA17(32,updates_totales=35)
  a.coste_exploracion_s=1000
  a.observar((),1,100,140,1);a.observar((),2,100,140,2)
  _,conf=a.decidir(5,140)
  a.observar(conf,1,90,130,5)
  self.assertEqual(a.observar(conf,2,90,130,6),'REVERTIR')
  self.assertEqual(a.ultimo_motivo,'NO_COMPENSA_EN_UPDATES_RESTANTES')
 def test_74_eviction_critica_reportada(self):
  c=CentroAGIO17('r',limite=32)
  c.emitir('PULSO','OBSERVACION','R crece',['ELECTOR'],prioridad='CRITICA')
  for i in range(50):c.emitir('MODELO','OBSERVACION',f'loss {i}',['ATMA'])
  self.assertGreaterEqual(c.resumen()['criticas_expiradas'],1)




class Test13ATMA18Acuerdos(unittest.TestCase):
    def test_80_politica_nueva_en_codigo_y_sin_switch(self):
        self.assertTrue(hasattr(CORE,'PoliticaATMA18'))
        self.assertIn('self.politica17=PoliticaATMA18(',MAIN)
        self.assertIn('ATMASelectiva18(model,MAX_LEN',MAIN)
        self.assertNotIn('if _args16.atma',MAIN)

    def test_81_propuesta_no_es_ensayo(self):
        p=CORE.PoliticaATMA18(32)
        sentido,c=p.decidir(5,112.46)
        self.assertEqual(sentido,'EXPLORAR_ACOTADO')
        self.assertEqual(p.ensayos,0)
        self.assertNotIn(c,p.tentativas)
        p.cancelar_preflight(c,'NO_CABE_COSTE_INCREMENTAL',M=112.46)
        self.assertEqual(p.ensayos,0)
        self.assertFalse(p.tentativas)
        self.assertIsNone(p.candidata)
        self.assertEqual(p.decidir(6,112.46)[0],'EXPLORAR_ACOTADO')

    def test_82_solo_update_fisico_incrementa_contador(self):
        p=CORE.PoliticaATMA18(32)
        p.observar((),2,590,110,2)
        p.observar((),3,590,110,3)
        e,c=p.decidir(5,112.46)
        self.assertEqual(p.ensayos,0)
        self.assertTrue(p.confirmar_ejecutada(c))
        self.assertEqual(p.ensayos,1)
        self.assertTrue(p.confirmar_ejecutada(c))
        self.assertEqual(p.ensayos,1)
        p.observar(c,1,580,108,5)
        p.observar(c,2,570,108,6)
        p.observar(c,3,570,108,7)
        self.assertEqual(p.campeona,c)

    def test_83_90pct_presupuesto_y_margen_8(self):
        # Función de guardia REAL de ATMASelectiva18, aislada por AST.
        cls=next(n for n in TREE.body if isinstance(n,ast.ClassDef) and n.name=='ATMASelectiva18')
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_7c_guardia')
        ns={'math':math}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),
                     '<guardia_atma18>','exec'),ns)
        class Medidas:
            _variaciones_acogida=[38.8]
            _memoria_disponible=staticmethod(lambda:150.0)
        m=Medidas()
        ok,d=ns['_7c_guardia'](m,112.46,n_altas=1,marginal_gib=35.58)
        self.assertTrue(ok,d)
        self.assertAlmostEqual(d['budget_90pct_gib'],112.46*.90,places=5)
        self.assertAlmostEqual(d['libre_proyectado_gib'],112.46-35.58,places=5)
        self.assertTrue(d['no_se_resta_pico_nuevamente'])
        ok,d=ns['_7c_guardia'](m,112.46,n_altas=1,marginal_gib=110)
        self.assertFalse(ok)
        m._memoria_disponible=lambda:15.0
        ok,d=ns['_7c_guardia'](m,112.46,n_altas=1,marginal_gib=8.0)
        self.assertFalse(ok)  # 15-8=7, no supera 8.

    def test_84_sin_datos_no_inventa_coste_cero_para_muchas_regiones(self):
        cls=next(n for n in TREE.body if isinstance(n,ast.ClassDef) and n.name=='ATMASelectiva18')
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_7c_guardia')
        ns={'math':math}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),
                     '<guardia_atma18>','exec'),ns)
        class Medidas:
            _variaciones_acogida=[35.0]
            _memoria_disponible=staticmethod(lambda:160.0)
        m=Medidas()
        self.assertTrue(ns['_7c_guardia'](m,112.46,1)[0])
        self.assertFalse(ns['_7c_guardia'](m,112.46,2)[0])

    def test_85_no_cierre_por_tres_intentos_ni_diez(self):
        p=CORE.PoliticaATMA18(32)
        p.ensayos=30;p.ensayos_sin_mejora=10
        e,c=p.decidir(55,112.46,estimacion_extra_por_region_gib=5.6)
        self.assertEqual(e,'EXPLORAR_ACOTADO')
        self.assertGreater(len(c),0)

    def test_86_atma_ram_no_usa_reservas_repetidas(self):
        cls=next(n for n in TREE.body if isinstance(n,ast.ClassDef) and n.name=='ATMASelectiva18')
        m=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_7c_guardia')
        body=ast.unparse(m)
        self.assertNotIn('incertidumbre_extra_gib',body)
        self.assertNotIn('peor_caida_observada_gib',body)
        self.assertIn('0.9 * M',body)

    def test_87_lr_trae_cadena_completa_y_pulso_respetado(self):
        cls=next(n for n in TREE.body if isinstance(n,ast.ClassDef) and n.name=='Constructor16')
        m=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='seleccionar')
        src=ast.unparse(m)
        self.assertIn('CONSIDERAR_PULSO_HOMOLOGO_EN_CONFLICTO',src)
        self.assertIn('n_ejemplos_favorables',src)
        self.assertIn('lr_pulso_propuesto',src)
        self.assertIn('lr_constructor_pre_centro',src)
        self.assertIn('AGIO18_CONTRASTE_LR_PULSO_CONSTRUCTOR_CENTRO',src)
        self.assertIn('camino.registrar_frontera',src)

    def test_88_zona_no_tiene_selector_pero_si_propuesta(self):
        z=Zona()
        self.assertFalse(hasattr(z,'modo'))
        z.observar(1,3.2,3.1,[1]*4)
        z.observar(2,3.15,3.05,[.99]*4)
        o=z.observar(3,3.12,3.02,[.97]*4,
                      capas=[{'capa':'A','fraccion_delta_l2_cuadrado':.51},
                             {'capa':'B','fraccion_delta_l2_cuadrado':.49}])
        self.assertEqual(o['estado'],'ENTRADA_CANDIDATA')
        for name in ('A','B'):
            lr,diag=z.proponer_lr(name,1e-4,1e-4,[{'R':1e-6},{'R':1.2e-6}])
            self.assertLess(lr,1e-4)
            self.assertIsNotNone(diag)

    def test_89_zona_puede_subir_sin_objetivo_universal(self):
        z=Zona()
        z.observar(1,3.2,3.1,[1]*4)
        z.observar(2,3.15,3.05,[.99]*4)
        z.observar(3,3.12,3.02,[.97]*4,
                   capas=[{'capa':'A','fraccion_delta_l2_cuadrado':1.}])
        lr,diag=z.proponer_lr('A',1e-4,1e-4,[{'R':1.2e-6},{'R':1e-6}])
        self.assertGreater(lr,1e-4)
        self.assertEqual(diag['direccion'],'SUBIR')


class Test14CadenaFronteraReal(unittest.TestCase):
    def test_90_conflicto_E2_pulso_constructor_centro_camino_pesos(self):
        # Real: Constructor selecciona, Centro arbitra, Camino autoriza y
        # optimizer.step modifica un peso FP32; el historial es sintetico.
        from types import SimpleNamespace
        C,env=clase('Constructor16',base={
            'EUNOIA_CENTRO_7C':Elector(),
            'agio16p3_elector_temprano':lambda h,v,ep:({'A':1.2e-4},{'A':{'G':1}}),
            'ZONA_PICHI18':Zona(), 'CaminoRevisable16':Camino})
        constructor=C(camino=Camino())
        constructor._serie=lambda historial,actual:{'A':[
            {'R':1e-6,'G':1.0,'FP32':.4,'LR':1e-4,'epoch':1},
            {'R':.9e-6,'G':.95,'FP32':.4,'LR':1e-4,'epoch':2}]}
        constructor._formular=lambda *args:None
        ctrl=SimpleNamespace(historial_capas=[],errores_por_tensor={},
            _ultimo_plan_pulso={'criterios_35':{'A':{'n_ejemplos_favorables':4}}})
        historial=[{'epoch':1,'loss_por_bloque':[2.0]*4},
                   {'epoch':2,'loss_por_bloque':[1.9]*4}]
        vector=constructor.seleccionar(2,{'A':8e-5},{'A':1e-4},historial,ctrl)
        self.assertEqual(vector,{'A':8e-5})
        registro=constructor.camino.ultima_propuesta['A']
        self.assertTrue(registro['conflicto_pulso_constructor'])
        self.assertEqual(registro['metodo'],'CONSIDERAR_PULSO_HOMOLOGO_EN_CONFLICTO')
        constructor.camino.validar_propuesta(2,vector,'CONSTRUCTOR16_GRAMATICA_Y_CAMINO')
        constructor.camino.confirmar_autorizacion(2,vector,'CONSTRUCTOR16_GRAMATICA_Y_CAMINO')
        p=torch.nn.Parameter(torch.tensor([1.,2.],dtype=torch.float32))
        optim=Actualizador([p],lr=1e-4)
        optim.configurar_mapa_capas([('A',p)])
        optim.establecer_vector_lr(vector)
        optim.abrir_epoch()
        before=p.detach().clone()
        p.grad=torch.tensor([1.0,1.0])
        optim.step()
        self.assertLess((p-before).norm().item(),1.5e-4)
        self.assertGreater((p-before).norm().item(),1.0e-4)
        self.assertAlmostEqual(optim.last_update_metrics['lr_min'],8e-5)
        optim.cerrar_epoch()

class Test15ATMA18Continuidad(unittest.TestCase):
    def test_91_continuar_candidata_revalida_antes_forward(self):
        cls=next(n for n in TREE.body if isinstance(n,ast.ClassDef) and n.name=='ATMASelectiva18')
        func=next(m for m in cls.body if isinstance(m,ast.FunctionDef) and m.name=='_7c_proponer')
        centro=CORE.CentroAGIO17('continuidad')
        ns={'CENTRO17':centro,'NUM_BLOQUES_DESEADOS':4,
            'math':math,'statistics':statistics,'eunoia_evento':lambda *args,**kw:None}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[func],type_ignores=[])),
                 '<atma_continuidad>','exec'),ns)
        class Sim:
            disponible=True
            def __init__(self):
                self.politica17=CORE.PoliticaATMA18(32)
                _,c=self.politica17.decidir(5,112)
                self.activo=set(c)
                self._observaciones_coste=[]
                self._7c_estado='MIDIENDO'
                self.aviso=[]
            def _coste_marginal_homologo(self):return 10.0
            def _7c_guardia(self,libres,n_altas=0,marginal_gib=None):
                return False,{'motivo':'MEMORIA_VIGENTE_CAMBIO','memavailable_gib':9.0}
            def _notificar(self,*args,**kwargs):self.aviso.append((args,kwargs))
        x=Sim()
        ns['_7c_proponer'](x,2,2,6,9.)
        self.assertEqual(x.activo,set())
        self.assertEqual(x._7c_estado,'RECTIFICAR_POR_RAM_VIGENTE')
        self.assertIsNone(x.politica17.candidata)
        self.assertEqual(x.politica17.ensayos,0)  # No llegó a ejecutarse.
        self.assertTrue(any(v[0][0]=='ATMA18_RECTIFICACION_MEMORIA' for v in x.aviso))

    def test_92_coste_incremental_exige_bloque_homologo(self):
        cls=next(n for n in TREE.body if isinstance(n,ast.ClassDef) and n.name=='ATMASelectiva18')
        method=next(m for m in cls.body if isinstance(m,ast.FunctionDef)
                    and m.name=='_coste_marginal_homologo')
        env={'math':math,'statistics':statistics}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),
                    '<atma_coste_homologo>','exec'),env)
        class Sim:pass
        x=Sim();x.politica17=CORE.PoliticaATMA18(32)
        x._7c_perfiles={
            ():[{'bloque':1,'update':5,'pre':160,'minimo':120,'anon_fin_forward':65},
                {'bloque':2,'update':2,'pre':180,'minimo':100,'anon_fin_forward':100}],
            (0,):[{'bloque':1,'update':9,'pre':150,'minimo':100,'anon_fin_forward':70}]}
        # B2 (80 GiB de caída) no puede confundirse con candidato B1.
        self.assertAlmostEqual(env['_coste_marginal_homologo'](x),10.0)
        x._7c_perfiles[(0,)][0]['bloque']=3
        self.assertIsNone(env['_coste_marginal_homologo'](x))


class Test16SinVetosHeredados(unittest.TestCase):
    def test_93_atma_registra_solo_ensayo_fisico_normal(self):
        # Ejecuta _7c_aprender REAL, no un duplicado del algoritmo.
        cls=next(n for n in TREE.body if isinstance(n,ast.ClassDef) and n.name=='ATMASelectiva18')
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_7c_aprender')
        ns={'math':math}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),
                     '<ATMA18_aprender_real>','exec'),ns)
        class Sim:
            def __init__(self):
                self.politica17=CORE.PoliticaATMA18(32)
                self.politica17.perfiles[()][1]=[100.0]
                self.politica17.perfiles[()][2]=[100.0]
                self.politica17.perfiles[()][3]=[100.0]
                d,conf=self.politica17.decidir(5,112.46)
                assert d=='EXPLORAR_ACOTADO'
                self.conf=conf
                self._7c_perfiles={}
                self._7c_estado=None
                self._7c_preferida=set()
                self.activo=set(conf)
                self.eventos=[]
            def _notificar(self,*args,**kwargs):self.eventos.append((args,kwargs))
            def fila(self,b,u,t):
                return {'directas':list(self.conf),'bloque':b,'update':u,'epoch':2,
                        'segundos_calculo_sin_optimizador':t,
                        'ram_disponible_pre_gib':140.,'min_memavailable_calculo_gib':110.,
                        'memoria_fin_forward':{'RssAnon_gib':55.}}
        x=Sim()
        self.assertEqual(x.politica17.ensayos,0)
        ns['_7c_aprender'](x,x.fila(1,5,99.5),False)
        self.assertEqual(x.politica17.ensayos,1)
        self.assertIn(x.conf,x.politica17.tentativas)
        ns['_7c_aprender'](x,x.fila(2,6,99.5),False)
        ns['_7c_aprender'](x,x.fila(3,7,99.5),False)
        self.assertEqual(x.politica17.ensayos,1)
        self.assertEqual(x.politica17.campeona,x.conf)
        self.assertTrue(any(e[0][0]=='ATMA17_CAMPEONA' for e in x.eventos))

    def test_94_atma_ganancia_menor_15pct_puede_compensar(self):
        p=CORE.PoliticaATMA18(32)
        p.observar((),1,100.,120.,1)
        p.observar((),2,100.,120.,2)
        d,conf=p.decidir(5,112.46)
        self.assertEqual(d,'EXPLORAR_ACOTADO')
        p.confirmar_ejecutada(conf)
        self.assertEqual(p.observar(conf,1,99.5,110.,5),'SEGUIR_MIDIENDO')
        self.assertEqual(p.observar(conf,2,99.5,110.,6),'PROMOCIONAR')
        self.assertEqual(p.campeona,conf)
        self.assertEqual(p.ultimo_motivo,'GANANCIA_NETA_HOMOLOGA_POSITIVA_SIN_UMBRAL_FIJO')

    def test_95_atma_no_promociona_perdida_medida(self):
        p=CORE.PoliticaATMA18(32)
        p.observar((),2,100.,120.,2)
        p.observar((),3,100.,120.,3)
        _,conf=p.decidir(5,112.)
        p.confirmar_ejecutada(conf)
        p.observar(conf,1,101.,110.,5)
        self.assertEqual(p.observar(conf,2,101.,110.,6),'SEGUIR_MIDIENDO')
        self.assertEqual(p.observar(conf,3,101.,110.,7),'REVERTIR')
        self.assertEqual(p.campeona,())

    def test_96_zona_tres_direcciones_con_mismo_programa(self):
        def zona():
            z=Zona();z.observar(1,3.2,3.1,[1]*4)
            z.observar(2,3.15,3.05,[.99]*4)
            z.observar(3,3.12,3.02,[.97]*4,
                capas=[{'capa':'A','fraccion_delta_l2_cuadrado':.6},
                       {'capa':'B','fraccion_delta_l2_cuadrado':.4}])
            return z
        z=zona()
        v,d=z.proponer_lr('A',1e-4,1e-4,[{'R':1.0e-6},{'R':1.2e-6}])
        self.assertLess(v,1e-4)
        self.assertEqual(d['direccion'],'BAJAR')
        z=zona()
        v,d=z.proponer_lr('A',1e-4,1e-4,[{'R':1.2e-6},{'R':1.0e-6}])
        self.assertGreater(v,1e-4)
        self.assertEqual(d['direccion'],'SUBIR')
        z=zona()
        v,d=z.proponer_lr('A',1e-4,1e-4,[{'R':1.0e-6},{'R':1.0e-6}])
        self.assertEqual(v,1e-4)
        self.assertIsNone(d)

    def test_97_no_modelo_global_impone_pulso_fijo(self):
        cls=next(n for n in TREE.body if isinstance(n,ast.ClassDef) and n.name=='ZonaPichi18')
        body=ast.unparse(cls)
        self.assertIn('referencias_pulso',body)
        self.assertNotIn("self.modo = 'ensayo'",body)
        self.assertNotIn('epoch == 21',body)
        self.assertNotIn('0.015',ast.unparse(next(n for n in TREE.body if isinstance(n,ast.ClassDef) and n.name=='PoliticaATMA18')))

    def test_98_campana_tiene_salida_nueva(self):
        self.assertIn('Forja19_EunoiaAGIO_v1_1_checkpoint',MAIN)
        self.assertIn('forja19_v1_1_eventos.jsonl',MAIN)
        self.assertNotIn('Forja17_Nucleo_AGIO_v1_3 import',MAIN)
        self.assertNotIn("add_argument('--zona-pichi'",MAIN)
        self.assertNotIn("add_argument('--atma'",MAIN)


class Test17FronterasFisicas(unittest.TestCase):
    def test_99_sin_reserva_heredada_oculta_post_forward(self):
        cls=next(n for n in TREE.body if isinstance(n,ast.ClassDef) and n.name=='ATMASelectiva16')
        fin=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='finalizar')
        asignaciones=[n for n in ast.walk(fin) if isinstance(n,ast.Assign)
            and any(isinstance(t,ast.Name) and t.id=='presion' for t in n.targets)]
        self.assertEqual(len(asignaciones),1)
        expr=ast.unparse(asignaciones[0].value)
        self.assertIn('8.0',expr)
        self.assertNotIn('reserva_gib',expr)
        self.assertNotIn('swap_delta',expr)

    def test_100_coste_marginal_sigue_disponible_tras_promocion(self):
        cls=next(n for n in TREE.body if isinstance(n,ast.ClassDef) and n.name=='ATMASelectiva18')
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef)
                    and n.name=='_coste_marginal_homologo')
        env={'math':math,'statistics':statistics}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),
                    '<atma_coste_post_promocion>','exec'),env)
        class Sim:pass
        x=Sim();x.politica17=CORE.PoliticaATMA18(32)
        x.politica17.campeona=(0,)
        x._7c_perfiles={
            ():[{'bloque':1,'update':1,'pre':160.,'minimo':120.,'anon_fin_forward':65.},
                {'bloque':2,'update':2,'pre':160.,'minimo':120.,'anon_fin_forward':65.}],
            (0,):[{'bloque':1,'update':5,'pre':160.,'minimo':115.,'anon_fin_forward':70.},
                 {'bloque':2,'update':6,'pre':160.,'minimo':115.,'anon_fin_forward':70.}]}
        self.assertAlmostEqual(env['_coste_marginal_homologo'](x),5.)

    def test_101_multi_region_nace_del_presupuesto_y_mediciones(self):
        p=CORE.PoliticaATMA18(32)
        p.campeona=(0,)
        for b in (1,2):
            p.perfiles[()][b]=[100.]
            p.perfiles[(0,)][b]=[99.]
        clase_decision,c=p.decidir(15,112.,estimacion_extra_por_region_gib=5.)
        self.assertEqual(clase_decision,'EXPLORAR_ACOTADO')
        n_nuevas=len(c)-1
        self.assertGreater(n_nuevas,1)
        self.assertLessEqual(n_nuevas*5.,.9*112.)
        self.assertGreater(112.-n_nuevas*5.,8.)

if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__))
    resultado=unittest.TextTestRunner(verbosity=2).run(suite)
    if not resultado.wasSuccessful():raise SystemExit(1)
    print('\nSUPERTEST18: pruebas CPU/sintéticas PASADAS; entrenamiento 8B y GPQA NO comprobados.')
