#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AGIO / Forja17: contratos técnicos puros y verificables.

PHRONESIS: código separable del entrenamiento 8B para probarlo sin cargar pesos.
No ejecuta acciones físicas a través de mensajes; ni un LR ni un checkpoint
se alteran por publicar una hipótesis. Igualdad de acceso, diferentes permisos.
"""
from __future__ import annotations
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import shutil
import statistics
import threading
import time
import uuid

PIEZAS17 = ('ACOGIDA','MODELO','TENSORES','PULSO','ATMA','MEMORIA_PENDIENTE',
            'ACTUALIZADOR','DESCUBRIDOR','OBSERVADOR','CONSTRUCTOR','ELECTOR',
            'VERIFICADOR','CAMINO','Z6','TESTIGOS')

class CentroAGIO17:
    """Bus de fichas compactas. EMITIDA/RECIBIDA nunca implica CONSIDERADA.

    Todos publican y reciben con el mismo contrato; consultas sin recorrer pesos.
    El estado es de tamaño acotado; las evidencias grandes residen en Camino.
    """
    TIPOS={'OBSERVACION','PREGUNTA','HIPOTESIS','PROPUESTA','EVIDENCIA',
           'CONTRASTE','RECTIFICACION','ABSTENCION','FIN_INVESTIGACION'}
    FASES={'PRE_UPDATE','POST_UPDATE','EPOCH_END','EXTERNA','SIN_APLICAR'}
    def __init__(self, run_id='prueba', limite=256):
        self.run_id=str(run_id);self.limite=max(32,int(limite))
        self._lock=threading.RLock();self._seq=0
        self._mensajes=collections.OrderedDict()
        self._por_pieza={p:collections.deque(maxlen=self.limite) for p in PIEZAS17}
        self._pendientes=collections.OrderedDict()
        self._contadores=collections.Counter()
    def emitir(self,origen,tipo,resumen,destinatarios=None,*,fase='SIN_APLICAR',
              epoch=None,update=None,bloque=None,evidencia_refs=None,
              instrumento='NO_ESPECIFICADO',estado='OBSERVADO',prioridad='NORMAL',
              codigo=None,datos_compactos=None):
        if origen not in PIEZAS17:raise ValueError('origen desconocido')
        if tipo not in self.TIPOS or fase not in self.FASES:raise ValueError('tipo/fase inválido')
        destinos=tuple(dict.fromkeys(destinatarios or (p for p in PIEZAS17 if p!=origen)))
        if any(p not in PIEZAS17 for p in destinos):raise ValueError('destinatario desconocido')
        if not isinstance(resumen,str) or not resumen.strip() or len(resumen)>800:
            raise ValueError('resumen ausente o demasiado extenso')
        referencias=list(evidencia_refs or [])
        if len(referencias)>12:raise ValueError('referencias excesivas')
        # Metadatos mínimos, no arrays/tensores ni objetos del entrenamiento.
        datos_compactos=dict(datos_compactos or {})
        if len(datos_compactos)>12 or any(not isinstance(v,(str,int,float,bool,type(None)))
                                          for v in datos_compactos.values()):
            raise ValueError('ficha compacta inválida')
        if any(isinstance(v,float) and not math.isfinite(v) for v in datos_compactos.values()):
            raise ValueError('número no finito en ficha compacta')
        if any(len(str(v))>200 for v in datos_compactos.values()):
            raise ValueError('ficha compacta excesiva')
        with self._lock:
            self._seq+=1;id_=f'{self.run_id}:{self._seq}'
            mensaje={'message_id':id_,'run_id':self.run_id,'seq':self._seq,
                'origen':origen,'tipo':tipo,'resumen_breve':resumen,'destinatarios':destinos,
                'fase':fase,'epoch':epoch,'update':update,'bloque':bloque,
                'estado_epistemico':estado,'instrumento':instrumento,
                'evidencia_refs':referencias,'prioridad':prioridad,'creado_ns':time.monotonic_ns(),
                'codigo':codigo,'datos_compactos':datos_compactos,
                # Publicar NO equivale a recibir: confirma la lectura el destinatario.
                'entrega':{p:'PENDIENTE' for p in destinos},'consideracion':{}}
            self._mensajes[id_]=mensaje;self._contadores['EMITIDA']+=1
            for p in destinos:self._por_pieza[p].append(id_)
            # Pendiente de consideración sólo para avisos importantes: no crear
            # 15 acuses por cada temperatura o gradiente ordinario.
            if prioridad=='CRITICA':self._pendientes[id_]=None
            while len(self._mensajes)>self.limite:
                oldest,_=self._mensajes.popitem(last=False)
                if oldest in self._pendientes:
                    self._contadores['CRITICA_EXPIRADA_SIN_CONSIDERAR']+=1
                self._pendientes.pop(oldest,None)
            while len(self._pendientes)>self.limite:
                self._pendientes.popitem(last=False)
                self._contadores['CRITICA_EXPIRADA_SIN_CONSIDERAR']+=1
            return id_
    def consultar(self,pieza,limite=12,*,solo_pendientes=False,codigo=None,update=None):
        if pieza not in PIEZAS17:raise ValueError('pieza desconocida')
        with self._lock:
            # Filtrar ANTES de marcar recibida: observar algo irrelevante no
            # puede fingir recepción/consideración de otra observación crítica.
            ids=[k for k in self._por_pieza[pieza] if k in self._mensajes and
                 (not solo_pendientes or pieza not in self._mensajes[k]['consideracion']) and
                 (codigo is None or self._mensajes[k]['codigo']==codigo) and
                 (update is None or self._mensajes[k]['update']==update)]
            ids=ids[-max(1,min(64,int(limite))):]
            salida=[]
            for key in ids:
                msg=self._mensajes[key]
                if msg['entrega'][pieza]=='PENDIENTE':
                    msg['entrega'][pieza]='RECIBIDA'
                    self._contadores['RECIBIDA']+=1
                salida.append(self._copia(msg))
            return salida
    @staticmethod
    def _copia(m):
        return {**m,'entrega':dict(m['entrega']),'consideracion':dict(m['consideracion'])}
    def considerar(self,pieza,message_id,decision,motivo):
        if decision not in ('USADA','DESCARTADA_CON_MOTIVO','POSPUESTA_CON_MOTIVO','NO_INTERPRETABLE'):
            raise ValueError('consideración inválida')
        if not isinstance(motivo,str) or not motivo.strip():raise ValueError('motivo obligatorio')
        with self._lock:
            m=self._mensajes[message_id]
            if pieza not in m['entrega']:raise PermissionError('no destinatario')
            if m['entrega'][pieza]!='RECIBIDA':
                raise ValueError('la pieza debe consultar antes de considerar')
            if pieza not in m['consideracion']:
                self._contadores['CONSIDERADA']+=1
            m['consideracion'][pieza]={'decision':decision,'motivo':motivo[:500]}
            if m['prioridad']=='CRITICA' and all(p in m['consideracion'] for p in m['destinatarios']):
                self._pendientes.pop(message_id,None)
            return self._copia(m)
    def pendientes_criticos(self):
        with self._lock:
            return [{'message_id':k,'faltan':[p for p in self._mensajes[k]['destinatarios']
                if p not in self._mensajes[k]['consideracion']]}
                for k in self._pendientes if k in self._mensajes]
    def resumen(self):
        with self._lock:return dict(piezas=len(PIEZAS17),mensajes=self._seq,
            contadores=dict(self._contadores),pendientes_criticos=len(self._pendientes),
            criticas_expiradas=self._contadores['CRITICA_EXPIRADA_SIN_CONSIDERAR'])


def considerar_guardia_preupdate17(centro,update,*,vector_autorizado,invariantes_validos):
    """Consumo REAL de una alerta por tres responsabilidades, antes del step.

    Un aviso finito no autoriza variar LR ni detener el entrenamiento. Se
    examinan las cifras de la ficha y los invariantes ya verificados en el
    controlador; solo entonces se confirma consideración. El Descubridor
    conserva una hipótesis SIN atribuir causalidad. No examina pesos extra.
    """
    if not vector_autorizado or not invariantes_validos:
        raise RuntimeError('AGIO17: vector/invariantes inválidos; no autorizar paso')
    resultados=[]
    for pieza in ('ELECTOR','VERIFICADOR','DESCUBRIDOR'):
        for msg in centro.consultar(pieza,limite=4,solo_pendientes=True,
                                   codigo='GUARDIA_PULSO_PRESTEP',update=update):
            datos=msg['datos_compactos']
            ratio=datos.get('ratio')
            if not isinstance(ratio,(int,float)) or not math.isfinite(float(ratio)) or ratio<=0:
                centro.considerar(pieza,msg['message_id'],'NO_INTERPRETABLE',
                                 'Falta relación R finita; advertencia no utilizable')
                raise RuntimeError('AGIO17: aviso crítico sin relación R válida')
            if pieza=='ELECTOR':
                eleccion='MANTENER_VECTOR_Y_VIGILAR'
                motivo=('Aviso R finito estudiado antes del optimizer.step; '
                        'sin evidencia para proponer otro LR ni detener automáticamente')
            elif pieza=='VERIFICADOR':
                eleccion='ADMITIR_AVISO_ESTADISTICO'
                motivo=('Invariantes y vector autorizados comprobados; '
                        'la alerta finita no implica por sí sola actualización inválida')
            else:
                eleccion='ABRIR_HIPOTESIS_SIN_CAUSALIDAD'
                motivo=('Se conserva discrepancia R y fuente en Camino para contraste posterior; '
                        'aún no identifica causa ni demanda nueva pasada de pesos')
            centro.considerar(pieza,msg['message_id'],'USADA',motivo)
            resultados.append({'pieza':pieza,'message_id':msg['message_id'],
                               'eleccion':eleccion,'ratio':float(ratio)})
    return resultados

class PoliticaATMA17:
    """Política pura de campeona + experimentos acotados.

    No autoriza RAM: el actuador consulta además su guardia física. No compara
    perfiles de bloques distintos como si fueran experimentos controlados.
    """
    def __init__(self,n_regiones,updates_totales=120,max_ensayos=10):
        self.n=int(n_regiones);self.updates_totales=int(updates_totales)
        self.max_ensayos=max(1,int(max_ensayos));self.campeona=tuple()
        self.explorando=True;self.finalizada=False;self.ensayos=0
        self.tentativas=set();self.candidata=None;self.ultimo_motivo='ACOGIDA'
        self.ensayos_sin_mejora=0
        self.coste_exploracion_s=0.0
        self.ahorro_estimado_s_por_update=0.0
        self.ultimo_balance_estimado_s=None
        self.perfiles=collections.defaultdict(lambda:collections.defaultdict(list))
        self.historico=[]
    def observar(self,config,bloque,tiempo,memoria_libre,update):
        key=tuple(sorted(config));b=int(bloque)
        if not isinstance(tiempo,(int,float)) or not math.isfinite(tiempo) or tiempo<=0:return None
        self.perfiles[key][b].append(float(tiempo))
        self.perfiles[key][b]=self.perfiles[key][b][-12:]
        self.historico.append(dict(update=int(update),config=key,bloque=b,segundos=float(tiempo),
                                   memavailable_min_gib=memoria_libre))
        self.historico=self.historico[-128:]
        c=self.candidata
        if c is None or key!=c['config']:return None
        base=self.perfiles[c['campeona']][b]
        # Una comparación homóloga anterior al ensayo; no usar muestras futuras
        # ni comparar B1 con B4. Se reconoce ruido entre épocas.
        if base:
            v=statistics.median(base)
            c['contrastes'].append((v-float(tiempo))/v)
            c['bloques_contrastados'].append(b)
            c['ahorros_s'].append(v-float(tiempo))
            self.coste_exploracion_s+=max(0.0,float(tiempo)-v)
        c['observados']+=1
        # Dos bloques DISTINTOS, no dos repeticiones del mismo sensor.
        if (len(set(c['bloques_contrastados']))<2 and c['observados']<4):
            return 'SEGUIR_MIDIENDO'
        med=statistics.median(c['contrastes']) if c['contrastes'] else float('-inf')
        mejores=sum(x>0.015 for x in c['contrastes'])
        delta=statistics.median(c['ahorros_s']) if c['ahorros_s'] else 0.0
        restantes=max(0,self.updates_totales-int(update))
        balance=max(0.0,delta)*restantes-self.coste_exploracion_s
        self.ultimo_balance_estimado_s=balance
        if (len(set(c['bloques_contrastados']))>=2 and med>0.015 and mejores>=2
                and balance>0):
            self.campeona=key;decision='PROMOCIONAR'
            self.ultimo_motivo='MEJORA_HOMOLOGA_Y_BALANCE_ESTIMADO_POSITIVO'
            self.ensayos_sin_mejora=0
            self.ahorro_estimado_s_por_update=max(0.0,delta)
        else:
            decision='REVERTIR'
            self.ensayos_sin_mejora+=1
            self.ultimo_motivo=('NO_COMPENSA_EN_UPDATES_RESTANTES' if delta>0 and balance<=0
                                else 'NO_SUPERA_CAMPEONA_O_INCONCLUSO')
        self.candidata=None
        return decision
    def decidir(self,update,libres,estimacion_extra_por_region_gib=None,reserva_gib=24.0):
        if self.candidata:return 'CONTINUAR_ENSAYO',self.candidata['config']
        if self.finalizada:return 'APROVECHAR',self.campeona
        restantes=self.updates_totales-int(update)
        if self.ensayos_sin_mejora>=3:
            self.finalizada=True;self.explorando=False
            self.ultimo_motivo='TRES_ENSAYOS_SIN_BENEFICIO_NETO_OBSERVABLE'
            return 'FINALIZAR_EXPLORACION',self.campeona
        if self.ensayos>=self.max_ensayos or restantes<max(8,2*self.n//4):
            self.finalizada=True;self.explorando=False;self.ultimo_motivo='PRESUPUESTO_O_HORIZONTE_AGOTADO'
            return 'FINALIZAR_EXPLORACION',self.campeona
        if libres is None or not math.isfinite(float(libres)) or libres<=0:
            return 'ABSTENERSE_MEMORIA',self.campeona
        if self.n<=len(self.campeona):
            self.finalizada=True;return 'FINALIZAR_EXPLORACION',self.campeona
        # La búsqueda incluye conjuntos de varias regiones, no solo una.
        # Escala gradualmente; recuperar 15–16 en Z6 es HIPOTESIS HISTÓRICA.
        l=len(self.campeona)
        incrementos=([1,2,4,4,1] if l==0 else
                    [min(4,max(2,l)),1,2,4])
        # Tras un ensayo fallido, otro subconjunto puede merecer prueba; nunca
        # regresar por defecto al cero si la campeona tiene 15 directas.
        candidatos=[i for i in range(self.n) if i not in self.campeona]
        if not candidatos:return 'FINALIZAR_EXPLORACION',self.campeona
        probado=None
        for delta in incrementos:
            nn=min(delta,len(candidatos))
            # rotar por número de ensayos: evita favoritismo por índice.
            giro=(self.ensayos*7)%len(candidatos)
            rot=candidatos[giro:]+candidatos[:giro]
            conf=tuple(sorted((*self.campeona,*rot[:nn])))
            if conf not in self.tentativas:
                probado=conf;break
        if probado is None:
            self.finalizada=True;return 'FINALIZAR_EXPLORACION',self.campeona
        nuevas=len(probado)-len(self.campeona)
        # Coste extrapolado con incertidumbre. SIN dato marginal: únicamente 1
        # región de calibración. No hacer una adición masiva por conjetura.
        if estimacion_extra_por_region_gib is None or not math.isfinite(float(estimacion_extra_por_region_gib)):
            if nuevas>1:
                conf=tuple(sorted((*self.campeona,candidatos[(self.ensayos*7)%len(candidatos)])))
                probado=conf;nuevas=1
            estimacion=8.0
        else:estimacion=max(1.0,float(estimacion_extra_por_region_gib))*1.75
        if float(libres)-nuevas*estimacion-float(reserva_gib)<=0:
            return 'ABSTENERSE_MEMORIA',self.campeona
        self.ensayos+=1;self.tentativas.add(probado)
        self.candidata={'config':probado,'campeona':self.campeona,'observados':0,
                        'contrastes':[],'bloques_contrastados':[],'ahorros_s':[]}
        return 'EXPLORAR_ACOTADO',probado
    def snapshot(self):
        return dict(n=self.n,campeona=list(self.campeona),finalizada=self.finalizada,
             ensayos=self.ensayos,tentativas=[list(t) for t in sorted(self.tentativas)],
             candidata=self.candidata,perfiles={str(k):dict(v) for k,v in self.perfiles.items()},
             ultimo_motivo=self.ultimo_motivo,updates_totales=self.updates_totales,
             ensayos_sin_mejora=self.ensayos_sin_mejora,
             coste_exploracion_s=self.coste_exploracion_s,
             ahorro_estimado_s_por_update=self.ahorro_estimado_s_por_update,
             ultimo_balance_estimado_s=self.ultimo_balance_estimado_s)

class ArchivadorConcurrente17:
    """Archivar checkpoints cerrados sin bloquear la siguiente época.

    Cola acotada. Jamás borra original sin copia verificada y renombrado atómico.
    Si no hay capacidad o surge un error, conserva el original. Solo procesa
    carpetas checkpoint-N del mismo run; no se deben modificar tras encolar.
    """
    def __init__(self,origen,destino,run_id,conservar=7,evento=None,max_cola=2,
                 reserva_bytes=4*1024**3):
        self.origen=Path(origen).resolve();self.destino=Path(destino).expanduser()/run_id
        self.run_id=str(run_id);self.conservar=max(2,int(conservar))
        self.evento=evento or (lambda *a,**k:None)
        self.reserva_bytes=int(reserva_bytes);self.traslados=[]
        self._cola=queue.Queue(maxsize=max(1,int(max_cola)))
        self._hilo=threading.Thread(target=self._trabajador,name='ArchivadorAGIO17',daemon=True)
        self._lock=threading.RLock();self._ocupado=False
        self._stop=threading.Event();self._encolados=set();self._hilo.start()
    def _checkpoints(self):
        return sorted((p for p in self.origen.glob('checkpoint-*')
            if p.is_dir() and p.name[11:].isdigit()),key=lambda p:int(p.name[11:]))
    @staticmethod
    def _sha(path):
        h=hashlib.sha256()
        with open(path,'rb') as f:
            for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
        return h.hexdigest()
    def archivar(self,ultimo_paso=None):
        # Ruta compatible con el callback heredado: solo encola, NO copia.
        with self._lock:
            candidatos=self._checkpoints()[:-self.conservar]
            for p in candidatos:
                if ultimo_paso is not None and p.name==f'checkpoint-{ultimo_paso}':continue
                if p.name in self._encolados:continue
                try:self._cola.put_nowait(p.name)
                except queue.Full:
                    self.evento('ARCHIVO17_COLA_LLENA',checkpoint=p.name,original_conservado=True)
                    break
                self._encolados.add(p.name)
        return list(self.traslados)
    def iniciar_estado(self):self._encolados=set()
    def _trabajador(self):
        while not self._stop.is_set() or not self._cola.empty():
            try:nombre=self._cola.get(timeout=.25)
            except queue.Empty:continue
            with self._lock:self._ocupado=True
            try:self._copiar_validar(nombre)
            except Exception as exc:
                self.evento('ARCHIVO17_ERROR',checkpoint=nombre,error=str(exc),original_conservado=True)
            finally:
                with self._lock:self._encolados.discard(nombre);self._ocupado=False
                self._cola.task_done()
    def _copiar_validar(self,nombre):
        origen=self.origen/nombre
        if not origen.is_dir():return
        if len(self._checkpoints())<=self.conservar:return
        if not (origen/'agio17_manifiesto.json').is_file():
            raise RuntimeError('checkpoint sin manifiesto cerrado')
        files={str(p.relative_to(origen)):p for p in origen.rglob('*') if p.is_file()}
        if not any(x.endswith('.safetensors') for x in files):raise RuntimeError('checkpoint sin pesos')
        self.destino.mkdir(parents=True,exist_ok=True)
        if origen.stat().st_dev==self.destino.stat().st_dev:raise RuntimeError('no es otro disco')
        total=sum(p.stat().st_size for p in files.values())
        if shutil.disk_usage(self.destino).free<total+self.reserva_bytes:raise OSError('sin espacio destino')
        destino=self.destino/nombre;tmp=self.destino/(nombre+'.parcial-'+uuid.uuid4().hex[:8])
        if destino.exists():raise RuntimeError('destino ya existe; no sobrescribir')
        try:
            shutil.copytree(origen,tmp,symlinks=False)
            copias={str(p.relative_to(tmp)):p for p in tmp.rglob('*') if p.is_file()}
            if files.keys()!=copias.keys():raise IOError('archivos incompletos')
            for k,v in files.items():
                if v.stat().st_size!=copias[k].stat().st_size or self._sha(v)!=self._sha(copias[k]):
                    raise IOError('hash incorrecto: '+k)
            for p in copias.values():
                with p.open('rb') as f:os.fsync(f.fileno())
            os.rename(tmp,destino)
            fd=os.open(self.destino,os.O_RDONLY)
            try:os.fsync(fd)
            finally:os.close(fd)
            # Mantener cualquier checkpoint asociado a estado Eunoia17 conservado;
            # la retención se administra antes de seleccionar candidatos.
            if (origen/'estado_eunoia.pt').exists():
                # El estado viaja con los pesos: la copia verificada sigue viva.
                pass
            shutil.rmtree(origen)
            dato=dict(checkpoint=nombre,bytes=total,destino=str(destino),sha256_verificado=True)
            self.traslados.append(dato);self.evento('CHECKPOINT_ARCHIVADO_17',**dato)
        except BaseException:
            if tmp.exists():shutil.rmtree(tmp,ignore_errors=True)
            raise
    def estado(self):
        with self._lock:return dict(pendientes=self._cola.qsize(),ocupado=self._ocupado,
                                    archivados=len(self.traslados))
    def cerrar(self,esperar=False):
        if esperar:self._cola.join()
        self._stop.set()
        if esperar:self._hilo.join(timeout=10)

class ParesDeEstado17:
    """Retención de dos estados de controlador ligados al checkpoint de pesos.

    No se proclama reanudación exacta sin prueba de restauración. El archivo
    `.pt` usa datos primitivos / tensores; carga solo desde origen confiable.
    """
    def __init__(self,origen,limite=2):self.origen=Path(origen);self.limite=int(limite)
    def guardar(self,checkpoint,datos,torch_module,manifiesto):
        path=Path(checkpoint);path.mkdir(parents=True,exist_ok=True)
        tmp=path/'estado_eunoia.pt.parcial';final=path/'estado_eunoia.pt'
        torch_module.save(datos,tmp)
        with tmp.open('rb') as f:os.fsync(f.fileno())
        os.replace(tmp,final)
        sha=ArchivadorConcurrente17._sha(final)
        meta={**manifiesto,'estado_sha256':sha,'estado_bytes':final.stat().st_size,
              'checkpoint_reanudable_exacto':False,
              'nota':'Estado serializado; falta ensayo de restauración funcional en Z6.'}
        mt=path/'agio17_manifiesto.json.parcial'
        mt.write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
        os.replace(mt,path/'agio17_manifiesto.json')
        # Retener estados sólo de checkpoints locales; los ya archivados pueden
        # conservar su copia: para límite GLOBAL hay que gestionar retención
        # también en segundo disco (ver limitación explícita de v1).
        estados=sorted((p for p in self.origen.glob('checkpoint-*')
           if p.is_dir() and p.name[11:].isdigit() and (p/'estado_eunoia.pt').exists()),
           key=lambda x:int(x.name[11:]))
        for viejo in estados[:-self.limite]:
            (viejo/'estado_eunoia.pt').unlink(missing_ok=True)
            m=viejo/'agio17_manifiesto.json'
            if m.exists():
                d=json.loads(m.read_text());d['estado_retenido']=False
                q=m.with_suffix('.tmp');q.write_text(json.dumps(d,ensure_ascii=False));os.replace(q,m)
        return final

def leer_estado_confiable(path,torch_module):
    return torch_module.load(str(path),map_location='cpu',weights_only=True)

class ContrastesTestigos17:
    """Compara pérdidas ya medidas, sin forward adicional ni juicio causal.

    Contraejemplo E22: referencia externa puede mejorar mientras internas
    empeoran. Una contradicción de cobertura pide ampliar evidencia, no
    modificar LR ni inferir colapso de lenguaje sin un testigo lingüístico.
    """
    def __init__(self):self.anterior=None
    def observar(self,epoch,resultados):
        externos=[v.get('loss') for k,v in resultados.items()
                   if k.startswith('EXTERNO') and isinstance(v,dict)]
        internos=[v.get('loss') for k,v in resultados.items()
                   if k.startswith('B') and '_dentro_cimiento' in k and isinstance(v,dict)]
        def mediana(xs):
            valid=[float(x) for x in xs if isinstance(x,(float,int))
                   and math.isfinite(float(x)) and float(x)>0]
            return statistics.median(valid) if valid else None
        actual={'epoch':int(epoch),'externo':mediana(externos),
                'interno':mediana(internos),'n_externos':len(externos),'n_internos':len(internos)}
        anterior=self.anterior;self.anterior=actual
        if anterior is None or None in (actual['externo'],actual['interno'],
                                         anterior['externo'],anterior['interno']):return None
        if actual['interno']>2*anterior['interno'] and actual['externo']<=1.1*anterior['externo']:
            return dict(tipo='CONTRADICCION_COBERTURA',epoch=int(epoch),
                        antes=anterior,ahora=actual,
                        explicacion='Testigos internos empeoran >2x; testigo externo mediano no acompaña. '
                          'No es una predicción causal ni una medición de lenguaje.',
                        solicitud='SOLICITAR_CONTRASTE_EXTERNO_DIVERSO')
        return None
