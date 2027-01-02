# Dos distinciones útiles: presupuesto y disponibilidad de propuestas (Forjas 18 y 19) — CC0

## Español

### 1. ¿Cabe una alternativa intermedia en el presupuesto estimado?

La [Forja 18](../../../experimentos/experimento_18/) conserva 13 rectificaciones `ATMA18_RECTIFICACION_MEMORIA`. Su guardia [`_7c_guardia`](../../../forja/historico/forja18/Forja18_AGIO_EUNOIA_UNICA_v1_2.py#L3540-L3579) registra un mínimo comparable (M), coste marginal estimado por región (c) y nuevas regiones (n). Compara n·c ≤ 0,9 M y M−n·c >8 GiB. La estimación no prueba seguridad.

Ejemplo U12, seq 271: M=39,526008606 GiB; c=5,482382965 GiB; candidato de 15 altas proyectaba 82,235744476 GiB. Se rechazó antes de calcular con ese candidato; U12 seq 278 calculó con una región directa. Con **los mismos supuestos**, el número entero máximo de altas que satisface ambas desigualdades es cinco (no quince); quedaría 12,114 GiB proyectados. Para 13 rechazos, los máximos aritméticos son 5,2,3,2,3,3,3,3,3,3,3,4,4 mientras se proponían 15–18 altas. No consta que esas cantidades intermedias se ejecutaran ni que fueran seguras o rentables. Tampoco es una instrucción para cambiar la Forja.

La operación reutilizable [`caben_unidades`](instrumentos.py) cuenta unidades enteras que caben **según un coste supuesto**, en cualquier unidad coherente (presupuesto, stock, memoria, espacio de almacenamiento). No confunde un límite máximo con un objetivo. Si ni siquiera cero unidades permite conservar estrictamente la reserva, devuelve `None`; coste desconocido/inválido no autoriza ampliar. Usa aritmética racional sobre las entradas decimales, no una política de seguridad real. Probada con 500 casos frente a enumeración exhaustiva y casos de frontera. [Los 13 casos originales](presupuestos18.csv) conservan seq de rechazo y update realmente aplicado.

### 2. ¿Mantener significa que se recibieron y ponderaron alternativas?

La [Forja 19](../../../experimentos/experimento_19/) separó dos contadores del resultado numérico común: `sin_propuestas` y `mantener_con_propuestas`. [Fuente archivada](../../../forja/historico/forja19/Forja19_AGIO_EUNOIA_UNICA_v1_1.py#L2278-L2310). Comprobamos los 119 eventos `AGIO18_DECISION_COMUN` (291 tensores cada uno) por nombre de tensor y datos registrados, sin inferir un resultado a partir del mero contador.

| Dirección exacta de propuesta resultante | Sin propuestas | Con propuestas |
|---|---:|---:|
| SUBIR | 0 | 12.416 |
| MANTENER | 2.328 | 0 |
| BAJAR | 0 | 19.885 |

En total 34.629 decisiones registradas; las primeras ocho fronteras no tienen propuestas (seq 27,48,70,101,137,160,184,220) y las 2.328 coincidencias de LR proceden de ese caso. Las restantes 111 fronteras aportan 32.301 casos con propuestas y **ninguno conserva exactamente** el LR previo. Ejemplo seq 27 E1/B2: embedding LR 0,000794252500875 se conserva sin propuestas. Seq 257 E3/B2: el mismo LR anterior, tres propuestas, resultado 0,001025067590039. No es prueba de que todos los cambios fueron aplicados, aprendidos o beneficiosos; no contar diferencias diminutas como grandes cambios. El programa permite igualdad con propuestas (p. ej. cancelación), pero no ocurrió en ese conjunto con igualdad exacta registrada. El contador tiene resolución exacta, no tolerancia de relevancia. [119 fronteras, CSV](decisiones19.csv).

La función [`clasificar_decision`](instrumentos.py) devuelve **dos ejes** separados: dirección y disponibilidad de propuestas. No equipara “no llegó ninguna oferta” con “llegaron ofertas y no cambió el resultado”. Sirve para decisiones humanas, mantenimientos, presupuestos y sistemas digitales. No prueba deliberación, rechazo, autorización o ejecución por sí sola.

## English

**Budget:** Forge 18 logged thirteen budget rectifications. U12 seq 271: comparable available memory 39.526 GiB, assumed marginal cost 5.482 GiB per region, fifteen new regions projected 82.236 GiB. The candidate was rejected; U12 seq 278 ran with one direct region. Under the same estimated cost, the two archived inequalities (n·c ≤ 0.9 M, M−n·c >8 GiB) yield an integer ceiling of five additions; across thirteen rejections the ceilings are 2–5 while proposed additions were 15–18. This is arithmetic under a linear estimate, not evidence that smaller candidates would be safe, fast, or profitable. The reusable `caben_unidades` helper works for consistent monetary/resource units, returns None if even zero additions fail the strict reserve, and was checked against exhaustive enumeration in 500 synthetic cases. The limit is a ceiling, not a goal.

**Proposal availability vs output:** Forge 19 logged 119 common-decision boundaries ×291 tensors =34,629 rows. Independent aggregation from each decision's old LR, proposed LR and proposal map yields 2,328 exact holds without proposals, 12,416 increases and 19,885 decreases with proposals, and zero exact holds with proposals. Eight initial boundaries have empty proposal maps; all later 111 have proposals per tensor. This does not establish that proposed values were enacted or useful, or that small differences matter. The code allows equality after combining proposals; none occurred in these records. `clasificar_decision` keeps proposal availability and exact numerical change separate; transferable to procurement offers, maintenance decisions and other decision logs, without claiming the proposals were reviewed or acted on.

## Reproducción / Reproduction

From the repository root:

```bash
python atlas/estudios/decisiones_18_19/test_instrumentos.py
python atlas/estudios/decisiones_18_19/analizar.py
```

[Tools](instrumentos.py) · [tests](test_instrumentos.py) · [analysis](analizar.py) · [F18 CSV](presupuestos18.csv) · [F19 CSV](decisiones19.csv). Standard library; no network, no historical code executed, no models loaded. The archived decoded SHA-256 and event counts are checked by the analysis. Snapshot [cad4d6a](https://github.com/Eunoia-Logos-Adri/AGIO/tree/cad4d6af0360540f281c3bc7d9b69830002564ed). CC0.
