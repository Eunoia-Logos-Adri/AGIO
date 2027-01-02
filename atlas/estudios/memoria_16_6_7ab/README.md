# Memoria pendiente: comparación histórica P6 / P7AB — CC0

## Español

**Pregunta:** ¿qué cambió al dejar de mantener un residuo FP64 por cada peso y observar solo una muestra? Se comparan los primeros 20 updates (5 épocas, 4 bloques), no se repite entrenamiento ni se afirma causalidad.

- [P6](../../../experimentos/experimento_16/prueba_06/FICHA_EJECUCION.md), ejecución `20261115T203006097077Z-d68ed2f4`: `MEMORIA_PENDIENTE_INICIADA`, seq 3, APLICAR, 64.242.221.056 bytes lógicos (59,830 GiB).
- [P7AB](../../../experimentos/experimento_16/prueba_07ab/FICHA_EJECUCION.md), ejecución `20261116T215553299151Z-63739a7a`: `P7AB_ABLACION_MEMORIA_PENDIENTE`, seq 3, OFF, fichero FP64 no creado, 4.074 muestras sombra (que no actúan sobre los pesos).
- Coinciden los hashes de modelo base y Cimiento registrados, 8.030.277.632 parámetros, 13.312 posiciones físicas y tamaños útiles 13.233/13.178/13.202/13.136. Comparación por identidad de update, época y bloque. No se conserva prueba criptográfica del ejecutable exacto ni de reproducibilidad determinista.

| Medida archivada | P6 | P7AB |
|---|---:|---:|
| Loss previo U1 | 2,281360149 | 2,281360149 |
| Loss previo U20/B4 | 1,871633053 | 1,871586084 |
| Media de 4 testigos internos E5 | 2,868966937 | 2,868835568 |
| Testigo externo histórico E5 | 2,870538950 | 2,870559216 |
| Suma step_s (s) | 6.223,74 | 1.542,48 |
| Suma ATMA_UPDATE.segundos (s) | 17.040,76 | 12.061,89 |
| Mediana RSS al actualizar (GiB) | 91,495 | 31,447 |
| Mediana RssFile (GiB) | 59,874 | 0,174 |
| Mediana RssAnon (GiB) | 31,641 | 31,323 |
| Máximo VmHWM acumulado observado (GiB) | 181,294 | 182,975 |
| Mínimo MemAvailable observado durante cálculo (GiB) | 32,789 | 0,00347 |
| Máximo VmSwap observado al actualizar (GiB) | 0,424 | 1,101 |

**Hallazgos.** La mayor diferencia absoluta de loss previo en 20 pares fue 0,00004696846 (U20). U1, U4 y U5 coinciden como escalares; U2 y U3 no. U1–4 tienen los 291 LR idénticos; U5–8 difieren 58, U9 en adelante 291. Al final los cuatro testigos internos comunes son muy próximos, pero el externo histórico empeora ligeramente en P7AB frente a P6; no equivale a igualdad de conocimientos ni de pesos. Se seleccionaron por nombre y número de tokens archivados, no por una nueva comprobación de tokens idénticos. Los tres externos adicionales de P7AB no se mezclan en la comparación.

El actualizador registrado empleó **4.681,26 s menos (75,22%)** en los 20 pasos y la suma del cronómetro ATMA fue **4.978,87 s menor (29,22%)**. Son diferencias observadas, no ahorro causal ni tiempo total de campaña. Los códigos archivados [v13](../../../forja/historico/forja16/prueba_06/Forja16_AGIO_Prueba6_REVISION_v13.py#L3672-L3775) y [v14](../../../forja/historico/forja16/prueba_07ab/Forja16_AGIO_Prueba7AB_OBSERVATORIO_v14.py#L3845-L3951) inician el contador step después de preflight; v14 también observa sombras. Cambiaron la instrumentación, el cálculo y la trayectoria de LR; no se atribuye toda la diferencia a eliminar el memmap.

**La paradoja útil:** unos 60 GiB menos de RSS al final de las actualizaciones no significaron menor pico acumulado ni mayor reserva disponible en todo momento. RssFile y RssAnon son medidas distintas; el memmap no equivale a memoria anónima irrevocablemente ocupada. Las rutas directas/checkpointed se separan a partir de U12 (9 frente a 20 regiones directas); en P7AB U18, seq 409, el mínimo MemAvailable muestreado fue aproximadamente 3,55 MiB. No debe concluirse que el sistema podía prescindir de sus protecciones. El proceso llegó a registrar más swap y un pico ligeramente mayor. No conocemos todos los factores del anfitrión ni instantes entre muestras.

**Límite y siguiente contraste posible:** mismos pesos iniciales, gradientes, LR, ruta de cálculo, observadores y condiciones físicas; variar únicamente la conservación del residuo; comprobar pesos, testigos, rendimiento, picos y efectos a largo plazo. El contraste histórico permite plantearlo con datos, no sustituye ese experimento.

## English

**Question:** what changed when retaining one FP64 residual per weight was replaced by observing a sample? The first 20 updates (five epochs, four blocks) are paired; no new training or causal claim.

[P6](../../../experimentos/experimento_16/prueba_06/FICHA_EJECUCION.md) seq 3 records APPLY and 64,242,221,056 logical bytes (59.830 GiB); [P7AB](../../../experimentos/experimento_16/prueba_07ab/FICHA_EJECUCION.md) seq 3 records OFF, no FP64 file created, 4,074 non-acting shadow samples. The recorded base-model and Cimiento hashes, parameter count and block geometry match. Exact executed source identity and deterministic reproducibility are not established.

| Archived measure | P6 | P7AB |
|---|---:|---:|
| U1 pre-update loss | 2.281360149 | 2.281360149 |
| U20/B4 pre-update loss | 1.871633053 | 1.871586084 |
| E5 four internal witnesses mean | 2.868966937 | 2.868835568 |
| E5 historical external witness | 2.870538950 | 2.870559216 |
| Sum step_s (s) | 6,223.74 | 1,542.48 |
| Sum ATMA_UPDATE.segundos (s) | 17,040.76 | 12,061.89 |
| Median post-update RSS (GiB) | 91.495 | 31.447 |
| Median RssFile (GiB) | 59.874 | 0.174 |
| Median RssAnon (GiB) | 31.641 | 31.323 |
| Maximum observed lifetime VmHWM (GiB) | 181.294 | 182.975 |
| Minimum observed computation MemAvailable (GiB) | 32.789 | 0.00347 |
| Maximum observed post-update VmSwap (GiB) | 0.424 | 1.101 |

Maximum absolute paired pre-update loss difference: 0.00004696846 at U20. All 291 learning rates match for U1–4; 58 differ at U5–8 and all 291 from U9. The shared internal witnesses are close at E5; the historical external witness is slightly worse in P7AB than P6. Witness names and recorded token counts match, not newly verified token-level identity; P7AB's three extra external witnesses are excluded. This does not establish equivalent weights or knowledge.

Recorded optimizer-step time differed by 4,681.26 s (75.22% lower), summed ATMA time by 4,978.87 s (29.22% lower). Neither is campaign duration nor a controlled savings estimate: both archived sources start step timing after preflight, while v14 also samples shadows; instrumentation, execution paths and LR diverge.

**Useful paradox:** around 60 GiB less post-update RSS did not imply lower lifetime peak or greater headroom throughout. File-backed and anonymous RSS differ. From U12 the direct/checkpointed routes differ (9 vs 20 direct regions); P7AB U18 seq 409 reported a minimum of about 3.55 MiB available. Swap and observed peak were higher. A smaller state alone does not establish physical safety.

A controlled follow-up would hold weights, gradients, LR, computation routes, observers and physical conditions fixed, vary only residual persistence, and compare weights, witnesses, timing, physical peaks and longer-term outcomes. This historical comparison poses the question with evidence rather than answering it causally.

## Reproducción / Reproduction

From the repository root: `python atlas/estudios/memoria_16_6_7ab/comparar.py` (Python standard library; reads the archived gzip JSONL logs, verifies decoded SHA-256 and event counts, no training or network). See [paired updates](updates.csv), [paired witnesses](testigos.csv). The source snapshot is [e7e37c3](https://github.com/Eunoia-Logos-Adri/AGIO/tree/e7e37c314689c7dac49ef832a6504f3c6112a8a3). Original event identities retained in CSV. CC0.
