# Iteraciones de evaluación (14 de diciembre de 2026)

Ciclo de hasta 8 iteraciones para buscar un modelo con noticias (GDELT) o
sanciones que supere a su propio modelo de solo precios. Las iteraciones 1 a
5 cubren las cuatro ideas propuestas; la 6 (tendencia de mediano plazo) se
añadió después a pedido. Cada iteración se registró en
`docs/decision_log.md` **antes** de correrla (DL-017 a DL-021), con
los mismos folds walk-forward (504 fechas iniciales, bloques de 21, embargo de
5, purga). Los 63 días finales del *hold-out* **no se usaron**.

**Criterio de "bueno".** El candidato debe tener menor pérdida que su modelo de
solo precios **y** p < 0,05 tras Holm, calculado sobre **todas** las pruebas
acumuladas de todas las iteraciones (438 al final), **y** debe pasar la prueba
de fuga: al permutar las variables añadidas, la ganancia tiene que
desaparecer.

**Resultado: ninguna iteración es buena.** El p ajustado más bajo de las 438
pruebas es 0,23, y corresponde a una celda donde el candidato es **peor**.

## Punto de partida: resultado actual

Este es el resultado que motivó las iteraciones. Viene de `reports/RESULTS.md`,
`results/metrics.csv` y `results/significance.csv`.

- **Modelos.** Diez modelos en tres familias, cada una con un miembro de solo
  precios:
  - Ridge/logística: B1 frente a M1 (+GDELT), M2 (+sanciones), M3 (+ambos) y
    M4 (+intensidad de sanciones).
  - *Gradient boosting*: G1 frente a G3.
  - ARIMA: A1 frente a A3.
  - B0 es el modelo ingenuo.
- **Periodo.** 25 folds; pronósticos fuera de muestra del 19 de febrero de 2024
  al 31 de julio de 2026 (480 por activo).
- **Acierto de dirección.** Entre 50,0 % y 52,9 % para todos los modelos.
- **RMSE frente al modelo de solo precios** (media entre activos, h = 1 / h = 5):
  - Ridge: entre −0,01 % y −0,41 %.
  - G3: +0,66 % / +1,92 %.
  - A3: +1,16 % / +4,64 %.
- **Significancia.** 217 pruebas (Diebold–Mariano, Clark–West y McNemar). 14
  tienen p < 0,05 sin corregir y **0** tras Holm (p ajustado mínimo 0,054).
  Las 8 pruebas DM con p < 0,05 indican que el modelo con noticias o sanciones
  es **peor**.
- **Fuga de datos.** Pasan los 252 controles con etiquetas y variables
  permutadas.
- **Event study** (todas las sanciones contra todos los activos):
  2.436 pares activo-evento; ninguna celda con p < 0,05 con errores agrupados.

## Cómo leer las tablas

- **Retornos:** la métrica es el error cuadrático (MSE) del retorno a 1 o 5
  sesiones. El "cambio" es el cambio porcentual del MSE frente al modelo de
  solo precios B1 (Ridge sobre retornos rezagados); **negativo = mejor**. Se da
  la mediana entre los 7 activos y el rango.
- **Volatilidad:** la métrica es QLIKE sobre la varianza realizada de las
  próximas 1 o 5 sesiones. El "cambio" es la reducción de QLIKE frente a V1
  (HAR); **positivo = mejor**.
- **p ajustado:** el menor p de Holm de la fila, calculado sobre las 438
  pruebas acumuladas de las 6 iteraciones.
- **Pruebas:** cada fila resume 14 pruebas Diebold–Mariano (7 activos × 2
  horizontes), salvo donde se indica otra cosa.

## Iteración 1: volatilidad en lugar de retornos (idea 1; DL-017, H1)

| Hipótesis | Modelo | Métrica | Cambio frente al modelo de solo precios | p ajustado | Veredicto |
|---|---|---|---|---|---|
| Las noticias y las sanciones cambian el riesgo más que la dirección | V2/V3/V4 = HAR + GDELT / + sanciones / + ambos, frente a V1 (HAR sobre varianza; pre-registrado) | QLIKE, prueba DM agrupada por sector (12 pruebas principales) | Mediana −0,12 (peor); rango −0,67 a +0,001 | 1,0 | No es bueno |
| Igual; robustez añadida después de ver la primera corrida | Mismos modelos, HAR sobre log-varianza | QLIKE agrupada por sector | Mediana −0,02 (peor); el único p < 0,001 indica que las sanciones **empeoran** la volatilidad de materias primas a h = 1 | 0,32 | No es bueno |

En total son 216 pruebas: principales, secundarias por activo, MSE y la
robustez en logaritmos. 15 tienen p < 0,05 sin corregir, de las cuales solo 5
favorecen al candidato. La versión lineal en varianza puede predecir
varianzas ≤ 0 (lo mostró un test con señal plantada), por eso desde la
iteración 3 se usa la versión en logaritmos.

## Iteración 2: *event study* dirigido (idea 2, parte 1; DL-017, H2)

| Hipótesis | Modelo | Métrica | Cambio | p ajustado | Veredicto |
|---|---|---|---|---|---|
| Las sanciones severas o vinculadas al sector del activo mueven su precio | CAR [0,1] y [0,5] de: severidad 3 en todo el sector (39 días); sanciones vinculadas al activo (64 días de endurecimiento en defensa, 78 en materias primas, 28 de relajación en materias primas) | Prueba t sobre medias de clúster, agrupada por sector (10 pruebas principales) | CAR medio entre −1,51 % y +0,79 %; todos los IC del 95 % incluyen 0 | 1,0 (p sin corregir ≥ 0,28) | No es bueno |

En total son 54 pruebas, incluidas las 42 por activo. Ninguna tiene p < 0,05
ni siquiera sin corregir.

## Iteración 3: sanciones severas emparejadas con el activo afectado (idea 2, parte 2; DL-018)

| Hipótesis | Modelo | Métrica | Cambio | p ajustado | Veredicto |
|---|---|---|---|---|---|
| Las sanciones de severidad 3 dirigidas al mercado del activo lo mueven en las sesiones siguientes | B1 + 3 variables (eventos del día anterior, suma con decaimiento de 5 sesiones, sesiones desde el último evento); emparejamiento: energía/transporte marítimo/tope de precio → BRENT, programa Rusia/grano → WHEAT, defensa → acciones de defensa | MSE del retorno | Mediana −0,005 %; rango −1,07 % a +0,68 % | 1,0 | No es bueno |
| Igual | V1 (log-HAR) + las mismas 3 variables | QLIKE de la volatilidad | Mediana +0,006; rango −0,047 a +0,041. 4 pruebas a favor con p < 0,05 sin corregir: RTX, RHM y NOC a h = 5, RHM a h = 1 | 1,0 | No es bueno |

No se pudo medir la "sorpresa": la columna `anticipated` está vacía en los 348
eventos. El patrón en la volatilidad de defensa queda solo como pista
exploratoria, porque una prueba diseñada a partir de él estaría sesgada.

## Iteración 4: sorpresa del tono GDELT por tema (idea 3; DL-019)

| Hipótesis | Modelo | Métrica | Cambio | p ajustado | Veredicto |
|---|---|---|---|---|---|
| Los cambios inesperados del tono en los temas propios del activo informan más que el nivel del tono | B1 + sorpresa del tono (tono del día menos su media de las 5 y de las 20 sesiones anteriores) para cada tema del activo: defensa/conflicto/sanciones, energía/sanciones o conflicto/sanciones | MSE del retorno | Mediana −0,08 %; rango −2,08 % a +0,27 % | 1,0 | No es bueno |
| Igual | V1 + las mismas variables | QLIKE de la volatilidad | Mediana −0,009 (peor). Las 2 pruebas con p < 0,05 (BRENT a h = 1 y h = 5) indican que el candidato es **peor** | 1,0 | No es bueno |

## Iteración 5: índice de riesgo geopolítico GPR (idea 4; DL-020)

| Hipótesis | Modelo | Métrica | Cambio | p ajustado | Veredicto |
|---|---|---|---|---|---|
| (a) El riesgo geopolítico general predice los activos | B1 + GPR: log de la media de 7 días, sorpresa frente a 30 días y log de la amenaza a 7 días; todo hasta el día anterior | MSE del retorno | Mediana +0,03 % (peor); rango −0,14 % a +3,78 %. La única prueba con p < 0,05 (RTX a h = 5) es en contra | 1,0 | No es bueno |
| (a) Igual | V1 + GPR | QLIKE de la volatilidad | Mediana −0,004 (peor). Las 2 pruebas con p < 0,05 (ITA y WHEAT a h = 5) son en contra | 1,0 | No es bueno |
| (b) Las noticias y las sanciones aportan una vez controlado el GPR | B1 + GPR + variables de M3, frente a B1 + GPR | MSE del retorno | Mediana +0,02 %; una prueba a favor (RTX a h = 5, −2,1 %, p = 0,014) y una en contra (WHEAT a h = 1) | 1,0 | No es bueno |
| (b) Igual | V1 + GPR + variables de M3, frente a V1 + GPR | QLIKE de la volatilidad | Mediana −0,012 (peor); una prueba a favor (WHEAT a h = 5, p = 0,047) | 1,0 | No es bueno |

## Iteración 6: tendencia de precios de mediano plazo (pedida después del ciclo; DL-021)

Los modelos de solo precios ven únicamente los últimos 5 retornos diarios y la
media del periodo de entrenamiento, mientras que los activos tuvieron
tendencias fuertes (RHM +705 %, RTX +110 %, WHEAT −35 %). Esta iteración
comprueba si esos modelos base eran demasiado débiles.

| Hipótesis | Modelo | Métrica | Cambio | p ajustado | Veredicto |
|---|---|---|---|---|---|
| (a) La tendencia de mediano plazo predice | B1 + tendencia: log del precio frente a hace 20, 60 y 120 sesiones y frente a su media móvil de 50 sesiones | MSE del retorno | Mediana +0,01 % (peor); rango −2,2 % a +4,5 %. La única prueba con p < 0,05 (LMT a h = 1) es en contra | 1,0 | No es bueno |
| (a) Igual | V1 + tendencia | QLIKE de la volatilidad | Mediana −0,011 (peor). Las 3 pruebas con p < 0,05 (WHEAT a h = 5, p = 0,0005; BRENT a h = 1 y h = 5) son en contra | 0,23 | No es bueno |
| (b) Las noticias y las sanciones aportan con la tendencia ya incluida | B1 + tendencia + variables de M3, frente a B1 + tendencia | MSE del retorno | Mediana +0,14 % (peor); rango −2,9 % a +1,0 % | 1,0 | No es bueno |
| (b) Igual | V1 + tendencia + variables de M3, frente a V1 + tendencia | QLIKE de la volatilidad | Mediana −0,019 (peor); una prueba a favor (WHEAT a h = 5, p = 0,017) y una en contra (BRENT a h = 1) | 1,0 | No es bueno |

Los modelos base no eran demasiado débiles: añadir la tendencia no los
mejora, y en volatilidad los empeora. Con la tendencia como control, las
noticias y las sanciones siguen sin aportar.

## Resumen

| Iteración | Idea | Pruebas | p < 0,05 sin corregir (a favor / en contra) | p ajustado mínimo (Holm acumulado) | Veredicto |
|---|---|---|---|---|---|
| 1 | Volatilidad (HAR) | 216 | 5 / 10 | 0,32 | No es bueno |
| 2 | *Event study* dirigido | 54 | 0 / 0 | 1,0 | No es bueno |
| 3 | Sanciones severas emparejadas | 28 | 4 / 0 | 1,0 | No es bueno |
| 4 | Sorpresa del tono por tema | 28 | 0 / 2 | 1,0 | No es bueno |
| 5 | Índice GPR | 56 | 2 / 4 | 1,0 | No es bueno |
| 6 | Tendencia de mediano plazo | 56 | 1 / 5 | 0,23 | No es bueno |
| **Total** | | **438** | **12 / 21** | **0,23** | |

Con 438 pruebas, si no hubiera ningún efecto, se esperarían unas 22 con
p < 0,05 por azar. Se observaron 33, y casi dos tercios en contra del
candidato: añadir variables suele costar más de lo que aporta.

No se corrió la prueba de fuga con permutación porque ninguna celda pasó el
umbral de Holm. Los tests offline comprueban que el método detecta una señal
plantada y que esa señal desaparece al permutar
(`tests/test_iterations.py`, `tests/test_followups.py`).

## Conclusión

Ninguna de las cuatro ideas consigue que las noticias GDELT o las sanciones
mejoren de forma robusta el pronóstico de retornos ni de volatilidad de estos
siete activos frente a su propio modelo de solo precios. Tampoco hay una
reacción de precio robusta a las sanciones severas o vinculadas al sector, ni
controlando por el riesgo geopolítico general ni por la tendencia de mediano
plazo de los precios.

El nulo es consistente entre objetivos (retorno y volatilidad), entre
especificaciones y entre formas de medir las sanciones y las noticias. Es un
resultado negativo bien documentado: con estos datos, la información pública
sobre sanciones y noticias parece incorporarse a los precios sin dejar
predictibilidad explotable a 1–5 sesiones.

La única pista para el futuro es exploratoria: las sanciones severas de
defensa y la volatilidad a 5 sesiones de RTX, RHM y NOC (iteración 3). Solo se
podría confirmar con datos nuevos, por ejemplo el *hold-out* de 63 días, que no
se ha tocado y que se usaría una sola vez y solo si lo pides.

## Análisis de reacción (DL-023, después del ciclo)

Esta pregunta es distinta a las de las iteraciones. No pregunta si las
sanciones ayudan a *pronosticar*. Pregunta si algo *reacciona* el día de la
publicación y los días siguientes. Se usan las etiquetas de sector revisadas
(DL-022) y no se toca el *hold-out*. Son 22 pruebas pre-registradas, con
Holm entre ellas.

| Análisis | Hipótesis | Medida | Resultado principal | p ajustado mínimo | Veredicto |
|---|---|---|---|---|---|
| 1. Volatilidad anómala | Sube la varianza tras sanciones severas o vinculadas | log-varianza del residuo frente a un HAR estimado antes del evento | 8 de 10 estimaciones positivas. La mayor (+0,50, commodities severas [0,1]) viene de feb–mar 2022 | 0,93 | No funciona |
| 2. Reacción en noticias | Sube la cobertura del tema; cae el tono | proporción del tema en GDELT y tono, frente a los días −30…−6 | Noticias sobre sanciones: +3,0 pp sobre un nivel normal de 9,6 % en [0,1] | **0,001** | Funciona (es un control de que los datos ven las sanciones) |
| 3. Movimientos extremos | Más días fuera de la banda del 95 % del HAR | tasa de excedencias, días de evento frente al resto | 4,9 %–8,8 % frente a 4,8 %–7,1 %, sin diferencia | 1,0 | No funciona |

En la familia acumulada de 460 pruebas (438 + 22), solo la prueba de noticias
sobre sanciones sigue siendo significativa (p = 0,021).

Un placebo en fechas al azar (descriptivo, hecho después) muestra que en
defensa la medida de volatilidad ya sale en +0,12/+0,15 sin evento. Las
estimaciones de defensa (+0,11 a +0,32) son compatibles con ese nivel.

En resumen, las sanciones se ven en las noticias el mismo día, pero no
mueven de forma detectable la volatilidad, el tono ni los movimientos
extremos de estos siete activos. Gráfica:
`reports/figures/current/07_reactions.png`.

## Reproducir

```bash
python scripts/run_followups.py              # iteraciones 1 y 2
python scripts/download_gpr.py               # índice GPR a data/bronze/gpr/ (red)
python scripts/run_iterations.py --iteration 3
python scripts/run_iterations.py --iteration 4
python scripts/run_iterations.py --iteration 5
python scripts/run_iterations.py --iteration 6
python scripts/run_reactions.py               # análisis de reacción (DL-023)
```

Cada iteración tarda unos 2–4 minutos. Las pruebas de cada iteración están en
`results/iterations/itNN_tests.csv`, y la familia acumulada con Holm en
`results/iterations/cumulative_tests.csv`.
