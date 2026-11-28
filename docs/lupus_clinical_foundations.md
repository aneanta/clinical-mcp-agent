# Fundamentos clínicos para la detección de indicios de LES

## 1. Objetivo del sistema

El objetivo es identificar posibles indicios de lupus eritematoso sistémico (LES) antes de que exista un diagnóstico registrado, combinando síntomas actuales, antecedentes y resultados clínicos históricos a lo largo del tiempo.

El sistema será una herramienta de apoyo a la decisión clínica. No realizará diagnósticos definitivos, no sustituirá el juicio clínico ni reemplazará la valoración de un profesional sanitario. Sus resultados deberán presentarse como información revisable y explicable.

## 2. Distinción entre sospecha, clasificación y diagnóstico

El sistema deberá mantener separados estos conceptos:

- **Sospecha clínica:** señal de apoyo que indica que las evidencias disponibles podrían justificar una valoración clínica adicional. No equivale a una enfermedad confirmada.
- **Clasificación:** aplicación de criterios diseñados para identificar grupos de pacientes homogéneos, especialmente para investigación. Los criterios EULAR/ACR 2019 son criterios de clasificación de LES; no constituyen por sí mismos un algoritmo diagnóstico ni sustituyen el juicio clínico.
- **Diagnóstico:** conclusión clínica establecida por profesionales sanitarios a partir de la valoración integral del paciente. En el sistema, un diagnóstico previamente registrado deberá distinguirse de una sospecha generada por el análisis.

El resultado del evaluador EULAR/ACR deberá describirse como evaluación de criterios de clasificación, no como confirmación o descarte diagnóstico.

## 3. Arquitectura conceptual

Se mantendrá el asistente clínico actual y, posteriormente, se podrá incorporar un flujo complementario dedicado a la detección de indicios de LES. Esta propuesta documental no modifica ni implementa la arquitectura existente.

Se contemplan dos mecanismos independientes:

1. **Detector experimental de sospecha clínica:** organiza evidencias longitudinales y propone si los hallazgos podrían justificar revisión clínica.
2. **Evaluador determinista de los criterios EULAR/ACR 2019:** evalúa por separado la información disponible frente a esos criterios de clasificación.

Ambos mecanismos deberán basarse en evidencias trazables. Las evidencias utilizadas deberán poder consultarse en el **Evidence Registry** y referenciarse mediante `evidence_refs`. La separación permite que una sospecha experimental no se confunda con el resultado de una clasificación.

## 4. Dominios clínicos

Las evidencias clínicas se organizarán, como mínimo, en los siguientes dominios:

- Constitucional.
- Hematológico.
- Neuropsiquiátrico.
- Mucocutáneo.
- Seroso.
- Musculoesquelético.
- Renal.

La asignación a un dominio organiza la evidencia; por sí sola no determina la presencia de LES.

## 5. Dominios inmunológicos

Se contemplarán estos dominios inmunológicos:

- Anticuerpos antifosfolípidos.
- Proteínas del complemento.
- Anticuerpos específicos de LES.

Los anticuerpos ANA se tratarán también como criterio de entrada del sistema de clasificación EULAR/ACR. Su resultado deberá conservarse como evidencia clínica trazable, pero un ANA positivo aislado no será suficiente para establecer un diagnóstico ni para generar por sí solo una alerta específica de LES.

## 6. Estados de las evidencias

Cada evidencia podrá representarse con uno de estos estados:

- `PRESENT`: existe evidencia registrada que respalda la presencia del hallazgo.
- `ABSENT`: existe una evaluación explícita y documentada que respalda su ausencia.
- `UNKNOWN`: no hay información suficiente o no se ha localizado información sobre el hallazgo.
- `INDETERMINATE`: la evidencia disponible es ambigua, incompleta o contradictoria y no permite asignar otro estado con fiabilidad.
- `ALTERNATIVE_CAUSE`: existe evidencia de que el hallazgo puede explicarse por una causa alternativa.

**La ausencia de un registro no podrá interpretarse como ausencia de una manifestación clínica.** La falta de datos debe distinguirse de una evaluación clínica explícitamente negativa.

## 7. Estados preliminares del detector

Se proponen los siguientes estados informáticos para resumir la salida del detector:

- `NO_RELEVANT_FINDINGS`: no se han identificado hallazgos relevantes para esta evaluación en la información disponible.
- `INSUFFICIENT_INFORMATION`: faltan datos o su calidad no permite una evaluación útil.
- `CLINICAL_SUSPICION`: el conjunto de evidencias merece consideración o revisión clínica adicional.
- `PREVIOUSLY_DIAGNOSED`: existe un diagnóstico de LES previamente registrado en el historial.

Estos estados son **categorías informáticas propuestas**, no categorías diagnósticas oficiales. En particular, `NO_RELEVANT_FINDINGS` no significa que se haya descartado LES.

## 8. Principios del sistema de alertas

El diseño futuro de las alertas deberá respetar estos principios:

- No generar alertas específicas de LES únicamente por síntomas inespecíficos.
- No considerar un ANA positivo aislado como diagnóstico ni como alerta suficiente.
- Analizar manifestaciones relevantes en distintos dominios y su evolución temporal.
- Interpretar las evidencias inmunológicas junto con el contexto clínico.
- Considerar posibles explicaciones alternativas de los hallazgos.
- Identificar información pendiente o insuficiente para la evaluación.
- Diferenciar sospechas nuevas de diagnósticos registrados previamente.
- Mantener la trazabilidad mediante el Evidence Registry y `evidence_refs`.
- No generar porcentajes de probabilidad sin un modelo validado.

**Las reglas de alerta descritas son propuestas experimentales pendientes de definición y validación clínica.** Este documento no establece umbrales, reglas de puntuación ni probabilidades.

## 9. Situación de los datos sintéticos

La instalación local de Synthea dispone de un módulo `lupus.json`. El módulo registra la condición de lupus antes de generar los síntomas y no proporciona pruebas inmunológicas específicas ni una trayectoria prediagnóstica adecuada para estudiar la detección temprana de LES.

Por este motivo, se contempla como trabajo posterior crear historiales FHIR sintéticos complementarios que permitan estudiar trayectorias longitudinales con indicios anteriores al diagnóstico. Esta posibilidad no implica generar ni modificar datos en el alcance de este documento.

## 10. Bibliografía de referencia

- Aringer et al. (2019). *2019 EULAR/ACR Classification Criteria for Systemic Lupus Erythematosus*. [https://pmc.ncbi.nlm.nih.gov/articles/PMC6827566/](https://pmc.ncbi.nlm.nih.gov/articles/PMC6827566/)
- British Society for Rheumatology (2026). *Guía clínica de lupus eritematoso sistémico*. [https://doi.org/10.1093/rheumatology/keag223](https://doi.org/10.1093/rheumatology/keag223)
- American Family Physician (2023). *Systemic Lupus Erythematosus: Diagnosis and Treatment*. [https://www.aafp.org/afp/2023/0400/systemic-lupus-erythematosus](https://www.aafp.org/afp/2023/0400/systemic-lupus-erythematosus)
