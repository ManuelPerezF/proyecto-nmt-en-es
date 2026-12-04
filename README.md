# Traducción automática EN → ES

Proyecto Final de Procesamiento de Lenguaje Natural (TC3009C). Compara cuatro modelos de traducción inglés → español, entrenados con el corpus Tatoeba (`data/spa.txt`):

- **A**: BiLSTM con atención (desde cero)
- **B**: Transformer compacto (desde cero)
- **C**: Transformer base (desde cero)
- **D**: fine-tuning de `Helsinki-NLP/opus-mt-en-es`

Partición: `Train: 29130 | Val: 3641 | Test: 3642` — `SHA-256 Test Audit ID: dbac04ac5648`

## Cómo correrlo

Ejecuta los notebooks de `notebooks/` en orden:

1. `00_datos_y_auditoria`: datos, partición y hash
2. `01` a `04`: entrenamiento de los modelos A, B, C y D
3. `05_evaluacion_test`: evaluación en test, mapas de atención y ejemplos

## Resultados en test

| | A | B | C | D |
|---|---|---|---|---|
| BLEU global | 30.4 | 34.5 | 36.1 | 57.6 |
| BLEU oraciones medias (8–18 palabras) | 30.6 | 34.8 | 36.5 | 57.5 |
| BLEU oraciones largas (>18 palabras) | 16.7 | 19.3 | 17.4 | 58.7 |

- B supera a A con 4 veces menos parámetros.
- C apenas mejora a B y es el que más sobreajusta.
- D, el modelo preentrenado, es el mejor por mucho, también en oraciones largas.
