# Guía de grabación

Grabas tu voz una sola vez. Todos los modelos usan esas grabaciones, así que **la calidad y la
consistencia importan más que la cantidad**. Graba los grupos **A, B, C y D en una sola sesión**, con el
mismo micrófono, en la misma posición y con el mismo volumen. Cuenta con unos 25–35 minutos. El grupo E
(entrenamiento) se graba más adelante, antes de la Fase 2.

Las grabaciones se guardan en tu carpeta privada (`cvt.local.yaml` → `data_dir`, por ejemplo
`F:\cvt\data\recordings\`). **Nunca entran en el repositorio.**

## Antes de empezar

- **Micrófono:** `cvt record` usa automáticamente la entrada **WASAPI** de tu micrófono predeterminado,
  a 48 kHz. Para ver los micrófonos, corre `cvt record --list-devices`. Para elegir otro, usa
  `--device <número>`.
- **Quita los "arreglos" de Windows:** en Configuración → Sistema → Sonido → tu micrófono → Propiedades,
  apaga **Mejoras de audio** y **Voice Clarity**, y cualquier supresión de ruido (AMD, Realtek). Cambian
  tu voz antes de grabarla.
- **Posición:** de 15 a 20 cm de la boca, un poco de lado para que la "p" y la "b" no golpeen el
  micrófono. No la cambies entre grupos.
- **Volumen:** que tu voz normal llegue a un pico de entre −12 y −6 dBFS. La herramienta te muestra el
  pico de cada toma y te avisa si está muy alto o muy bajo.
- **Habitación:** apaga abanicos y aire acondicionado, y cierra las ventanas. Al empezar cada grupo, la
  herramienta graba 5 s de silencio para medir el ruido de fondo.

## Cómo hablar

- **Habla como hablas normalmente.** No pongas "voz de locutor" ni pronuncies todas las "s" si no lo
  haces en la vida diaria. El benchmark mide si los modelos copian **tu** acento dominicano. Si lees
  "neutro", estás quitando justo lo que queremos medir.
- Las frases están escritas con ortografía normal ("los mismos", "cansados"). **Léelas como tú las
  dirías.**
- Si te equivocas, repite la toma (`r`). No hace falta que sea perfecta, solo natural y clara.

## Los grupos

| Grupo | Qué es | Para qué sirve |
| --- | --- | --- |
| **A** | 4 textos de unos 6, 10, 20 y 60 segundos | La voz de referencia que reciben los modelos (cada uno usa el más largo que acepte) |
| **B** | 10 frases | Control: nunca se le dan a ningún modelo. Sirven para medir el timbre |
| **C** | Las 28 frases de prueba | Tu versión real de cada frase que dicen los modelos |
| **D** | 3 preguntas para **contestar** libremente (no leerlas en voz alta), alrededor de 1 minuto cada una | Habla espontánea, para la Fase 1.5 |
| **E** | Unas 600 frases (unos 60 min) | Entrenamiento de la Fase 2. **Se graba después** |

## Comandos

```powershell
uv run --project harness cvt record --status          # qué falta por grabar
uv run --project harness cvt record --set A           # graba el grupo A
uv run --project harness cvt record --set B
uv run --project harness cvt record --set C
uv run --project harness cvt record --set D
uv run --project harness cvt record --set C --redo S07   # repite una toma concreta
uv run --project harness cvt record --set D --redo-all   # repite todo el grupo, con el silencio inicial
```

En cada toma:
1. Lee el texto en pantalla.
2. Presiona **Enter** para empezar, habla, y presiona **Enter** otra vez para parar.
3. Elige **k** para guardar, **r** para repetir o **p** para escucharla.

Cada toma se guarda al momento. Puedes parar con **q** o con Ctrl+C y seguir otro día con el mismo
comando, porque continúa donde lo dejaste. Aun así, intenta grabar A–D el mismo día: si cambian la voz,
la habitación o el micrófono, la comparación se vuelve menos justa.

## Revisar las frases antes de grabar

Las frases están en [`eval/sentences/es-DO_v1.tsv`](../eval/sentences/es-DO_v1.tsv) y los textos en
[`eval/prompts/`](../eval/prompts/). **Revísalas antes de grabar el grupo C.** Si alguna palabra no la
usarías nunca, o suena forzada, cámbiala ahora. Después de grabar, cualquier cambio en las frases crea
una nueva versión del benchmark, y hay que volver a correr todos los modelos.
