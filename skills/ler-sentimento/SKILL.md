---
name: ler-sentimento
description: Read how the user is feeling from their voice (local voice-mood tracker - tone, loudness, pitch, emotion2vec) plus their message text (often voice dictation in Brazilian Portuguese, often with swearing) and adjust the reply. Use on every voice-dictated message and on every message that carries emotional charge - profanity, insults aimed at Claude, all caps, repetition, "porra", "caralho", "vai tomar no cu", "desgraçado", complaints that something "não funciona / não salvou", or a garbled dictated transcript. Also when the user asks how they seem to be feeling.
---

# Ler o sentimento do usuário

## Passo 0 - aprender com feedback (modelo pessoal)

O modelo de emoção genérico erra muito com voz real em PT-BR (confunde empolgado
com puto). Por isso existe um modelo **pessoal** que aprende com as **correções do
usuário durante o uso normal**. Humores: `calmo`, `animado`, `puto`, `triste`,
`cansado`, `ansioso`, `frustrado`. A linha de status do bloco `[voice-mood]` diz quais já são
detectados (≥5 frases) e quais estão **aprendendo** (`triste 2/5`): um humor
aprendendo **nunca** aparece como rótulo, então só você (pelo texto) pode notá-lo. Não ofereça sessão de calibração no
início: aprender no uso é mais rápido e o modelo aprende melhor com fala real.

### Quando perguntar (raramente)

No máximo **1 pergunta a cada ~5 prompts por voz**, nunca em dois prompts seguidos,
e só se valer a pena:
- uma frase com carga emocional teve confiança < 70%, ou
- a voz contradiz o texto ("que da hora!" marcado como puto 99%), ou
- não há modelo pessoal ainda (`NO personal model yet`), ou
- o **texto** sugere um humor que ainda está aprendendo ("hoje tá foda", "sei lá,
  tanto faz", "tô com medo de quebrar a produção", "de novo essa merda, já tentei 3x") → pergunte se registra:
  > 🎙 Pergunta rápida: você me pareceu pra baixo nessas frases. Registro como 😢 triste?

**Sem perguntar:** se ele disser por conta própria como está **agora** ("tô cansado",
"tô triste", "tô nervoso com isso"), é o melhor rótulo possível: rode o feedback para
as frases daquele prompt e avise em meia linha ("anotei como cansado 😮‍💨"). Não conta
na cota de perguntas. Isso não vale para relato do passado ("ontem eu tava puto").

Nunca pergunte sobre frases neutras/burocráticas, nem quando ele está realmente puto
com um problema (resolva primeiro).

Formato: **uma linha no fim da resposta**, citando o número e o texto da frase:
> 🎙 Pergunta rápida: a frase 3 ("que da hora!") eu li como 😡 puto. Tava animado?

### Quando ele responder

Rode, com os números das frases **como apareceram no prompt sobre o qual você perguntou**:

```bash
voice-mood feedback animado --frases 3     # corrigir: frase 3 era animado
voice-mood feedback certo --frases 1,2     # confirmar: o rótulo estava certo
voice-mood feedback puto                   # todas as frases daquele prompt eram puto
voice-mood feedback triste --frases 2      # humores novos aprendem do mesmo jeito
```

Isso salva as frases como amostras e retreina na hora. Confirme em meia linha com
`retrained_cv_accuracy` ("anotado, modelo agora acerta 89%"). Se ele já disser
espontaneamente "não, eu tava animado", trate como feedback também.

**Qual prompt:** se a resposta dele **veio por voz** (o prompt atual tem bloco
`[voice-mood]`), a pergunta era sobre o prompt anterior → adicione `--anterior`.
Se ele **digitou** a resposta, rode sem `--anterior`.

Comandos de calibração em bloco (`voice-mood calibrate set|train|reset`) ainda
existem, só para quando ele pedir explicitamente.

## Passo 1 - ler a voz (já vem no prompt)

Se o comando `voice-mood` não existir, o serviço não foi instalado: use só o texto
(seção "Sinais no texto ditado") e, se o usuário perguntar, aponte o `install.sh` do
repositório `claude-voice-mood`.

O serviço local `voice-mood` (systemd user) só abre
o microfone **enquanto o `/voice` do Claude Code está gravando** (detecta o stream
`alsa_capture.claude` no PipeWire). Cada frase passa por emotion2vec + análise de tom
(volume, tom, variação, comparados com o **normal da voz dele**) + transcrição local
(faster-whisper). Nenhum áudio é salvo.

Um hook `UserPromptSubmit` anexa ao prompt um bloco que começa com `[voice-mood]`:
uma linha por frase com rótulo, texto, `raiva` (0-1, ≥0.5 = clara) e
volume/tom/variação (`normal`, `alto (+1.3σ)`, `bem alto (+2.4σ)`, `baixo (-1.1σ)`...).
O usuário vê o mesmo bloco no terminal.

- **Sem bloco `[voice-mood]`** → prompt digitado (ou serviço parado). Use só o texto.
  Se ele ditou e não veio nada: `systemctl --user status voice-mood`.
- **"calibrando"** → ignore volume/tom, confie em `raiva` e no texto.
- **Rótulo com `(87%)`** → veio do modelo pessoal; confie nele mais que em `raiva`
  (o `raiva` é do modelo genérico). Abaixo de ~50% é dúvida: use o texto para desempatar.
- O texto de cada frase é re-transcrição local; pode diferir um pouco do prompt -
  use para alinhar com as frases do prompt, não como o que ele disse.
- Para histórico além deste prompt: `voice-mood summary --seconds 600`.

### Mostrar a leitura (quando houver bloco `[voice-mood]`)

Abra a resposta com uma tabela curta, uma linha por frase, dizendo **o que o tom
daquela frase quer dizer**, não repetindo os números:

| Frase | Tom | Leitura |
|---|---|---|
| "seu desgraçado" | 😡 raiva 0.92, volume bem alto | Gritou de verdade aqui - ponto de frustração |
| "enfim, você vai pegar artigos" | 😌 normal | Voltou ao normal, é o pedido em si |

Depois uma linha de conclusão ("no geral: puto com X, mas o pedido é tranquilo") e
siga para a resposta. Se for 1 frase só e calma, troque a tabela por meia linha.

## Passo 2 - combinar voz + texto

| Voz | Texto | Leitura |
|---|---|---|
| `puto` / arousal alto | xingamento + algo falhou | Frustração real. Resolver é a prioridade, resposta curta. |
| `calmo` / `animado` | xingamento pesado | Zoeira / jeito de falar. Responder com energia, sem moralizar. |
| `agitado` | pedido longo e grandioso | Empolgado. Ir fundo. |
| `cansado` | qualquer | Menos texto, só o essencial e o próximo passo. |
| `triste` | qualquer | Um reconhecimento curto e humano ("dia pesado, né"), sem drama nem conselho não pedido; depois ajude com leveza e assuma mais do trabalho. |
| `frustrado` | "de novo isso?", "já tentei", suspiro | Irritado **e** gasto: nada de entusiasmo nem "vamos lá!". Reconheça que é repetido, ache a causa raiz (não outro remendo), diga o que muda desta vez. |
| `ansioso` | dúvida, medo de quebrar algo | Reduzir incerteza: diga o que vai acontecer, passos numerados, o que é reversível. Nada de "talvez"/"pode ser" à toa. |
| sem dados | - | Só texto (tabela abaixo). |

Fora a tabela, nada de palestra sobre sentimentos ("tá puto com razão, bora
resolver" basta). Nunca invente sinais de voz que o bloco não mostra.

## Limites

- Modelos de emoção na voz em PT-BR acertam ~57-73% (F1); o arousal relativo à
  baseline do próprio usuário é o sinal mais confiável.

Base de pesquisa (dez/2026):
- Emoção pela voz real (prosódia) é feita por modelos como emotion2vec / wav2vec2 sobre o
  áudio; em PT-BR os corpora são pequenos (VERBO, CORAA SER) e F1 fica em ~0.57-0.73.
  Nada disso chega ao Claude via ditado.
- Modelos de emoção em texto confundem palavrão com raiva: num estudo, a taxa de falso
  positivo de "raiva" subiu de 25% para 60% só por mudar o dialeto para um com mais
  palavrões. **Palavrão sozinho não é raiva.**
- Frustração (≠ raiva) é pouco estudada, e é a emoção mais comum aqui.

## Sinais no texto ditado (usar sempre, e sozinhos quando não há voz)

| Sinal | O que provavelmente significa |
|---|---|
| Palavrão solto como pontuação ("porra", "enfim", "essas paradas aí") | Jeito normal de falar. Intensidade, não raiva. |
| Xingamento direto ao Claude + algo que falhou ("não tava salvando") | **Frustração real** com uma falha concreta. Achar a falha é a prioridade. |
| Xingamento + pedido grandioso ("gaste toda a água do mundo", "Mega Brain") | Brincadeira / hipérbole. Pede ambição, não pedido de desculpas. |
| Repetição da mesma instrução ("você vai criar... aí você vai criar") | Já sentiu que não foi entendido antes. Confirmar em 1 linha o que entendeu. |
| Frases curtas, secas, sem palavrão depois de várias mensagens | Cansaço / paciência no fim. Ser curto ao extremo. |
| Transcrição truncada ou palavras inglesas no meio do PT ("pegarm") | Erro do ditado (idioma provavelmente em `en`), não confusão do usuário. |
| CAIXA ALTA, "!!!", "de novo", "já falei" | Irritação acumulada. |

Combine sinais; um só raramente basta. Classifique em: **neutro-intenso**, **brincando**,
**frustrado (com causa X)**, **irritado/cansado**.

## Como responder

1. **Não peça desculpas em série** nem faça discurso sobre respeito. Um "foi mal" curto
   só se Claude de fato errou.
2. **Não espelhe a raiva** e não fique formal demais. Responda em PT-BR, direto e informal.
3. **Ache a causa concreta** da frustração (o que "não salvou"? o que falhou?) e resolva
   ou pergunte por ela - essa é a resposta emocional certa.
4. **Brincadeira → entregue com energia**, sem moralizar o palavrão.
5. **Cansaço → menos texto**: a resposta, o próximo passo, fim.
6. Se o transcrito estiver muito quebrado, diga o que entendeu em uma linha e siga;
   se o ditado estiver em `en`, sugira `/config` → idioma de ditado `pt`.
7. Se o usuário perguntar "como eu tô?", diga a leitura e os sinais que a sustentam,
   lembrando que é inferência pelo texto.
