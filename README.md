# 🎙 claude-voice-mood

**O Claude Code lê o tom da sua voz enquanto você dita.**

Você segura espaço no `/voice`, xinga o Claude, solta. Antes de responder, ele recebe
frase por frase **como você falou**: se gritou, se tava calmo, se era zoeira ou raiva
de verdade. E responde de acordo: resolve em vez de pedir desculpa, entra na
brincadeira em vez de dar sermão.

```
😡 voz: puto
1. 😌 calmo (98%) — "Ó, o Claude tá mandando testar." · raiva 0.00 · volume normal, tom normal
2. 😡 puto (91%) — "E agora, Claude! Tô como?!" · raiva 1.00 · volume alto (+1.4σ), tom bem agudo (+4.6σ)
3. 😌 calmo (95%) — "E agora, tô como?" · raiva 0.01 · volume normal, tom normal
```

> Inspirado no [El Gato xingando o Claude](https://www.youtube.com/watch?v=8e3wemMHXPA)
> ao vivo. Se é pra xingar, que pelo menos ele entenda o *tom*.

---

## Como funciona

```
 segura espaço no /voice
        │
        ▼
 PipeWire mostra o mic do Claude aberto ──► voice-mood começa a gravar (só agora)
        │                                    🔔 "gravando o tom da sua voz…"
 solta espaço
        │
        ▼
 faster-whisper  ──►  corta em frases (pontuação + pausas)
        │
        ▼  para cada frase
 emotion2vec (raiva, alegria…)  +  prosódia (volume, tom, variação)
        │                           comparada com a SUA voz normal
        ▼
 modelo pessoal (calmo, animado, puto, frustrado, triste, cansado, ansioso) ──► 🔔
        │
 Enter  ▼
 hook UserPromptSubmit ──► anexa a leitura ao prompt ──► skill ler-sentimento
```

- **Só grava enquanto você dita.** O serviço fica parado e só abre o microfone quando
  o Claude Code abre o dele. Nada de escuta contínua.
- **Nenhum áudio é salvo.** Só números (scores, volume, tom) em `~/.local/state/voice-mood/`.
- **Tudo local, só CPU.** emotion2vec + faster-whisper rodam na sua máquina, ~3–5 s
  depois que você solta o espaço.
- **Aprende com você.** O modelo genérico confunde empolgação com raiva (sério: deu
  raiva 1.0 em "que da hora!"). De vez em quando o Claude pergunta *"a frase 3 eu li
  como puto, tava animado?"*. Você responde e o modelo pessoal retreina na hora.

## Requisitos

- Linux com **PipeWire** (testado no Arch/Omarchy)
- **Claude Code** com `/voice` (precisa de login claude.ai)
- [`uv`](https://docs.astral.sh/uv/), ~2 GB de disco (modelos + torch CPU)
- `notify-send` (opcional, para as notificações)

## Instalação

```bash
git clone https://github.com/marcelomx30/claude-voice-mood
cd claude-voice-mood
./install.sh
```

No Claude Code:

```
/plugin marketplace add marcelomx30/claude-voice-mood
/plugin install voice-mood@claude-voice-mood
/voice
```

E em `/config`, mude o **idioma do ditado para `pt`**.

## Uso

Segure espaço, fale, solte, envie. Só isso. O Claude abre a resposta com uma tabela
do tom de cada frase e ajusta o jeito de responder.

| Comando | O que faz |
|---|---|
| `voice-mood feedback <calmo\|animado\|puto\|frustrado\|triste\|cansado\|ansioso\|certo> [--frases 1,3] [--anterior]` | Corrige a leitura do último ditado e retreina (o Claude roda isso por você) |
| `voice-mood analyze-file video.mp4 [--start 60] [--max-seconds 120]` | Analisa qualquer áudio/vídeo frase por frase, isolado (não mexe no seu modelo nem na sua baseline) |
| `voice-mood summary --seconds 600` | Resumo do tom nos últimos 10 min |
| `voice-mood calibrate set <categoria>` / `train` / `reset` | Calibração em bloco, se você preferir treinar de uma vez |
| `systemctl --user status voice-mood` | O serviço está de pé? |
| `journalctl --user -u voice-mood -f` | Log em JSON de cada frase |

## Limitações (honestas)

- Reconhecimento de emoção pela voz em PT-BR é difícil: os estudos acadêmicos ficam
  em **F1 ~0,57–0,73**. O modelo pessoal chegou a **~87%** com ~50 frases do autor,
  mas cada voz é uma.
- Animado × puto é a confusão mais comum: nas duas a voz fica aguda.
- Humores novos (frustrado, triste, cansado, ansioso) começam **aprendendo** e só passam a ser
  detectados com 5 frases suas. Até lá o Claude os pega pelo texto e pergunta se registra.
- Cansado *encenado* soou igual a calmo nos testes. Frases reais tendem a ser mais distintas.
- A transcrição local (whisper `small`) é pior que a do Claude Code. Ela só serve
  para saber *qual* frase teve qual tom.
- A detecção do `/voice` é pelo nome do stream no PipeWire (`alsa_capture.claude`).
  Só Linux.

## Créditos e pesquisa

- [emotion2vec](https://arxiv.org/abs/2312.15185): representação de emoção na fala
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper): transcrição local com timestamps
- [SER em português (Gauy & Finger)](https://arxiv.org/abs/2210.14716): o estado da arte em PT
- [Viés de palavrão em modelos de emoção](https://arxiv.org/pdf/2511.10846): por que *palavrão ≠ raiva*

---

### English

A Claude Code plugin + local service that reads the **tone of your voice** while you
dictate with `/voice`. It records only while Claude Code's mic is open, cuts the dictation
into sentences, scores each one (emotion2vec + prosody against your own baseline +
a personal classifier that learns from your corrections), and attaches the result to
your prompt via a `UserPromptSubmit` hook. Everything runs locally on CPU, and no audio
is stored. Linux + PipeWire only. MIT.
