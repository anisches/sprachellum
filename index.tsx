import React, { useState, useEffect, useRef } from 'react';
import { render, Box, Text, useInput, useApp } from 'ink';
import WebSocket from 'ws';
import { spawn, ChildProcessWithoutNullStreams } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';
import * as os from 'os';

// ==========================================
// SHELL ENVIRONMENT CONFIGURATION
// ==========================================
const PROVIDER_NAME = process.env.LLM_PROVIDER_NAME || 'Custom LLM';
const BASE_URL = process.env.UNSLOTH_BASE_URL || 'http://localhost:8000/v1';
const API_KEY = process.env.UNSLOTH_API_KEY || '';
const MODEL_NAME = process.env.LLM_MODEL || 'unsloth-local';

// STT & TTS Overrides
const STT_BASE_URL = process.env.STT_BASE_URL || BASE_URL;
const STT_API_KEY = process.env.STT_API_KEY || API_KEY;
const STT_MODEL = process.env.STT_MODEL || 'whisper-1';

// TTS configuration (defaults to native macOS 'say' command, highly responsive and free)
const TTS_PROVIDER = (process.env.TTS_PROVIDER || 'say').toLowerCase(); 

// Audio settings
const INPUT_SAMPLE_RATE = 16000;

interface ChatMessage {
  sender: string;
  text: string;
  isStreaming?: boolean;
}

function App() {
  const { exit } = useApp();

  // App States
  const [messages, setMessages] = useState<ChatMessage[]>([
    { sender: 'System', text: `Welcome to Sprachellum: Generic Voice CLI connected to [${PROVIDER_NAME}]!` },
    { sender: 'System', text: `Target Endpoint: ${BASE_URL} | Model: ${MODEL_NAME}` },
    { sender: 'System', text: 'Commands: /exit to quit. Simply speak to chat, or type text below.' }
  ]);
  const [inputVal, setInputVal] = useState('');
  const [statusText, setStatusText] = useState('Initializing audio...');
  const [rmsVolume, setRmsVolume] = useState(0);
  const [hasFFmpeg, setHasFFmpeg] = useState(false);

  // References to handle persistent streams
  const recordProcessRef = useRef<ChildProcessWithoutNullStreams | null>(null);
  const speakProcessRef = useRef<any | null>(null);
  const audioBufferRef = useRef<Buffer>(Buffer.alloc(0));
  const isSpeakingRef = useRef(false);
  const silenceTimerRef = useRef<NodeJS.Timeout | null>(null);
  const appStateRef = useRef<{ isProcessing: boolean }>({ isProcessing: false });

  // Detect FFmpeg presence
  useEffect(() => {
    async function checkFFmpeg() {
      const ffmpegExists = await new Promise<boolean>((resolve) => {
        const process = spawn('ffmpeg', ['-version']);
        process.on('error', () => resolve(false));
        process.on('close', (code) => resolve(code === 0));
      });
      setHasFFmpeg(ffmpegExists);

      if (!ffmpegExists) {
        setStatusText('⚠️ Missing FFmpeg!');
        addSystemMessage('❌ FFmpeg not found. Voice recording disabled. You can still type prompts.');
      } else {
        setStatusText('Listening (RMS Auto-VAD)...');
        startVoiceCapture();
      }
    }
    checkFFmpeg();

    return () => {
      cleanupAudio();
    };
  }, []);

  // Keyboard and command listeners
  useInput((input, key) => {
    if (key.return) {
      const trimmed = inputVal.trim();
      setInputVal('');
      if (!trimmed) return;

      if (trimmed.startsWith('/')) {
        handleCommand(trimmed);
      } else {
        handleUserTextSubmit(trimmed);
      }
    } else if (key.backspace) {
      setInputVal((prev) => prev.slice(0, -1));
    } else if (key.escape) {
      cleanupAndExit();
    } else if (input) {
      setInputVal((prev) => prev + input);
    }
  });

  function addSystemMessage(text: string) {
    setMessages((prev) => [...prev, { sender: 'System', text }]);
  }

  function cleanupAudio() {
    if (recordProcessRef.current) {
      recordProcessRef.current.kill('SIGKILL');
      recordProcessRef.current = null;
    }
    stopTTS();
  }

  function cleanupAndExit() {
    cleanupAudio();
    exit();
    process.exit(0);
  }

  function handleCommand(cmdString: string) {
    const cmd = cmdString.split(' ')[0].toLowerCase();
    if (cmd === '/exit' || cmd === '/quit') {
      cleanupAndExit();
    } else {
      addSystemMessage(`❌ Unknown command: ${cmd}`);
    }
  }

  // ==========================================
  // VOICE LOOP & AUTO-VAD CAPTURE
  // ==========================================
  
  function startVoiceCapture() {
    if (recordProcessRef.current) return;

    audioBufferRef.current = Buffer.alloc(0);

    // Spawn FFmpeg to capture raw mono 16kHz PCM audio
    recordProcessRef.current = spawn('ffmpeg', [
      '-f', 'avfoundation',
      '-i', ':default',
      '-ar', INPUT_SAMPLE_RATE.toString(),
      '-ac', '1',
      '-f', 's16le',
      '-'
    ]);

    const SILENCE_THRESHOLD = 800; // RMS Volume Threshold for silence
    const SILENCE_DURATION_MS = 1500; // Wait 1.5s after silence to transcribe

    recordProcessRef.current.stdout.on('data', (chunk: Buffer) => {
      // If we are currently talking/waiting for LLM response, discard incoming audio chunks
      if (appStateRef.current.isProcessing) {
        return;
      }

      // Append audio chunk
      audioBufferRef.current = Buffer.concat([audioBufferRef.current, chunk]);

      // Calculate Root Mean Square (RMS) volume of this chunk
      const rms = calculateRMS(chunk);
      setRmsVolume(Math.round(rms));

      if (rms > SILENCE_THRESHOLD) {
        // User is actively speaking
        if (!isSpeakingRef.current) {
          isSpeakingRef.current = true;
          setStatusText('🎙️ Speaking...');
          stopTTS(); // Interrupt active AI speech if the user starts speaking!
        }
        
        // Reset the silence timer
        if (silenceTimerRef.current) {
          clearTimeout(silenceTimerRef.current);
          silenceTimerRef.current = null;
        }
      } else {
        // Silence detected
        if (isSpeakingRef.current && !silenceTimerRef.current) {
          silenceTimerRef.current = setTimeout(() => {
            // User finished speaking! Trigger transcription.
            triggerSpeechToText();
          }, SILENCE_DURATION_MS);
        }
      }
    });

    recordProcessRef.current.on('error', (err) => {
      addSystemMessage(`❌ FFmpeg error: ${err.message}`);
    });
  }

  function calculateRMS(pcmBuffer: Buffer): number {
    let sum = 0;
    for (let i = 0; i < pcmBuffer.length; i += 2) {
      if (i + 1 >= pcmBuffer.length) break;
      const sample = pcmBuffer.readInt16LE(i);
      sum += sample * sample;
    }
    const mean = sum / (pcmBuffer.length / 2);
    return Math.sqrt(mean);
  }

  // Helper to compile PCM buffer to a valid WAV file buffer
  function buildWavBuffer(pcmBuffer: Buffer, sampleRate: number): Buffer {
    const header = Buffer.alloc(44);
    header.write('RIFF', 0);
    header.writeInt32LE(36 + pcmBuffer.length, 4);
    header.write('WAVE', 8);
    header.write('fmt ', 12);
    header.writeInt32LE(16, 16); // Chunk size
    header.writeInt16LE(1, 20); // Mono PCM audio
    header.writeInt16LE(1, 22); // 1 channel
    header.writeInt32LE(sampleRate, 24);
    header.writeInt32LE(sampleRate * 2, 28); // Byte rate
    header.writeInt16LE(2, 32); // Block align
    header.writeInt16LE(16, 34); // Bits per sample
    header.write('data', 36);
    header.writeInt32LE(pcmBuffer.length, 40);
    return Buffer.concat([header, pcmBuffer]);
  }

  // Transcribe audio using Gemini's API as a robust, ultra-fast cloud fallback
  async function transcribeWithGemini(wavBuffer: Buffer, geminiKey: string): Promise<string> {
    const url = `https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key=${geminiKey}`;
    const response = await fetch(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({
        contents: {
          parts: [
            {
              inlineData: {
                mimeType: 'audio/wav',
                data: wavBuffer.toString('base64')
              }
            },
            {
              text: 'Transcribe the audio exactly. If there is no clear speech, return nothing. Output ONLY the raw transcription text, with no headers, explanations, or quotes.'
            }
          ]
        }
      })
    });

    if (!response.ok) {
      throw new Error(`Gemini STT status ${response.status}`);
    }

    const resJson: any = await response.json();
    const text = resJson.candidates?.[0]?.content?.parts?.[0]?.text || '';
    return text.trim();
  }

  // Transcribe voice recording via OpenAI-compatible Whisper STT endpoint
  async function triggerSpeechToText() {
    isSpeakingRef.current = false;
    silenceTimerRef.current = null;
    appStateRef.current.isProcessing = true;
    setStatusText('✍️ Transcribing audio...');

    const pcmData = audioBufferRef.current;
    audioBufferRef.current = Buffer.alloc(0); // clear buffer

    if (pcmData.length < INPUT_SAMPLE_RATE * 2 * 0.5) {
      // Discard clips shorter than 0.5s to prevent accidental background triggers
      appStateRef.current.isProcessing = false;
      setStatusText('Listening (RMS Auto-VAD)...');
      return;
    }

    try {
      const wavBuffer = buildWavBuffer(pcmData, INPUT_SAMPLE_RATE);
      
      // Save wav temporarily to upload
      const tempWavPath = path.join(os.tmpdir(), `sprachellum-${Date.now()}.wav`);
      fs.writeFileSync(tempWavPath, wavBuffer);

      const formData = new FormData();
      const blob = new Blob([wavBuffer], { type: 'audio/wav' });
      formData.append('file', blob, 'audio.wav');
      formData.append('model', STT_MODEL);

      const response = await fetch(`${STT_BASE_URL}/audio/transcriptions`, {
        method: 'POST',
        headers: {
          ...(STT_API_KEY ? { 'Authorization': `Bearer ${STT_API_KEY}` } : {})
        },
        body: formData
      });

      // Cleanup temp WAV file
      try { fs.unlinkSync(tempWavPath); } catch {}

      if (!response.ok) {
        throw new Error(`STT failed with status ${response.status}`);
      }

      const resJson: any = await response.json();
      const transcribedText = resJson.text?.trim() || '';

      if (transcribedText) {
        setMessages((prev) => [...prev, { sender: 'You', text: transcribedText }]);
        // Pass to the generic LLM chat completion pipeline
        await runLLMChatStream(transcribedText);
      } else {
        appStateRef.current.isProcessing = false;
        setStatusText('Listening (RMS Auto-VAD)...');
      }

    } catch (err: any) {
      // If local STT failed, try Gemini Cloud fallback automatically if key is present
      const GEMINI_KEY = process.env.GEMINI_API_KEY;
      if (GEMINI_KEY) {
        addSystemMessage('🔌 Local Whisper failed. Falling back to Gemini Cloud STT...');
        try {
          const wavBuffer = buildWavBuffer(pcmData, INPUT_SAMPLE_RATE);
          const transcribedText = await transcribeWithGemini(wavBuffer, GEMINI_KEY);
          if (transcribedText) {
            setMessages((prev) => [...prev, { sender: 'You', text: transcribedText }]);
            await runLLMChatStream(transcribedText);
            return;
          }
        } catch (geminiErr: any) {
          addSystemMessage(`❌ Gemini Cloud STT fallback failed: ${geminiErr.message}`);
        }
      } else {
        addSystemMessage('❌ Local Whisper server offline (Connection Refused).');
        addSystemMessage('💡 Tip: Run `export GEMINI_API_KEY="your_key"` in this terminal for seamless fallback voice transcription!');
      }

      addSystemMessage(`⚠️ Speech-to-Text failed: ${err.message}. Voice fallback enabled.`);
      appStateRef.current.isProcessing = false;
      setStatusText('Listening (RMS Auto-VAD)...');
    }
  }

  // ==========================================
  // TEXT & COMMAND PROCESSING
  // ==========================================
  
  async function handleUserTextSubmit(text: string) {
    setMessages((prev) => [...prev, { sender: 'You', text }]);
    appStateRef.current.isProcessing = true;
    stopTTS(); // Silence active speaker if a new text prompt is typed
    await runLLMChatStream(text);
  }

  // ==========================================
  // GENERIC LLM STREAMING CHAT COMPLETIONS
  // ==========================================
  
  async function runLLMChatStream(userPrompt: string) {
    setStatusText(`${PROVIDER_NAME} is thinking...`);
    
    // Append blank streaming response message for AI
    setMessages((prev) => [...prev, { sender: PROVIDER_NAME, text: '', isStreaming: true }]);

    try {
      const response = await fetch(`${BASE_URL}/chat/completions`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...(API_KEY ? { 'Authorization': `Bearer ${API_KEY}` } : {})
        },
        body: JSON.stringify({
          model: MODEL_NAME,
          messages: [{ role: 'user', content: userPrompt }],
          stream: true
        })
      });

      if (!response.ok || !response.body) {
        const errorText = await response.text();
        updateStreamingMessage(`❌ Request failed (${response.status}): ${errorText}`);
        appStateRef.current.isProcessing = false;
        setStatusText('Ready');
        return;
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let responseText = '';
      let buffer = '';

      // Set up simple sentence queue for live TTS streaming
      let speechBuffer = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() || '';

        for (const line of lines) {
          const cleanLine = line.trim();
          if (!cleanLine) continue;

          if (cleanLine.startsWith('data: ')) {
            const dataStr = cleanLine.substring(6);
            if (dataStr === '[DONE]') continue;

            try {
              const parsed = JSON.parse(dataStr);
              const deltaContent = parsed.choices?.[0]?.delta?.content || '';
              responseText += deltaContent;
              speechBuffer += deltaContent;

              // Incremental screen update
              updateStreamingMessage(responseText);

              // Standard Text-To-Speech Sentence Extraction
              // Send completed sentences to the speakers to read immediately!
              if (speechBuffer.includes('.') || speechBuffer.includes('?') || speechBuffer.includes('!') || speechBuffer.includes('\n')) {
                const sentences = speechBuffer.match(/[^.!?\n]+[.!?\n]+/g);
                if (sentences) {
                  for (const sentence of sentences) {
                    speakText(sentence.trim());
                    speechBuffer = speechBuffer.replace(sentence, '');
                  }
                }
              }
            } catch (err) {
              // Parse error bypass
            }
          }
        }
      }

      // Speak remaining text in the buffer
      if (speechBuffer.trim()) {
        speakText(speechBuffer.trim());
      }

      // Finalize message turn
      setMessages((prev) => {
        return prev.map((m) => m.isStreaming ? { ...m, text: responseText, isStreaming: false } : m);
      });

      // Reset states
      appStateRef.current.isProcessing = false;
      setStatusText('Listening (RMS Auto-VAD)...');

    } catch (err: any) {
      updateStreamingMessage(`❌ Connection error: ${err.message}`);
      appStateRef.current.isProcessing = false;
      setStatusText('Connection Failed');
    }
  }

  function updateStreamingMessage(text: string) {
    setMessages((prev) => {
      return prev.map((m) => m.isStreaming ? { ...m, text } : m);
    });
  }

  // ==========================================
  // TEXT-TO-SPEECH ENGINES (SAY vs OPENAI)
  // ==========================================

  function speakText(text: string) {
    if (!text || text.length < 2) return;

    if (TTS_PROVIDER === 'say') {
      // Native macOS "say" command - offline, ultra-low latency, clean
      if (speakProcessRef.current) {
        // Queue sentences cleanly by appending to the active speak process stdin
        speakProcessRef.current.stdin.write(text + '\n');
      } else {
        speakProcessRef.current = spawn('say', ['-v', 'Samantha']);
        speakProcessRef.current.stdin.write(text + '\n');

        speakProcessRef.current.on('close', () => {
          speakProcessRef.current = null;
        });
      }
    } else if (TTS_PROVIDER === 'openai') {
      // OpenAI-compatible /v1/audio/speech API
      playOpenAiSpeechChunk(text);
    }
  }

  function stopTTS() {
    if (speakProcessRef.current) {
      if (TTS_PROVIDER === 'say') {
        speakProcessRef.current.kill('SIGKILL');
      } else {
        speakProcessRef.current.kill('SIGKILL');
      }
      speakProcessRef.current = null;
    }
  }

  // Plays synthesized speech chunk from an OpenAI-compatible TTS endpoint
  async function playOpenAiSpeechChunk(text: string) {
    try {
      const response = await fetch(`${BASE_URL}/audio/speech`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...(API_KEY ? { 'Authorization': `Bearer ${API_KEY}` } : {})
        },
        body: JSON.stringify({
          model: 'tts-1',
          input: text,
          voice: 'alloy'
        })
      });

      if (!response.ok || !response.body) return;

      const reader = response.body.getReader();
      
      // Spawn ffplay to play incoming raw audio stream
      const ttsPlayer = spawn('ffplay', [
        '-nodisp',
        '-autoexit',
        '-'
      ]);
      speakProcessRef.current = ttsPlayer;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (ttsPlayer.stdin.writable) {
          ttsPlayer.stdin.write(Buffer.from(value));
        }
      }

      ttsPlayer.stdin.end();

    } catch (err) {
      // Fail silently for TTS errors
    }
  }

  // ==========================================
  // RENDER INTERACTIVE INK CLI
  // ==========================================

  const visibleMessages = messages.slice(-10);

  // Generate dynamic volume meter based on RMS input
  const volBarsCount = Math.min(Math.floor(rmsVolume / 400), 20);
  const volumeMeter = '█'.repeat(volBarsCount) + '░'.repeat(Math.max(20 - volBarsCount, 0));

  return (
    <Box flexDirection="column" borderStyle="double" borderColor="cyan" padding={1} width={80}>
      {/* Title */}
      <Box justifyContent="center" marginBottom={1}>
        <Text bold color="magenta">🎙️ SPRACHELLUM GENERAL VOICE TERMINAL 🎙️</Text>
      </Box>

      {/* Stats */}
      <Box flexDirection="row" justifyContent="space-between" marginBottom={1}>
        <Box>
          <Text>LLM Provider: </Text>
          <Text bold color="green">{PROVIDER_NAME}</Text>
        </Box>
        <Box>
          <Text>TTS: </Text>
          <Text bold color="blue">{TTS_PROVIDER.toUpperCase()}</Text>
        </Box>
      </Box>

      {/* Auto-VAD Volume Meter (micro-animation!) */}
      <Box flexDirection="row" marginBottom={1}>
        <Text>Mic Volume Level: [</Text>
        <Text color={rmsVolume > 800 ? 'yellow' : 'gray'}>{volumeMeter}</Text>
        <Text>] {rmsVolume}</Text>
      </Box>

      {/* State Info */}
      <Box borderStyle="single" borderColor="gray" paddingX={1} marginBottom={1}>
        <Text color="yellow">Status: </Text>
        <Text bold italic color="white">{statusText}</Text>
      </Box>

      {/* Logs */}
      <Box flexDirection="column" borderStyle="round" borderColor="blue" padding={1} minHeight={12} marginBottom={1}>
        {visibleMessages.map((msg, index) => {
          let prefixColor = 'white';
          if (msg.sender === 'You') prefixColor = 'yellow';
          else if (msg.sender === 'System') prefixColor = 'gray';
          else prefixColor = 'green';

          return (
            <Box key={index} marginBottom={0}>
              <Text bold color={prefixColor}>[{msg.sender}]: </Text>
              <Text color={msg.sender === 'System' ? 'gray' : 'white'}>
                {msg.text}
              </Text>
            </Box>
          );
        })}
      </Box>

      {/* Command prompt */}
      <Box flexDirection="row">
        <Text bold color="cyan">Prompt &gt; </Text>
        <Text color="white">{inputVal}</Text>
        <Text color="cyan">█</Text>
      </Box>
      
      {/* Footer */}
      <Box marginTop={1}>
        <Text dimColor color="gray">
          ESC to Quit | Speech-to-Text via Whisper | Speak naturally or type text
        </Text>
      </Box>
    </Box>
  );
}

render(<App />);
