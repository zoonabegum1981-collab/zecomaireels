// 100% Free Client-Side Procedural Cinematic Soundtrack & Ambient Bed Generator
// Uses the browser Web Audio OfflineAudioContext to render stereo WAV audio locally with zero API cost.

export type SoundtrackMoodId =
  | 'cinematic_thriller'
  | 'tech_pulse'
  | 'bollywood_warm'
  | 'inspiring_doc'
  | 'lofi_chill'
  | 'epic_action';

export interface SoundtrackMoodPreset {
  id: SoundtrackMoodId;
  label: string;
  description: string;
  defaultBpm: number;
  chords: number[][];
  bassScale: number[];
  padType: OscillatorType;
  arpType: OscillatorType;
  filterCutoff: number;
  hasKick: boolean;
  hasHat: boolean;
  arpDensity: number;
}

export const SOUNDTRACK_MOODS: SoundtrackMoodPreset[] = [
  {
    id: 'cinematic_thriller',
    label: 'Cinematic Thriller',
    description: 'Deep pulsing bass, tense minor pads, and crisp subtle hits',
    defaultBpm: 92,
    chords: [
      [50, 53, 57, 62],
      [46, 50, 53, 58],
      [43, 46, 50, 55],
      [45, 49, 52, 57],
    ],
    bassScale: [38, 34, 31, 33],
    padType: 'sawtooth',
    arpType: 'triangle',
    filterCutoff: 680,
    hasKick: true,
    hasHat: false,
    arpDensity: 2,
  },
  {
    id: 'tech_pulse',
    label: 'Tech Pulse',
    description: 'Modern electronic underscore ideal for AI news & Shorts hooks',
    defaultBpm: 118,
    chords: [
      [48, 55, 60, 63],
      [44, 51, 56, 60],
      [46, 53, 58, 62],
      [43, 50, 55, 58],
    ],
    bassScale: [36, 32, 34, 31],
    padType: 'triangle',
    arpType: 'sine',
    filterCutoff: 1400,
    hasKick: true,
    hasHat: true,
    arpDensity: 2,
  },
  {
    id: 'bollywood_warm',
    label: 'Bollywood Warm',
    description: 'Lifting emotional strings & gentle rhythmic shimmer',
    defaultBpm: 98,
    chords: [
      [52, 56, 59, 64],
      [49, 52, 56, 61],
      [45, 49, 52, 57],
      [47, 51, 54, 59],
    ],
    bassScale: [40, 37, 33, 35],
    padType: 'sawtooth',
    arpType: 'sine',
    filterCutoff: 1200,
    hasKick: true,
    hasHat: true,
    arpDensity: 2,
  },
  {
    id: 'inspiring_doc',
    label: 'Inspiring Documentary',
    description: 'Spacious hopeful chords for storytelling and explainers',
    defaultBpm: 84,
    chords: [
      [48, 52, 55, 60],
      [45, 48, 52, 57],
      [41, 45, 48, 53],
      [43, 47, 50, 55],
    ],
    bassScale: [36, 33, 29, 31],
    padType: 'triangle',
    arpType: 'sine',
    filterCutoff: 950,
    hasKick: false,
    hasHat: false,
    arpDensity: 2,
  },
  {
    id: 'lofi_chill',
    label: 'Lo-Fi Chill Bed',
    description: 'Soft dusty Rhodes-style chords that sit quietly behind voiceover',
    defaultBpm: 76,
    chords: [
      [53, 57, 60, 64],
      [50, 53, 57, 60],
      [48, 52, 55, 59],
      [45, 48, 52, 55],
    ],
    bassScale: [41, 38, 36, 33],
    padType: 'sine',
    arpType: 'triangle',
    filterCutoff: 760,
    hasKick: true,
    hasHat: true,
    arpDensity: 1,
  },
  {
    id: 'epic_action',
    label: 'Epic Action Trailer',
    description: 'Driving low brass-style swell and energetic rhythmic pulse',
    defaultBpm: 128,
    chords: [
      [45, 52, 57, 60],
      [41, 48, 53, 57],
      [48, 55, 60, 64],
      [43, 50, 55, 59],
    ],
    bassScale: [33, 29, 36, 31],
    padType: 'sawtooth',
    arpType: 'sawtooth',
    filterCutoff: 1100,
    hasKick: true,
    hasHat: true,
    arpDensity: 4,
  },
];

function midiToFreq(midi: number): number {
  return 440 * Math.pow(2, (midi - 69) / 12);
}

function encodeWavStereo(buffer: AudioBuffer): Blob {
  const numChannels = buffer.numberOfChannels;
  const sampleRate = buffer.sampleRate;
  const numFrames = buffer.length;
  const bytesPerSample = 2;
  const blockAlign = numChannels * bytesPerSample;
  const dataSize = numFrames * blockAlign;
  const arrayBuffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(arrayBuffer);

  const writeString = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i += 1) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeString(0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  writeString(8, 'WAVE');
  writeString(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * blockAlign, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, 16, true);
  writeString(36, 'data');
  view.setUint32(40, dataSize, true);

  const channels: Float32Array[] = [];
  for (let c = 0; c < numChannels; c += 1) {
    channels.push(buffer.getChannelData(c));
  }

  let offset = 44;
  for (let i = 0; i < numFrames; i += 1) {
    for (let c = 0; c < numChannels; c += 1) {
      const sample = Math.max(-1, Math.min(1, channels[c][i]));
      view.setInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
      offset += 2;
    }
  }

  return new Blob([arrayBuffer], { type: 'audio/wav' });
}

export interface GeneratedSoundtrack {
  blob: Blob;
  url: string;
  durationSec: number;
  bpm: number;
  mood: SoundtrackMoodId;
}

export async function renderProceduralSoundtrack(opts: {
  mood: SoundtrackMoodId;
  durationSec: number;
  bpm?: number;
  intensity?: number;
}): Promise<GeneratedSoundtrack> {
  const preset = SOUNDTRACK_MOODS.find((m) => m.id === opts.mood) || SOUNDTRACK_MOODS[0];
  const durationSec = Math.max(8, Math.min(60, Math.round(opts.durationSec)));
  const bpm = Math.max(60, Math.min(150, Math.round(opts.bpm || preset.defaultBpm)));
  const intensity = Math.max(0.25, Math.min(1, opts.intensity ?? 0.72));

  const sampleRate = 44100;
  const offline = new OfflineAudioContext(2, sampleRate * durationSec, sampleRate);

  const master = offline.createGain();
  master.gain.setValueAtTime(0.001, 0);
  master.gain.linearRampToValueAtTime(0.55 * intensity, Math.min(1.5, durationSec * 0.12));
  master.gain.setValueAtTime(0.55 * intensity, Math.max(1.5, durationSec - 2.2));
  master.gain.linearRampToValueAtTime(0.001, durationSec);

  const masterFilter = offline.createBiquadFilter();
  masterFilter.type = 'lowpass';
  masterFilter.frequency.setValueAtTime(preset.filterCutoff + intensity * 600, 0);
  masterFilter.Q.setValueAtTime(0.9, 0);

  const compressor = offline.createDynamicsCompressor();
  compressor.threshold.setValueAtTime(-16, 0);
  compressor.knee.setValueAtTime(18, 0);
  compressor.ratio.setValueAtTime(3.2, 0);
  compressor.attack.setValueAtTime(0.02, 0);
  compressor.release.setValueAtTime(0.22, 0);

  masterFilter.connect(compressor);
  compressor.connect(master);
  master.connect(offline.destination);

  const beatSec = 60 / bpm;
  const barSec = beatSec * 4;
  const totalBars = Math.ceil(durationSec / barSec);

  const noiseBuffer = offline.createBuffer(1, Math.floor(sampleRate * 0.09), sampleRate);
  const noiseData = noiseBuffer.getChannelData(0);
  for (let i = 0; i < noiseData.length; i += 1) {
    noiseData[i] = (Math.random() * 2 - 1) * Math.exp(-i / (sampleRate * 0.02));
  }

  for (let bar = 0; bar < totalBars; bar += 1) {
    const barStart = bar * barSec;
    if (barStart >= durationSec) break;
    const barEnd = Math.min(durationSec, barStart + barSec);
    const chord = preset.chords[bar % preset.chords.length];
    const bassMidi = preset.bassScale[bar % preset.bassScale.length];

    chord.forEach((midi, idx) => {
      const freq = midiToFreq(midi);
      for (const detune of [-7, 7]) {
        const osc = offline.createOscillator();
        const gain = offline.createGain();
        const panner = offline.createStereoPanner();
        osc.type = preset.padType;
        osc.frequency.setValueAtTime(freq, barStart);
        osc.detune.setValueAtTime(detune, barStart);
        panner.pan.setValueAtTime((idx % 2 === 0 ? -0.35 : 0.35) + (detune > 0 ? 0.1 : -0.1), barStart);

        const peak = (0.065 / chord.length) * (0.85 + intensity * 0.3);
        gain.gain.setValueAtTime(0.0001, barStart);
        gain.gain.linearRampToValueAtTime(peak, barStart + Math.min(0.45, barSec * 0.2));
        gain.gain.setValueAtTime(peak * 0.85, Math.max(barStart + 0.5, barEnd - 0.35));
        gain.gain.linearRampToValueAtTime(0.0001, barEnd + 0.08);

        osc.connect(gain);
        gain.connect(panner);
        panner.connect(masterFilter);
        osc.start(barStart);
        osc.stop(Math.min(durationSec, barEnd + 0.12));
      }
    });

    const bassOsc = offline.createOscillator();
    const bassGain = offline.createGain();
    bassOsc.type = 'sine';
    bassOsc.frequency.setValueAtTime(midiToFreq(bassMidi), barStart);
    bassGain.gain.setValueAtTime(0.001, barStart);
    bassGain.gain.linearRampToValueAtTime(0.24 * intensity, barStart + 0.08);
    bassGain.gain.exponentialRampToValueAtTime(0.11 * intensity, barEnd);
    bassOsc.connect(bassGain);
    bassGain.connect(master);
    bassOsc.start(barStart);
    bassOsc.stop(barEnd + 0.02);

    const stepSec = beatSec / preset.arpDensity;
    const totalSteps = Math.floor((barEnd - barStart) / stepSec);
    for (let s = 0; s < totalSteps; s += 1) {
      const t = barStart + s * stepSec;
      const note = chord[(s + bar) % chord.length] + (s % 4 === 3 ? 12 : 0);
      const osc = offline.createOscillator();
      const gain = offline.createGain();
      const panner = offline.createStereoPanner();
      osc.type = preset.arpType;
      osc.frequency.setValueAtTime(midiToFreq(note), t);
      panner.pan.setValueAtTime(Math.sin(s * 0.9) * 0.45, t);
      gain.gain.setValueAtTime(0.0001, t);
      gain.gain.linearRampToValueAtTime(0.075 * intensity, t + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.0001, t + stepSec * 0.92);
      osc.connect(gain);
      gain.connect(panner);
      panner.connect(masterFilter);
      osc.start(t);
      osc.stop(Math.min(durationSec, t + stepSec));
    }

    if (preset.hasKick) {
      for (let b = 0; b < 4; b += 1) {
        const beatTime = barStart + b * beatSec;
        if (beatTime >= durationSec) break;
        if (preset.id === 'cinematic_thriller' && b % 2 !== 0) continue;
        const kickOsc = offline.createOscillator();
        const kickGain = offline.createGain();
        kickOsc.type = 'sine';
        kickOsc.frequency.setValueAtTime(118, beatTime);
        kickOsc.frequency.exponentialRampToValueAtTime(38, beatTime + 0.14);
        kickGain.gain.setValueAtTime(0.32 * intensity, beatTime);
        kickGain.gain.exponentialRampToValueAtTime(0.001, beatTime + 0.22);
        kickOsc.connect(kickGain);
        kickGain.connect(master);
        kickOsc.start(beatTime);
        kickOsc.stop(Math.min(durationSec, beatTime + 0.24));
      }
    }

    if (preset.hasHat) {
      for (let h = 0; h < 8; h += 1) {
        if (preset.id === 'lofi_chill' && h % 2 === 0) continue;
        const hatTime = barStart + h * (beatSec / 2);
        if (hatTime >= durationSec) break;
        const src = offline.createBufferSource();
        src.buffer = noiseBuffer;
        const hp = offline.createBiquadFilter();
        hp.type = 'highpass';
        hp.frequency.setValueAtTime(5200, hatTime);
        const hatGain = offline.createGain();
        hatGain.gain.setValueAtTime(0.045 * intensity, hatTime);
        hatGain.gain.exponentialRampToValueAtTime(0.001, hatTime + 0.06);
        src.connect(hp);
        hp.connect(hatGain);
        hatGain.connect(master);
        src.start(hatTime);
      }
    }
  }

  const rendered = await offline.startRendering();
  const blob = encodeWavStereo(rendered);
  const url = URL.createObjectURL(blob);
  return { blob, url, durationSec, bpm, mood: preset.id };
}
