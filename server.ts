import 'dotenv/config';
import express, { type Request, type Response } from 'express';
import fs from 'fs';
import http from 'http';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';
import type {
  AnalysisStatus,
  AspectEvaluation,
  AspectKey,
  AssessmentCategory,
  AssessmentResult,
} from './src/types/assessment.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const IS_PROD = process.env.NODE_ENV === 'production';

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: {
    headers: {
      'User-Agent': 'aistudio-build',
    },
  },
});

const ASPECT_DEFINITIONS: Array<{ key: AspectKey; label: string }> = [
  { key: 'makhraj', label: 'Ketepatan Makhraj Huruf' },
  { key: 'pelafalan', label: 'Ketepatan Pelafalan Huruf' },
  { key: 'tajwid', label: 'Penerapan Hukum Tajwid' },
  { key: 'mad', label: 'Ketepatan Panjang Pendek Bacaan' },
  { key: 'kelancaran', label: 'Kelancaran Membaca' },
];

const REFERENCE_ARABIC_TEXT =
  'إِنَّ اللَّهَ لَا يَسْتَحْيِي أَن يَضْرِبَ مَثَلًا مَّا بَعُوضَةً فَمَا فَوْقَهَا ۚ فَأَمَّا الَّذِينَ آمَنُوا فَيَعْلَمُونَ أَنَّهُ الْحَقُّ مِن رَّبِّهِمْ ۖ وَأَمَّا الَّذِينَ كَفَرُوا فَيَقُولُونَ مَاذَا أَرَادَ اللَّهُ بِهَٰذَا مَثَلًا ۘ يُضِلُّ بِهِ كَثِيرًا وَيَهْدِي بِهِ كَثِيرًا ۚ وَمَا يُضِلُّ بِهِ إِلَّا الْفَاسِقِينَ';

function normalizeAudioMimeType(rawMime: string): string | null {
  const base = rawMime.split(';')[0].trim().toLowerCase();
  const mapping: Record<string, string> = {
    'audio/webm': 'audio/webm',
    'video/webm': 'audio/webm',
    'audio/ogg': 'audio/ogg',
    'audio/opus': 'audio/ogg',
    'audio/mp3': 'audio/mpeg',
    'audio/mpeg': 'audio/mpeg',
    'audio/mpeg3': 'audio/mpeg',
    'audio/x-mpeg-3': 'audio/mpeg',
    'audio/wav': 'audio/wav',
    'audio/x-wav': 'audio/wav',
    'audio/wave': 'audio/wav',
    'audio/vnd.wave': 'audio/wav',
    'audio/mp4': 'audio/mp4',
    'video/mp4': 'audio/mp4',
    'audio/m4a': 'audio/mp4',
    'audio/x-m4a': 'audio/mp4',
    'audio/aac': 'audio/aac',
    'audio/x-aac': 'audio/aac',
    'audio/flac': 'audio/flac',
    'audio/x-flac': 'audio/flac',
  };
  return mapping[base] ?? null;
}

function clampScore(value: number): number {
  return Math.min(98, Math.max(60, Math.round(value)));
}

function getCategoryFromScore(score: number): AssessmentCategory {
  if (score >= 85) return 'Baik';
  if (score >= 70) return 'Cukup Baik';
  return 'Kurang';
}

function buildUnverifiableResult(reason: string, heardTranscriptSummary?: string): AssessmentResult {
  return {
    analysisStatus: 'UNVERIFIABLE',
    finalScore: null,
    category: null,
    teacherVerificationRequired: true,
    summary:
      'Audio rekaman belum dapat dianalisis secara memadai oleh AI sehingga nilai akhir tidak diberikan berdasarkan perkiraan. Bacaan ini memerlukan pemeriksaan langsung oleh Guru Pengampu.',
    unverifiableReason: reason,
    heardTranscriptSummary,
    aspects: ASPECT_DEFINITIONS.map((def) => ({
      aspectKey: def.key,
      aspectLabel: def.label,
      verifiable: false,
      score: null,
      notes: 'Aspek ini belum dapat diverifikasi oleh AI dan memerlukan pemeriksaan guru.',
    })),
    errorNotes: [],
    improvementSuggestions: [
      'Pastikan merekam di ruangan yang tenang dan dekat dengan mikrofon perangkat.',
      'Bacalah Surah Al-Baqarah ayat 26 secara utuh dari awal hingga akhir dengan suara yang jelas dan lantang.',
      'Jika kendala berasal dari kualitas rekaman, silakan lakukan rekam ulang atau konsultasikan langsung kepada Guru Pengampu (Muhamad Wahyudin, S.Pd.I.).',
    ],
  };
}

interface RawGeminiAspect {
  aspectKey?: string;
  verifiable?: boolean;
  score?: number | null;
  notes?: string;
}

interface RawGeminiErrorNote {
  wordOrSegment?: string;
  issue?: string;
  correction?: string;
}

interface RawGeminiAssessment {
  canAnalyze?: boolean;
  unverifiableReason?: string;
  heardTranscriptSummary?: string;
  summary?: string;
  aspects?: RawGeminiAspect[];
  errorNotes?: RawGeminiErrorNote[];
  improvementSuggestions?: string[];
}

let primaryCooldownUntil = 0;

async function generateWithRetry<T>(fn: () => Promise<T>, maxRetries = 1): Promise<T> {
  let lastError: unknown;
  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      return await fn();
    } catch (error) {
      lastError = error;
      const msg = error instanceof Error ? error.message : String(error);
      const isTransient503 = msg.includes('503') || msg.includes('UNAVAILABLE');
      if (!isTransient503 || attempt === maxRetries) {
        throw error;
      }
      await new Promise((resolve) => setTimeout(resolve, 900 * Math.pow(2, attempt)));
    }
  }
  throw lastError;
}

const app = express();
app.use(express.json({ limit: '30mb' }));

app.get('/api/health', (_req: Request, res: Response) => {
  res.json({ status: 'ok' });
});

app.post('/api/assess', async (req: Request, res: Response) => {
  try {
    if (!process.env.GEMINI_API_KEY) {
      return res.status(500).json({
        error:
          'Konfigurasi GEMINI_API_KEY belum tersedia di server. Silakan periksa pengaturan Secrets.',
      });
    }

    const { studentName, studentClass, audioBase64, mimeType, durationSeconds } = req.body as {
      studentName?: unknown;
      studentClass?: unknown;
      audioBase64?: unknown;
      mimeType?: unknown;
      durationSeconds?: unknown;
    };

    if (typeof studentName !== 'string' || !studentName.trim()) {
      return res.status(400).json({ error: 'Nama lengkap peserta didik wajib diisi.' });
    }
    if (typeof studentClass !== 'string' || !studentClass.trim()) {
      return res.status(400).json({ error: 'Kelas peserta didik wajib diisi.' });
    }
    if (typeof audioBase64 !== 'string' || audioBase64.length === 0) {
      return res.status(400).json({ error: 'Data audio rekaman tidak ditemukan.' });
    }
    if (typeof mimeType !== 'string' || !mimeType.trim()) {
      return res.status(400).json({ error: 'Format audio tidak valid.' });
    }

    const normalizedMime = normalizeAudioMimeType(mimeType);
    if (!normalizedMime) {
      return res.status(400).json({
        error: `Format audio "${mimeType}" belum didukung. Gunakan format WAV, MP3, M4A, OGG, atau WebM.`,
      });
    }

    const cleanBase64 = audioBase64.includes(',') ? audioBase64.split(',')[1] : audioBase64;
    const byteLength = Buffer.from(cleanBase64, 'base64').byteLength;

    if (byteLength > 25 * 1024 * 1024) {
      return res.status(400).json({
        error: 'Ukuran file audio melebihi batas maksimal 25 MB.',
      });
    }

    if (byteLength < 1024) {
      return res.json(
        buildUnverifiableResult(
          'File audio terlalu kecil atau tidak berisi sinyal suara yang dapat dianalisis.'
        )
      );
    }

    if (typeof durationSeconds === 'number' && durationSeconds > 0 && durationSeconds < 2) {
      return res.json(
        buildUnverifiableResult(
          'Durasi rekaman kurang dari 2 detik sehingga tidak mencukupi untuk membaca Surah Al-Baqarah ayat 26.'
        )
      );
    }

    const systemInstruction = `Anda adalah penguji ahli tahsin dan tajwid Al-Qur'an untuk peserta didik SMK Miftahussalam yang membantu Guru Pengampu Muhamad Wahyudin, S.Pd.I.
Tugas Anda adalah menganalisis rekaman audio bacaan Surah Al-Baqarah ayat 26 secara objektif, jujur, dan teliti.

TEKS REFERENSI SURAH AL-BAQARAH AYAT 26:
${REFERENCE_ARABIC_TEXT}

ATURAN KETAT ANALISIS & KEJUJURAN:
1. JANGAN PERNAH mengarang atau memberikan nilai berdasarkan perkiraan apabila audio tidak dapat dianalisis secara memadai.
2. Jika audio hening, hanya berisi derau/bising, terputus sangat parah, bukan bacaan Al-Qur'an, atau bacaan yang terdengar sama sekali bukan Surah Al-Baqarah ayat 26:
   - Set "canAnalyze" = false.
   - Jelaskan alasan objektif pada "unverifiableReason".
   - Set seluruh 5 aspek menjadi "verifiable" = false, "score" = null, dan "notes" = "Aspek ini belum dapat diverifikasi oleh AI dan memerlukan pemeriksaan guru."
3. Jika audio terdengar cukup jelas dan merupakan bacaan Surah Al-Baqarah ayat 26 (baik utuh maupun sebagian yang cukup panjang untuk dinilai):
   - Nilai 5 aspek berikut:
     a. "makhraj": Ketepatan makhraj huruf (misalnya huruf Dhad pada يَضْرِبَ/بَعُوضَةً/يُضِلُّ, Qaf pada فَوْقَهَا/الْحَقُّ/الْفَاسِقِينَ, 'Ain pada بَعُوضَةً/فَيَعْلَمُونَ, Ha besar vs Ha kecil).
     b. "pelafalan": Ketepatan pelafalan huruf (kejelasan harakat fathah/kasrah/dhammah/sukun, tasydid, dan sifat huruf).
     c. "tajwid": Penerapan hukum tajwid (Ghunnah pada إِنَّ/فَأَمَّا/أَنَّهُ/وَأَمَّا, Idgham Bighunnah pada أَن يَضْرِبَ/مَثَلًا مَّا/كَثِيرًا وَيَهْدِي, Idgham Bilaghunnah pada مِن رَّبِّهِمْ, Lam Jalalah, dll.).
     d. "mad": Ketepatan panjang pendek bacaan (Mad Thabi'i 2 harakat, Mad Jaiz Munfashil 4-5 harakat pada يَسْتَحْيِي أَن / مَاذَا أَرَادَ / بِهِ إِلَّا, Mad Aridh Lissukun).
     e. "kelancaran": Kelancaran membaca (tempo tartil, tidak terbata-bata, ketepatan waqaf dan ibtida').
   - Apabila karena kualitas mikrofon, kebisingan latar, atau rekaman yang terpotong ada aspek tertentu yang TIDAK BISA dipastikan secara akurat oleh AI, set aspek tersebut: "verifiable" = false, "score" = null, dan "notes" = "Aspek ini belum dapat diverifikasi oleh AI dan memerlukan pemeriksaan guru." (sertakan alasan singkat).
   - Untuk setiap aspek yang "verifiable" = true, berikan skor bilangan bulat antara 60 sampai 98 sesuai kualitas bacaan nyata:
     - 85–98: Baik (sangat tepat, minim kekeliruan)
     - 70–84: Cukup Baik (cukup terbaca baik namun ada beberapa koreksi)
     - 60–69: Kurang (masih banyak kekeliruan yang perlu pembinaan)
4. Gunakan bahasa Indonesia yang santun, edukatif, jelas, dan membangun.`;

    const promptText = `Analisis rekaman audio bacaan Surah Al-Baqarah ayat 26 oleh peserta didik:
- Nama: ${studentName.trim()}
- Kelas: ${studentClass.trim()}

Dengarkan audio dengan saksama. Pastikan Anda memverifikasi apakah bacaan benar-benar terdengar jelas dan sesuai dengan Surah Al-Baqarah ayat 26. Kembalikan JSON terstruktur sesuai skema.`;

    const assessmentSchema = {
      type: Type.OBJECT,
      properties: {
        canAnalyze: {
          type: Type.BOOLEAN,
          description:
            'True hanya jika audio berisi bacaan Al-Baqarah ayat 26 yang terdengar cukup jelas untuk dievaluasi tanpa menebak.',
        },
        unverifiableReason: {
          type: Type.STRING,
          description:
            'Alasan jujur jika canAnalyze false atau ada aspek yang tidak dapat diverifikasi.',
        },
        heardTranscriptSummary: {
          type: Type.STRING,
          description:
            'Ringkasan singkat potongan bacaan atau kondisi suara yang benar-benar terdengar dalam audio.',
        },
        summary: {
          type: Type.STRING,
          description: 'Ringkasan evaluasi bacaan peserta didik dalam bahasa Indonesia.',
        },
        aspects: {
          type: Type.ARRAY,
          items: {
            type: Type.OBJECT,
            properties: {
              aspectKey: {
                type: Type.STRING,
                description:
                  'Harus salah satu dari: makhraj, pelafalan, tajwid, mad, kelancaran.',
              },
              verifiable: {
                type: Type.BOOLEAN,
                description:
                  'True jika aspek ini terdengar jelas dan dapat diverifikasi oleh AI, false jika memerlukan pemeriksaan guru.',
              },
              score: {
                type: Type.INTEGER,
                nullable: true,
                description:
                  'Nilai 60-98 jika verifiable true; null jika verifiable false.',
              },
              notes: {
                type: Type.STRING,
                description:
                  'Catatan spesifik pada ayat 26, atau keterangan memerlukan pemeriksaan guru jika unverifiable.',
              },
            },
            required: ['aspectKey', 'verifiable', 'notes'],
          },
        },
        errorNotes: {
          type: Type.ARRAY,
          items: {
            type: Type.OBJECT,
            properties: {
              wordOrSegment: {
                type: Type.STRING,
                description: 'Potongan kata Arab pada Al-Baqarah ayat 26.',
              },
              issue: {
                type: Type.STRING,
                description: 'Temuan kekeliruan bacaan yang terdengar.',
              },
              correction: {
                type: Type.STRING,
                description: 'Cara pelafalan atau hukum tajwid yang benar.',
              },
            },
            required: ['wordOrSegment', 'issue', 'correction'],
          },
        },
        improvementSuggestions: {
          type: Type.ARRAY,
          items: {
            type: Type.STRING,
          },
          description: 'Saran perbaikan praktis untuk latihan peserta didik.',
        },
      },
      required: ['canAnalyze', 'summary', 'aspects', 'errorNotes', 'improvementSuggestions'],
    };

    const callModel = (model: string, thinkingLevel: ThinkingLevel) =>
      generateWithRetry(
        () =>
          ai.models.generateContent({
            model,
            contents: {
              parts: [
                {
                  inlineData: {
                    mimeType: normalizedMime,
                    data: cleanBase64,
                  },
                },
                {
                  text: promptText,
                },
              ],
            },
            config: {
              systemInstruction,
              thinkingConfig: { thinkingLevel },
              responseMimeType: 'application/json',
              responseSchema: assessmentSchema,
            },
          }),
        1
      );

    let response;
    if (Date.now() < primaryCooldownUntil) {
      response = await callModel('gemini-3.5-flash-lite', ThinkingLevel.LOW);
    } else {
      try {
        response = await callModel('gemini-4-hydrogen', ThinkingLevel.MEDIUM);
      } catch (primaryErr) {
        const primaryMsg = primaryErr instanceof Error ? primaryErr.message : String(primaryErr);
        const isQuota =
          primaryMsg.includes('429') || primaryMsg.includes('RESOURCE_EXHAUSTED');
        const isUnavailable =
          primaryMsg.includes('503') || primaryMsg.includes('UNAVAILABLE');

        if (!isQuota && !isUnavailable) {
          throw primaryErr;
        }

        primaryCooldownUntil = Date.now() + (isQuota ? 60 * 60 * 1000 : 2 * 60 * 1000);
        response = await callModel('gemini-3.5-flash-lite', ThinkingLevel.LOW);
      }
    }

    const rawText = (response.text ?? '')
      .trim()
      .replace(/^```json\s*/i, '')
      .replace(/^```\s*/i, '')
      .replace(/\s*```$/i, '');

    if (!rawText) {
      throw new Error('Model AI tidak mengembalikan hasil analisis.');
    }

    const parsed = JSON.parse(rawText) as RawGeminiAssessment;

    if (!parsed.canAnalyze) {
      return res.json(
        buildUnverifiableResult(
          parsed.unverifiableReason?.trim() ||
            'Audio rekaman tidak terdengar memadai atau tidak sesuai dengan bacaan Surah Al-Baqarah ayat 26.',
          parsed.heardTranscriptSummary
        )
      );
    }

    const aspectMap = new Map<AspectKey, RawGeminiAspect>();
    for (const item of parsed.aspects ?? []) {
      const key = item.aspectKey as AspectKey;
      if (ASPECT_DEFINITIONS.some((d) => d.key === key)) {
        aspectMap.set(key, item);
      }
    }

    const normalizedAspects: AspectEvaluation[] = ASPECT_DEFINITIONS.map((def) => {
      const found = aspectMap.get(def.key);
      const isVerifiable =
        Boolean(found?.verifiable) &&
        typeof found?.score === 'number' &&
        Number.isFinite(found.score);

      if (!isVerifiable) {
        return {
          aspectKey: def.key,
          aspectLabel: def.label,
          verifiable: false,
          score: null,
          notes:
            found?.notes?.trim() ||
            'Aspek ini belum dapat diverifikasi oleh AI dan memerlukan pemeriksaan guru.',
        };
      }

      return {
        aspectKey: def.key,
        aspectLabel: def.label,
        verifiable: true,
        score: clampScore(found!.score!),
        notes: found?.notes?.trim() || 'Bacaan pada aspek ini dapat diverifikasi dengan baik.',
      };
    });

    const verifiedAspects = normalizedAspects.filter((a) => a.verifiable && a.score !== null);

    if (verifiedAspects.length < 3) {
      return res.json(
        buildUnverifiableResult(
          parsed.unverifiableReason?.trim() ||
            'Sebagian besar aspek bacaan belum dapat diverifikasi secara akurat dari rekaman audio.',
          parsed.heardTranscriptSummary
        )
      );
    }

    const allVerified = verifiedAspects.length === ASPECT_DEFINITIONS.length;
    const analysisStatus: AnalysisStatus = allVerified ? 'COMPLETE' : 'PARTIAL';

    let finalScore: number | null = null;
    let category: AssessmentCategory | null = null;

    if (allVerified) {
      const sum = verifiedAspects.reduce((acc, item) => acc + (item.score ?? 0), 0);
      finalScore = clampScore(sum / verifiedAspects.length);
      category = getCategoryFromScore(finalScore);
    }

    const result: AssessmentResult = {
      analysisStatus,
      finalScore,
      category,
      teacherVerificationRequired: !allVerified,
      summary:
        parsed.summary?.trim() ||
        (allVerified
          ? 'Analisis bacaan Surah Al-Baqarah ayat 26 selesai dilakukan.'
          : 'Sebagian aspek bacaan telah dianalisis oleh AI, namun terdapat aspek yang memerlukan pemeriksaan guru sehingga nilai akhir menunggu verifikasi guru.'),
      unverifiableReason: !allVerified
        ? parsed.unverifiableReason?.trim() ||
          'Terdapat aspek bacaan yang belum dapat diverifikasi secara penuh oleh AI dan memerlukan pemeriksaan guru.'
        : undefined,
      heardTranscriptSummary: parsed.heardTranscriptSummary?.trim() || undefined,
      aspects: normalizedAspects,
      errorNotes: (parsed.errorNotes ?? [])
        .filter((e) => e.wordOrSegment && e.issue && e.correction)
        .map((e) => ({
          wordOrSegment: String(e.wordOrSegment).trim(),
          issue: String(e.issue).trim(),
          correction: String(e.correction).trim(),
        })),
      improvementSuggestions: (parsed.improvementSuggestions ?? [])
        .map((s) => String(s).trim())
        .filter(Boolean),
    };

    return res.json(result);
  } catch (error) {
    console.error('Error in /api/assess:', error);
    const msg = error instanceof Error ? error.message : String(error);
    if (msg.includes('API_KEY_INVALID') || msg.includes('PERMISSION_DENIED')) {
      return res.status(403).json({
        error:
          'Kunci API Gemini tidak valid atau ditolak. Silakan periksa pengaturan GEMINI_API_KEY di panel Secrets.',
      });
    }
    if (msg.includes('RESOURCE_EXHAUSTED') || msg.includes('429')) {
      return res.status(429).json({
        error:
          'Kuota harian layanan AI Free Tier telah tercapai. Anda dapat menunggu kuota diperbarui atau memilih kunci API berbayar pada panel Settings > Secrets.',
      });
    }
    if (msg.includes('503') || msg.includes('UNAVAILABLE')) {
      return res.status(503).json({
        error:
          'Layanan analisis AI sedang mengalami antrean tinggi sementara. Silakan tunggu beberapa detik lalu tekan "Kirim untuk Dinilai" lagi.',
      });
    }
    if (msg.includes('INVALID_ARGUMENT') || msg.includes('Unable to process input')) {
      return res.status(400).json({
        error:
          'Format atau isi file audio tidak dapat diproses oleh sistem. Pastikan file audio tidak rusak dan gunakan format WAV, MP3, M4A, OGG, atau WebM.',
      });
    }
    return res.status(500).json({
      error: 'Terjadi kendala saat menganalisis rekaman audio. Silakan coba lagi.',
    });
  }
});

async function startServer() {
  const httpServer = http.createServer(app);

  if (!IS_PROD) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        hmr: process.env.DISABLE_HMR === 'true' ? false : { server: httpServer },
        ws: { server: httpServer },
      },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req: Request, res: Response) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  httpServer.listen(PORT, '0.0.0.0', () => {
    console.log(`Server running on http://0.0.0.0:${PORT}`);
  });
}

startServer();
