import "dotenv/config";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import express, { type Request, type Response } from "express";
import { GoogleGenAI, ThinkingLevel, Type, type Part, type Schema } from "@google/genai";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);
const MODEL_NAME = "gemini-4-hydrogen";
const TTS_MODEL_NAME = "gemini-3.8-flash-lite-tts";
const DEFAULT_TTS_VOICE = "Kore";

type AiRlcRequestKind =
  | "patrol_text"
  | "patrol_audio"
  | "rlc_console_text"
  | "rlc_console_audio"
  | "call_request";

interface AiRlcRequestBody {
  kind?: AiRlcRequestKind;
  userPrompt?: string;
  systemInstruction?: string;
  audioBase64?: string;
  mimeType?: string;
  includeAudio?: boolean;
  voiceName?: string;
}

const DIGIT_WORDS_SV: Record<string, string> = {
  "0": "noll",
  "1": "ett",
  "2": "två",
  "3": "tre",
  "4": "fyra",
  "5": "fem",
  "6": "sex",
  "7": "sju",
  "8": "åtta",
  "9": "nio",
};

const ONES_SV = ["noll", "ett", "två", "tre", "fyra", "fem", "sex", "sju", "åtta", "nio"];
const TEENS_SV = ["tio", "elva", "tolv", "tretton", "fjorton", "femton", "sexton", "sjutton", "arton", "nitton"];
const TENS_SV = ["", "", "tjugo", "trettio", "fyrtio", "femtio", "sextio", "sjuttio", "åttio", "nittio"];

function formatTwoDigitPairSvServer(pairStr: string): string {
  if (!pairStr || pairStr.length !== 2 || !/^\d{2}$/.test(pairStr)) return pairStr;
  const d1 = Number(pairStr[0]);
  const d2 = Number(pairStr[1]);
  if (d1 === 0) {
    return `noll ${ONES_SV[d2]}`;
  }
  if (d1 === 1) {
    return TEENS_SV[d2];
  }
  return d2 === 0 ? TENS_SV[d1] : `${TENS_SV[d1]}${ONES_SV[d2]}`;
}

function formatSwedishRadioSpeechServer(rawText: string): string {
  if (!rawText) return "";
  let txt = String(rawText);

  // 1. Patrullnummer: alltid två siffror i taget (t.ex. 97-3320, 97-33 20, 97 33 20, 97 3320, 973320 -> nittiosju trettiotre tjugo)
  txt = txt.replace(/(?<![\d.:-])(\d{2})\s*[-–]\s*(\d{2})\s*(\d{2})(?![\d.:-])/g, (_m, p1, p2, p3) => {
    return `${formatTwoDigitPairSvServer(p1)} ${formatTwoDigitPairSvServer(p2)} ${formatTwoDigitPairSvServer(p3)}`;
  });
  txt = txt.replace(/(?<![\d.:-])(\d{2})\s+(\d{2})\s*(\d{2})(?![\d.:-])/g, (_m, p1, p2, p3) => {
    return `${formatTwoDigitPairSvServer(p1)} ${formatTwoDigitPairSvServer(p2)} ${formatTwoDigitPairSvServer(p3)}`;
  });
  txt = txt.replace(/(?<![\d.:-])(\d{2})(\d{2})(\d{2})(?![\d.:-])/g, (_m, p1, p2, p3) => {
    return `${formatTwoDigitPairSvServer(p1)} ${formatTwoDigitPairSvServer(p2)} ${formatTwoDigitPairSvServer(p3)}`;
  });

  // 2. RLC-nummer: enstaviga/enskilda siffror (t.ex. RLC 9-7, RLC 9 7, 9-7, RLC 97 -> nio sju)
  txt = txt.replace(/\bRLC\s*(\d)\s*[-–\s]?\s*(\d)\b/gi, (_m, d1, d2) => {
    return `RLC ${DIGIT_WORDS_SV[d1] || d1} ${DIGIT_WORDS_SV[d2] || d2}`;
  });
  txt = txt.replace(/(?<![\d.:-])(9)\s*[-–]\s*([0-9])(?![\d.:-])/g, (_m, _d1, d2) => {
    return `nio ${DIGIT_WORDS_SV[d2] || d2}`;
  });

  return txt;
}

const TTS_FALLBACK_MODELS = [TTS_MODEL_NAME, "gemini-3.8-flash-tts"];
const ttsCooldownUntil = new Map<string, number>();

function parseRetryDelayMs(errText: string): number {
  const match = errText.match(/retryDelay["']?\s*:\s*["']?(\d+)s/i) || errText.match(/retry in\s+(?:(\d+)h)?(?:(\d+)m)?(\d+)/i);
  if (match && match[1] && !match[2] && !match[3]) {
    const sec = Number(match[1]);
    if (Number.isFinite(sec) && sec > 0) return Math.min(sec * 1000, 60 * 60 * 1000);
  }
  return 15 * 60 * 1000;
}

async function synthesizeSwedishRadioSpeech(
  ai: GoogleGenAI,
  text: string,
  voiceName = DEFAULT_TTS_VOICE
): Promise<{ audioBase64: string | null; audioMimeType: string | null; ttsFallbackReason: string | null }> {
  const spokenText = formatSwedishRadioSpeechServer(text).trim();
  if (!spokenText) {
    return { audioBase64: null, audioMimeType: null, ttsFallbackReason: null };
  }

  let sawQuotaLimit = false;
  const now = Date.now();

  for (const ttsModel of TTS_FALLBACK_MODELS) {
    const cooldown = ttsCooldownUntil.get(ttsModel) || 0;
    if (cooldown > now) {
      sawQuotaLimit = true;
      continue;
    }

    try {
      const ttsResult = await ai.models.generateContent({
        model: ttsModel,
        contents: [
          {
            role: "user",
            parts: [
              {
                text: spokenText,
                speechMetadata: {
                  style:
                    "Lugn, saklig och tydlig svensk polisradiooperatör som talar på svenska över Rakel-radio med kort, professionell radiodisciplin.",
                },
              },
            ],
          },
        ],
        config: {
          responseModalities: ["AUDIO"],
          speechConfig: {
            voiceConfig: {
              prebuiltVoiceConfig: {
                voiceName: voiceName || DEFAULT_TTS_VOICE,
              },
            },
          },
          abortSignal: AbortSignal.timeout(10000),
        },
      });

      const parts = ttsResult.candidates?.[0]?.content?.parts || [];
      for (const part of parts) {
        if (part.inlineData?.data) {
          return {
            audioBase64: part.inlineData.data,
            audioMimeType: part.inlineData.mimeType || "audio/wav",
            ttsFallbackReason: null,
          };
        }
      }
    } catch (ttsErr) {
      const { status, message } = extractStatusAndMessage(ttsErr);
      if (status === 429 || /RESOURCE_EXHAUSTED|quota/i.test(message)) {
        sawQuotaLimit = true;
        const cooldownMs = parseRetryDelayMs(message);
        ttsCooldownUntil.set(ttsModel, Date.now() + cooldownMs);
        console.info(`Server TTS ${ttsModel} quota reached (429); caching fallback cooldown.`);
      } else {
        console.info(`Server TTS ${ttsModel} unavailable (${status}); using browser speechSynthesis fallback.`);
      }
    }
  }

  return {
    audioBase64: null,
    audioMimeType: null,
    ttsFallbackReason: sawQuotaLimit ? "quota_exceeded" : "unavailable",
  };
}

function getGeminiClient(apiVersion?: string): GoogleGenAI {
  const apiKey = (process.env.GEMINI_API_KEY || "").trim();
  if (!apiKey) {
    throw new Error("GEMINI_API_KEY är inte konfigurerad på servern.");
  }
  return new GoogleGenAI({
    apiKey,
    ...(apiVersion ? { apiVersion } : {}),
    httpOptions: {
      headers: {
        "User-Agent": "aistudio-build",
      },
    },
  });
}

function getResponseSchemaForKind(kind: AiRlcRequestKind): Schema {
  if (kind === "rlc_console_text") {
    return {
      type: Type.OBJECT,
      properties: {
        responderCallsign: { type: Type.STRING, description: "Anropad patrulls/enhets anropsnummer, t.ex. 97 54 20." },
        spokenResponse: { type: Type.STRING, description: "Kort och realistiskt radiosvar på svenska som slutar med 'kom'." },
      },
      required: ["responderCallsign", "spokenResponse"],
    };
  }
  if (kind === "rlc_console_audio") {
    return {
      type: Type.OBJECT,
      properties: {
        transcript: { type: Type.STRING, description: "Ordagrann svensk transkribering av RLC-operatörens röst." },
        responderCallsign: { type: Type.STRING, description: "Anropad patrulls/enhets anropsnummer, t.ex. 97 54 20." },
        spokenResponse: { type: Type.STRING, description: "Kort och realistiskt radiosvar på svenska som slutar med 'kom'." },
      },
      required: ["transcript", "responderCallsign", "spokenResponse"],
    };
  }
  if (kind === "patrol_audio") {
    return {
      type: Type.OBJECT,
      properties: {
        transcript: { type: Type.STRING, description: "Ordagrann svensk transkribering av patrullens radiosändning." },
        shouldReply: {
          type: Type.BOOLEAN,
          description: "Alltid true när patrullen talar, ställer en fråga, lämnar ett svar/rapport eller avslutar med 'kom' eller 'slut, kom'. Endast false vid ren tystnad/brus utan begripliga ord.",
        },
        responderLabel: { type: Type.STRING, description: "T.ex. RLC 9-7." },
        spokenResponse: { type: Type.STRING, description: "Tydligt och sakligt radiosvar på svenska från RLC (eller RAPS-enhet)." },
        sdsFollowUp: { type: Type.STRING },
        newStatus: { type: Type.STRING },
      },
      required: ["transcript", "shouldReply", "spokenResponse"],
    };
  }
  return {
    type: Type.OBJECT,
    properties: {
      shouldReply: {
        type: Type.BOOLEAN,
        description: "Alltid true när patrullen ställer en fråga, lämnar ett svar/rapport, skickar anropsbegäran eller avslutar med 'kom' eller 'slut, kom'. Endast false om meddelandet är helt tomt.",
      },
      responderLabel: { type: Type.STRING, description: "T.ex. RLC 9-7." },
      spokenResponse: { type: Type.STRING, description: "Tydligt och sakligt radiosvar på svenska från RLC (eller RAPS-enhet)." },
      sdsFollowUp: { type: Type.STRING },
      newStatus: { type: Type.STRING },
    },
    required: ["shouldReply", "spokenResponse"],
  };
}

function extractStatusAndMessage(err: unknown): { status: number; message: string } {
  const anyErr = err as { name?: string; status?: number; code?: number; message?: string } | undefined;
  const rawMessage = anyErr?.message || String(err || "Okänt serverfel");
  if (anyErr?.name === "AbortError" || anyErr?.name === "TimeoutError" || /aborted|timeout/i.test(rawMessage)) {
    return { status: 504, message: "AI-tjänsten tog för lång tid att svara (timeout). Försök igen." };
  }
  const statusCandidate = Number(anyErr?.status || anyErr?.code);
  if (Number.isInteger(statusCandidate) && statusCandidate >= 400 && statusCandidate < 600) {
    return { status: statusCandidate, message: rawMessage };
  }
  const match = rawMessage.match(/\b(400|401|403|404|429|500|502|503|504)\b/);
  if (match) {
    return { status: Number(match[1]), message: rawMessage };
  }
  return { status: 500, message: rawMessage };
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: "15mb" }));

  const allowedOriginsEnv = (process.env.ALLOWED_ORIGINS || "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);

  app.use("/api", (req: Request, res: Response, next) => {
    const reqOrigin = req.headers.origin;
    if (allowedOriginsEnv.length === 0 || allowedOriginsEnv.includes("*")) {
      res.setHeader("Access-Control-Allow-Origin", "*");
    } else if (reqOrigin && allowedOriginsEnv.includes(reqOrigin)) {
      res.setHeader("Access-Control-Allow-Origin", reqOrigin);
      res.setHeader("Vary", "Origin");
    }
    res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    res.setHeader("Access-Control-Allow-Headers", "Content-Type, Authorization");
    if (req.method === "OPTIONS") {
      res.status(204).end();
      return;
    }
    next();
  });

  app.get("/api/health", (_req: Request, res: Response) => {
    res.json({ ok: true });
  });

  app.post("/api/ai-rlc", async (req: Request, res: Response) => {
    try {
      const body = (req.body || {}) as AiRlcRequestBody;
      const kind: AiRlcRequestKind = body.kind || "patrol_text";
      const userPrompt = typeof body.userPrompt === "string" ? body.userPrompt.trim() : "";
      const systemInstruction = typeof body.systemInstruction === "string" ? body.systemInstruction : "";

      if (!userPrompt) {
        res.status(400).json({ error: "Saknar userPrompt i anropet." });
        return;
      }

      const ai = getGeminiClient();
      const parts: Part[] = [{ text: userPrompt }];
      if (typeof body.audioBase64 === "string" && body.audioBase64.length > 0) {
        parts.push({
          inlineData: {
            mimeType: body.mimeType || "audio/wav",
            data: body.audioBase64,
          },
        });
      }

      const responseSchema = getResponseSchemaForKind(kind);

      const candidateModels: Array<{ model: string; timeoutMs: number; thinkingLevel?: ThinkingLevel; delayBeforeMs?: number }> = [
        { model: "gemini-3.1-flash-lite", timeoutMs: 10000, thinkingLevel: ThinkingLevel.MINIMAL },
        { model: MODEL_NAME, timeoutMs: 12000, thinkingLevel: ThinkingLevel.LOW },
        { model: "gemini-3.1-flash-lite", timeoutMs: 12000, thinkingLevel: ThinkingLevel.MINIMAL, delayBeforeMs: 400 },
      ];
      let result: Awaited<ReturnType<typeof ai.models.generateContent>> | null = null;
      let lastErr: unknown = null;

      for (const cfg of candidateModels) {
        if (cfg.delayBeforeMs) {
          await new Promise((r) => setTimeout(r, cfg.delayBeforeMs));
        }
        try {
          result = await ai.models.generateContent({
            model: cfg.model,
            contents: [{ role: "user", parts }],
            config: {
              ...(systemInstruction ? { systemInstruction } : {}),
              ...(cfg.thinkingLevel ? { thinkingConfig: { thinkingLevel: cfg.thinkingLevel } } : {}),
              responseMimeType: "application/json",
              responseSchema,
              abortSignal: AbortSignal.timeout(cfg.timeoutMs),
            },
          });
          break;
        } catch (modelErr) {
          lastErr = modelErr;
          const { status, message } = extractStatusAndMessage(modelErr);
          console.warn(`Server /api/ai-rlc model ${cfg.model} fallback (${status}): ${message}`);
          if (status === 400 || status === 401 || status === 403) {
            throw modelErr;
          }
        }
      }

      if (!result) {
        throw lastErr || new Error("Alla Gemini-modeller misslyckades eller tog för lång tid.");
      }

      const rawText = (result.text ?? "").trim();
      if (!rawText) {
        res.status(502).json({ error: "Tomt svar från Gemini (inga candidates)" });
        return;
      }

      const cleanedJson = rawText.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "").trim();
      const parsed = JSON.parse(cleanedJson);

      if (kind === "patrol_text" || kind === "patrol_audio" || kind === "call_request") {
        const hasSpoken = typeof parsed?.spokenResponse === "string" && parsed.spokenResponse.trim().length > 0;
        const transcriptOrPrompt = kind === "patrol_audio"
          ? (typeof parsed?.transcript === "string" ? parsed.transcript.trim() : "")
          : userPrompt;
        const expectsReply = /\b(kom|slut)\b|\?/i.test(transcriptOrPrompt) || (kind !== "patrol_audio" && transcriptOrPrompt.length > 0);
        if (hasSpoken && (parsed?.shouldReply === false && expectsReply)) {
          parsed.shouldReply = true;
        } else if (!hasSpoken && expectsReply && (transcriptOrPrompt.length >= 3 || kind === "call_request")) {
          parsed.shouldReply = true;
          parsed.spokenResponse = "Uppfattat, fortsätt, kom.";
        }
      }

      let audioBase64: string | null = null;
      let audioMimeType: string | null = null;
      let ttsFallbackReason: string | null = null;
      if (
        body.includeAudio !== false &&
        parsed?.shouldReply !== false &&
        typeof parsed?.spokenResponse === "string" &&
        parsed.spokenResponse.trim().length > 0
      ) {
        const ttsAi = getGeminiClient("v1beta");
        const ttsAudio = await synthesizeSwedishRadioSpeech(
          ttsAi,
          parsed.spokenResponse,
          typeof body.voiceName === "string" && body.voiceName.trim() ? body.voiceName.trim() : DEFAULT_TTS_VOICE
        );
        audioBase64 = ttsAudio.audioBase64;
        audioMimeType = ttsAudio.audioMimeType;
        ttsFallbackReason = ttsAudio.ttsFallbackReason;
      }

      res.json({
        ...parsed,
        audioBase64,
        audioMimeType,
        ttsFallbackReason,
      });
    } catch (err) {
      const { status, message } = extractStatusAndMessage(err);
      console.error("Server /api/ai-rlc error:", err);
      res.status(status).json({ error: message });
    }
  });

  app.post("/api/ai-rlc-tts", async (req: Request, res: Response) => {
    try {
      const body = (req.body || {}) as { text?: string; voiceName?: string };
      const text = typeof body.text === "string" ? body.text.trim() : "";
      if (!text) {
        res.status(400).json({ error: "Saknar text i TTS-anropet." });
        return;
      }
      const ttsAi = getGeminiClient("v1beta");
      const ttsAudio = await synthesizeSwedishRadioSpeech(
        ttsAi,
        text,
        typeof body.voiceName === "string" && body.voiceName.trim() ? body.voiceName.trim() : DEFAULT_TTS_VOICE
      );
      res.json(ttsAudio);
    } catch (err) {
      const { status, message } = extractStatusAndMessage(err);
      console.info(`Server /api/ai-rlc-tts fallback (${status}): ${message}`);
      res.json({ audioBase64: null, audioMimeType: null, ttsFallbackReason: "unavailable" });
    }
  });

  const distDir = path.join(__dirname, "dist");
  const distIndex = path.join(distDir, "index.html");
  const isDev = process.env.NODE_ENV === "development" || !fs.existsSync(distIndex);

  if (isDev) {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    app.use(express.static(distDir));
    app.get("/manifest.json", (_req: Request, res: Response) => {
      const target = fs.existsSync(path.join(distDir, "manifest.json"))
        ? path.join(distDir, "manifest.json")
        : path.join(__dirname, "manifest.json");
      res.sendFile(target);
    });
    app.get("/sw.js", (_req: Request, res: Response) => {
      const target = fs.existsSync(path.join(distDir, "sw.js"))
        ? path.join(distDir, "sw.js")
        : path.join(__dirname, "sw.js");
      res.type("application/javascript").sendFile(target);
    });
    app.use((_req: Request, res: Response) => {
      res.sendFile(distIndex);
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Rakel simulator server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error("Failed to start server:", err);
  process.exit(1);
});
