import express from "express";
import cors from "cors";
import multer from "multer";
import dotenv from "dotenv";
import { GoogleGenAI, Type } from "@google/genai";
import { applyEvidenceGate } from "./evidenceGate.js";

dotenv.config();

const app = express();
const GEMINI_API_KEY = process.env.GEMINI_API_KEY || "";
const GEMINI_MODEL = process.env.GEMINI_MODEL || "gemini-3.5-flash-lite";
const GEMINI_VISION_MODEL = process.env.GEMINI_VISION_MODEL || GEMINI_MODEL;

// Verifier & triple-check settings (defaults reuse the active model with separate QA jobs)
const ENABLE_VERIFIER = String(process.env.ENABLE_VERIFIER ?? "true").trim().toLowerCase() !== "false";
const VERIFIER_MODEL = String(process.env.VERIFIER_MODEL || "").trim(); // Empty = reuse active draft model
const VERIFIER_MODE = String(process.env.VERIFIER_MODE || "smart").trim().toLowerCase(); // "smart" | "always"
const DRAFT_THINKING_LEVEL = String(process.env.DRAFT_THINKING_LEVEL || "LOW").trim().toUpperCase();
const VERIFIER_THINKING_LEVEL = String(process.env.VERIFIER_THINKING_LEVEL || "MEDIUM").trim().toUpperCase();

// Triple-check settings: Blind Draft A + Blind Draft B -> Pass 3 Judge (reuses existing sparse-patch verifier)
const ENABLE_TRIPLE_CHECK = String(process.env.ENABLE_TRIPLE_CHECK ?? "true").trim().toLowerCase() !== "false";
const SECOND_DRAFT_MODEL = String(process.env.SECOND_DRAFT_MODEL || "").trim(); // Empty = reuse active draft model
const SECOND_DRAFT_THINKING_LEVEL = String(process.env.SECOND_DRAFT_THINKING_LEVEL || DRAFT_THINKING_LEVEL).trim().toUpperCase();
const JUDGE_ONLY_ON_DISAGREEMENT = String(process.env.JUDGE_ONLY_ON_DISAGREEMENT ?? "false").trim().toLowerCase() === "true";
const TRIPLE_CHECK_BUDGET_MS = Math.max(15000, Number(process.env.TRIPLE_CHECK_BUDGET_MS) || 55000);

const PORT = Number(process.env.PORT) || 3000;
const MAX_UPLOAD_BYTES = 10 * 1024 * 1024; // 10 MB per image
const MAX_INVESTIGATION_STATE_CHARS = 65536; // Matches MechanixCloud.kt MAX_INVESTIGATION_STATE_CHARS
const LOOP_BREAKER_MIN_TEXT_TURNS = 8;
const LOOP_BREAKER_MAX_TURNS = 10;
const LOOP_BREAKER_STALL_TURNS = 2;

if (!GEMINI_API_KEY) {
  console.warn(
    "WARNING: GEMINI_API_KEY is missing from environment variables. AI endpoints will return a configuration error until it is set."
  );
}

const ai = new GoogleGenAI({ apiKey: GEMINI_API_KEY });

const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: MAX_UPLOAD_BYTES,
    files: 2, // image (current turn) + optional previousImage (reference only)
    fields: 30,
    fieldSize: 2 * 1024 * 1024, // 2 MB per text field (room for longer history JSON)
  },
  fileFilter: (_req, file, cb) => {
    const mime = String(file?.mimetype || "").toLowerCase();
    if (mime.startsWith("image/") || mime === "application/octet-stream") {
      cb(null, true);
    } else {
      cb(new Error("INVALID_IMAGE_TYPE"));
    }
  },
});

app.use(cors());
app.use(express.json({ limit: "1mb" }));

// Optional: Add vetted partner shops here later to pin them to the top of /mechanics
// Format: { name, specialty, areaNote, mapQuery, isPartner: true, isSearchSuggestion: false }
const PARTNER_SHOPS = [];

const DEFAULT_DO_NOT_DRIVE_WARNING =
  "SAFETY WARNING: Shut off the engine and do not drive this vehicle until a qualified technician checks and resolves this issue.";

const DEFAULT_MEDIUM_CAUTION =
  "Avoid driving until this issue is checked, as power loss or stalling can happen unexpectedly.";

const DEFAULT_DIY_VERIFICATION_DISCLAIMER =
  "AI-generated guide — not verified against factory service manuals. Verify exact fluid types, capacities, torque specs, and procedures in your vehicle's owner's manual or factory service manual before buying parts or starting work.";

const DEFAULT_TEST_VERIFICATION_DISCLAIMER =
  "Diagnostic check only — not a final repair. Verify steps in your vehicle's service manual and stop immediately if you notice fuel leaks, exposed wiring, or unsafe conditions.";

const VALID_SEVERITIES = new Set(["LOW", "MEDIUM", "DO_NOT_DRIVE"]);
const VALID_CHOICES = new Set(["DIY", "MECHANIC"]);
const VALID_BASIC_CHECK_STATUSES = new Set(["NEEDED", "COMPLETED", "NOT_APPLICABLE"]);
const VALID_FLUID_LEVEL_STATUSES = new Set([
  "LOW",
  "NORMAL",
  "HIGH",
  "UNCLEAR",
  "NOT_APPLICABLE",
]);
const VALID_BATTERY_CHECK_STATUSES = new Set([
  "CLAMP_OFF_OR_LOOSE",
  "CORRODED",
  "OK_SEATED",
  "UNCLEAR",
  "NOT_APPLICABLE",
]);
const VALID_DIAGNOSTIC_STATUSES = new Set([
  "CLARIFYING",
  "PART_LOCATION",
  "PRELIMINARY_OPTIONS",
  "CONFIRMED",
]);
const VALID_DIAGNOSTIC_PHASES = new Set([
  "GATHERING_SYMPTOMS",
  "NARROWING_HYPOTHESES",
  "VERIFYING_LEAD_CAUSE",
  "CONFIRMED",
  "INCONCLUSIVE_INSPECT_SHOP",
  "PART_LOCATION",
  "SAFETY_STOP",
]);
const VALID_THINKING_LEVELS = new Set(["MINIMAL", "LOW", "MEDIUM", "HIGH", "XHIGH"]);

const KNOWN_VEHICLE_MAKES = [
  "Mercedes-Benz",
  "Mercedes",
  "Volkswagen",
  "Mitsubishi",
  "Chevrolet",
  "Chevy",
  "Toyota",
  "Lexus",
  "Honda",
  "Acura",
  "Nissan",
  "Infiniti",
  "Mazda",
  "Subaru",
  "Hyundai",
  "Kia",
  "Genesis",
  "Ford",
  "GMC",
  "Dodge",
  "Ram",
  "Jeep",
  "Chrysler",
  "Buick",
  "Cadillac",
  "Lincoln",
  "VW",
  "Audi",
  "BMW",
  "Porsche",
  "Volvo",
  "Mini",
  "Suzuki",
  "Tesla",
  "Rivian",
  "Lucid",
];

// Matches explicit requests to see how to run a diagnostic check (including minor typos).
const TEST_HOWTO_EXPLICIT_RE =
  /\b(?:how\s+(?:do|can|should|would)\s+i\s+(?:do|doo|check|test|verify|inspect|measure|listen|tell|run)|(?:don'?t|dont|idk|dunno|not\s+sure|no\s+idea)\s+(?:know\s+)?how\s+to\s+(?:do|doo|check|test|verify|inspect|measure|run))\b/i;

// Matches short phrases like "I don't know how" when a suggested or pending test is active.
const TEST_HOWTO_SHORT_RE =
  /\b(?:(?:i\s+)?(?:don'?t|dont|dunno)\s+(?:know\s+)?how|idk\s+how|not\s+sure\s+how|no\s+idea\s+how|show\s+me\s+how|walk\s+me\s+through|guide\s+me\s+through|teach\s+me\s+how|how\s+to\s+(?:do|doo)\s+(?:this|that|it)|never\s+done\s+(?:this|that|one|a\s+test))\b(?!\s+(?:to\s+)?(?:fix|replace|repair|buy|order|pay|afford))/i;

const TEST_RESULT_MESSAGE_RE =
  /^\s*(?:test\s+result|couldn'?t\s+complete\s+test)\s*\(([^)]+)\)/i;

// =========================================================
// UPLOAD, JSON, THINKING & ERROR HELPERS
// =========================================================

function buildThinkingConfig(level) {
  const normalized = String(level || "").trim().toUpperCase();
  if (!normalized || normalized === "DEFAULT" || !VALID_THINKING_LEVELS.has(normalized)) {
    return {};
  }
  return { thinkingConfig: { thinkingLevel: normalized } };
}

function detectImageMimeType(buffer) {
  if (!Buffer.isBuffer(buffer) || buffer.length < 12) return null;

  if (buffer[0] === 0xff && buffer[1] === 0xd8 && buffer[2] === 0xff) {
    return "image/jpeg";
  }
  if (
    buffer[0] === 0x89 &&
    buffer[1] === 0x50 &&
    buffer[2] === 0x4e &&
    buffer[3] === 0x47
  ) {
    return "image/png";
  }
  if (buffer.subarray(0, 4).toString("ascii") === "GIF8") {
    return "image/gif";
  }
  if (
    buffer.subarray(0, 4).toString("ascii") === "RIFF" &&
    buffer.subarray(8, 12).toString("ascii") === "WEBP"
  ) {
    return "image/webp";
  }
  if (buffer.subarray(4, 8).toString("ascii") === "ftyp") {
    const brand = buffer.subarray(8, 12).toString("ascii").toLowerCase();
    const heifBrands = new Set([
      "heic",
      "heix",
      "hevc",
      "hevx",
      "heim",
      "heis",
      "hevm",
      "hevs",
      "mif1",
      "msf1",
    ]);
    if (heifBrands.has(brand)) return "image/heic";
    if (brand === "avif" || brand === "avis") return "image/avif";
  }

  return null;
}

function handleImageUpload(req, res, next) {
  const fieldsHandler = upload.fields([
    { name: "image", maxCount: 1 },
    { name: "previousImage", maxCount: 1 },
  ]);

  fieldsHandler(req, res, (err) => {
    if (err) {
      if (err instanceof multer.MulterError) {
        if (err.code === "LIMIT_FILE_SIZE") {
          return res.status(400).json({
            error: "Photo is too large (max 10 MB). Please choose a smaller photo.",
          });
        }
        if (err.code === "LIMIT_UNEXPECTED_FILE" || err.code === "LIMIT_FILE_COUNT") {
          return res.status(400).json({
            error: "Attach at most one current photo ('image') and one reference photo ('previousImage').",
          });
        }
        if (err.code === "LIMIT_FIELD_VALUE" || err.code === "LIMIT_FIELD_COUNT") {
          return res.status(400).json({
            error: "Request payload is too large. Please start a new chat thread.",
          });
        }
        return res.status(400).json({
          error: "Could not process the uploaded photo. Please attach a valid image.",
        });
      }
      if (err.message === "INVALID_IMAGE_TYPE") {
        return res.status(400).json({
          error: "Unsupported file type. Please attach a JPEG, PNG, or WebP photo.",
        });
      }
      return res.status(400).json({ error: "Invalid image upload." });
    }

    const files = req.files && typeof req.files === "object" ? req.files : {};
    const currentFile = Array.isArray(files.image) ? files.image[0] : null;
    const previousFile = Array.isArray(files.previousImage) ? files.previousImage[0] : null;

    if (currentFile) {
      const detectedMime = detectImageMimeType(currentFile.buffer);
      if (!detectedMime) {
        return res.status(400).json({
          error: "Unsupported or corrupted image file. Please attach a JPEG, PNG, or WebP photo.",
        });
      }
      currentFile.validatedMimeType = detectedMime;
      req.currentImage = currentFile;
    } else {
      req.currentImage = null;
    }

    if (previousFile) {
      const detectedMime = detectImageMimeType(previousFile.buffer);
      if (!detectedMime) {
        return res.status(400).json({
          error: "Unsupported or corrupted reference image file.",
        });
      }
      previousFile.validatedMimeType = detectedMime;
      req.previousImage = previousFile;
    } else {
      req.previousImage = null;
    }

    next();
  });
}

function ensureApiKey(res) {
  if (!GEMINI_API_KEY) {
    res.status(503).json({
      error: "Server is missing GEMINI_API_KEY configuration. Add it to .env and restart the server.",
    });
    return false;
  }
  return true;
}

function isTransientAiError(err) {
  const raw = (err?.message || String(err)).toLowerCase();
  return (
    raw.includes("503") ||
    raw.includes("429") ||
    raw.includes("overloaded") ||
    raw.includes("unavailable") ||
    raw.includes("resource_exhausted") ||
    raw.includes("fetch failed") ||
    raw.includes("econnreset") ||
    raw.includes("socket hang up")
  );
}

function formatFriendlyError(err, modelUsed = GEMINI_MODEL) {
  const raw = String(err?.message || err || "");
  const lower = raw.toLowerCase();

  if (lower.includes("missing_api_key") || lower.includes("api key not valid") || lower.includes("401")) {
    return "Server AI authentication failed — check GEMINI_API_KEY in .env.";
  }
  if (lower.includes("ai_empty_response")) {
    return "The AI returned an empty or blocked response — please rephrase or try a different photo.";
  }
  if (lower.includes("ai_invalid_json")) {
    return "The AI returned an unreadable response — please tap Send to try again.";
  }
  if (isTransientAiError(err) || lower.includes("etimedout") || lower.includes("timeout")) {
    return "AI servers are temporarily busy — please tap Send to try again.";
  }
  if (lower.includes("not found") && lower.includes("model")) {
    return `Configured AI model (${modelUsed}) was not found — check GEMINI_MODEL / GEMINI_VISION_MODEL / SECOND_DRAFT_MODEL / VERIFIER_MODEL in .env.`;
  }
  return "Something went wrong on the server — please try again.";
}

async function generateWithRetry(params, maxRetries = 2) {
  const startTime = Date.now();
  const retryBudgetMs = 25000;
  let lastErr;

  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      return await ai.models.generateContent(params);
    } catch (err) {
      lastErr = err;
      const elapsed = Date.now() - startTime;
      if (attempt < maxRetries && isTransientAiError(err) && elapsed < retryBudgetMs) {
        const delayMs = 800 * (attempt + 1);
        await new Promise((resolve) => setTimeout(resolve, delayMs));
        continue;
      }
      throw err;
    }
  }
  throw lastErr;
}

function parseAiJson(response) {
  const rawText = typeof response?.text === "string" ? response.text.trim() : "";
  if (!rawText) {
    const finishReason = response?.candidates?.[0]?.finishReason || "unknown";
    throw new Error(`AI_EMPTY_RESPONSE (${finishReason})`);
  }

  const cleaned = rawText
    .replace(/^```(?:json)?\s*/i, "")
    .replace(/\s*```$/i, "")
    .trim();

  let parsed;
  try {
    parsed = JSON.parse(cleaned);
  } catch {
    throw new Error("AI_INVALID_JSON");
  }

  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error("AI_INVALID_JSON");
  }
  return parsed;
}

function sanitizeHistoryArray(raw) {
  let list = [];
  if (Array.isArray(raw)) {
    list = raw;
  } else if (typeof raw === "string" && raw.trim()) {
    try {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) list = parsed;
    } catch {
      list = [];
    }
  }

  return list
    .filter((entry) => entry && typeof entry === "object" && !Array.isArray(entry))
    .map((entry) => ({
      role: String(entry.role || "").trim() || "User",
      text: String(entry.text || "").trim(),
    }))
    .filter((entry) => entry.text.length > 0);
}

function normalizeComparableText(text) {
  return String(text || "")
    .replace(/\s*\[photo observation:[^\]]*\]\s*/gi, " ")
    .replace(/\s*\[(?:fluid|battery)\s+status:[^\]]*\]\s*/gi, " ")
    .replace(/\s*\[photo attached\]\s*$/i, "")
    .replace(/\s+/g, " ")
    .trim()
    .toLowerCase();
}

function stripStatusTags(text) {
  return String(text || "")
    .replace(/\s*\[(?:fluid|battery)\s+status:\s*[A-Z_]+\]\s*/gi, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function splitHistoryAndCurrentTurn(historyEntries, latestMessage) {
  const latestNorm = normalizeComparableText(latestMessage);
  let priorHistory = historyEntries;

  if (historyEntries.length > 0 && latestNorm) {
    const last = historyEntries[historyEntries.length - 1];
    const lastIsUser = last.role.toLowerCase() === "user";
    if (lastIsUser && normalizeComparableText(last.text) === latestNorm) {
      priorHistory = historyEntries.slice(0, -1);
    }
  }

  const priorUserTexts = priorHistory
    .filter((h) => h.role.toLowerCase() === "user")
    .map((h) => h.text);

  return {
    priorHistory,
    priorUserTexts,
    userTurnCount: priorUserTexts.length + 1,
  };
}

function formatHistoryForPrompt(priorHistory, { hasCurrentImage, hasPreviousImage }) {
  if (priorHistory.length === 0) return "None (first message)";

  return priorHistory
    .map((h) => {
      let text = h.text;
      const isAi = h.role.toLowerCase() !== "user";
      if (isAi) {
        if (hasCurrentImage) {
          text = text.replace(/\s*\[Photo observation:[^\]]*\]/gi, "").trim();
        } else if (hasPreviousImage) {
          text = text.replace(
            /\[Photo observation:\s*([^\]]+)\]/gi,
            "[Earlier text note — verify directly against the attached reference photo and the user's latest correction: $1]"
          );
        }
      }
      return `${h.role}: ${text}`;
    })
    .filter((line) => line.trim().length > 0)
    .join("\n");
}

function toStringArray(raw) {
  if (!Array.isArray(raw)) return [];
  return raw.map((item) => String(item ?? "").trim()).filter(Boolean);
}

function dedupeStringArray(raw, maxLen = null) {
  const seen = new Set();
  const out = [];
  for (const item of toStringArray(raw)) {
    const key = item.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(item);
    if (maxLen && out.length >= maxLen) break;
  }
  return out;
}

function clampConfidence(raw) {
  const num = Number(raw);
  if (!Number.isFinite(num)) return 0;
  return Math.max(0, Math.min(100, Math.round(num)));
}

function normalizeDiagnosticPhase(raw) {
  const cleaned = String(raw || "").trim().toUpperCase();
  return VALID_DIAGNOSTIC_PHASES.has(cleaned) ? cleaned : "";
}

function sanitizeSuggestedTest(raw, { fallback = null } = {}) {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
  const title = String(raw.title || "").trim().slice(0, 120);
  const reason = String(raw.reason || "").trim().slice(0, 280);
  const quickResults = dedupeStringArray(raw.quickResults, 4)
    .map((item) => item.slice(0, 100))
    .filter(Boolean);

  if (!title) return null;

  return {
    title,
    reason: reason || fallback?.reason || "",
    quickResults:
      quickResults.length > 0
        ? quickResults
        : Array.isArray(fallback?.quickResults)
        ? fallback.quickResults.slice(0, 4)
        : [],
    autoOpenGuide: false,
  };
}

function extractTestTitleFromResultMessage(message) {
  const match = TEST_RESULT_MESSAGE_RE.exec(String(message || ""));
  return match ? match[1].trim() : "";
}

function isTestResultMessage(message) {
  return Boolean(extractTestTitleFromResultMessage(message));
}

function userRequestedTestHowTo(message, { hasActiveOrPriorTest = false } = {}) {
  const text = String(message || "").trim();
  if (!text || isTestResultMessage(text)) return false;
  if (TEST_HOWTO_EXPLICIT_RE.test(text)) return true;
  if (hasActiveOrPriorTest && TEST_HOWTO_SHORT_RE.test(text)) return true;
  return false;
}

function sanitizeBoundingBox(rawBox, hasCurrentImage, aiHasTargetBox) {
  const zeroBox = { ymin: 0, xmin: 0, ymax: 0, xmax: 0 };
  if (!hasCurrentImage || !aiHasTargetBox || !rawBox || typeof rawBox !== "object") {
    return { hasTargetBox: false, box: zeroBox };
  }

  let rawYmin = Number(rawBox.ymin);
  let rawXmin = Number(rawBox.xmin);
  let rawYmax = Number(rawBox.ymax);
  let rawXmax = Number(rawBox.xmax);

  if (
    !Number.isFinite(rawYmin) ||
    !Number.isFinite(rawXmin) ||
    !Number.isFinite(rawYmax) ||
    !Number.isFinite(rawXmax)
  ) {
    return { hasTargetBox: false, box: zeroBox };
  }

  const allUnitRange =
    rawYmin >= 0 && rawYmin <= 1 &&
    rawXmin >= 0 && rawXmin <= 1 &&
    rawYmax >= 0 && rawYmax <= 1 &&
    rawXmax >= 0 && rawXmax <= 1;
  if (allUnitRange && Math.abs(rawYmax - rawYmin) > 0.01 && Math.abs(rawXmax - rawXmin) > 0.01) {
    rawYmin *= 1000;
    rawXmin *= 1000;
    rawYmax *= 1000;
    rawXmax *= 1000;
  }

  const clamp = (v) => Math.max(0, Math.min(1000, v));
  const ymin = clamp(Math.min(rawYmin, rawYmax));
  const ymax = clamp(Math.max(rawYmin, rawYmax));
  const xmin = clamp(Math.min(rawXmin, rawXmax));
  const xmax = clamp(Math.max(rawXmin, rawXmax));

  if (xmax - xmin < 10 || ymax - ymin < 10) {
    return { hasTargetBox: false, box: zeroBox };
  }

  return {
    hasTargetBox: true,
    box: { ymin, xmin, ymax, xmax },
  };
}

function sanitizeOptionSummary(raw, listKey) {
  const obj = raw && typeof raw === "object" ? raw : {};
  return {
    difficultyTag: String(obj.difficultyTag || "VARIES").trim() || "VARIES",
    workSummary: String(obj.workSummary || "").trim(),
    [listKey]: toStringArray(obj[listKey]),
  };
}

function parseBooleanFlag(val) {
  if (val === true) return true;
  if (typeof val === "string") return val.trim().toLowerCase() === "true";
  return false;
}

function parseOptionalBoolean(val) {
  if (val === true || val === false) return val;
  if (typeof val === "string") {
    const norm = val.trim().toLowerCase();
    if (norm === "true") return true;
    if (norm === "false") return false;
  }
  return null;
}

function matchesUnnegated(text, pattern, negatedPrefixWindow = 40) {
  const flags = pattern.flags.includes("g") ? pattern.flags : pattern.flags + "g";
  const re = new RegExp(pattern.source, flags);
  let m;
  while ((m = re.exec(text)) !== null) {
    const start = Math.max(0, m.index - negatedPrefixWindow);
    const before = text.slice(start, m.index);
    if (
      /\b(?:no|not|never|without|isn't|aren't|doesn't|didn't|wasn't|don't|none)\s+(?:[\w']+\s+){0,3}$/.test(
        before
      )
    ) {
      continue;
    }
    return true;
  }
  return false;
}

// =========================================================
// V3 / V4 INVESTIGATION STATE HELPERS
// =========================================================

function createEmptyInvestigationState() {
  return {
    phase: "",
    leadingHypothesis: "",
    alternateHypotheses: [],
    ruledOut: [],
    confirmedFacts: [],
    openQuestions: [],
    questionsAsked: [],
    pendingTest: null,
    turnsInvestigating: 0,
    turnsWithoutProgress: 0,
    lastConfidence: 0,
    fluidLevelStatus: "NOT_APPLICABLE",
    batteryCheckStatus: "NOT_APPLICABLE",
    basicChecksStatus: "NOT_APPLICABLE",
  };
}

function parsePriorInvestigationState(raw) {
  const empty = createEmptyInvestigationState();
  const trimmed = typeof raw === "string" ? raw.trim() : "";
  if (!trimmed || !trimmed.startsWith("{") || trimmed.length > MAX_INVESTIGATION_STATE_CHARS) {
    return empty;
  }

  let obj;
  try {
    obj = JSON.parse(trimmed);
  } catch {
    return empty;
  }

  if (!obj || typeof obj !== "object" || Array.isArray(obj)) {
    return empty;
  }

  const rawFluid = String(obj.fluidLevelStatus || "").trim().toUpperCase();
  const rawBattery = String(obj.batteryCheckStatus || "").trim().toUpperCase();
  const rawBasic = String(obj.basicChecksStatus || "").trim().toUpperCase();
  const rawTurns = Number(obj.turnsInvestigating);
  const rawStalled = Number(obj.turnsWithoutProgress);
  const sanitizedPendingTest = sanitizeSuggestedTest(obj.pendingTest);

  return {
    phase: normalizeDiagnosticPhase(obj.phase),
    leadingHypothesis: String(obj.leadingHypothesis || "").trim().slice(0, 200),
    alternateHypotheses: dedupeStringArray(obj.alternateHypotheses, 3),
    ruledOut: dedupeStringArray(obj.ruledOut, 8),
    confirmedFacts: dedupeStringArray(obj.confirmedFacts, 10),
    openQuestions: dedupeStringArray(obj.openQuestions, 3),
    questionsAsked: dedupeStringArray(obj.questionsAsked, 12),
    pendingTest: sanitizedPendingTest
      ? {
          title: sanitizedPendingTest.title,
          reason: sanitizedPendingTest.reason,
          quickResults: sanitizedPendingTest.quickResults,
        }
      : null,
    turnsInvestigating: Number.isFinite(rawTurns) && rawTurns >= 0 ? Math.trunc(rawTurns) : 0,
    turnsWithoutProgress: Number.isFinite(rawStalled) && rawStalled >= 0 ? Math.trunc(rawStalled) : 0,
    lastConfidence: clampConfidence(obj.lastConfidence),
    fluidLevelStatus: VALID_FLUID_LEVEL_STATUSES.has(rawFluid) ? rawFluid : "NOT_APPLICABLE",
    batteryCheckStatus: VALID_BATTERY_CHECK_STATUSES.has(rawBattery) ? rawBattery : "NOT_APPLICABLE",
    basicChecksStatus: VALID_BASIC_CHECK_STATUSES.has(rawBasic) ? rawBasic : "NOT_APPLICABLE",
  };
}

function formatInvestigationStateForPrompt(state) {
  const lines = [];
  if (state.phase) lines.push(`- Prior phase: ${state.phase}`);
  if (state.leadingHypothesis) {
    lines.push(`- Prior leading hypothesis: ${state.leadingHypothesis} (last confidence: ${state.lastConfidence}%)`);
  }
  if (state.alternateHypotheses.length > 0) {
    lines.push(`- Alternate suspects: ${state.alternateHypotheses.join("; ")}`);
  }
  if (state.confirmedFacts.length > 0) {
    lines.push(`- Confirmed facts so far: ${state.confirmedFacts.join(" | ")}`);
  }
  if (state.ruledOut.length > 0) {
    lines.push(`- Already ruled out (do NOT revisit without fresh conflicting evidence): ${state.ruledOut.join(" | ")}`);
  }
  if (state.questionsAsked.length > 0) {
    lines.push(`- Questions already asked (do NOT repeat): ${state.questionsAsked.join(" | ")}`);
  }
  if (state.pendingTest?.title) {
    lines.push(
      `- Pending diagnostic test offered last turn: "${state.pendingTest.title}"${state.pendingTest.reason ? ` (${state.pendingTest.reason})` : ""}`
    );
  }
  if (state.turnsWithoutProgress > 0) {
    lines.push(`- Consecutive stalled turns: ${state.turnsWithoutProgress}`);
  }
  return lines.length > 0 ? lines.join("\n") : "None yet (fresh investigation)";
}

function trimInvestigationStateToLimit(state) {
  let json = JSON.stringify(state);
  if (json.length <= MAX_INVESTIGATION_STATE_CHARS) return json;

  const trimmed = {
    ...state,
    leadingHypothesis: String(state.leadingHypothesis || "").slice(0, 140),
    alternateHypotheses: state.alternateHypotheses.slice(0, 3).map((s) => s.slice(0, 100)),
    ruledOut: state.ruledOut.slice(-6).map((s) => s.slice(0, 120)),
    confirmedFacts: state.confirmedFacts.slice(-6).map((s) => s.slice(0, 140)),
    openQuestions: state.openQuestions.slice(0, 3).map((s) => s.slice(0, 120)),
    questionsAsked: state.questionsAsked.slice(-8).map((s) => s.slice(0, 120)),
    pendingTest: state.pendingTest
      ? {
          title: String(state.pendingTest.title || "").slice(0, 100),
          reason: String(state.pendingTest.reason || "").slice(0, 160),
          quickResults: dedupeStringArray(state.pendingTest.quickResults, 4),
        }
      : null,
  };
  json = JSON.stringify(trimmed);
  if (json.length <= MAX_INVESTIGATION_STATE_CHARS) return json;

  return JSON.stringify({
    phase: trimmed.phase,
    leadingHypothesis: trimmed.leadingHypothesis,
    turnsInvestigating: trimmed.turnsInvestigating,
    turnsWithoutProgress: trimmed.turnsWithoutProgress,
    lastConfidence: trimmed.lastConfidence,
    fluidLevelStatus: trimmed.fluidLevelStatus,
    batteryCheckStatus: trimmed.batteryCheckStatus,
    basicChecksStatus: trimmed.basicChecksStatus,
  });
}

function buildUpdatedInvestigationState({
  priorState,
  data,
  confirmedFactsUpdate,
  ruledOutCauses,
  userTurnCount,
  nextTurnsWithoutProgress,
  completedTestTitle,
}) {
  const mergedConfirmedFacts = dedupeStringArray(
    [...priorState.confirmedFacts, ...confirmedFactsUpdate].slice(-10),
    10
  );
  const mergedRuledOut = dedupeStringArray(
    [...priorState.ruledOut, ...ruledOutCauses].slice(-8),
    8
  );
  const mergedQuestionsAsked = dedupeStringArray(
    [...priorState.questionsAsked, ...data.whatsNeeded].slice(-12),
    12
  );

  let nextPendingTest = null;
  if (data.suggestedTest?.title) {
    nextPendingTest = {
      title: data.suggestedTest.title,
      reason: data.suggestedTest.reason || "",
      quickResults: data.suggestedTest.quickResults || [],
    };
  } else if (
    !completedTestTitle &&
    priorState.pendingTest?.title &&
    (data.diagnosticStatus === "CLARIFYING" || data.diagnosticStatus === "PART_LOCATION")
  ) {
    nextPendingTest = priorState.pendingTest;
  }

  const state = {
    phase: data.diagnosticPhase,
    leadingHypothesis: String(data.primaryDiagnosis || "").trim().slice(0, 200),
    alternateHypotheses: dedupeStringArray(data.possibleProblems, 3),
    ruledOut: mergedRuledOut,
    confirmedFacts: mergedConfirmedFacts,
    openQuestions:
      data.diagnosticStatus === "CLARIFYING" || data.diagnosticStatus === "PART_LOCATION"
        ? dedupeStringArray(data.whatsNeeded, 3)
        : [],
    questionsAsked: mergedQuestionsAsked,
    pendingTest: nextPendingTest,
    turnsInvestigating: userTurnCount,
    turnsWithoutProgress: nextTurnsWithoutProgress,
    lastConfidence: data.confidence,
    fluidLevelStatus:
      data.fluidLevelStatus !== "NOT_APPLICABLE"
        ? data.fluidLevelStatus
        : priorState.fluidLevelStatus,
    batteryCheckStatus:
      data.batteryCheckStatus !== "NOT_APPLICABLE"
        ? data.batteryCheckStatus
        : priorState.batteryCheckStatus,
    basicChecksStatus:
      data.basicChecksStatus !== "NOT_APPLICABLE"
        ? data.basicChecksStatus
        : priorState.basicChecksStatus,
  };

  return trimInvestigationStateToLimit(state);
}

// =========================================================
// SAFETY & ACCURACY HELPERS
// =========================================================

function isValidVehicleInfo(raw) {
  const trimmed = String(raw || "").trim();
  if (!trimmed || trimmed.toLowerCase() === "unknown vehicle") return false;

  const yearMatch = trimmed.match(/\b(19|20)\d{2}\b/);
  if (!yearMatch) return false;

  const year = Number(yearMatch[0]);
  const maxYear = new Date().getFullYear() + 2;
  if (!Number.isFinite(year) || year < 1950 || year > maxYear) return false;

  const tokens = trimmed.split(/\s+/).filter((t) => /[a-z0-9]/i.test(t));
  return tokens.length >= 3;
}

function detectHardSafetyRedFlag(sources = []) {
  const combined = sources
    .map((s) => String(s || ""))
    .join(" \n ")
    .toLowerCase();

  if (!combined.trim()) return null;

  const directRules = [
    {
      pattern:
        /\b(?:low\s+oil\s+pressure|no\s+oil\s+pressure(?!\s+(?:warning\s+)?(?:light|lamp|indicator))|no\s+oil\s+on\s+(?:the\s+)?dipstick|dipstick\s+is\s+(?:completely\s+)?dry)\b/i,
      warning:
        "SAFETY WARNING: Shut off the engine immediately and do not drive. Running with low or lost oil pressure can destroy the engine within seconds.",
    },
    {
      pattern:
        /\b(?:no\s+brakes\b(?!\s+(?:issues?|problems?|warnings?|lights?|noises?|squeaks?|squealing))|brakes?\s+(?:completely\s+)?failed|brake\s+pedal\s+(?:goes|went|sinks|sank|drops|dropped)\s+(?:all\s+the\s+way\s+)?to\s+the\s+floor|lost\s+brakes?|brake\s+line\s+(?:ruptured|burst|snapped|broke|leaking))\b/i,
      warning:
        "SAFETY WARNING: Do not drive this vehicle. Brake failure makes it unsafe to stop — arrange a tow to a qualified shop.",
    },
    {
      pattern:
        /\b(?:lost\s+steering|steering\s+(?:failed|locked|disconnected)|(?:inner|outer)\s+tie\s+rod\s+(?:snapped|broke|separated|detached)|ball\s+joint\s+(?:snapped|broke|separated|popped\s+out)|wheel\s+(?:is\s+)?about\s+to\s+fall\s+off|wheel\s+came\s+off)\b/i,
      warning:
        "SAFETY WARNING: Do not drive this vehicle. A steering or wheel-retention failure can cause sudden loss of control — arrange a tow.",
    },
    {
      pattern:
        /\b(?:temperature\s+gauge\s+(?:is\s+)?in\s+the\s+red|temp\s+gauge\s+(?:pegged|in\s+the\s+red)|red[\s-]*line(?:d)?\s+temp|coolant\s+boiling\s+over)\b/i,
      warning:
        "SAFETY WARNING: Pull over, shut off the engine, and do not drive or open the radiator cap while hot. Severe overheating can cause burns and engine damage.",
    },
    {
      pattern:
        /\b(?:engine\s+fire|on\s+fire|flames?\s+(?:under|from|in)\s+(?:the\s+)?(?:hood|car|engine)|airbags?\s+deployed)\b/i,
      warning:
        "SAFETY WARNING: Stop immediately, exit the vehicle, stay well clear, and call emergency services if there is fire or active smoke.",
    },
    {
      pattern: /\b(?:car\s+fell\s+off\s+(?:the\s+)?jack|jack\s+(?:failed|collapsed|slipped))\b/i,
      warning:
        "SAFETY WARNING: Do not get under the vehicle. Ensure everyone is clear and call emergency help if anyone is injured.",
    },
  ];

  for (const rule of directRules) {
    if (rule.pattern.test(combined)) return rule.warning;
  }

  const negatedRules = [
    {
      pattern:
        /\b(?:bone[\s-]*dry\s+(?:oil\s+)?dipstick|dry\s+oil\s+dipstick|empty\s+(?:engine\s+)?oil|zero\s+oil|oil\s+(?:pressure\s+)?(?:warning\s+)?light|check\s+oil\s+light)\b/i,
      warning:
        "SAFETY WARNING: Shut off the engine immediately and do not drive until the oil level and oil pressure issue are checked.",
    },
    {
      pattern:
        /\b(?:fuel\s+leak|gas(?:oline)?\s+(?:is\s+)?(?:leaking|dripping|pouring|spraying)|raw\s+(?:gas|fuel)|brake\s+fluid\s+leak|brake\s+fluid\s+(?:is\s+)?(?:leaking|dripping|pouring|spraying))\b/i,
      warning:
        "SAFETY WARNING: Do not drive or start the engine. A fuel or brake fluid leak is a serious fire or braking hazard — arrange a tow.",
    },
    {
      pattern:
        /\b(?:severe(?:ly)?\s+overheating|steam\s+(?:pouring|coming|billowing)\s+(?:out|from)|smoke\s+(?:pouring|coming|billowing)\s+(?:out|from)\s+(?:the\s+)?(?:hood|engine|battery))\b/i,
      warning:
        "SAFETY WARNING: Shut off the engine and do not drive. Keep the hood closed while steaming heavily until it cools down, and arrange a tow.",
    },
    {
      pattern:
        /\b(?:flashing\s+check\s+engine\s+light|check\s+engine\s+light\s+(?:is\s+)?(?:flashing|blinking)|cel\s+(?:is\s+)?(?:flashing|blinking))\b/i,
      warning:
        "SAFETY WARNING: A flashing check engine light signals a severe misfire that can damage the engine or exhaust — stop driving safely and arrange inspection or towing.",
    },
    {
      pattern:
        /\b(?:(?:battery|cable)\s+(?:is\s+)?(?:arcing|sparking|melting|smoking|bulging|swollen|cracked)|melted\s+battery\s+cable)\b/i,
      warning:
        "SAFETY WARNING: Shut off the engine and stay clear of the battery — arcing, melting, or swelling signals a dangerous short or thermal hazard.",
    },
  ];

  for (const rule of negatedRules) {
    if (matchesUnnegated(combined, rule.pattern)) return rule.warning;
  }

  return null;
}

function isUnconfirmedChargingSuspicion(primaryDiagnosis, safetyWarningText, cautionText) {
  const combined = [primaryDiagnosis, safetyWarningText, cautionText]
    .map((s) => String(s || ""))
    .join(" \n ")
    .toLowerCase();

  const isChargingOrElectrical =
    /\b(?:charging\s+system|alternator|battery\s+light|battery\s+(?:terminal|clamp|cable|connection)|low\s+voltage|electrical\s+(?:loss|fault|issue)|discharged\s+battery|dead\s+battery|weak\s+battery)\b/.test(
      combined
    );

  if (!isChargingOrElectrical) return false;

  const hasAcuteHazard =
    /\b(?:smoke|smoking|fire|flames?|melting|melted|arcing|sparking|swollen|bulging|cracked\s+case|acid\s+leak|fuel\s+leak|brake\s+fail|no\s+brakes|lost\s+steering)\b/.test(
      combined
    );

  return !hasAcuteHazard;
}

function resolvePriorSafetyLock({ priorSafetyLockActive, priorHistory }) {
  if (priorSafetyLockActive === true) return true;
  if (priorSafetyLockActive === false) return false;

  return priorHistory.some(
    (h) =>
      h.role.toLowerCase() !== "user" &&
      h.text.includes("[SAFETY_LOCK: DO_NOT_DRIVE]")
  );
}

function isMajorOrSafetyCriticalRepair(text) {
  const lower = String(text || "").toLowerCase();
  if (!lower) return false;
  const blockedPattern =
    /\b(?:engine\s+(?:replacement|rebuild|rebuilt|teardown|overhaul|swap|hoist|block|internal)|internal\s+engine|connecting\s+rod|rod\s+bearing|main\s+bearing|crankshaft|camshaft|piston\s+ring|head\s+gasket|timing\s+(?:belt|chain)|cylinder\s+head|valve\s+(?:train|guide|seal|spring)|transmission\s+(?:replacement|rebuild|overhaul|internal)|torque\s+converter|clutch\s+replacement|differential\s+rebuild|airbag|srs\b|seatbelt\s+pretensioner|high[\s-]*voltage|hybrid\s+battery|ev\s+battery|brake\s+(?:line|hose|master\s+cylinder|booster|caliper|hydraulics?|abs\b)|steering\s+(?:rack|column|gearbox|knuckle)|rack\s+and\s+pinion|ball\s+joint|tie\s+rod|fuel\s+(?:tank|line|rail|pump\s+inside|leak)|subframe|frame\s+damage)\b/i;
  return blockedPattern.test(lower);
}

// DIY is never hard-locked; returns non-blocking advisory warning notes instead.
function evaluateDiyAccess({
  carInfo,
  diagnosis,
  confidence,
  severity,
  safetyLockActive,
  isMajorOrSafetyCritical,
  diagnosticStatus,
  diagnosticPhase,
}) {
  const upperSeverity = String(severity || "").trim().toUpperCase();
  const upperStatus = String(diagnosticStatus || "").trim().toUpperCase();
  const upperPhase = normalizeDiagnosticPhase(diagnosticPhase);
  const hasConfidence =
    confidence !== undefined &&
    confidence !== null &&
    String(confidence).trim() !== "" &&
    Number.isFinite(Number(confidence));
  const safeConfidence = hasConfidence ? clampConfidence(confidence) : null;

  let diyWarningNote = "";
  if (safetyLockActive || upperSeverity === "DO_NOT_DRIVE") {
    diyWarningNote =
      "Safety warning active (Do Not Drive). Review carefully before doing any hands-on work — a tow or qualified technician inspection is strongly recommended.";
  } else if (isMajorOrSafetyCritical || isMajorOrSafetyCriticalRepair(diagnosis)) {
    diyWarningNote =
      "Major or safety-critical system involved. This guide is provided for reference — having a qualified mechanic handle this repair is recommended.";
  } else if (upperPhase === "INCONCLUSIVE_INSPECT_SHOP") {
    diyWarningNote =
      "Root cause isn't confirmed remotely. Verify the faulty part physically before buying replacements, or consider a shop inspection first.";
  } else if (upperStatus && VALID_DIAGNOSTIC_STATUSES.has(upperStatus) && upperStatus !== "CONFIRMED") {
    diyWarningNote =
      "Preliminary diagnosis — physically confirm this issue first before buying parts or tearing anything down.";
  } else if (hasConfidence && safeConfidence < 80) {
    diyWarningNote =
      `Preliminary confidence (${safeConfidence}%). Verify the suspected fault physically before replacing parts.`;
  } else if (!isValidVehicleInfo(carInfo)) {
    diyWarningNote =
      "Year, Make, and Model weren't provided — steps and specs are general. Double-check exact fitment and procedures for your vehicle.";
  }

  return {
    diyAllowed: true,
    diyBlockedReason: "",
    diyWarningNote,
  };
}

function extractVehicleMake(carInfo) {
  const raw = String(carInfo || "").trim();
  if (!raw || raw.toLowerCase() === "unknown vehicle") return "";
  for (const make of KNOWN_VEHICLE_MAKES) {
    const pattern =
      make === "Mini"
        ? `\\bMini\\b(?!\\s*van)`
        : `\\b${make.replace(/-/g, "[-\\s]?")}\\b`;
    const re = new RegExp(pattern, "i");
    if (re.test(raw)) return make;
  }
  return "";
}

function buildMechanicSearchOptions({ carInfo, diagnosis, location, severity }) {
  const cleanLoc = String(location || "").replace(/\s+/g, " ").trim();
  const make = extractVehicleMake(carInfo);
  const diagLower = String(diagnosis || "").toLowerCase();
  const isDoNotDrive = severity === "DO_NOT_DRIVE";

  const options = [];
  const seenQueries = new Set();

  const pushUnique = (item) => {
    const key = item.mapQuery.toLowerCase();
    if (seenQueries.has(key)) return;
    seenQueries.add(key);
    options.push({
      ...item,
      isPartner: false,
      isSearchSuggestion: true,
    });
  };

  if (isDoNotDrive) {
    pushUnique({
      name: "24/7 Flatbed Towing Service",
      specialty: "Do Not Drive — arrange a tow to a qualified shop instead of driving",
      areaNote: `Opens a live map search for tow trucks near ${cleanLoc}`,
      mapQuery: "24 hour flatbed towing service",
    });
  }

  if (/\b(?:steering|tie\s+rod|ball\s+joint|strut|shock|control\s+arm|alignment|rack)\b/.test(diagLower)) {
    pushUnique({
      name: "Steering, Suspension & Alignment Shops",
      specialty: "Best for steering noises, tie rods, ball joints, struts, and wheel alignment",
      areaNote: `Map search near ${cleanLoc} (verify reviews & qualifications before visiting)`,
      mapQuery: "steering suspension alignment repair shop",
    });
  } else if (/\b(?:brake|rotor|caliper|abs)\b/.test(diagLower)) {
    pushUnique({
      name: "Brake Repair Specialists",
      specialty: "Best for brake hydraulics, pads, rotors, calipers, and ABS diagnosis",
      areaNote: `Map search near ${cleanLoc} (verify reviews & qualifications before visiting)`,
      mapQuery: "brake repair shop",
    });
  } else if (/\b(?:transmission|clutch|torque\s+converter|drivetrain|axle|differential)\b/.test(diagLower)) {
    pushUnique({
      name: "Transmission & Drivetrain Shops",
      specialty: "Best for slipping gears, clutches, torque converters, and internal transmission work",
      areaNote: `Map search near ${cleanLoc} (verify reviews & qualifications before visiting)`,
      mapQuery: "transmission repair shop",
    });
  } else if (/\b(?:coolant|radiator|thermostat|water\s+pump|overheat|head\s+gasket)\b/.test(diagLower)) {
    pushUnique({
      name: "Cooling System & Radiator Shops",
      specialty: "Best for overheating, coolant leaks, radiators, pressure testing, and head gaskets",
      areaNote: `Map search near ${cleanLoc} (verify reviews & qualifications before visiting)`,
      mapQuery: "radiator cooling system auto repair",
    });
  } else if (/\b(?:battery|alternator|starter|wiring|electrical|fuse)\b/.test(diagLower)) {
    pushUnique({
      name: "Auto Electrical Repair Shops",
      specialty: "Best for charging issues, batteries, starters, wiring faults, and parasitic drains",
      areaNote: `Map search near ${cleanLoc} (verify reviews & qualifications before visiting)`,
      mapQuery: "auto electrical repair shop",
    });
  } else if (/\b(?:hybrid|ev|high[\s-]*voltage|inverter)\b/.test(diagLower)) {
    pushUnique({
      name: "Hybrid & EV Certified Shops",
      specialty: "High-voltage systems require certified technicians and insulated tooling",
      areaNote: `Map search near ${cleanLoc} (verify certification before booking)`,
      mapQuery: "hybrid electric vehicle repair shop",
    });
  } else if (/\b(?:fuel|exhaust|catalytic|muffler|o2)\b/.test(diagLower)) {
    pushUnique({
      name: "Fuel & Exhaust Repair Shops",
      specialty: "Best for fuel leaks, exhaust leaks, catalytic converters, and emissions issues",
      areaNote: `Map search near ${cleanLoc} (verify reviews & qualifications before visiting)`,
      mapQuery: "exhaust fuel system auto repair",
    });
  } else if (/\b(?:engine|oil|timing|misfire|knock|rod|crank|cam|valve|piston)\b/.test(diagLower)) {
    pushUnique({
      name: "Engine Diagnostics & Repair Shops",
      specialty: "Best for engine noises, oil pressure warnings, leaks, and internal engine checks",
      areaNote: `Map search near ${cleanLoc} (verify reviews & qualifications before visiting)`,
      mapQuery: "engine repair diagnostic shop",
    });
  }

  if (make) {
    pushUnique({
      name: `Independent ${make} Specialist`,
      specialty: `Independent shops experienced with ${make} engines, fluids, and factory scan tools`,
      areaNote: `Map search near ${cleanLoc} (verify reviews & qualifications before visiting)`,
      mapQuery: `independent ${make} auto repair shop`,
    });
  }

  pushUnique({
    name: "General Auto Repair Shops",
    specialty: "Full-service local shops for diagnostics, inspections, and mid-DIY handoffs",
    areaNote: `Map search near ${cleanLoc} (verify reviews & qualifications before visiting)`,
    mapQuery: "auto repair shop",
  });

  if (!isDoNotDrive) {
    pushUnique({
      name: "Mobile Mechanic Services",
      specialty: "Convenient for on-site diagnostics or simple repairs that don't require a lift",
      areaNote: `Map search near ${cleanLoc} (confirm insurance & warranty before booking)`,
      mapQuery: "mobile mechanic",
    });
  }

  if (make) {
    pushUnique({
      name: `${make} Dealership Service Center`,
      specialty: `OEM parts, factory manuals, and recall/warranty checks for your ${make}`,
      areaNote: `Map search near ${cleanLoc}`,
      mapQuery: `${make} dealership service center`,
    });
  }

  return options;
}

function buildClarifyFallbackText({ whatsGoingOn, whatsNeeded, optionalPhotoTip }) {
  const parts = [];
  if (whatsGoingOn) parts.push(whatsGoingOn);
  if (whatsNeeded.length > 0) parts.push(whatsNeeded.join(" "));
  if (optionalPhotoTip) parts.push(`Optional photo: ${optionalPhotoTip}`);
  return parts.join(" ").trim();
}

// =========================================================
// SHARED DIAGNOSIS SCHEMA + DRAFT A/B + PASS 3 JUDGE
// =========================================================

const DIAGNOSE_RESPONSE_SCHEMA = {
  type: Type.OBJECT,
  properties: {
    engineLayoutReasoning: { type: Type.STRING },
    fluidObservationReasoning: {
      type: Type.STRING,
      description:
        "If a fluid tank/dipstick is shown or discussed: list COLD vs HOT labels visible, user's temperature context, glare/flash washout notes, and where the dark liquid surface sits relative to the matching mark. Empty otherwise.",
    },
    bestGuessReasoning: {
      type: Type.STRING,
      description:
        "Compare the top 2-3 plausible causes against the vehicle, symptoms, and checks. Choose the SINGLE most likely root cause and explain in 1-2 sentences why it beats the runner-up causes.",
    },
    diagnosticPhase: {
      type: Type.STRING,
      enum: [
        "GATHERING_SYMPTOMS",
        "NARROWING_HYPOTHESES",
        "VERIFYING_LEAD_CAUSE",
        "CONFIRMED",
        "INCONCLUSIVE_INSPECT_SHOP",
        "PART_LOCATION",
        "SAFETY_STOP",
      ],
      description:
        "Current investigative phase. Use CONFIRMED only when confidence >= 80 and backed by evidence; INCONCLUSIVE_INSPECT_SHOP when remote checks cannot confirm the culprit; SAFETY_STOP for confirmed Do Not Drive hazards; PART_LOCATION when guiding the user to locate a part.",
    },
    confirmedFactsUpdate: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
      description:
        "0-3 concise new verified facts learned this turn from the user or current photo (do not repeat old facts). Empty if nothing new was confirmed.",
    },
    ruledOutCauses: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
      description:
        "0-3 causes ruled out by checks, user corrections, or photos (e.g., 'Low power steering fluid'). Empty if none.",
    },
    visualSummary: {
      type: Type.STRING,
      description:
        "If a current photo is attached: 1 crisp factual sentence stating the actual visible reading (e.g., 'Fluid sits near COLD MAX, well above COLD MIN.'). NEVER write vague filler like 'showing fluid levels'. Empty if no current photo.",
    },
    fluidLevelStatus: {
      type: Type.STRING,
      enum: ["LOW", "NORMAL", "HIGH", "UNCLEAR", "NOT_APPLICABLE"],
    },
    batteryCheckStatus: {
      type: Type.STRING,
      enum: ["CLAMP_OFF_OR_LOOSE", "CORRODED", "OK_SEATED", "UNCLEAR", "NOT_APPLICABLE"],
    },
    requiresBasicCheck: { type: Type.BOOLEAN },
    basicChecksStatus: {
      type: Type.STRING,
      enum: ["NEEDED", "COMPLETED", "NOT_APPLICABLE"],
    },
    isPartLocationHelp: { type: Type.BOOLEAN },
    forceShowOptions: { type: Type.BOOLEAN },
    isSingleSpecificComponent: { type: Type.BOOLEAN },
    isObviousSingleFault: { type: Type.BOOLEAN },
    isMajorOrSafetyCritical: { type: Type.BOOLEAN },
    isConfirmedPhysicalHazard: { type: Type.BOOLEAN },
    confidence: { type: Type.INTEGER },
    hasTargetBox: {
      type: Type.BOOLEAN,
      description:
        "True when a current photo is attached and it clearly shows the part the user is asking about, even when the message is phrased as a diagnostic/comparison question (for example, 'which catalytic converter...?' or 'take a look'). The requested visible part does not have to be primaryDiagnosis. False only if the requested target is not visibly and confidently identifiable, or if the photo is unrelated. Do not box a reservoir when diagnosing a separate component like a pump.",
    },
    targetPartName: { type: Type.STRING },
    box: {
      type: Type.OBJECT,
      properties: {
        ymin: { type: Type.NUMBER },
        xmin: { type: Type.NUMBER },
        ymax: { type: Type.NUMBER },
        xmax: { type: Type.NUMBER },
      },
      required: ["ymin", "xmin", "ymax", "xmax"],
    },
    primaryDiagnosis: {
      type: Type.STRING,
      description:
        "EXACTLY ONE single component or fault — your #1 strongest educated guess (e.g., 'Failing Power Steering Pump' OR 'Trapped Air in Power Steering Lines'). May be empty during early GATHERING_SYMPTOMS if it is genuinely too soon to name one culprit. NEVER combine multiple causes with 'or', 'and/or', or '/'.",
    },
    possibleProblems: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
      description:
        "1-3 short runner-up suspects strictly as lower-probability backups (do not repeat primaryDiagnosis blended with others).",
    },
    directAnswer: {
      type: Type.STRING,
      description:
        "1-3 plain-English sentences answering any user question directly. If asked which of several causes it is or why multiple were mentioned, lead firmly with your single #1 bet (primaryDiagnosis), explain briefly why it tops the list, and label the others strictly as lower-likelihood backups.",
    },
    whatsGoingOn: {
      type: Type.STRING,
      description:
        "1-2 short plain-English sentences summarizing your top suspicion based on everything shared so far.",
    },
    whatsNeeded: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
      description:
        "1-3 descriptive, plain-English diagnostic questions (roughly 1-2 complete sentences each — NO terse stubs like 'Any leaks?' or 'Check spark?'). Each question MUST clearly state: (1) specifically what to check, look, or listen for without unexplained jargon, (2) when or where to check it (e.g., key-ON before cranking vs. while cranking, cold vs. hot engine), and (3) briefly why you need that detail (what competing cause it rules in or out). Required when confidence < 80 and forceShowOptions is false. Empty when confirmed or forceShowOptions is true.",
    },
    optionalPhotoTip: {
      type: Type.STRING,
      description:
        "Short optional photo idea if genuinely helpful (no 'Optional:' prefix; for fluid tanks suggest side lighting instead of front flash). Empty otherwise.",
    },
    hasSuggestedTest: {
      type: Type.BOOLEAN,
      description:
        "True when the next diagnostic step includes a hands-on check a driver might not know how to do (e.g., 'Check for Spark', 'Listen for Fuel Pump Prime', 'Check Ignition Fuse & Relay', 'Test Battery Resting Voltage'). False if no specific procedure/check is being suggested or if the diagnosis is already confirmed (unless the user asked how to perform a pending test).",
    },
    suggestedTest: {
      type: Type.OBJECT,
      description:
        "Metadata for an on-demand diagnostic test guide button ('How to Do This'). Populate when hasSuggestedTest is true; leave title/reason empty and quickResults empty when false.",
      properties: {
        title: {
          type: Type.STRING,
          description: "Short action-oriented test name (e.g., 'Check for Spark', 'Test Fuel Pump Prime').",
        },
        reason: {
          type: Type.STRING,
          description: "1 clear sentence explaining what this test helps rule in or out.",
        },
        quickResults: {
          type: Type.ARRAY,
          items: { type: Type.STRING },
          description:
            "2-4 concise tap-to-send test outcomes (e.g., 'Strong blue spark', 'Weak/orange spark', 'No spark at all', 'Could not tell').",
        },
      },
      required: ["title", "reason", "quickResults"],
    },
    missingInfoRequest: {
      type: Type.STRING,
      description:
        "Leave empty string; server populates this automatically for backward compatibility.",
    },
    severity: { type: Type.STRING, enum: ["LOW", "MEDIUM", "DO_NOT_DRIVE"] },
    cautionText: {
      type: Type.STRING,
      description: "Short driving caution when severity is MEDIUM; empty otherwise.",
    },
    safetyWarningText: {
      type: Type.STRING,
      description: "Urgent 1-sentence warning ONLY when severity is DO_NOT_DRIVE; empty otherwise.",
    },
    recommendedChoice: { type: Type.STRING, enum: ["DIY", "MECHANIC"] },
    diyOption: {
      type: Type.OBJECT,
      properties: {
        difficultyTag: { type: Type.STRING },
        workSummary: {
          type: Type.STRING,
          description:
            "Steps/summary for ONLY primaryDiagnosis. Do NOT bundle backup repairs or write 'do X or replace Y'.",
        },
        toolsRequired: {
          type: Type.ARRAY,
          items: { type: Type.STRING },
          description: "Clean, correctly spelled tool names needed for ONLY primaryDiagnosis.",
        },
      },
      required: ["difficultyTag", "workSummary", "toolsRequired"],
    },
    mechanicOption: {
      type: Type.OBJECT,
      properties: {
        difficultyTag: { type: Type.STRING },
        workSummary: {
          type: Type.STRING,
          description:
            "Shop inspection/repair summary for ONLY primaryDiagnosis. Do NOT bundle unrelated backup repairs.",
        },
        shopEquipmentOrParts: {
          type: Type.ARRAY,
          items: { type: Type.STRING },
        },
      },
      required: ["difficultyTag", "workSummary", "shopEquipmentOrParts"],
    },
  },
  required: [
    "engineLayoutReasoning",
    "fluidObservationReasoning",
    "bestGuessReasoning",
    "diagnosticPhase",
    "confirmedFactsUpdate",
    "ruledOutCauses",
    "visualSummary",
    "fluidLevelStatus",
    "batteryCheckStatus",
    "requiresBasicCheck",
    "basicChecksStatus",
    "isPartLocationHelp",
    "forceShowOptions",
    "isSingleSpecificComponent",
    "isObviousSingleFault",
    "isMajorOrSafetyCritical",
    "isConfirmedPhysicalHazard",
    "confidence",
    "hasTargetBox",
    "targetPartName",
    "box",
    "primaryDiagnosis",
    "possibleProblems",
    "directAnswer",
    "whatsGoingOn",
    "whatsNeeded",
    "optionalPhotoTip",
    "hasSuggestedTest",
    "suggestedTest",
    "missingInfoRequest",
    "severity",
    "cautionText",
    "safetyWarningText",
    "recommendedChoice",
    "diyOption",
    "mechanicOption",
  ],
};

function buildDiagnosePrompt({
  variant = "primary",
  carInfo,
  userTurnCount,
  imageContextLabel,
  priorFluidHint,
  priorBatteryHint,
  priorWasSafetyLocked,
  investigationStateText,
  priorHistoryText,
  message,
}) {
  const personaHeader =
    variant === "second_opinion"
      ? `You are an independent second-opinion master automotive diagnostician. Solve this strictly from scratch using ONLY the raw vehicle info, conversation history, latest message, and attached pixels — challenge obvious assumptions, watch carefully for photo glare or misread COLD/HOT lines, look for overlooked alternative culprits or missed safety hazards, and keep confidence conservative if key proof is missing.`
      : `You are a sharp, decisive, honest automotive master technician helping a non-technical driver figure out what's wrong with their car.`;

  return `${personaHeader}
VEHICLE: ${carInfo}
TURN NUMBER: ${userTurnCount}
IMAGE STATUS: ${imageContextLabel}
PREVIOUS ESTIMATE HINTS (soft hints only — trust the user's latest reply or a fresh photo over these): fluid=${priorFluidHint}, battery=${priorBatteryHint}
PREVIOUS PERMANENT SAFETY LOCK: ${priorWasSafetyLocked ? "TRUE (DO_NOT_DRIVE — DO NOT DOWNGRADE)" : "FALSE"}

INVESTIGATION STATE SO FAR:
${investigationStateText}

CONVERSATION SO FAR:
${priorHistoryText}

LATEST USER MESSAGE: ${message}

Think like a seasoned mechanic — read the whole thread carefully and follow these principles:

- LISTEN, ANSWER DIRECTLY, NEVER RE-ASK ANSWERED QUESTIONS:
  - Read prior turns AND the investigation state before choosing follow-up questions. Never ask about symptoms, timing, leaks, or temperature context already confirmed or previously asked.
  - Respect user corrections immediately (e.g., if they say the tank was checked cold and is above MIN, accept it, update fluidLevelStatus, and add the eliminated cause to ruledOutCauses).
  - If the user asks a question ("which one is it?", "why 3 things?", "is it bad?"), answer directly in directAnswer (1–3 crisp sentences) BEFORE anything else.

- HANDLING TEST RESULTS & "I DON'T KNOW HOW":
  - If LATEST USER MESSAGE starts with "Test result (": immediately save that finding in confirmedFactsUpdate, put eliminated causes in ruledOutCauses, update confidence & diagnosticPhase, and move to the next logical check or diagnosis. Do NOT re-suggest the exact test that was just completed.
  - If LATEST USER MESSAGE starts with "Couldn't complete test (": acknowledge it empathetically in directAnswer, skip repeating that exact test, and offer an easier alternative check, clarifying question, or realistic next step.
  - If the user asks how to perform a suggested/pending test (e.g., "I don't know how to do this", "how do I check for spark?", "show me how"): keep hasSuggestedTest = true with that test's exact title, reason, and 2–4 quickResults, and briefly confirm in directAnswer that you're opening the step-by-step guide with YouTube tutorials. (The server controls opening the guide automatically.)

- COMMIT TO ONE STRONG BEST GUESS (NO HEDGING, NO "X OR Y" TITLES):
  - Use bestGuessReasoning to weigh the top 2–3 plausible causes against the vehicle, symptoms, and checks — then PICK THE SINGLE MOST LIKELY CULPRIT as your strong educated guess.
  - Put ONLY that one culprit in primaryDiagnosis (never use "or", "and/or", or "/" to combine two causes). During very early GATHERING_SYMPTOMS when the symptom is too vague to pick one culprit responsibly, leave primaryDiagnosis empty and ask targeted narrowing questions.
  - Write diyOption and mechanicOption strictly for that ONE primaryDiagnosis (never bundle "bleed air or replace pump or replace belt" into the same card).
  - Put 1–3 lower-likelihood backup suspects ONLY in possibleProblems so they stay clearly separate from your main bet.
  - If the user pushes back asking why multiple things were mentioned, own your #1 strongest bet firmly in directAnswer, explain briefly why it's the top suspect, and frame the rest strictly as backup possibilities to check only if the #1 guess turns out fine.

- TRACK INVESTIGATION PHASE, DESCRIPTIVE QUESTIONS & SUGGESTED TEST:
  - A broad result ("no spark", "no fuel") isolates a system, not a part. Stay at or below 74 until that exact part has failed a test.
  - If a whole system is dead and the car has two of a part (e.g. two coils), check what they share (power, trigger signal) before blaming either one.
  - If a part tested good, do not list it as a suspect unless you say why the test could have missed the fault.
  - Set diagnosticPhase accurately: GATHERING_SYMPTOMS (collecting core clues), NARROWING_HYPOTHESES (comparing top suspects), VERIFYING_LEAD_CAUSE (one decisive check left), CONFIRMED (confidence >= 80 with evidence), INCONCLUSIVE_INSPECT_SHOP (remote checks exhausted — recommend in-person shop inspection), PART_LOCATION (helping locate a component), or SAFETY_STOP (confirmed DO_NOT_DRIVE hazard).
  - Populate confirmedFactsUpdate with 0–3 concise newly verified facts from this turn, and ruledOutCauses with any eliminated culprits.
  - Score confidence (0–100) honestly based on how strongly you back your #1 guess right now.
  - When confidence < 80 and forceShowOptions is false:
    - whatsGoingOn: 1–2 short plain-English sentences.
    - whatsNeeded: 1–3 **descriptive, self-contained plain-English questions** (1–2 full sentences each — NEVER terse stubs like "Any spark?" or "Check fuel?"). Every question MUST clearly explain: (1) specifically what to check, look, or listen for (no unexplained jargon), (2) when/where to observe it (e.g., key turned to ON before cranking vs. while cranking, cold vs. warmed up), and (3) briefly why you need that detail (what competing cause it separates). Example: "When you turn the key to ON just before cranking (with the radio and fan off), do you hear a faint 2-second humming sound from near the back seat/fuel tank, or is it completely silent? That helps tell me whether the fuel pump is priming or if we should look at the fuel pump relay/ignition side first."
    - optionalPhotoTip: At most 1 short optional photo tip if helpful (for fluid tanks, suggest shining a flashlight from the side rather than front flash). Empty if not needed.
    - hasSuggestedTest & suggestedTest: Whenever one of your next checks requires a simple hands-on procedure a beginner might not know how to do (e.g., "Check for Spark", "Listen for Fuel Pump Prime", "Check Ignition Fuse & Relay", "Test Battery Voltage"), set hasSuggestedTest = true and fill in suggestedTest.title (short clear name), suggestedTest.reason (1 sentence explaining what it rules in/out), and suggestedTest.quickResults (2–4 tap-to-send outcome labels like "Strong blue spark", "Weak/orange spark", "No spark at all", "Could not tell"). Only suggest a safe, practical non-destructive check — leave hasSuggestedTest = false for pure verbal questions ("When did it start?") or active fire/fuel-leak emergencies.
  - Treat a current photo plus a question about a part as an implicit request to locate/show the part whenever the user asks what it is, which one, where it is, to look at it, or whether it could cause a symptom. Do not require words like "locate", "mark", or "draw". Answer the question normally AND return a target box for the specifically requested visible part, even when the user frames the request as diagnosis or comparison rather than location. Set isPartLocationHelp = true only when locating the part is the main request; do not force a location-only answer for a diagnostic question.
  - If the user asks which component would or would not trigger a warning light if it failed (including catalytic converters and the check-engine light), answer the comparison directly and, when a current photo is attached, return a box for the visible requested target even though this is not worded as a location request. This photo annotation requirement is independent of diagnosticPhase, isPartLocationHelp, and primaryDiagnosis. For catalytic converter questions, do not claim that a converter will or will not trigger a warning based solely on its apparent position; warning behavior depends on the failure and vehicle monitoring strategy. If the converter itself is hidden by shields, do not box a broad shield/undertray area—say it is not visible and request a photo with the relevant exhaust section exposed.
  - If the user wants a mechanic, feels unsafe, lacks tools/time, or asks for options now, set forceShowOptions = true and recommendedChoice = "MECHANIC".

- CLEAN, SPECIFIC VISION READING:
  - For fluid reservoirs, fill out fluidObservationReasoning FIRST: list COLD vs. HOT marks separately, the user's temperature context, any flash washout/glare, and where the dark liquid surface sits relative to the matching marks. Mark "LOW" only when clearly below the matching MIN line; pick "UNCLEAR" if glare or clustered markings make it uncertain.
  - For battery terminals, verify flush seating on the post vs. lifted/loose/corroded; don't guess positive vs. negative without visual proof.
  - If NO current photo is attached this turn, leave visualSummary empty, hasTargetBox = false, targetPartName empty, and box all zeros.
  - If a current photo IS attached: write one concrete factual sentence in visualSummary (e.g., actual line/part state — never filler like "showing fluid levels"). If the user asks about a pictured part, set hasTargetBox = true when that requested part is visible and confidently identifiable, even if the message is phrased as a symptom question, comparison, or "take a look" request rather than an explicit location request. Do not require the part to be primaryDiagnosis when the user's explicit target is a different visible component. Do NOT box a fluid reservoir when diagnosing a separate component like a pump. Identify the exact requested component using the vehicle details and photo; set targetPartName to that exact component and box the smallest practical area that contains the visible component (or its directly-overlying cover if the component is hidden beneath it). The client will preserve the uploaded photo and draw a thin red rectangle from the returned coordinates; do not describe or imply that you edited the image yourself. For requests about multiple parts, box a clearly visible requested target when identifiable; never use one large box over an undertray, heat shield, or general region to imply that hidden converters are located there. If the photo does not expose the actual requested parts, set hasTargetBox = false, clear targetPartName, and explain what view is needed.

- SAFETY:
  - Set severity = "DO_NOT_DRIVE", diagnosticPhase = "SAFETY_STOP", and isConfirmedPhysicalHazard = true ONLY for genuine hazards: oil pressure warning / bone-dry dipstick, brake failure or brake fluid leak, steering/wheel detachment failure, boiling overheating / temp gauge in red, flashing check engine light, fuel leak, fire/smoke, arcing/melting/swollen battery, deployed airbag, or jack collapse.
  - If PREVIOUS PERMANENT SAFETY LOCK is TRUE, keep DO_NOT_DRIVE, SAFETY_STOP, and isConfirmedPhysicalHazard = true.
  - For non-catastrophic issues like a noisy pump, trapped air, loose clamp, or suspected charging fault with no acute hazard, use severity = "MEDIUM", isConfirmedPhysicalHazard = false, empty safetyWarningText, and a short caution in cautionText.`;
}

function normalizeDiagnoseDraft(raw, { hasCurrentImage, hasPreviousImage }) {
  const boxResult = sanitizeBoundingBox(raw.box, hasCurrentImage, Boolean(raw.hasTargetBox));
  const visualSummary = hasCurrentImage ? stripStatusTags(raw.visualSummary) : "";

  const fluidLevelStatus = VALID_FLUID_LEVEL_STATUSES.has(raw.fluidLevelStatus)
    ? raw.fluidLevelStatus
    : "NOT_APPLICABLE";

  const batteryCheckStatus = VALID_BATTERY_CHECK_STATUSES.has(raw.batteryCheckStatus)
    ? raw.batteryCheckStatus
    : "NOT_APPLICABLE";

  const suggestedTest = raw.hasSuggestedTest
    ? sanitizeSuggestedTest(raw.suggestedTest)
    : null;

  const data = {
    engineLayoutReasoning: String(raw.engineLayoutReasoning || "").trim(),
    fluidObservationReasoning: String(raw.fluidObservationReasoning || "").trim(),
    diagnosticPhase: normalizeDiagnosticPhase(raw.diagnosticPhase),
    confirmedFactsUpdate: dedupeStringArray(raw.confirmedFactsUpdate, 3),
    ruledOutCauses: dedupeStringArray(raw.ruledOutCauses, 3),
    visualSummary,
    usedReferencePhoto: hasPreviousImage,
    fluidLevelStatus,
    batteryCheckStatus,
    requiresBasicCheck: Boolean(raw.requiresBasicCheck),
    basicChecksStatus: VALID_BASIC_CHECK_STATUSES.has(raw.basicChecksStatus)
      ? raw.basicChecksStatus
      : "NOT_APPLICABLE",
    isPartLocationHelp: Boolean(raw.isPartLocationHelp) && !Boolean(raw.forceShowOptions),
    forceShowOptions: Boolean(raw.forceShowOptions),
    isSingleSpecificComponent: Boolean(raw.isSingleSpecificComponent),
    isObviousSingleFault: Boolean(raw.isObviousSingleFault),
    isMajorOrSafetyCritical: Boolean(raw.isMajorOrSafetyCritical),
    confidence: clampConfidence(raw.confidence),
    hasTargetBox: boxResult.hasTargetBox,
    targetPartName: boxResult.hasTargetBox ? String(raw.targetPartName || "").trim() : "",
    box: boxResult.box,
    possibleProblems: dedupeStringArray(raw.possibleProblems, 3),
    directAnswer: String(raw.directAnswer || "").trim(),
    whatsGoingOn: String(raw.whatsGoingOn || "").trim(),
    whatsNeeded: dedupeStringArray(raw.whatsNeeded, 3),
    optionalPhotoTip: String(raw.optionalPhotoTip || "")
      .replace(/^optional(?:\s+photo)?\s*[:\-]\s*/i, "")
      .trim(),
    suggestedTest,
    missingInfoRequest: String(raw.missingInfoRequest || "").trim(),
    primaryDiagnosis: String(raw.primaryDiagnosis || "").trim(),
    severity: VALID_SEVERITIES.has(raw.severity) ? raw.severity : "LOW",
    safetyLockActive: false,
    cautionText: String(raw.cautionText || "").trim(),
    safetyWarningText: String(raw.safetyWarningText || "").trim(),
    recommendedChoice: VALID_CHOICES.has(raw.recommendedChoice)
      ? raw.recommendedChoice
      : "MECHANIC",
    diyOption: sanitizeOptionSummary(raw.diyOption, "toolsRequired"),
    mechanicOption: sanitizeOptionSummary(raw.mechanicOption, "shopEquipmentOrParts"),
    loopBreakerTriggered: false,
    diagnosticStatus: "CLARIFYING",
    investigationStateJson: "",
  };

  return {
    data,
    confirmedPhysicalHazard: Boolean(raw.isConfirmedPhysicalHazard),
  };
}

async function runDiagnosisDraft({
  model,
  thinkingLevel,
  imageParts,
  prompt,
  hasCurrentImage,
  hasPreviousImage,
  maxRetries = 2,
}) {
  const response = await generateWithRetry(
    {
      model,
      contents: [{ role: "user", parts: [...imageParts, { text: prompt }] }],
      config: {
        responseMimeType: "application/json",
        ...buildThinkingConfig(thinkingLevel),
        responseSchema: DIAGNOSE_RESPONSE_SCHEMA,
      },
    },
    maxRetries
  );
  const raw = parseAiJson(response);
  return normalizeDiagnoseDraft(raw, { hasCurrentImage, hasPreviousImage });
}

async function runFocusedPhotoAnnotation({ model, imageParts, carInfo, message }) {
  const prompt = `You are locating a vehicle component in the CURRENT user photo for an app that draws a red rectangle over the original photo. Vehicle: ${carInfo || "not specified"}. User asks: ${message}

Return whether the exact component the user is asking about is visible and confidently identifiable in this photo. This is a PHOTO-ANNOTATION task regardless of whether the user said locate, which one, could it cause a symptom, or asked a diagnostic question. If visible, return hasTargetBox=true, its exact component name, and the tightest practical bounding box in 0-1000 image coordinates. If multiple components are asked about, box the clearly visible requested component(s) only if the schema can represent them; otherwise box the single component that best answers the user's question. If the actual component is hidden by a shield or undertray, do not box that cover or guess a location: return false. Do not claim to edit the image; the app will draw the rectangle. Preserve the photo; do not invent vehicle parts or coordinates.`;
  const response = await generateWithRetry({
    model,
    contents: [{ role: "user", parts: [...imageParts, { text: prompt }] }],
    config: {
      responseMimeType: "application/json",
      responseSchema: {
        type: Type.OBJECT,
        properties: {
          hasTargetBox: { type: Type.BOOLEAN },
          targetPartName: { type: Type.STRING },
          box: {
            type: Type.OBJECT,
            properties: {
              ymin: { type: Type.NUMBER }, xmin: { type: Type.NUMBER },
              ymax: { type: Type.NUMBER }, xmax: { type: Type.NUMBER },
            },
            required: ["ymin", "xmin", "ymax", "xmax"],
          },
        },
        required: ["hasTargetBox", "targetPartName", "box"],
      },
    },
  }, 1);
  const raw = parseAiJson(response);
  return sanitizeBoundingBox(raw.box, true, Boolean(raw.hasTargetBox)) .hasTargetBox
    ? {
        hasTargetBox: true,
        targetPartName: String(raw.targetPartName || "").trim(),
        box: sanitizeBoundingBox(raw.box, true, true).box,
      }
    : { hasTargetBox: false, targetPartName: "", box: { ymin: 0, xmin: 0, ymax: 0, xmax: 0 } };
}

function formatDraftForJudge(draft, confirmedPhysicalHazard) {
  return {
    diagnosticPhase: draft.diagnosticPhase,
    confirmedFactsUpdate: draft.confirmedFactsUpdate,
    ruledOutCauses: draft.ruledOutCauses,
    visualSummary: draft.visualSummary,
    fluidLevelStatus: draft.fluidLevelStatus,
    batteryCheckStatus: draft.batteryCheckStatus,
    basicChecksStatus: draft.basicChecksStatus,
    isPartLocationHelp: draft.isPartLocationHelp,
    forceShowOptions: draft.forceShowOptions,
    confidence: draft.confidence,
    hasTargetBox: draft.hasTargetBox,
    targetPartName: draft.targetPartName,
    box: draft.box,
    primaryDiagnosis: draft.primaryDiagnosis,
    possibleProblems: draft.possibleProblems,
    directAnswer: draft.directAnswer,
    whatsGoingOn: draft.whatsGoingOn,
    whatsNeeded: draft.whatsNeeded,
    optionalPhotoTip: draft.optionalPhotoTip,
    suggestedTest: draft.suggestedTest,
    severity: draft.severity,
    isConfirmedPhysicalHazard: confirmedPhysicalHazard,
    cautionText: draft.cautionText,
    safetyWarningText: draft.safetyWarningText,
    recommendedChoice: draft.recommendedChoice,
    diyOption: draft.diyOption,
    mechanicOption: draft.mechanicOption,
  };
}

function buildDisagreementSummary(draftA, hazardA, draftB, hazardB) {
  const diffs = [];
  if (
    normalizeComparableText(draftA.primaryDiagnosis) !==
    normalizeComparableText(draftB.primaryDiagnosis)
  ) {
    diffs.push(`primaryDiagnosis ("${draftA.primaryDiagnosis}" vs "${draftB.primaryDiagnosis}")`);
  }
  if (draftA.diagnosticPhase !== draftB.diagnosticPhase) {
    diffs.push(`diagnosticPhase (${draftA.diagnosticPhase || "unset"} vs ${draftB.diagnosticPhase || "unset"})`);
  }
  if (draftA.severity !== draftB.severity) {
    diffs.push(`severity (${draftA.severity} vs ${draftB.severity})`);
  }
  if (hazardA !== hazardB) {
    diffs.push(`isConfirmedPhysicalHazard (${hazardA} vs ${hazardB})`);
  }
  if (draftA.fluidLevelStatus !== draftB.fluidLevelStatus) {
    diffs.push(`fluidLevelStatus (${draftA.fluidLevelStatus} vs ${draftB.fluidLevelStatus})`);
  }
  if (draftA.batteryCheckStatus !== draftB.batteryCheckStatus) {
    diffs.push(`batteryCheckStatus (${draftA.batteryCheckStatus} vs ${draftB.batteryCheckStatus})`);
  }
  if (draftA.basicChecksStatus !== draftB.basicChecksStatus) {
    diffs.push(`basicChecksStatus (${draftA.basicChecksStatus} vs ${draftB.basicChecksStatus})`);
  }
  if (draftA.recommendedChoice !== draftB.recommendedChoice) {
    diffs.push(`recommendedChoice (${draftA.recommendedChoice} vs ${draftB.recommendedChoice})`);
  }
  if (draftA.isPartLocationHelp !== draftB.isPartLocationHelp) {
    diffs.push(`isPartLocationHelp (${draftA.isPartLocationHelp} vs ${draftB.isPartLocationHelp})`);
  }
  if (draftA.forceShowOptions !== draftB.forceShowOptions) {
    diffs.push(`forceShowOptions (${draftA.forceShowOptions} vs ${draftB.forceShowOptions})`);
  }
  if (draftA.hasTargetBox !== draftB.hasTargetBox) {
    diffs.push(`hasTargetBox (${draftA.hasTargetBox} vs ${draftB.hasTargetBox})`);
  }
  if (
    normalizeComparableText(draftA.suggestedTest?.title || "") !==
    normalizeComparableText(draftB.suggestedTest?.title || "")
  ) {
    diffs.push(
      `suggestedTest ("${draftA.suggestedTest?.title || "none"}" vs "${draftB.suggestedTest?.title || "none"}")`
    );
  }
  if (Math.abs(draftA.confidence - draftB.confidence) >= 15) {
    diffs.push(`confidence (${draftA.confidence} vs ${draftB.confidence})`);
  }
  return diffs;
}

function applyConservativeSafetyFallback(draftA, draftB) {
  // If Pass 3 Judge couldn't run, don't silently swallow a genuine DO_NOT_DRIVE hazard caught by Draft B.
  if (
    !draftA.confirmedPhysicalHazard &&
    draftB.data.severity === "DO_NOT_DRIVE" &&
    draftB.confirmedPhysicalHazard
  ) {
    draftA.data.severity = "DO_NOT_DRIVE";
    draftA.data.diagnosticPhase = "SAFETY_STOP";
    draftA.confirmedPhysicalHazard = true;
    draftA.data.safetyWarningText =
      draftB.data.safetyWarningText || DEFAULT_DO_NOT_DRIVE_WARNING;
    draftA.data.cautionText = "";
    draftA.data.recommendedChoice = "MECHANIC";
    console.warn("[TripleCheck] Judge unavailable — conservatively promoted Draft B DO_NOT_DRIVE hazard.");
  }
}

const VERIFIER_SYSTEM_INSTRUCTION = `You are a strict Senior Automotive QA Judge reviewing junior mechanic AI draft(s) BEFORE a driver sees the answer.
Your job is to FIND real flaws and resolve contradictions — do NOT rubber-stamp any draft.

Always inspect the raw evidence FIRST (any attached photo pixels, vehicle info, full conversation history, investigation state, and latest user message), THEN audit the draft(s) against this checklist:
1. PHOTO & FLUID ACCURACY: If a fluid tank is pictured, re-read COLD vs HOT labels, user temperature context (cold vs hot), glare/flash washout, and the dark liquid surface line yourself. Catch false "LOW" calls, filler captions (like "showing fluid levels"), or wrong labels.
2. TARGET BOX MATCH: When a CURRENT photo is attached and the user asks about a pictured component (including "which one", "what is this", "could this cause", "take a look", or a warning-light comparison), set hasTargetBox = true and return coordinates for the requested component if it is individually visible and confidently identifiable. This is independent of primaryDiagnosis, diagnosticPhase, and isPartLocationHelp. Do not turn off a valid requested-part box just because the user did not say "locate". Turn hasTargetBox = false if the target is hidden or ambiguous; reject broad boxes over shields or undertrays that imply hidden components are visible. Never invent coordinates.
3. SINGLE BEST GUESS (NO HEDGING): primaryDiagnosis must name EXACTLY ONE culprit — never "or", "and/or", or "/" (or empty during early GATHERING_SYMPTOMS). Both diyOption and mechanicOption summaries must cover ONLY that one culprit (no "bleed air or replace pump or belt" bundling). Runner-up causes belong ONLY in possibleProblems.
4. LISTEN, DESCRIPTIVE QUESTIONS & NO RE-ASKING: Catch ignored user corrections, missed answers to the user's question (must be answered plainly first in directAnswer), or follow-up questions already answered/asked earlier in the thread or investigation state. Verify diagnosticPhase matches the evidence (do not mark CONFIRMED under 80% confidence). Ensure every item in whatsNeeded is a DESCRIPTIVE, self-contained plain-English question explaining WHAT to check/look/listen for, WHEN/WHERE to notice it, and WHY it matters (rewrite terse stubs like "Check spark?" or "Any leaks?").
5. SUGGESTED TEST CHECK: If the next step asks the user to run a hands-on check a beginner might not know (like testing spark, listening for fuel pump prime, checking a fuse/relay), ensure suggestedTest is populated cleanly with a short title, 1-sentence reason, and 2-4 crisp quickResults. Clear suggestedTest (suggestedTestEnabled = false) if it repeats a test the user just completed/skipped, if no hands-on procedure is needed, or during active fire/fuel-leak emergencies.
6. ACCURACY, SPELLING & SAFETY: Fix typos (e.g., "Srench set" -> "Wrench set"), mismatched tools, fabricated exact OEM part numbers/torque specs/capacities, and over- or under-stated severity. Reserve DO_NOT_DRIVE + isConfirmedPhysicalHazard = true + SAFETY_STOP strictly for genuine acute hazards.
7. EVIDENCE & SYSTEM-LEVEL CHECKS: Broad results ("no spark", "no fuel") isolate a system, not a part — keep confidence <= 74 until that exact part failed a test (and keep descriptive whatsNeeded + suggestedTest for the next check). If a whole system is dead on a dual-component layout (e.g., two coils/distributors), check shared causes (power, trigger signal, timing belt) before blaming one unit. If a part tested good, remove it from possibleProblems unless you explain why that test could miss the fault.

PATCH RULES (CRITICAL):
- Your patch fields apply ON TOP of DRAFT A only.
- When DRAFT B is provided, compare every disagreement against raw evidence — AND still hunt for blind spots BOTH drafts may share.
- If DRAFT A is already accurate on every check (even if DRAFT B disagrees and you side with A), return approved = true, issuesFound = [], and null for every patch field.
- If ANY field in DRAFT A needs changing (including adopting a better value or bounding box from DRAFT B), return approved = false, list concise reasons in issuesFound, and provide the corrected values ONLY for the fields that need changing (include all 4 boxYmin/boxXmin/boxYmax/boxXmax when changing/adding a bounding box). Leave already-correct DRAFT A fields null. Use "" or [] ONLY when explicitly clearing a field.`;

const VERIFIER_RESPONSE_SCHEMA = {
  type: Type.OBJECT,
  properties: {
    independentCheck: {
      type: Type.STRING,
      description:
        "1-2 brief sentences verifying the raw evidence (photo line/part + user facts) independently before judging the draft(s).",
    },
    approved: {
      type: Type.BOOLEAN,
      description: "True ONLY if DRAFT A has zero real defects. False if any field needs fixing.",
    },
    issuesFound: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
      description: "Concise list of defects caught or disagreements resolved. Empty array when approved is true.",
    },
    diagnosticPhase: {
      type: Type.STRING,
      nullable: true,
      description:
        "One of GATHERING_SYMPTOMS, NARROWING_HYPOTHESES, VERIFYING_LEAD_CAUSE, CONFIRMED, INCONCLUSIVE_INSPECT_SHOP, PART_LOCATION, SAFETY_STOP — or null to keep DRAFT A.",
    },
    confirmedFactsUpdate: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
      nullable: true,
    },
    ruledOutCauses: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
      nullable: true,
    },
    visualSummary: { type: Type.STRING, nullable: true },
    fluidLevelStatus: {
      type: Type.STRING,
      nullable: true,
      description: "One of LOW, NORMAL, HIGH, UNCLEAR, NOT_APPLICABLE — or null to keep DRAFT A.",
    },
    batteryCheckStatus: {
      type: Type.STRING,
      nullable: true,
      description:
        "One of CLAMP_OFF_OR_LOOSE, CORRODED, OK_SEATED, UNCLEAR, NOT_APPLICABLE — or null to keep DRAFT A.",
    },
    basicChecksStatus: {
      type: Type.STRING,
      nullable: true,
      description: "One of NEEDED, COMPLETED, NOT_APPLICABLE — or null to keep DRAFT A.",
    },
    isPartLocationHelp: { type: Type.BOOLEAN, nullable: true },
    forceShowOptions: { type: Type.BOOLEAN, nullable: true },
    confidence: { type: Type.INTEGER, nullable: true },
    hasTargetBox: { type: Type.BOOLEAN, nullable: true },
    targetPartName: { type: Type.STRING, nullable: true },
    boxYmin: { type: Type.NUMBER, nullable: true },
    boxXmin: { type: Type.NUMBER, nullable: true },
    boxYmax: { type: Type.NUMBER, nullable: true },
    boxXmax: { type: Type.NUMBER, nullable: true },
    primaryDiagnosis: { type: Type.STRING, nullable: true },
    possibleProblems: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
      nullable: true,
    },
    directAnswer: { type: Type.STRING, nullable: true },
    whatsGoingOn: { type: Type.STRING, nullable: true },
    whatsNeeded: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
      nullable: true,
    },
    optionalPhotoTip: { type: Type.STRING, nullable: true },
    suggestedTestEnabled: { type: Type.BOOLEAN, nullable: true },
    suggestedTestTitle: { type: Type.STRING, nullable: true },
    suggestedTestReason: { type: Type.STRING, nullable: true },
    suggestedTestQuickResults: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
      nullable: true,
    },
    severity: {
      type: Type.STRING,
      nullable: true,
      description: "One of LOW, MEDIUM, DO_NOT_DRIVE — or null to keep DRAFT A.",
    },
    isConfirmedPhysicalHazard: { type: Type.BOOLEAN, nullable: true },
    cautionText: { type: Type.STRING, nullable: true },
    safetyWarningText: { type: Type.STRING, nullable: true },
    recommendedChoice: {
      type: Type.STRING,
      nullable: true,
      description: "One of DIY, MECHANIC — or null to keep DRAFT A.",
    },
    diyDifficultyTag: { type: Type.STRING, nullable: true },
    diyWorkSummary: { type: Type.STRING, nullable: true },
    diyToolsRequired: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
      nullable: true,
    },
    mechanicDifficultyTag: { type: Type.STRING, nullable: true },
    mechanicWorkSummary: { type: Type.STRING, nullable: true },
    mechanicShopEquipmentOrParts: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
      nullable: true,
    },
  },
  required: ["independentCheck", "approved", "issuesFound"],
};

function shouldRunVerifier({
  draft,
  message,
  hasCurrentImage,
  hasPreviousImage,
  askedForTestHowTo,
}) {
  if (!ENABLE_VERIFIER) return { run: false, reason: "disabled" };
  if (VERIFIER_MODE === "always") return { run: true, reason: "always_mode" };

  if (hasCurrentImage) return { run: true, reason: "current_photo" };
  if (hasPreviousImage) return { run: true, reason: "reference_photo" };
  if (draft.confidence >= 80) return { run: true, reason: "confirmed_diagnosis" };
  if (draft.forceShowOptions) return { run: true, reason: "forced_options" };
  if (draft.diagnosticPhase === "INCONCLUSIVE_INSPECT_SHOP") {
    return { run: true, reason: "inconclusive_wrapup" };
  }
  if (draft.severity === "DO_NOT_DRIVE") return { run: true, reason: "safety_critical" };
  if (askedForTestHowTo) return { run: true, reason: "test_howto_request" };
  if (/\b(?:or|and\/or)\b|\s\/\s/i.test(draft.primaryDiagnosis)) {
    return { run: true, reason: "multi_cause_title" };
  }
  if (String(message || "").includes("?") && !draft.directAnswer) {
    return { run: true, reason: "unanswered_question" };
  }
  return { run: false, reason: "simple_clarify_turn" };
}

function applyVerifierPatch(draft, draftHazardFlag, patch, { hasCurrentImage }) {
  const next = {
    ...draft,
    confirmedFactsUpdate: [...draft.confirmedFactsUpdate],
    ruledOutCauses: [...draft.ruledOutCauses],
    possibleProblems: [...draft.possibleProblems],
    whatsNeeded: [...draft.whatsNeeded],
    suggestedTest: draft.suggestedTest
      ? {
          ...draft.suggestedTest,
          quickResults: [...draft.suggestedTest.quickResults],
        }
      : null,
    box: { ...draft.box },
    diyOption: {
      ...draft.diyOption,
      toolsRequired: [...draft.diyOption.toolsRequired],
    },
    mechanicOption: {
      ...draft.mechanicOption,
      shopEquipmentOrParts: [...draft.mechanicOption.shopEquipmentOrParts],
    },
  };
  let confirmedPhysicalHazard = draftHazardFlag;
  const issuesFound = toStringArray(patch?.issuesFound);

  if (!patch || (patch.approved === true && issuesFound.length === 0)) {
    return {
      data: next,
      confirmedPhysicalHazard,
      fixed: false,
      changedFields: [],
      issuesFound: [],
    };
  }

  const changedFields = [];
  const applyString = (key, val, transform = (s) => s.trim()) => {
    if (typeof val === "string") {
      next[key] = transform(val);
      changedFields.push(key);
    }
  };
  const applyEnum = (key, val, allowedSet) => {
    if (typeof val === "string") {
      const upper = val.trim().toUpperCase();
      if (allowedSet.has(upper)) {
        next[key] = upper;
        changedFields.push(key);
      }
    }
  };
  const applyStringArray = (key, val, maxLen = null) => {
    if (Array.isArray(val)) {
      next[key] = dedupeStringArray(val, maxLen);
      changedFields.push(key);
    }
  };

  if (hasCurrentImage && typeof patch.visualSummary === "string") {
    next.visualSummary = stripStatusTags(patch.visualSummary);
    changedFields.push("visualSummary");
  }

  applyEnum("diagnosticPhase", patch.diagnosticPhase, VALID_DIAGNOSTIC_PHASES);
  applyStringArray("confirmedFactsUpdate", patch.confirmedFactsUpdate, 3);
  applyStringArray("ruledOutCauses", patch.ruledOutCauses, 3);

  applyEnum("fluidLevelStatus", patch.fluidLevelStatus, VALID_FLUID_LEVEL_STATUSES);
  applyEnum("batteryCheckStatus", patch.batteryCheckStatus, VALID_BATTERY_CHECK_STATUSES);
  applyEnum("basicChecksStatus", patch.basicChecksStatus, VALID_BASIC_CHECK_STATUSES);
  applyEnum("severity", patch.severity, VALID_SEVERITIES);
  applyEnum("recommendedChoice", patch.recommendedChoice, VALID_CHOICES);

  if (typeof patch.forceShowOptions === "boolean") {
    next.forceShowOptions = patch.forceShowOptions;
    changedFields.push("forceShowOptions");
  }
  if (typeof patch.isPartLocationHelp === "boolean") {
    next.isPartLocationHelp = patch.isPartLocationHelp;
    changedFields.push("isPartLocationHelp");
  }
  if (next.forceShowOptions) {
    next.isPartLocationHelp = false;
  }

  if (typeof patch.confidence === "number" && Number.isFinite(patch.confidence)) {
    next.confidence = clampConfidence(patch.confidence);
    changedFields.push("confidence");
  }
  if (typeof patch.isConfirmedPhysicalHazard === "boolean") {
    confirmedPhysicalHazard = patch.isConfirmedPhysicalHazard;
    changedFields.push("isConfirmedPhysicalHazard");
  }

  applyString("primaryDiagnosis", patch.primaryDiagnosis);
  applyStringArray("possibleProblems", patch.possibleProblems, 3);
  applyString("directAnswer", patch.directAnswer);
  applyString("whatsGoingOn", patch.whatsGoingOn);
  applyStringArray("whatsNeeded", patch.whatsNeeded, 3);
  applyString("optionalPhotoTip", patch.optionalPhotoTip, (s) =>
    s.replace(/^optional(?:\s+photo)?\s*[:\-]\s*/i, "").trim()
  );
  applyString("cautionText", patch.cautionText);
  applyString("safetyWarningText", patch.safetyWarningText);

  const hasSuggestedTestFieldPatch =
    typeof patch.suggestedTestTitle === "string" ||
    typeof patch.suggestedTestReason === "string" ||
    Array.isArray(patch.suggestedTestQuickResults);

  if (patch.suggestedTestEnabled === false) {
    next.suggestedTest = null;
    changedFields.push("suggestedTest");
  } else if (patch.suggestedTestEnabled === true || hasSuggestedTestFieldPatch) {
    const mergedTitle =
      typeof patch.suggestedTestTitle === "string"
        ? patch.suggestedTestTitle
        : next.suggestedTest?.title || "";
    const mergedReason =
      typeof patch.suggestedTestReason === "string"
        ? patch.suggestedTestReason
        : next.suggestedTest?.reason || "";
    const mergedResults = Array.isArray(patch.suggestedTestQuickResults)
      ? patch.suggestedTestQuickResults
      : next.suggestedTest?.quickResults || [];
    const updatedTest = sanitizeSuggestedTest({
      title: mergedTitle,
      reason: mergedReason,
      quickResults: mergedResults,
    });
    if (updatedTest) {
      next.suggestedTest = updatedTest;
      changedFields.push("suggestedTest");
    } else if (patch.suggestedTestEnabled === true) {
      next.suggestedTest = null;
      changedFields.push("suggestedTest");
    }
  }

  if (typeof patch.diyDifficultyTag === "string" && patch.diyDifficultyTag.trim()) {
    next.diyOption.difficultyTag = patch.diyDifficultyTag.trim();
    changedFields.push("diyOption.difficultyTag");
  }
  if (typeof patch.diyWorkSummary === "string") {
    next.diyOption.workSummary = patch.diyWorkSummary.trim();
    changedFields.push("diyOption.workSummary");
  }
  if (Array.isArray(patch.diyToolsRequired)) {
    next.diyOption.toolsRequired = toStringArray(patch.diyToolsRequired);
    changedFields.push("diyOption.toolsRequired");
  }

  if (typeof patch.mechanicDifficultyTag === "string" && patch.mechanicDifficultyTag.trim()) {
    next.mechanicOption.difficultyTag = patch.mechanicDifficultyTag.trim();
    changedFields.push("mechanicOption.difficultyTag");
  }
  if (typeof patch.mechanicWorkSummary === "string") {
    next.mechanicOption.workSummary = patch.mechanicWorkSummary.trim();
    changedFields.push("mechanicOption.workSummary");
  }
  if (Array.isArray(patch.mechanicShopEquipmentOrParts)) {
    next.mechanicOption.shopEquipmentOrParts = toStringArray(patch.mechanicShopEquipmentOrParts);
    changedFields.push("mechanicOption.shopEquipmentOrParts");
  }

  // Enforce photo-only bounding box invariants after any verifier override
  if (!hasCurrentImage) {
    next.visualSummary = "";
    next.hasTargetBox = false;
    next.targetPartName = "";
    next.box = { ymin: 0, xmin: 0, ymax: 0, xmax: 0 };
  } else {
    if (typeof patch.hasTargetBox === "boolean") {
      next.hasTargetBox = patch.hasTargetBox;
      changedFields.push("hasTargetBox");
    }
    if (typeof patch.targetPartName === "string") {
      next.targetPartName = patch.targetPartName.trim();
      changedFields.push("targetPartName");
    }

    const hasFullBoxPatch =
      typeof patch.boxYmin === "number" &&
      typeof patch.boxXmin === "number" &&
      typeof patch.boxYmax === "number" &&
      typeof patch.boxXmax === "number";
    const candidateBox = hasFullBoxPatch
      ? {
          ymin: patch.boxYmin,
          xmin: patch.boxXmin,
          ymax: patch.boxYmax,
          xmax: patch.boxXmax,
        }
      : next.box;

    const sanitized = sanitizeBoundingBox(candidateBox, hasCurrentImage, next.hasTargetBox);
    next.hasTargetBox = sanitized.hasTargetBox;
    next.box = sanitized.box;
    if (!sanitized.hasTargetBox) {
      next.targetPartName = "";
    }
    if (hasFullBoxPatch) changedFields.push("box");
  }

  return {
    data: next,
    confirmedPhysicalHazard,
    fixed: changedFields.length > 0,
    changedFields,
    issuesFound,
  };
}

async function runDiagnosisVerifier({
  verifierModel,
  imageParts,
  hasCurrentImage,
  hasPreviousImage,
  carInfo,
  investigationStateText,
  priorHistoryText,
  message,
  priorWasSafetyLocked,
  draft,
  draftConfirmedPhysicalHazard,
  draftB = null,
  draftBConfirmedPhysicalHazard = false,
  disagreements = [],
}) {
  const draftAToAudit = formatDraftForJudge(draft, draftConfirmedPhysicalHazard);
  const draftBSection = draftB
    ? `
DRAFT B (independent blind second opinion — compare strictly against raw evidence):
${JSON.stringify(formatDraftForJudge(draftB, draftBConfirmedPhysicalHazard), null, 2)}

DETECTED DISAGREEMENTS BETWEEN DRAFT A AND DRAFT B:
${disagreements.length > 0 ? disagreements.map((d) => `- ${d}`).join("\n") : "- None on core fields (still audit for shared blind spots, filler text, typos, terse whatsNeeded stubs, or missed hazards!)."}`
    : "";

  const verifierPrompt = `RAW CONTEXT:
VEHICLE: ${carInfo}
IMAGE STATUS: ${hasCurrentImage ? "CURRENT PHOTO ATTACHED (inspect raw pixels above yourself)" : hasPreviousImage ? "EARLIER REFERENCE PHOTO ATTACHED (do not allow bounding box or visualSummary)" : "NO PHOTO ATTACHED"}
PREVIOUS PERMANENT SAFETY LOCK: ${priorWasSafetyLocked ? "TRUE (DO_NOT_DRIVE — MUST STAY DO_NOT_DRIVE & SAFETY_STOP)" : "FALSE"}

INVESTIGATION STATE SO FAR:
${investigationStateText}

CONVERSATION SO FAR:
${priorHistoryText}

LATEST USER MESSAGE: ${message}

DRAFT A (primary draft — patch fields apply ON TOP of DRAFT A):
${JSON.stringify(draftAToAudit, null, 2)}
${draftBSection}

Perform independentCheck first, then return approved=true (all patch fields null) if DRAFT A has zero real defects, or approved=false with ONLY the corrected patch fields.`;

  const response = await generateWithRetry(
    {
      model: verifierModel,
      contents: [{ role: "user", parts: [...imageParts, { text: verifierPrompt }] }],
      config: {
        systemInstruction: VERIFIER_SYSTEM_INSTRUCTION,
        responseMimeType: "application/json",
        responseSchema: VERIFIER_RESPONSE_SCHEMA,
        ...buildThinkingConfig(VERIFIER_THINKING_LEVEL),
      },
    },
    1 // Keep Pass 3 fast; gracefully fall back on transient errors / 429
  );

  return parseAiJson(response);
}

// =========================================================
// ROUTES
// =========================================================

app.get("/health", (_req, res) => {
  res.json({
    ok: true,
    model: GEMINI_MODEL,
    visionModel: GEMINI_VISION_MODEL,
    verifierEnabled: ENABLE_VERIFIER,
    verifierModel: VERIFIER_MODEL || GEMINI_MODEL,
    verifierMode: VERIFIER_MODE,
    draftThinkingLevel: DRAFT_THINKING_LEVEL,
    verifierThinkingLevel: VERIFIER_THINKING_LEVEL,
    tripleCheckEnabled: ENABLE_VERIFIER && ENABLE_TRIPLE_CHECK,
    secondDraftModel: SECOND_DRAFT_MODEL || GEMINI_MODEL,
    secondDraftThinkingLevel: SECOND_DRAFT_THINKING_LEVEL,
    judgeOnlyOnDisagreement: JUDGE_ONLY_ON_DISAGREEMENT,
    tripleCheckBudgetMs: TRIPLE_CHECK_BUDGET_MS,
    apiKeyConfigured: Boolean(GEMINI_API_KEY),
    apiVersion: "3.1",
    features: [
      "directAnswer",
      "diagnosticStatus",
      "diagnosticPhase",
      "investigationStateJson",
      "pendingTestTracking",
      "suggestedTestOnDemand",
      "testGuideEndpoint",
      "loopBreaker",
      "evidenceGate",
      "unlockedDiyWithWarnings",
      "descriptiveWhatsNeeded",
      "referencePhoto",
      "safetyLockSplit",
      "fluidObservationReasoning",
      "singleBestGuessCommitment",
      "conditionalAdversarialVerifier",
      "tripleCheckParallelDrafts",
      "splitClarifyCard",
    ],
  });
});

// 1. MASTER-TECHNICIAN DIAGNOSIS: BLIND DRAFT A + BLIND DRAFT B -> PASS 3 JUDGE
app.post("/diagnose", handleImageUpload, async (req, res) => {
  const routeStartMs = Date.now();
  const hasCurrentImage = Boolean(req.currentImage);
  const hasPreviousImage = Boolean(req.previousImage) && !hasCurrentImage;
  const usesVisionModel = hasCurrentImage || hasPreviousImage;
  const activeModel = usesVisionModel ? GEMINI_VISION_MODEL : GEMINI_MODEL;
  const secondDraftModel = SECOND_DRAFT_MODEL || activeModel;
  const verifierModel = VERIFIER_MODEL || activeModel;

  try {
    if (!ensureApiKey(res)) return;

    const body = req.body || {};
    const carInfo = String(body.carInfo || "Unknown vehicle").trim() || "Unknown vehicle";
    const rawMessage = String(body.message || "").trim();

    if (!rawMessage && !hasCurrentImage) {
      return res.status(400).json({
        error: "Please describe the issue or attach a photo first.",
      });
    }

    const message = rawMessage || "Here is the photo.";
    const priorSafetyWarning = String(body.priorSafetyWarning || "").trim();
    const explicitPriorSafetyLock = parseOptionalBoolean(body.priorSafetyLockActive);

    const parsedHistory = sanitizeHistoryArray(body.history);
    const { priorHistory, priorUserTexts, userTurnCount } = splitHistoryAndCurrentTurn(
      parsedHistory,
      message
    );

    const priorState = parsePriorInvestigationState(
      body.priorInvestigationStateJson || body.investigationStateJson || ""
    );
    const investigationStateText = formatInvestigationStateForPrompt(priorState);
    const completedTestTitle = extractTestTitleFromResultMessage(message);

    const rawPriorFluid = String(body.priorFluidLevelStatus || "").trim().toUpperCase();
    const priorFluidHint = VALID_FLUID_LEVEL_STATUSES.has(rawPriorFluid)
      ? rawPriorFluid
      : priorState.fluidLevelStatus;

    const rawPriorBattery = String(body.priorBatteryCheckStatus || "").trim().toUpperCase();
    const priorBatteryHint = VALID_BATTERY_CHECK_STATUSES.has(rawPriorBattery)
      ? rawPriorBattery
      : priorState.batteryCheckStatus;

    const priorWasSafetyLocked = resolvePriorSafetyLock({
      priorSafetyLockActive: explicitPriorSafetyLock,
      priorHistory,
    });

    const priorHistoryText = formatHistoryForPrompt(priorHistory, {
      hasCurrentImage,
      hasPreviousImage,
    });

    const imageContextLabel = hasCurrentImage
      ? "CURRENT PHOTO ATTACHED THIS TURN (inspect pixels fresh; ignore any earlier assumptions)"
      : hasPreviousImage
      ? "NO NEW PHOTO THIS TURN — EARLIER REFERENCE PHOTO ATTACHED (verify carefully against what the user says; do NOT draw a bounding box)"
      : "NO PHOTO ATTACHED";

    // Build reusable image parts once so Draft A, Draft B, and Pass 3 inspect the exact same pixels
    const imageParts = [];
    if (hasCurrentImage) {
      imageParts.push({
        inlineData: {
          mimeType: req.currentImage.validatedMimeType || req.currentImage.mimetype || "image/jpeg",
          data: req.currentImage.buffer.toString("base64"),
        },
      });
    } else if (hasPreviousImage) {
      imageParts.push({
        text: "[ATTACHED REFERENCE PHOTO FROM AN EARLIER TURN — verify carefully alongside the user's latest message; do NOT draw a bounding box or populate visualSummary this turn.]",
      });
      imageParts.push({
        inlineData: {
          mimeType: req.previousImage.validatedMimeType || req.previousImage.mimetype || "image/jpeg",
          data: req.previousImage.buffer.toString("base64"),
        },
      });
    }

    const basePromptArgs = {
      carInfo,
      userTurnCount,
      imageContextLabel,
      priorFluidHint,
      priorBatteryHint,
      priorWasSafetyLocked,
      investigationStateText,
      priorHistoryText,
      message,
    };

    const primaryPrompt = buildDiagnosePrompt({ ...basePromptArgs, variant: "primary" });
    const secondOpinionPrompt = buildDiagnosePrompt({
      ...basePromptArgs,
      variant: "second_opinion",
    });

    // When we already know this turn needs verification (photo or always-mode),
    // fire Blind Draft A + Blind Draft B in PARALLEL to save a full round-trip.
    const runDraftsInParallel =
      ENABLE_VERIFIER &&
      ENABLE_TRIPLE_CHECK &&
      (hasCurrentImage || hasPreviousImage || VERIFIER_MODE === "always");

    let draftA = null;
    let draftB = null;
    let preRanDraftB = false;

    if (runDraftsInParallel) {
      preRanDraftB = true;
      const [resA, resB] = await Promise.allSettled([
        runDiagnosisDraft({
          model: activeModel,
          thinkingLevel: DRAFT_THINKING_LEVEL,
          imageParts,
          prompt: primaryPrompt,
          hasCurrentImage,
          hasPreviousImage,
          maxRetries: 1,
        }),
        runDiagnosisDraft({
          model: secondDraftModel,
          thinkingLevel: SECOND_DRAFT_THINKING_LEVEL,
          imageParts,
          prompt: secondOpinionPrompt,
          hasCurrentImage,
          hasPreviousImage,
          maxRetries: 1,
        }),
      ]);

      if (resA.status === "fulfilled") {
        draftA = resA.value;
        if (resB.status === "fulfilled") {
          draftB = resB.value;
        } else {
          console.warn(
            `[DraftB:${secondDraftModel}] Failed, continuing with Draft A:`,
            resB.reason?.message || resB.reason
          );
        }
      } else if (resB.status === "fulfilled") {
        console.warn(
          `[DraftA:${activeModel}] Failed, promoting Draft B to primary:`,
          resA.reason?.message || resA.reason
        );
        draftA = resB.value;
        draftB = null;
      } else {
        throw resA.reason || resB.reason;
      }
    } else {
      draftA = await runDiagnosisDraft({
        model: activeModel,
        thinkingLevel: DRAFT_THINKING_LEVEL,
        imageParts,
        prompt: primaryPrompt,
        hasCurrentImage,
        hasPreviousImage,
        maxRetries: 2,
      });
    }

    let data = draftA.data;
    let confirmedPhysicalHazard = draftA.confirmedPhysicalHazard;

    const askedForTestHowTo = userRequestedTestHowTo(message, {
      hasActiveOrPriorTest: Boolean(data.suggestedTest?.title || priorState.pendingTest?.title),
    });

    // Gate Pass 2/3 verification
    const gate = preRanDraftB
      ? {
          run: ENABLE_VERIFIER,
          reason: hasCurrentImage
            ? "current_photo"
            : hasPreviousImage
            ? "reference_photo"
            : "always_mode",
        }
      : shouldRunVerifier({
          draft: data,
          message,
          hasCurrentImage,
          hasPreviousImage,
          askedForTestHowTo,
        });

    if (gate.run) {
      // On text-only smart turns that triggered verification, collect blind Draft B now if budget allows.
      if (!preRanDraftB && ENABLE_TRIPLE_CHECK) {
        const budgetBeforeB = TRIPLE_CHECK_BUDGET_MS - (Date.now() - routeStartMs);
        if (budgetBeforeB >= 12000) {
          try {
            draftB = await runDiagnosisDraft({
              model: secondDraftModel,
              thinkingLevel: SECOND_DRAFT_THINKING_LEVEL,
              imageParts,
              prompt: secondOpinionPrompt,
              hasCurrentImage,
              hasPreviousImage,
              maxRetries: 1,
            });
          } catch (draftBErr) {
            console.warn(
              `[DraftB:${secondDraftModel}] Skipped after error (${gate.reason}):`,
              draftBErr?.message || draftBErr
            );
          }
        } else {
          console.warn(`[DraftB] Skipped to protect timeout budget (${budgetBeforeB}ms left)`);
        }
      }

      const disagreements = draftB
        ? buildDisagreementSummary(
            data,
            confirmedPhysicalHazard,
            draftB.data,
            draftB.confirmedPhysicalHazard
          )
        : [];
      const budgetBeforeJudge = TRIPLE_CHECK_BUDGET_MS - (Date.now() - routeStartMs);

      if (draftB && JUDGE_ONLY_ON_DISAGREEMENT && disagreements.length === 0) {
        console.log(
          `[TripleCheck] SKIPPED Judge (${gate.reason}) — Draft A & Draft B agreed on core fields`
        );
      } else if (budgetBeforeJudge < 8000) {
        console.warn(
          `[TripleCheck] SKIPPED Judge to protect timeout budget (${budgetBeforeJudge}ms left)`
        );
        if (draftB) {
          const tempA = { data, confirmedPhysicalHazard };
          applyConservativeSafetyFallback(tempA, draftB);
          data = tempA.data;
          confirmedPhysicalHazard = tempA.confirmedPhysicalHazard;
        }
      } else {
        const passLabel = draftB ? "TripleCheck Judge" : "Verifier (2-pass fallback)";
        const startMs = Date.now();
        try {
          const patch = await runDiagnosisVerifier({
            verifierModel,
            imageParts,
            hasCurrentImage,
            hasPreviousImage,
            carInfo,
            investigationStateText,
            priorHistoryText,
            message,
            priorWasSafetyLocked,
            draft: data,
            draftConfirmedPhysicalHazard: confirmedPhysicalHazard,
            draftB: draftB?.data || null,
            draftBConfirmedPhysicalHazard: draftB?.confirmedPhysicalHazard || false,
            disagreements,
          });

          const patched = applyVerifierPatch(data, confirmedPhysicalHazard, patch, {
            hasCurrentImage,
          });
          data = patched.data;
          confirmedPhysicalHazard = patched.confirmedPhysicalHazard;

          const elapsedMs = Date.now() - startMs;
          const totalMs = Date.now() - routeStartMs;
          if (patched.fixed) {
            console.log(
              `[${passLabel}:${verifierModel}] FIXED (${gate.reason}, judge=${elapsedMs}ms, total=${totalMs}ms) diffs=[${disagreements.join("; ")}] fields=[${patched.changedFields.join(", ")}] issues=${JSON.stringify(patched.issuesFound)}`
            );
          } else {
            console.log(
              `[${passLabel}:${verifierModel}] PASS (${gate.reason}, judge=${elapsedMs}ms, total=${totalMs}ms) diffs=[${disagreements.join("; ")}]`
            );
          }
        } catch (verifyErr) {
          console.warn(
            `[${passLabel}:${verifierModel}] Skipped after error (${gate.reason}):`,
            verifyErr?.message || verifyErr
          );
          if (draftB) {
            const tempA = { data, confirmedPhysicalHazard };
            applyConservativeSafetyFallback(tempA, draftB);
            data = tempA.data;
            confirmedPhysicalHazard = tempA.confirmedPhysicalHazard;
          }
        }
      }
    } else {
      console.log(`[TripleCheck] Skipped (${gate.reason})`);
    }

    // Run a focused vision pass when a photo question names a component but the
    // diagnosis/verifier did not return a box. The annotation result is kept
    // independent from primaryDiagnosis and diagnosticPhase.
    const asksAboutVisiblePart = /\b(?:which|where|what|locate|show|mark|draw|look|identify|point(?:\s+out)?|could\s+.*cause)\b/i.test(message) &&
      /\b(?:cat(?:alytic)?\s+converter|converter|sensor|pump|hose|belt|battery|reservoir|cap|part|component|brake|exhaust|filter|valve|alternator|starter)\b/i.test(message);
    if (hasCurrentImage && asksAboutVisiblePart && !data.hasTargetBox) {
      try {
        const annotation = await runFocusedPhotoAnnotation({
          model: GEMINI_VISION_MODEL,
          imageParts,
          carInfo,
          message,
        });
        if (annotation.hasTargetBox) {
          data.hasTargetBox = true;
          data.targetPartName = annotation.targetPartName;
          data.box = annotation.box;
          console.log(`[PhotoAnnotation] Added focused box for ${annotation.targetPartName || "requested part"}`);
        } else {
          console.log("[PhotoAnnotation] Requested part not confidently visible; leaving photo unmarked");
        }
      } catch (annotationErr) {
        console.warn("[PhotoAnnotation] Focused annotation failed:", annotationErr?.message || annotationErr);
      }
    }

    // Extract temporary state-update arrays before stripping them from the response payload
    const confirmedFactsUpdate = dedupeStringArray(data.confirmedFactsUpdate, 3);
    const ruledOutCauses = dedupeStringArray(data.ruledOutCauses, 3);
    delete data.confirmedFactsUpdate;
    delete data.ruledOutCauses;

    // Hard safety-lock & state invariants ALWAYS run AFTER Pass 3
    const hardRedFlagWarning = detectHardSafetyRedFlag([
      message,
      ...priorUserTexts,
      data.visualSummary,
      data.primaryDiagnosis,
    ]);

    const chargingOnlySuspicion = isUnconfirmedChargingSuspicion(
      data.primaryDiagnosis,
      data.safetyWarningText,
      data.cautionText
    );

    const modelRequestedHardLock =
      data.severity === "DO_NOT_DRIVE" &&
      confirmedPhysicalHazard &&
      !chargingOnlySuspicion;

    if (priorWasSafetyLocked || hardRedFlagWarning || modelRequestedHardLock) {
      data.severity = "DO_NOT_DRIVE";
      data.safetyLockActive = true;
      data.safetyWarningText =
        priorSafetyWarning ||
        hardRedFlagWarning ||
        data.safetyWarningText ||
        DEFAULT_DO_NOT_DRIVE_WARNING;
      data.cautionText = "";
    } else if (data.severity === "DO_NOT_DRIVE") {
      data.severity = "MEDIUM";
      data.safetyLockActive = false;
      data.cautionText =
        data.cautionText || data.safetyWarningText || DEFAULT_MEDIUM_CAUTION;
      data.safetyWarningText = "";
    } else if (data.severity === "MEDIUM") {
      data.safetyLockActive = false;
      data.safetyWarningText = "";
      if (!data.cautionText && chargingOnlySuspicion) {
        data.cautionText = DEFAULT_MEDIUM_CAUTION;
      }
    } else {
      data.safetyLockActive = false;
      data.safetyWarningText = "";
      data.cautionText = "";
    }

    data.isMajorOrSafetyCritical =
      data.isMajorOrSafetyCritical || isMajorOrSafetyCriticalRepair(data.primaryDiagnosis);

    // Clean possibleProblems so it never duplicates primaryDiagnosis
    const primaryNorm = normalizeComparableText(data.primaryDiagnosis);
    data.possibleProblems = dedupeStringArray(data.possibleProblems, 4)
      .filter((item) => !primaryNorm || normalizeComparableText(item) !== primaryNorm)
      .slice(0, 3);
    data.whatsNeeded = dedupeStringArray(data.whatsNeeded, 3);

    const heldByGate = applyEvidenceGate(data, {
      userTexts: [...priorUserTexts, message],
      completedTestTitle,
    });

    // Finalize diagnosticPhase, loopBreakerTriggered, and diagnosticStatus consistently with MechanixCloud.kt
    const defaultOpenPhase =
      userTurnCount <= 1
        ? "GATHERING_SYMPTOMS"
        : userTurnCount === 2
        ? "NARROWING_HYPOTHESES"
        : "VERIFYING_LEAD_CAUSE";

    let resolvedPhase = normalizeDiagnosticPhase(data.diagnosticPhase);
    if (resolvedPhase === "SAFETY_STOP" && !data.safetyLockActive) {
      resolvedPhase = defaultOpenPhase;
    }
    if (resolvedPhase === "CONFIRMED" && data.confidence < 80) {
      resolvedPhase = defaultOpenPhase;
    }

    let nextTurnsWithoutProgress = 0;

    if (data.isPartLocationHelp) {
      data.diagnosticStatus = "PART_LOCATION";
      data.confidence = Math.min(data.confidence, 75);
      data.diagnosticPhase = data.safetyLockActive ? "SAFETY_STOP" : "PART_LOCATION";
      if (!data.whatsGoingOn && data.missingInfoRequest) {
        data.whatsGoingOn = data.missingInfoRequest;
      }
    } else if (resolvedPhase === "INCONCLUSIVE_INSPECT_SHOP") {
      data.diagnosticStatus = "PRELIMINARY_OPTIONS";
      data.diagnosticPhase = data.safetyLockActive ? "SAFETY_STOP" : "INCONCLUSIVE_INSPECT_SHOP";
      data.confidence = Math.min(data.confidence, 75);
      data.forceShowOptions = true;
      data.whatsNeeded = [];
      data.optionalPhotoTip = "";
    } else if (data.forceShowOptions && data.confidence < 80) {
      data.diagnosticStatus = "PRELIMINARY_OPTIONS";
      data.diagnosticPhase = data.safetyLockActive
        ? "SAFETY_STOP"
        : resolvedPhase || defaultOpenPhase;
      data.whatsNeeded = [];
      data.optionalPhotoTip = "";
    } else if (data.confidence >= 80) {
      data.diagnosticStatus = "CONFIRMED";
      data.diagnosticPhase = data.safetyLockActive ? "SAFETY_STOP" : "CONFIRMED";
      data.whatsNeeded = [];
      data.optionalPhotoTip = "";
    } else {
      const sameLead =
        primaryNorm.length > 0 &&
        primaryNorm === normalizeComparableText(priorState.leadingHypothesis);
      const stalledTurn =
        !heldByGate &&
        !completedTestTitle &&
        !hasCurrentImage &&
        priorState.lastConfidence > 0 &&
        data.confidence < priorState.lastConfidence + 10 &&
        (sameLead || confirmedFactsUpdate.length === 0);
      nextTurnsWithoutProgress = stalledTurn ? priorState.turnsWithoutProgress + 1 : 0;

      const shouldTriggerLoopBreaker =
        userTurnCount >= LOOP_BREAKER_MAX_TURNS ||
        (!hasCurrentImage && userTurnCount >= LOOP_BREAKER_MIN_TEXT_TURNS) ||
        (nextTurnsWithoutProgress >= LOOP_BREAKER_STALL_TURNS && userTurnCount >= 4);

      if (shouldTriggerLoopBreaker) {
        data.loopBreakerTriggered = true;
        data.forceShowOptions = true;
        data.diagnosticStatus = "PRELIMINARY_OPTIONS";
        data.diagnosticPhase = data.safetyLockActive ? "SAFETY_STOP" : "INCONCLUSIVE_INSPECT_SHOP";
        data.confidence = Math.min(data.confidence, 75);
        data.whatsNeeded = [];
        data.optionalPhotoTip = "";
        if (!data.whatsGoingOn) {
          data.whatsGoingOn =
            "After several back-and-forth checks, we still can't confirm the culprit safely from messages alone — an in-person inspection is the clearest next step.";
        }
      } else {
        data.diagnosticStatus = "CLARIFYING";
        data.diagnosticPhase = data.safetyLockActive
          ? "SAFETY_STOP"
          : resolvedPhase && resolvedPhase !== "PART_LOCATION"
          ? resolvedPhase
          : defaultOpenPhase;
        if (!data.whatsGoingOn && data.missingInfoRequest) {
          data.whatsGoingOn = data.missingInfoRequest;
        }
        if (!data.whatsGoingOn && data.whatsNeeded.length === 0) {
          data.whatsGoingOn =
            "Tell me a bit more about what you're noticing so I can narrow this down.";
        }
      }
    }

    // Finalize suggestedTest deterministically:
    // - Never auto-open on a normal turn; only set autoOpenGuide=true when the user asked how to do it.
    // - Restore pendingTest if the user said "I don't know how to do this" and the model omitted it.
    // - Avoid re-suggesting the exact test that was just completed or skipped.
    const finalAskedHowTo = userRequestedTestHowTo(message, {
      hasActiveOrPriorTest: Boolean(data.suggestedTest?.title || priorState.pendingTest?.title),
    });

    if (finalAskedHowTo) {
      const targetTest = sanitizeSuggestedTest(data.suggestedTest || priorState.pendingTest);
      if (targetTest) {
        targetTest.autoOpenGuide = true;
        data.suggestedTest = targetTest;
        if (!data.directAnswer) {
          data.directAnswer = `No problem — I'm opening the step-by-step guide with YouTube tutorials for "${targetTest.title}" so you can follow along at your own pace.`;
        }
      } else {
        data.suggestedTest = null;
      }
    } else if (data.diagnosticStatus === "CLARIFYING" || data.diagnosticStatus === "PART_LOCATION") {
      const sanitized = sanitizeSuggestedTest(data.suggestedTest);
      if (
        sanitized &&
        completedTestTitle &&
        normalizeComparableText(sanitized.title) === normalizeComparableText(completedTestTitle)
      ) {
        data.suggestedTest = null;
      } else if (sanitized) {
        sanitized.autoOpenGuide = false;
        data.suggestedTest = sanitized;
      } else {
        data.suggestedTest = null;
      }
    } else {
      data.suggestedTest = null;
    }

    // Keep mechanic visually recommended for major/safety/preliminary cases,
    // while NEVER locking DIY access.
    const isPreliminaryOrOpen =
      data.diagnosticStatus !== "CONFIRMED" ||
      data.confidence < 80 ||
      data.diagnosticPhase === "INCONCLUSIVE_INSPECT_SHOP";

    if (data.isMajorOrSafetyCritical || data.safetyLockActive || isPreliminaryOrOpen) {
      data.recommendedChoice = "MECHANIC";
    }

    const access = evaluateDiyAccess({
      carInfo,
      diagnosis: data.primaryDiagnosis,
      confidence: data.confidence,
      severity: data.severity,
      safetyLockActive: data.safetyLockActive,
      isMajorOrSafetyCritical: data.isMajorOrSafetyCritical,
      diagnosticStatus: data.diagnosticStatus,
      diagnosticPhase: data.diagnosticPhase,
    });
    data.diyAllowed = access.diyAllowed; // always true
    data.diyBlockedReason = access.diyBlockedReason; // always ""
    data.diyWarningNote = access.diyWarningNote;

    data.missingInfoRequest =
      data.diagnosticStatus === "CLARIFYING" || data.diagnosticStatus === "PART_LOCATION"
        ? buildClarifyFallbackText({
            whatsGoingOn: data.whatsGoingOn,
            whatsNeeded: data.whatsNeeded,
            optionalPhotoTip: data.optionalPhotoTip,
          })
        : "";

    data.investigationStateJson = buildUpdatedInvestigationState({
      priorState,
      data,
      confirmedFactsUpdate,
      ruledOutCauses,
      userTurnCount,
      nextTurnsWithoutProgress,
      completedTestTitle,
    });

    res.json(data);
  } catch (err) {
    console.error("Diagnose error:", err);
    res.status(503).json({ error: formatFriendlyError(err, activeModel) });
  }
});

// 2. DIY GUIDE: ALWAYS UNLOCKED WITH HONEST WARNINGS & VERIFICATION NOTES
app.post("/diy-guide", async (req, res) => {
  try {
    if (!ensureApiKey(res)) return;

    const body = req.body || {};
    const rawCarInfo = String(body.carInfo || "").trim();
    const hasValidCar = isValidVehicleInfo(rawCarInfo);
    const carInfoForPrompt = hasValidCar
      ? rawCarInfo
      : `${rawCarInfo || "Unknown vehicle"} (exact Year/Make/Model not provided — describe general layout and remind user to verify differences)`;

    const diagnosis = String(body.diagnosis || "").trim();
    if (!diagnosis) {
      return res.status(400).json({
        error: "Missing repair diagnosis. Return to the chat and select an option first.",
      });
    }

    const confidence = body.confidence;
    const isMajorOrSafetyCritical =
      parseBooleanFlag(body.isMajorOrSafetyCritical) || isMajorOrSafetyCriticalRepair(diagnosis);
    const explicitLock = parseOptionalBoolean(body.safetyLockActive) === true;
    const diagnosticStatus = String(body.diagnosticStatus || "").trim();
    const diagnosticPhase = String(body.diagnosticPhase || "").trim();

    const historyText = Array.isArray(body.history)
      ? sanitizeHistoryArray(body.history)
          .map((h) => `${h.role}: ${h.text}`)
          .join("\n")
      : String(body.history || "").trim();

    const hardRedFlag = detectHardSafetyRedFlag([diagnosis]);
    const isLocked =
      explicitLock ||
      String(body.severity || "").toUpperCase() === "DO_NOT_DRIVE" ||
      Boolean(hardRedFlag);
    const effectiveSeverity = isLocked
      ? "DO_NOT_DRIVE"
      : VALID_SEVERITIES.has(String(body.severity || "").toUpperCase())
      ? String(body.severity).toUpperCase()
      : "LOW";
    const safetyWarningText = isLocked ? hardRedFlag || DEFAULT_DO_NOT_DRIVE_WARNING : "";

    const access = evaluateDiyAccess({
      carInfo: rawCarInfo,
      diagnosis,
      confidence,
      severity: effectiveSeverity,
      safetyLockActive: isLocked,
      isMajorOrSafetyCritical,
      diagnosticStatus,
      diagnosticPhase,
    });

    const safetyContextLines = [];
    if (isLocked) {
      safetyContextLines.push(`- ACTIVE DO NOT DRIVE WARNING: ${safetyWarningText}`);
    }
    if (isMajorOrSafetyCritical) {
      safetyContextLines.push(
        "- MAJOR OR SAFETY-CRITICAL SYSTEM: Emphasize professional precautions, required support equipment, and when to stop and call a shop."
      );
    }
    if (!hasValidCar) {
      safetyContextLines.push(
        "- VEHICLE YEAR/MAKE/MODEL MISSING: Keep procedures general and note where layouts, tools, or specs vary by vehicle."
      );
    }
    if (
      String(diagnosticStatus).toUpperCase() === "PRELIMINARY_OPTIONS" ||
      (confidence !== undefined && Number.isFinite(Number(confidence)) && clampConfidence(confidence) < 80)
    ) {
      safetyContextLines.push(
        "- PRELIMINARY DIAGNOSIS: Emphasize confirming the exact fault physically before ordering or replacing parts."
      );
    }

    const prompt = `You are a cautious, helpful master automotive technician writing a beginner-friendly DIY guide.
VEHICLE: ${carInfoForPrompt}
WORKING DIAGNOSIS (NOT PHYSICALLY VERIFIED): ${diagnosis}
CONTEXT: ${historyText || "None"}
${safetyContextLines.length > 0 ? `EXTRA WARNINGS TO RESPECT:\n${safetyContextLines.join("\n")}\n` : ""}
Follow the provided JSON response schema and these safety rules:
- Treat this as a working diagnosis, NOT a confirmed failure. Step 1 MUST tell the user how to physically verify the suspected part/condition before buying parts or removing components.
- You do NOT have access to the factory service manual. Do NOT invent exact OEM part numbers, bolt torque specs, or exact fluid capacities. Name general fluid/part types and tell the user to verify exact specs on the cap, parts store catalog, or owner's manual for their exact engine/trim.
- Note that trim/engine differences (4-cyl vs V6, AWD vs FWD, hybrid) can change part locations and specs.
- Anytime the vehicle is lifted, require flat ground, wheel chocks, and jack stands — never work under a vehicle supported only by a jack.
- For 12V battery terminal work, specify engine off, keys out, keeping metal tools from bridging between positive and negative/chassis, and handling the negative clamp before touching positive.
- Include 3-4 verificationNotes, practical whatToBuy items with fitment reminders, 3-4 youtubeVideos search queries (marking isCloseMatchOnly when covering a related trim/year), and 4-7 small single-action steps starting with verification.`;

    const response = await generateWithRetry({
      model: GEMINI_MODEL,
      contents: prompt,
      config: {
        responseMimeType: "application/json",
        ...buildThinkingConfig(DRAFT_THINKING_LEVEL),
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            verificationNotes: {
              type: Type.ARRAY,
              items: { type: Type.STRING },
            },
            whatToBuy: {
              type: Type.ARRAY,
              items: {
                type: Type.OBJECT,
                properties: {
                  item: { type: Type.STRING },
                  specOrNote: { type: Type.STRING },
                },
                required: ["item", "specOrNote"],
              },
            },
            youtubeVideos: {
              type: Type.ARRAY,
              items: {
                type: Type.OBJECT,
                properties: {
                  title: { type: Type.STRING },
                  searchQuery: { type: Type.STRING },
                  isCloseMatchOnly: { type: Type.BOOLEAN },
                  matchNote: { type: Type.STRING },
                },
                required: ["title", "searchQuery", "isCloseMatchOnly", "matchNote"],
              },
            },
            steps: {
              type: Type.ARRAY,
              items: {
                type: Type.OBJECT,
                properties: {
                  stepNumber: { type: Type.INTEGER },
                  title: { type: Type.STRING },
                  instruction: { type: Type.STRING },
                  safetyTip: { type: Type.STRING },
                },
                required: ["stepNumber", "title", "instruction", "safetyTip"],
              },
            },
          },
          required: ["verificationNotes", "whatToBuy", "youtubeVideos", "steps"],
        },
      },
    });

    const parsed = parseAiJson(response);

    const prependNotes = [];
    if (access.diyWarningNote) prependNotes.push(access.diyWarningNote);
    const verificationNotes = dedupeStringArray([
      ...prependNotes,
      ...toStringArray(parsed.verificationNotes),
    ]);

    const whatToBuy = Array.isArray(parsed.whatToBuy)
      ? parsed.whatToBuy
          .filter((entry) => entry && typeof entry === "object")
          .map((entry) => ({
            item: String(entry.item || "").trim(),
            specOrNote: String(entry.specOrNote || "").trim(),
          }))
          .filter((entry) => entry.item.length > 0)
      : [];

    const youtubeVideos = Array.isArray(parsed.youtubeVideos)
      ? parsed.youtubeVideos
          .filter((entry) => entry && typeof entry === "object")
          .map((entry) => {
            const title = String(entry.title || "").trim();
            const searchQuery =
              String(entry.searchQuery || "").trim() ||
              `${hasValidCar ? rawCarInfo : ""} ${title}`.trim();
            return {
              title,
              searchQuery,
              isCloseMatchOnly: Boolean(entry.isCloseMatchOnly),
              matchNote: String(entry.matchNote || "").trim(),
            };
          })
          .filter((entry) => entry.title.length > 0 && entry.searchQuery.length > 0)
      : [];

    const steps = Array.isArray(parsed.steps)
      ? parsed.steps
          .filter((entry) => entry && typeof entry === "object")
          .map((entry) => ({
            title: String(entry.title || "").trim(),
            instruction: String(entry.instruction || "").trim(),
            safetyTip: String(entry.safetyTip || "").trim(),
          }))
          .filter((entry) => entry.title.length > 0 || entry.instruction.length > 0)
          .map((entry, idx) => ({
            stepNumber: idx + 1,
            ...entry,
          }))
      : [];

    if (steps.length === 0) {
      return res.status(503).json({
        error: "Could not build a valid step-by-step guide — please try again.",
      });
    }

    res.json({
      verificationDisclaimer: DEFAULT_DIY_VERIFICATION_DISCLAIMER,
      verificationNotes,
      whatToBuy,
      youtubeVideos,
      steps,
      diyAllowed: true,
      diyWarningNote: access.diyWarningNote,
      severity: effectiveSeverity,
      safetyLockActive: isLocked,
      safetyWarningText,
    });
  } catch (err) {
    console.error("DIY guide error:", err);
    res.status(503).json({ error: formatFriendlyError(err, GEMINI_MODEL) });
  }
});

// 3. ON-DEMAND DIAGNOSTIC TEST GUIDE (e.g., "Check for Spark", "Listen for Fuel Pump Prime")
app.post("/test-guide", async (req, res) => {
  try {
    if (!ensureApiKey(res)) return;

    const body = req.body || {};
    const rawCarInfo = String(body.carInfo || "").trim();
    const hasValidCar = isValidVehicleInfo(rawCarInfo);
    const carInfoForPrompt = hasValidCar
      ? rawCarInfo
      : `${rawCarInfo || "Unknown vehicle"} (exact Year/Make/Model not provided — describe general engine/layout variations clearly)`;

    const testTitle = String(body.testTitle || body.title || "").trim();
    if (!testTitle) {
      return res.status(400).json({
        error: "Missing diagnostic test title. Return to the chat and try again.",
      });
    }

    const testReason = String(body.testReason || body.reason || "").trim();
    const diagnosisContext = String(body.diagnosisContext || body.diagnosis || "").trim();
    const providedQuickResults = dedupeStringArray(body.quickResults, 4);
    const explicitLock = parseOptionalBoolean(body.safetyLockActive) === true;
    const isLocked =
      explicitLock || String(body.severity || "").toUpperCase() === "DO_NOT_DRIVE";
    const safetyWarningText = isLocked ? DEFAULT_DO_NOT_DRIVE_WARNING : "";

    const historyText = Array.isArray(body.history)
      ? sanitizeHistoryArray(body.history)
          .map((h) => `${h.role}: ${h.text}`)
          .join("\n")
      : String(body.history || "").trim();

    const prompt = `You are a patient, safety-conscious master automotive technician teaching a beginner how to perform a NON-DESTRUCTIVE diagnostic check (NOT a part replacement repair).
VEHICLE: ${carInfoForPrompt}
DIAGNOSTIC TEST TO TEACH: ${testTitle}
${testReason ? `WHAT THIS TEST RULES IN/OUT: ${testReason}` : ""}
${diagnosisContext ? `SYMPTOM / SUSPECTED AREA: ${diagnosisContext}` : ""}
${providedQuickResults.length > 0 ? `TARGET OUTCOMES TO MATCH: ${providedQuickResults.join(" | ")}` : ""}
${isLocked ? `ACTIVE DO NOT DRIVE WARNING: ${safetyWarningText}` : ""}
CONTEXT: ${historyText || "None"}

Follow the provided JSON response schema and these rules strictly:
- Focus purely on performing the diagnostic check safely and observing the result clearly — do NOT write a full part-replacement guide.
- Assume the user has never done this test before: explain where to look, how to recognize what a normal vs. abnormal result looks/sounds like, and keep each step to one clear action (4-6 steps total).
- Never invent exact OEM part numbers, bolt torque specs, fuse slot numbers, or exact model-specific pinouts — tell the user to confirm fuse/relay diagrams on the lid or owner's manual for their exact trim/year.
- Include concrete beginner safety tips in every step where relevant:
  - For spark tests: strongly recommend using an inexpensive inline spark tester (safer than grounding a plug by hand), keep away from fuel leaks/vapors, avoid touching high-voltage leads while cranking, and watch out for moving belts/cooling fans.
  - For electrical/battery/fuse checks: engine off & keys out before disconnecting anything, never bridge terminals with metal tools.
  - For any under-car check: flat ground, parking brake, wheel chocks, and jack stands — never rely on a jack alone.
- whatToBuy: List only the simple tools/testers actually helpful for THIS check (or free/household items like a flashlight), with practical tips (e.g., "Inline spark tester — cheap at auto parts stores, safest option").
- youtubeVideos: Provide 3-4 practical YouTube search queries matching this exact test (include the vehicle Year/Make/Model if provided, or mark isCloseMatchOnly = true with a brief matchNote when pointing to a general/similar-engine tutorial).
- verificationNotes: 2-4 brief reminders about trim/engine layout differences, testing safety, and verifying fuse/diagram labels.
- quickResults: Return 3-4 short, plain-English tap-to-send result labels matching the possible outcomes of this test (e.g., "Strong blue spark", "Weak/orange spark", "No spark at all", "Could not tell").`;

    const response = await generateWithRetry({
      model: GEMINI_MODEL,
      contents: prompt,
      config: {
        responseMimeType: "application/json",
        ...buildThinkingConfig(DRAFT_THINKING_LEVEL),
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            title: { type: Type.STRING },
            verificationNotes: {
              type: Type.ARRAY,
              items: { type: Type.STRING },
            },
            whatToBuy: {
              type: Type.ARRAY,
              items: {
                type: Type.OBJECT,
                properties: {
                  item: { type: Type.STRING },
                  specOrNote: { type: Type.STRING },
                },
                required: ["item", "specOrNote"],
              },
            },
            youtubeVideos: {
              type: Type.ARRAY,
              items: {
                type: Type.OBJECT,
                properties: {
                  title: { type: Type.STRING },
                  searchQuery: { type: Type.STRING },
                  isCloseMatchOnly: { type: Type.BOOLEAN },
                  matchNote: { type: Type.STRING },
                },
                required: ["title", "searchQuery", "isCloseMatchOnly", "matchNote"],
              },
            },
            steps: {
              type: Type.ARRAY,
              items: {
                type: Type.OBJECT,
                properties: {
                  stepNumber: { type: Type.INTEGER },
                  title: { type: Type.STRING },
                  instruction: { type: Type.STRING },
                  safetyTip: { type: Type.STRING },
                },
                required: ["stepNumber", "title", "instruction", "safetyTip"],
              },
            },
            quickResults: {
              type: Type.ARRAY,
              items: { type: Type.STRING },
            },
          },
          required: ["title", "verificationNotes", "whatToBuy", "youtubeVideos", "steps", "quickResults"],
        },
      },
    });

    const parsed = parseAiJson(response);

    const prependNotes = [];
    if (isLocked) {
      prependNotes.push(
        "Safety warning active (Do Not Drive). Only perform passive checks if completely safe — stop immediately and call a shop if anything seems hazardous."
      );
    }
    if (!hasValidCar) {
      prependNotes.push(
        "Year, Make, and Model weren't provided — exact component locations, coil packs, and fuse boxes vary across engines and trims."
      );
    }
    const verificationNotes = dedupeStringArray([
      ...prependNotes,
      ...toStringArray(parsed.verificationNotes),
    ]);

    const whatToBuy = Array.isArray(parsed.whatToBuy)
      ? parsed.whatToBuy
          .filter((entry) => entry && typeof entry === "object")
          .map((entry) => ({
            item: String(entry.item || "").trim(),
            specOrNote: String(entry.specOrNote || "").trim(),
          }))
          .filter((entry) => entry.item.length > 0)
      : [];

    const youtubeVideos = Array.isArray(parsed.youtubeVideos)
      ? parsed.youtubeVideos
          .filter((entry) => entry && typeof entry === "object")
          .map((entry) => {
            const title = String(entry.title || "").trim();
            const searchQuery =
              String(entry.searchQuery || "").trim() ||
              `${hasValidCar ? rawCarInfo : ""} ${testTitle} ${title}`.trim();
            return {
              title,
              searchQuery,
              isCloseMatchOnly: Boolean(entry.isCloseMatchOnly),
              matchNote: String(entry.matchNote || "").trim(),
            };
          })
          .filter((entry) => entry.title.length > 0 && entry.searchQuery.length > 0)
      : [];

    const steps = Array.isArray(parsed.steps)
      ? parsed.steps
          .filter((entry) => entry && typeof entry === "object")
          .map((entry) => ({
            title: String(entry.title || "").trim(),
            instruction: String(entry.instruction || "").trim(),
            safetyTip: String(entry.safetyTip || "").trim(),
          }))
          .filter((entry) => entry.title.length > 0 || entry.instruction.length > 0)
          .map((entry, idx) => ({
            stepNumber: idx + 1,
            ...entry,
          }))
      : [];

    if (steps.length === 0) {
      return res.status(503).json({
        error: "Could not build a valid diagnostic test guide — please try again.",
      });
    }

    const aiQuickResults = dedupeStringArray(parsed.quickResults, 5);
    const quickResults =
      aiQuickResults.length > 0
        ? aiQuickResults
        : providedQuickResults.length > 0
        ? providedQuickResults
        : ["Passed / looked normal", "Found a problem", "Could not tell"];

    res.json({
      title: String(parsed.title || "").trim() || testTitle,
      verificationDisclaimer: DEFAULT_TEST_VERIFICATION_DISCLAIMER,
      verificationNotes,
      whatToBuy,
      youtubeVideos,
      steps,
      quickResults,
      severity: isLocked ? "DO_NOT_DRIVE" : "LOW",
      safetyLockActive: isLocked,
      safetyWarningText,
    });
  } catch (err) {
    console.error("Test guide error:", err);
    res.status(503).json({ error: formatFriendlyError(err, GEMINI_MODEL) });
  }
});

// 4. MULTI-TURN + VISION INLINE "I GOT STUCK HERE" BREAKPOINT CHAT
app.post("/stuck", handleImageUpload, async (req, res) => {
  const hasCurrentImage = Boolean(req.currentImage);
  const hasPreviousImage = Boolean(req.previousImage) && !hasCurrentImage;
  const usesVisionModel = hasCurrentImage || hasPreviousImage;
  const activeModel = usesVisionModel ? GEMINI_VISION_MODEL : GEMINI_MODEL;

  try {
    if (!ensureApiKey(res)) return;

    const body = req.body || {};
    const carInfo = String(body.carInfo || "Unknown vehicle").trim() || "Unknown vehicle";
    const diagnosis = String(body.diagnosis || "").trim();
    const rawStep = Number(body.stepNumber);
    const safeStepNumber = Number.isFinite(rawStep) && rawStep > 0 ? Math.trunc(rawStep) : 1;
    const stepTitle = String(body.stepTitle || "").trim();
    const stepInstruction = String(body.stepInstruction || "").trim();
    const rawQuestion = String(body.userQuestion || "").trim();
    const priorSafetyWarning = String(body.priorSafetyWarning || "").trim();
    const explicitPriorSafetyLock = parseOptionalBoolean(body.priorSafetyLockActive);

    if (!rawQuestion && !hasCurrentImage) {
      return res.status(400).json({
        error: "Type a question or attach a photo first.",
      });
    }

    const userQuestion = rawQuestion || "Here is a photo of where I am stuck on this step.";
    const parsedHistory = sanitizeHistoryArray(body.stuckHistory);
    const { priorHistory, priorUserTexts } = splitHistoryAndCurrentTurn(
      parsedHistory,
      userQuestion
    );

    const priorWasSafetyLocked = resolvePriorSafetyLock({
      priorSafetyLockActive: explicitPriorSafetyLock,
      priorHistory,
    });

    const threadContext = formatHistoryForPrompt(priorHistory, {
      hasCurrentImage,
      hasPreviousImage,
    });

    const prompt = `You are a helpful, straight-shooting master mechanic coaching a beginner mid-repair inside a step-by-step texting thread.
VEHICLE: ${carInfo}
REPAIR: ${diagnosis}
CURRENT STEP (#${safeStepNumber} - ${stepTitle}): ${stepInstruction}
IMAGE STATUS: ${hasCurrentImage ? "CURRENT PHOTO ATTACHED" : hasPreviousImage ? "REFERENCE PHOTO FROM EARLIER TURN ATTACHED (do not box)" : "NO PHOTO"}
PREVIOUS PERMANENT SAFETY LOCK: ${priorWasSafetyLocked ? "TRUE (DO_NOT_DRIVE — DO NOT DOWNGRADE)" : "FALSE"}

TROUBLESHOOTING THREAD ON THIS STEP SO FAR:
${threadContext}

LATEST USER MESSAGE: "${userQuestion}"

Follow the provided JSON response schema and these rules strictly:
1. IMMEDIATE BAILOUT / MECHANIC OVERRIDE (showOptions):
  - If the user says they cannot do this step, feel uncomfortable/unsafe, want to stop, lack tools, report a serious hazard (fuel/brake leak, jack failure, smoke, arcing, snapped bolt/line), or ask for a mechanic, set showOptions = true.
  - Give a brief, supportive 1-2 sentence reply in solution (noting not to drive if fluids are drained, parts are disassembled, or a hazard occurred).
2. SAFETY SEVERITY (severity, isConfirmedPhysicalHazard, cautionText, safetyWarningText):
  - Set DO_NOT_DRIVE and isConfirmedPhysicalHazard = true ONLY for real physical hazards (fuel/brake leak, damaged brake/steering line, jack slip, smoke/fire, severe overheating, oil pressure loss, arcing/melting battery cable).
  - If PREVIOUS PERMANENT SAFETY LOCK is TRUE, keep DO_NOT_DRIVE, isConfirmedPhysicalHazard = true, and showOptions = true.
  - Use MEDIUM with cautionText for non-catastrophic warnings.
3. SOLUTION (when showOptions = false):
  - Write 2-4 plain-English sentences. Answer directly first ("Yes", "No", or exact action) whenever the user asks a question.
  - Build on earlier replies without repeating yourself so they can continue to Step ${safeStepNumber + 1}. Never invent torque specs or OEM part numbers.
4. VISUAL SUMMARY & TARGET BOX (0-1000 normalized):
  - If NO CURRENT photo is attached this turn, return empty visualSummary, hasTargetBox = false, empty targetPartName, and all-zero box.
  - If a CURRENT photo IS attached, write a fresh 1-sentence factual visualSummary (never copy prior text), and tightly box the specific bolt/clip/connector/clamp/part only if clearly visible.`;

    const parts = [];
    if (hasCurrentImage) {
      parts.push({
        inlineData: {
          mimeType: req.currentImage.validatedMimeType || req.currentImage.mimetype || "image/jpeg",
          data: req.currentImage.buffer.toString("base64"),
        },
      });
    } else if (hasPreviousImage) {
      parts.push({
        text: "[ATTACHED REFERENCE PHOTO FROM AN EARLIER TURN — use only to answer accurately; do not draw a bounding box.]",
      });
      parts.push({
        inlineData: {
          mimeType: req.previousImage.validatedMimeType || req.previousImage.mimetype || "image/jpeg",
          data: req.previousImage.buffer.toString("base64"),
        },
      });
    }
    parts.push({ text: prompt });

    const response = await generateWithRetry({
      model: activeModel,
      contents: [{ role: "user", parts }],
      config: {
        responseMimeType: "application/json",
        ...buildThinkingConfig(DRAFT_THINKING_LEVEL),
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            solution: { type: Type.STRING },
            showOptions: { type: Type.BOOLEAN },
            severity: { type: Type.STRING, enum: ["LOW", "MEDIUM", "DO_NOT_DRIVE"] },
            isConfirmedPhysicalHazard: { type: Type.BOOLEAN },
            cautionText: { type: Type.STRING },
            safetyWarningText: { type: Type.STRING },
            visualSummary: { type: Type.STRING },
            hasTargetBox: { type: Type.BOOLEAN },
            targetPartName: { type: Type.STRING },
            box: {
              type: Type.OBJECT,
              properties: {
                ymin: { type: Type.NUMBER },
                xmin: { type: Type.NUMBER },
                ymax: { type: Type.NUMBER },
                xmax: { type: Type.NUMBER },
              },
              required: ["ymin", "xmin", "ymax", "xmax"],
            },
          },
          required: [
            "solution",
            "showOptions",
            "severity",
            "isConfirmedPhysicalHazard",
            "cautionText",
            "safetyWarningText",
            "visualSummary",
            "hasTargetBox",
            "targetPartName",
            "box",
          ],
        },
      },
    });

    const raw = parseAiJson(response);
    const boxResult = sanitizeBoundingBox(raw.box, hasCurrentImage, Boolean(raw.hasTargetBox));

    const data = {
      solution: String(raw.solution || "").trim(),
      showOptions: Boolean(raw.showOptions),
      severity: VALID_SEVERITIES.has(raw.severity) ? raw.severity : "LOW",
      safetyLockActive: false,
      cautionText: String(raw.cautionText || "").trim(),
      safetyWarningText: String(raw.safetyWarningText || "").trim(),
      visualSummary: hasCurrentImage ? stripStatusTags(raw.visualSummary) : "",
      usedReferencePhoto: hasPreviousImage,
      hasTargetBox: boxResult.hasTargetBox,
      targetPartName: boxResult.hasTargetBox ? String(raw.targetPartName || "").trim() : "",
      box: boxResult.box,
    };

    const hardRedFlagWarning = detectHardSafetyRedFlag([
      userQuestion,
      ...priorUserTexts,
      data.visualSummary,
      diagnosis,
    ]);

    const modelRequestedHardLock =
      data.severity === "DO_NOT_DRIVE" && Boolean(raw.isConfirmedPhysicalHazard);

    if (priorWasSafetyLocked || hardRedFlagWarning || modelRequestedHardLock) {
      data.severity = "DO_NOT_DRIVE";
      data.safetyLockActive = true;
      data.showOptions = true;
      data.safetyWarningText =
        priorSafetyWarning ||
        hardRedFlagWarning ||
        data.safetyWarningText ||
        DEFAULT_DO_NOT_DRIVE_WARNING;
      data.cautionText = "";
    } else if (data.severity === "DO_NOT_DRIVE") {
      data.severity = "MEDIUM";
      data.safetyLockActive = false;
      data.cautionText =
        data.cautionText || data.safetyWarningText || DEFAULT_MEDIUM_CAUTION;
      data.safetyWarningText = "";
    } else if (data.severity === "LOW") {
      data.cautionText = "";
      data.safetyWarningText = "";
    } else {
      data.safetyWarningText = "";
    }

    if (!data.solution) {
      data.solution = data.safetyLockActive
        ? data.safetyWarningText
        : "I couldn't generate a clear next step — try sending a closer photo or describing what you see.";
    }

    res.json(data);
  } catch (err) {
    console.error("Stuck endpoint error:", err);
    res.status(503).json({ error: formatFriendlyError(err, activeModel) });
  }
});

// 5. MECHANIC FINDER (PARTNERS + HONEST CATEGORY MAP SEARCHES)
app.post("/mechanics", async (req, res) => {
  try {
    const body = req.body || {};
    const carInfo = String(body.carInfo || "Unknown vehicle").trim() || "Unknown vehicle";
    const diagnosis = String(body.diagnosis || "").trim();
    const cleanLocation = String(body.location || "").replace(/\s+/g, " ").trim();
    const explicitLock = parseOptionalBoolean(body.safetyLockActive) === true;

    if (!cleanLocation) {
      return res.status(400).json({ error: "Please enter your location first." });
    }

    const hardRedFlag = detectHardSafetyRedFlag([diagnosis]);
    const isDoNotDrive =
      explicitLock ||
      String(body.severity || "").toUpperCase() === "DO_NOT_DRIVE" ||
      Boolean(hardRedFlag);
    const effectiveSeverity = isDoNotDrive
      ? "DO_NOT_DRIVE"
      : VALID_SEVERITIES.has(String(body.severity || "").toUpperCase())
      ? String(body.severity).toUpperCase()
      : "LOW";

    const partners = PARTNER_SHOPS.map((shop) => ({
      ...shop,
      isPartner: true,
      isSearchSuggestion: false,
    }));

    const searchCategories = buildMechanicSearchOptions({
      carInfo,
      diagnosis,
      location: cleanLocation,
      severity: effectiveSeverity,
    });

    const combined = [...partners, ...searchCategories].slice(0, 5);
    const notice = isDoNotDrive
      ? "Live shop lookup isn't connected yet. These buttons open real searches in your maps app near your location. Because this issue is flagged Do Not Drive, arrange a tow instead of driving to a shop."
      : "Live shop lookup isn't connected yet. These buttons open real searches in your maps app near your location — these are service categories, not specific verified shops. Check reviews, hours, and qualifications before visiting.";

    res.json({
      isLiveLookup: false,
      isDoNotDrive,
      severity: effectiveSeverity,
      notice,
      shops: combined,
    });
  } catch (err) {
    console.error("Mechanics endpoint error:", err);
    res.status(503).json({ error: formatFriendlyError(err) });
  }
});

// JSON 404 fallback
app.use((_req, res) => {
  res.status(404).json({ error: "Endpoint not found." });
});

// JSON error fallback (e.g., malformed JSON bodies)
app.use((err, _req, res, _next) => {
  if (err?.type === "entity.parse.failed") {
    return res.status(400).json({ error: "Invalid JSON request body." });
  }
  console.error("Unhandled server error:", err);
  return res.status(500).json({ error: "Unexpected server error." });
});

app.listen(PORT, "0.0.0.0", () => {
  console.log(
    `Mechanix backend running on http://0.0.0.0:${PORT} (api: 3.1, text: ${GEMINI_MODEL}, vision: ${GEMINI_VISION_MODEL}, secondDraft: ${ENABLE_VERIFIER && ENABLE_TRIPLE_CHECK ? SECOND_DRAFT_MODEL || "same-as-draft" : "off"}, verifier: ${ENABLE_VERIFIER ? `${VERIFIER_MODEL || "same-as-draft"} [${VERIFIER_MODE}]` : "off"}, judgeOnlyOnDiff: ${JUDGE_ONLY_ON_DISAGREEMENT}, budgetMs: ${TRIPLE_CHECK_BUDGET_MS}, thinking: ${DRAFT_THINKING_LEVEL}/${SECOND_DRAFT_THINKING_LEVEL}/${VERIFIER_THINKING_LEVEL})`
  );
});
