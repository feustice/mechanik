import express from "express";
import cors from "cors";
import multer from "multer";
import dotenv from "dotenv";
import { GoogleGenAI, Type } from "@google/genai";

dotenv.config();

const app = express();
const GEMINI_API_KEY = process.env.GEMINI_API_KEY || "";
const GEMINI_MODEL = process.env.GEMINI_MODEL || "gemini-3.5-flash-lite";
const GEMINI_VISION_MODEL = process.env.GEMINI_VISION_MODEL || GEMINI_MODEL;

// Verifier settings (defaults reuse the same AI with a separate QA job)
const ENABLE_VERIFIER = String(process.env.ENABLE_VERIFIER ?? "true").trim().toLowerCase() !== "false";
const VERIFIER_MODEL = String(process.env.VERIFIER_MODEL || "").trim(); // Empty = reuse active draft model
const VERIFIER_MODE = String(process.env.VERIFIER_MODE || "smart").trim().toLowerCase(); // "smart" | "always"
const DRAFT_THINKING_LEVEL = String(process.env.DRAFT_THINKING_LEVEL || "LOW").trim().toUpperCase();
const VERIFIER_THINKING_LEVEL = String(process.env.VERIFIER_THINKING_LEVEL || "MEDIUM").trim().toUpperCase();

const PORT = Number(process.env.PORT) || 3000;
const MAX_UPLOAD_BYTES = 10 * 1024 * 1024; // 10 MB per image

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
    return `Configured AI model (${modelUsed}) was not found — check GEMINI_MODEL / GEMINI_VISION_MODEL / VERIFIER_MODEL in .env.`;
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

function clampConfidence(raw) {
  const num = Number(raw);
  if (!Number.isFinite(num)) return 0;
  return Math.max(0, Math.min(100, Math.round(num)));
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

function matchesUnnegated(text, pattern, negatedPrefixWindow = 32) {
  const flags = pattern.flags.includes("g") ? pattern.flags : pattern.flags + "g";
  const re = new RegExp(pattern.source, flags);
  let m;
  while ((m = re.exec(text)) !== null) {
    const start = Math.max(0, m.index - negatedPrefixWindow);
    const before = text.slice(start, m.index);
    if (
      /\b(?:no|not|never|without|isn't|aren't|doesn't|didn't|wasn't|don't|none)\s+(?:[\w']+\s+){0,2}$/.test(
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

function evaluateDiyAccess({ carInfo }) {
  if (!isValidVehicleInfo(carInfo)) {
    return {
      diyAllowed: false,
      diyBlockedReason:
        "Enter your vehicle's Year, Make, and Model above before starting a DIY guide.",
    };
  }
  return { diyAllowed: true, diyBlockedReason: "" };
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
// PASS 2: ADVERSARIAL QA VERIFIER (SPARSE PATCH)
// =========================================================

const VERIFIER_SYSTEM_INSTRUCTION = `You are a strict Senior Automotive QA Inspector reviewing a junior mechanic AI's draft diagnosis BEFORE a driver sees it.
Your job is to FIND real flaws — do NOT rubber-stamp the draft.

Always inspect the raw evidence FIRST (any attached photo pixels, vehicle info, full conversation history, and latest user message), THEN audit the draft against this checklist:
1. PHOTO & FLUID ACCURACY: If a fluid tank is pictured, re-read COLD vs HOT labels, user temperature context (cold vs hot), glare/flash washout, and the dark liquid surface line yourself. Catch false "LOW" calls, filler captions (like "showing fluid levels"), or wrong labels.
2. TARGET BOX MATCH: Only allow hasTargetBox = true when a CURRENT photo is attached AND the pictured part actually IS primaryDiagnosis (or the exact inspection target). Turn hasTargetBox = false if the draft boxed a reservoir while blaming a separate part like a pump.
3. SINGLE BEST GUESS (NO HEDGING): primaryDiagnosis must name EXACTLY ONE culprit — never "or", "and/or", or "/". Both diyOption and mechanicOption summaries must cover ONLY that one culprit (no "bleed air or replace pump or belt" bundling). Runner-up causes belong ONLY in possibleProblems.
4. LISTEN & DO NOT RE-ASK: Catch ignored user corrections, missed answers to the user's question (must be answered plainly first in directAnswer), or follow-up questions already answered earlier in the thread.
5. ACCURACY, SPELLING & SAFETY: Fix typos (e.g., "Srench set" -> "Wrench set"), mismatched tools, fabricated exact OEM part numbers/torque specs/capacities, and over- or under-stated severity. Reserve DO_NOT_DRIVE + isConfirmedPhysicalHazard = true strictly for genuine acute hazards.

EFFICIENCY RULE:
- If EVERY check passes with zero real defects, return approved = true, issuesFound = [], and null for every patch field.
- If ANY check fails, return approved = false, list each concise defect in issuesFound, and provide corrected values ONLY for the fields that actually need changing (leave already-correct fields null). Use "" or [] ONLY when explicitly clearing a field.`;

const VERIFIER_RESPONSE_SCHEMA = {
  type: Type.OBJECT,
  properties: {
    independentCheck: {
      type: Type.STRING,
      description:
        "1-2 brief sentences verifying the raw evidence (photo line/part + user facts) independently before judging the draft.",
    },
    approved: {
      type: Type.BOOLEAN,
      description: "True ONLY if zero real defects were found. False if any field needs fixing.",
    },
    issuesFound: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
      description: "Concise list of defects caught. Empty array when approved is true.",
    },
    visualSummary: { type: Type.STRING, nullable: true },
    fluidLevelStatus: {
      type: Type.STRING,
      nullable: true,
      description: "One of LOW, NORMAL, HIGH, UNCLEAR, NOT_APPLICABLE — or null to keep draft.",
    },
    batteryCheckStatus: {
      type: Type.STRING,
      nullable: true,
      description:
        "One of CLAMP_OFF_OR_LOOSE, CORRODED, OK_SEATED, UNCLEAR, NOT_APPLICABLE — or null to keep draft.",
    },
    basicChecksStatus: {
      type: Type.STRING,
      nullable: true,
      description: "One of NEEDED, COMPLETED, NOT_APPLICABLE — or null to keep draft.",
    },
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
    severity: {
      type: Type.STRING,
      nullable: true,
      description: "One of LOW, MEDIUM, DO_NOT_DRIVE — or null to keep draft.",
    },
    isConfirmedPhysicalHazard: { type: Type.BOOLEAN, nullable: true },
    cautionText: { type: Type.STRING, nullable: true },
    safetyWarningText: { type: Type.STRING, nullable: true },
    recommendedChoice: {
      type: Type.STRING,
      nullable: true,
      description: "One of DIY, MECHANIC — or null to keep draft.",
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

function shouldRunVerifier({ draft, message, hasCurrentImage, hasPreviousImage }) {
  if (!ENABLE_VERIFIER) return { run: false, reason: "disabled" };
  if (VERIFIER_MODE === "always") return { run: true, reason: "always_mode" };

  if (hasCurrentImage) return { run: true, reason: "current_photo" };
  if (hasPreviousImage) return { run: true, reason: "reference_photo" };
  if (draft.confidence >= 80) return { run: true, reason: "confirmed_diagnosis" };
  if (draft.forceShowOptions) return { run: true, reason: "forced_options" };
  if (draft.severity === "DO_NOT_DRIVE") return { run: true, reason: "safety_critical" };
  if (/\b(?:or|and\/or)\b|\//i.test(draft.primaryDiagnosis)) {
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
    possibleProblems: [...draft.possibleProblems],
    whatsNeeded: [...draft.whatsNeeded],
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
    return { data: next, confirmedPhysicalHazard, fixed: false, issuesFound: [] };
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
      const arr = toStringArray(val);
      next[key] = maxLen ? arr.slice(0, maxLen) : arr;
      changedFields.push(key);
    }
  };

  if (hasCurrentImage && typeof patch.visualSummary === "string") {
    next.visualSummary = stripStatusTags(patch.visualSummary);
    changedFields.push("visualSummary");
  }

  applyEnum("fluidLevelStatus", patch.fluidLevelStatus, VALID_FLUID_LEVEL_STATUSES);
  applyEnum("batteryCheckStatus", patch.batteryCheckStatus, VALID_BATTERY_CHECK_STATUSES);
  applyEnum("basicChecksStatus", patch.basicChecksStatus, VALID_BASIC_CHECK_STATUSES);
  applyEnum("severity", patch.severity, VALID_SEVERITIES);
  applyEnum("recommendedChoice", patch.recommendedChoice, VALID_CHOICES);

  if (typeof patch.confidence === "number" && Number.isFinite(patch.confidence)) {
    next.confidence = clampConfidence(patch.confidence);
    changedFields.push("confidence");
  }
  if (typeof patch.isConfirmedPhysicalHazard === "boolean") {
    confirmedPhysicalHazard = patch.isConfirmedPhysicalHazard;
    changedFields.push("isConfirmedPhysicalHazard");
  }

  applyString("primaryDiagnosis", patch.primaryDiagnosis);
  applyStringArray("possibleProblems", patch.possibleProblems);
  applyString("directAnswer", patch.directAnswer);
  applyString("whatsGoingOn", patch.whatsGoingOn);
  applyStringArray("whatsNeeded", patch.whatsNeeded, 3);
  applyString("optionalPhotoTip", patch.optionalPhotoTip, (s) =>
    s.replace(/^optional(?:\s+photo)?\s*[:\-]\s*/i, "").trim()
  );
  applyString("cautionText", patch.cautionText);
  applyString("safetyWarningText", patch.safetyWarningText);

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
  priorHistoryText,
  message,
  priorWasSafetyLocked,
  draft,
  draftConfirmedPhysicalHazard,
}) {
  const draftToAudit = {
    visualSummary: draft.visualSummary,
    fluidLevelStatus: draft.fluidLevelStatus,
    batteryCheckStatus: draft.batteryCheckStatus,
    basicChecksStatus: draft.basicChecksStatus,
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
    severity: draft.severity,
    isConfirmedPhysicalHazard: draftConfirmedPhysicalHazard,
    cautionText: draft.cautionText,
    safetyWarningText: draft.safetyWarningText,
    recommendedChoice: draft.recommendedChoice,
    diyOption: draft.diyOption,
    mechanicOption: draft.mechanicOption,
  };

  const verifierPrompt = `RAW CONTEXT:
VEHICLE: ${carInfo}
IMAGE STATUS: ${hasCurrentImage ? "CURRENT PHOTO ATTACHED (inspect raw pixels above yourself)" : hasPreviousImage ? "EARLIER REFERENCE PHOTO ATTACHED (do not allow bounding box or visualSummary)" : "NO PHOTO ATTACHED"}
PREVIOUS PERMANENT SAFETY LOCK: ${priorWasSafetyLocked ? "TRUE (DO_NOT_DRIVE — MUST STAY DO_NOT_DRIVE)" : "FALSE"}

CONVERSATION SO FAR:
${priorHistoryText}

LATEST USER MESSAGE: ${message}

DRAFT TO AUDIT (JSON from junior AI — verify strictly, fix only what is actually wrong):
${JSON.stringify(draftToAudit, null, 2)}

Perform independentCheck first, then return approved=true (all patch fields null) or approved=false with ONLY the corrected patch fields.`;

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
    1 // Keep verifier fast; gracefully fall back to draft on transient errors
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
    apiKeyConfigured: Boolean(GEMINI_API_KEY),
    apiVersion: "2.3",
    features: [
      "directAnswer",
      "diagnosticStatus",
      "referencePhoto",
      "safetyLockSplit",
      "fluidObservationReasoning",
      "singleBestGuessCommitment",
      "conditionalAdversarialVerifier",
      "splitClarifyCard",
    ],
  });
});

// 1. MASTER-TECHNICIAN DIAGNOSIS: PASS 1 DRAFT -> CONDITIONAL PASS 2 VERIFIER/FIXER
app.post("/diagnose", handleImageUpload, async (req, res) => {
  const hasCurrentImage = Boolean(req.currentImage);
  const hasPreviousImage = Boolean(req.previousImage) && !hasCurrentImage;
  const usesVisionModel = hasCurrentImage || hasPreviousImage;
  const activeModel = usesVisionModel ? GEMINI_VISION_MODEL : GEMINI_MODEL;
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

    const rawPriorFluid = String(body.priorFluidLevelStatus || "").trim().toUpperCase();
    const priorFluidHint = VALID_FLUID_LEVEL_STATUSES.has(rawPriorFluid)
      ? rawPriorFluid
      : "NOT_APPLICABLE";

    const rawPriorBattery = String(body.priorBatteryCheckStatus || "").trim().toUpperCase();
    const priorBatteryHint = VALID_BATTERY_CHECK_STATUSES.has(rawPriorBattery)
      ? rawPriorBattery
      : "NOT_APPLICABLE";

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

    // Build reusable image parts once so Pass 2 inspects the exact same pixels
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

    const prompt = `You are a sharp, decisive, honest automotive master technician helping a non-technical driver figure out what's wrong with their car.
VEHICLE: ${carInfo}
TURN NUMBER: ${userTurnCount}
IMAGE STATUS: ${imageContextLabel}
PREVIOUS ESTIMATE HINTS (soft hints only — trust the user's latest reply or a fresh photo over these): fluid=${priorFluidHint}, battery=${priorBatteryHint}
PREVIOUS PERMANENT SAFETY LOCK: ${priorWasSafetyLocked ? "TRUE (DO_NOT_DRIVE — DO NOT DOWNGRADE)" : "FALSE"}

CONVERSATION SO FAR:
${priorHistoryText}

LATEST USER MESSAGE: ${message}

Think like a seasoned mechanic — read the whole thread carefully and follow these principles:

- LISTEN, ANSWER DIRECTLY, NEVER RE-ASK ANSWERED QUESTIONS:
  - Read prior turns before choosing follow-up questions. Never ask about symptoms, timing, leaks, or temperature context the user already gave you.
  - Respect user corrections immediately (e.g., if they say the tank was checked cold and is above MIN, accept it and update fluidLevelStatus).
  - If the user asks a question ("which one is it?", "why 3 things?", "is it bad?"), answer directly in directAnswer (1–3 crisp sentences) BEFORE anything else.

- COMMIT TO ONE STRONG BEST GUESS (NO HEDGING, NO "X OR Y" TITLES):
  - Drivers hate getting told 3 different parts at 85% confidence. Use bestGuessReasoning to weigh the top 2–3 plausible causes against the vehicle, symptoms, and checks — then PICK THE SINGLE MOST LIKELY CULPRIT as your strong educated guess.
  - Put ONLY that one culprit in primaryDiagnosis (never use "or", "and/or", or "/" to combine two causes).
  - Write diyOption and mechanicOption strictly for that ONE primaryDiagnosis (never bundle "bleed air or replace pump or replace belt" into the same card).
  - Put 1–3 lower-likelihood backup suspects ONLY in possibleProblems so they stay clearly separate from your main bet.
  - If the user pushes back asking why multiple things were mentioned, own your #1 strongest bet firmly in directAnswer, explain briefly why it's the top suspect, and frame the rest strictly as backup possibilities to check only if the #1 guess turns out fine.

- HONEST CONFIDENCE:
  - Score confidence (0–100) honestly based on how strongly you back your #1 guess right now.
  - Feel free to give 80+ once you have enough context (symptom + basic check like fluid level) to make a strong educated guess and show DIY vs. Mechanic options.
  - Stay below 80 when a key basic detail or clear photo is genuinely still missing and would immediately rule in/out the top suspect.
  - When confidence < 80 and forceShowOptions is false:
    - whatsGoingOn: 1–2 short plain-English sentences.
    - whatsNeeded: 1–3 short, NEW questions tailored to this symptom and vehicle (about 15 words max each). Never re-ask answered items.
    - optionalPhotoTip: At most 1 short optional photo tip if helpful (for fluid tanks, suggest shining a flashlight from the side rather than front flash). Empty if not needed.
  - If the user asks where a part/cap/reservoir is located, set isPartLocationHelp = true (confidence under 80).
  - If the user wants a mechanic, feels unsafe, lacks tools/time, or asks for options now, set forceShowOptions = true and recommendedChoice = "MECHANIC".

- CLEAN, SPECIFIC VISION READING:
  - For fluid reservoirs, fill out fluidObservationReasoning FIRST: list COLD vs. HOT marks separately, the user's temperature context, any flash washout/glare, and where the dark liquid surface sits relative to the matching marks. Mark "LOW" only when clearly below the matching MIN line; pick "UNCLEAR" if glare or clustered markings make it uncertain.
  - For battery terminals, verify flush seating on the post vs. lifted/loose/corroded; don't guess positive vs. negative without visual proof.
  - If NO current photo is attached this turn, leave visualSummary empty, hasTargetBox = false, targetPartName empty, and box all zeros.
  - If a current photo IS attached: write one concrete factual sentence in visualSummary (e.g., actual line/part state — never filler like "showing fluid levels"). Only set hasTargetBox = true when the pictured part IS primaryDiagnosis or the specific part the user needs to inspect — do NOT box a fluid reservoir when diagnosing a separate component like a pump.

- SAFETY:
  - Set severity = "DO_NOT_DRIVE" and isConfirmedPhysicalHazard = true ONLY for genuine hazards: oil pressure warning / bone-dry dipstick, brake failure or brake fluid leak, steering/wheel detachment failure, boiling overheating / temp gauge in red, flashing check engine light, fuel leak, fire/smoke, arcing/melting/swollen battery, deployed airbag, or jack collapse.
  - If PREVIOUS PERMANENT SAFETY LOCK is TRUE, keep DO_NOT_DRIVE and isConfirmedPhysicalHazard = true.
  - For non-catastrophic issues like a noisy pump, trapped air, loose clamp, or suspected charging fault with no acute hazard, use severity = "MEDIUM", isConfirmedPhysicalHazard = false, empty safetyWarningText, and a short caution in cautionText.`;

    // PASS 1: Generate initial diagnosis draft
    const response = await generateWithRetry({
      model: activeModel,
      contents: [{ role: "user", parts: [...imageParts, { text: prompt }] }],
      config: {
        responseMimeType: "application/json",
        ...buildThinkingConfig(DRAFT_THINKING_LEVEL),
        responseSchema: {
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
                "True ONLY if a current photo is attached AND the pictured part IS primaryDiagnosis (or the exact check part requested). False if diagnosing a different component not pictured (e.g., do not box the reservoir when diagnosing the pump).",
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
                "EXACTLY ONE single component or fault — your #1 strongest educated guess (e.g., 'Failing Power Steering Pump' OR 'Trapped Air in Power Steering Lines'). NEVER combine multiple causes with 'or', 'and/or', or '/'.",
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
                "1-3 short, new unanswered questions (15 words max each). Required when confidence < 80 and forceShowOptions is false. Empty when confirmed or forceShowOptions is true.",
            },
            optionalPhotoTip: {
              type: Type.STRING,
              description:
                "Short optional photo idea if genuinely helpful (no 'Optional:' prefix; for fluid tanks suggest side lighting instead of front flash). Empty otherwise.",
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
            "missingInfoRequest",
            "severity",
            "cautionText",
            "safetyWarningText",
            "recommendedChoice",
            "diyOption",
            "mechanicOption",
          ],
        },
      },
    });

    const raw = parseAiJson(response);
    const boxResult = sanitizeBoundingBox(raw.box, hasCurrentImage, Boolean(raw.hasTargetBox));
    const visualSummary = hasCurrentImage ? stripStatusTags(raw.visualSummary) : "";

    const fluidLevelStatus = VALID_FLUID_LEVEL_STATUSES.has(raw.fluidLevelStatus)
      ? raw.fluidLevelStatus
      : "NOT_APPLICABLE";

    const batteryCheckStatus = VALID_BATTERY_CHECK_STATUSES.has(raw.batteryCheckStatus)
      ? raw.batteryCheckStatus
      : "NOT_APPLICABLE";

    let data = {
      engineLayoutReasoning: String(raw.engineLayoutReasoning || "").trim(),
      fluidObservationReasoning: String(raw.fluidObservationReasoning || "").trim(),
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
      possibleProblems: toStringArray(raw.possibleProblems),
      directAnswer: String(raw.directAnswer || "").trim(),
      whatsGoingOn: String(raw.whatsGoingOn || "").trim(),
      whatsNeeded: toStringArray(raw.whatsNeeded).slice(0, 3),
      optionalPhotoTip: String(raw.optionalPhotoTip || "")
        .replace(/^optional(?:\s+photo)?\s*[:\-]\s*/i, "")
        .trim(),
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
    };

    let confirmedPhysicalHazard = Boolean(raw.isConfirmedPhysicalHazard);

    // PASS 2: Conditional adversarial verifier + sparse patch
    const gate = shouldRunVerifier({
      draft: data,
      message,
      hasCurrentImage,
      hasPreviousImage,
    });

    if (gate.run) {
      const startMs = Date.now();
      try {
        const patch = await runDiagnosisVerifier({
          verifierModel,
          imageParts,
          hasCurrentImage,
          hasPreviousImage,
          carInfo,
          priorHistoryText,
          message,
          priorWasSafetyLocked,
          draft: data,
          draftConfirmedPhysicalHazard: confirmedPhysicalHazard,
        });

        const patched = applyVerifierPatch(data, confirmedPhysicalHazard, patch, {
          hasCurrentImage,
        });
        data = patched.data;
        confirmedPhysicalHazard = patched.confirmedPhysicalHazard;

        const elapsedMs = Date.now() - startMs;
        if (patched.fixed) {
          console.log(
            `[Verifier:${verifierModel}] FIXED (${gate.reason}, ${elapsedMs}ms) fields=[${patched.changedFields.join(", ")}] issues=${JSON.stringify(patched.issuesFound)}`
          );
        } else {
          console.log(
            `[Verifier:${verifierModel}] PASS (${gate.reason}, ${elapsedMs}ms)`
          );
        }
      } catch (verifyErr) {
        console.warn(
          `[Verifier:${verifierModel}] Skipped after error (${gate.reason}):`,
          verifyErr?.message || verifyErr
        );
      }
    } else {
      console.log(`[Verifier] Skipped (${gate.reason})`);
    }

    // Hard safety-lock & state invariants ALWAYS run AFTER Pass 2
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

    if (data.isMajorOrSafetyCritical || data.safetyLockActive) {
      data.recommendedChoice = "MECHANIC";
    }

    const access = evaluateDiyAccess({
      carInfo,
      diagnosis: data.primaryDiagnosis,
      confidence: data.confidence,
      severity: data.severity,
      safetyLockActive: data.safetyLockActive,
      recommendedChoice: data.recommendedChoice,
      isMajorOrSafetyCritical: data.isMajorOrSafetyCritical,
    });
    data.diyAllowed = access.diyAllowed;
    data.diyBlockedReason = access.diyBlockedReason;

    if (data.isPartLocationHelp) {
      data.diagnosticStatus = "PART_LOCATION";
      data.confidence = Math.min(data.confidence, 75);
      if (!data.whatsGoingOn && data.missingInfoRequest) {
        data.whatsGoingOn = data.missingInfoRequest;
      }
    } else if (data.forceShowOptions && data.confidence < 80) {
      data.diagnosticStatus = "PRELIMINARY_OPTIONS";
      data.whatsNeeded = [];
      data.optionalPhotoTip = "";
    } else if (data.confidence >= 80 || data.forceShowOptions) {
      data.diagnosticStatus = "CONFIRMED";
      data.whatsNeeded = [];
      data.optionalPhotoTip = "";
    } else {
      data.diagnosticStatus = "CLARIFYING";
      if (!data.whatsGoingOn && data.missingInfoRequest) {
        data.whatsGoingOn = data.missingInfoRequest;
      }
      if (!data.whatsGoingOn && data.whatsNeeded.length === 0) {
        data.whatsGoingOn =
          "Tell me a bit more about what you're noticing so I can narrow this down.";
      }
    }

    data.missingInfoRequest =
      data.diagnosticStatus === "CLARIFYING" || data.diagnosticStatus === "PART_LOCATION"
        ? buildClarifyFallbackText({
            whatsGoingOn: data.whatsGoingOn,
            whatsNeeded: data.whatsNeeded,
            optionalPhotoTip: data.optionalPhotoTip,
          })
        : "";

    res.json(data);
  } catch (err) {
    console.error("Diagnose error:", err);
    res.status(503).json({ error: formatFriendlyError(err, activeModel) });
  }
});

// 2. DIY GUIDE: VERIFICATION-FIRST, VEHICLE-GATED, NO UNCHECKED OEM CLAIMS
app.post("/diy-guide", async (req, res) => {
  try {
    if (!ensureApiKey(res)) return;

    const body = req.body || {};
    const carInfo = String(body.carInfo || "").trim();
    const diagnosis = String(body.diagnosis || "").trim();
    const confidence = body.confidence;
    const recommendedChoice = String(body.recommendedChoice || "MECHANIC").trim();
    const isMajorOrSafetyCritical = parseBooleanFlag(body.isMajorOrSafetyCritical);
    const explicitLock = parseOptionalBoolean(body.safetyLockActive) === true;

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
      : String(body.severity || "").toUpperCase();

    const access = evaluateDiyAccess({
      carInfo,
      diagnosis,
      confidence,
      severity: effectiveSeverity,
      safetyLockActive: isLocked,
      recommendedChoice,
      isMajorOrSafetyCritical,
    });

    if (!access.diyAllowed) {
      return res.status(400).json({ error: access.diyBlockedReason });
    }

    const prompt = `You are a cautious master automotive technician writing a beginner-friendly DIY guide.
VEHICLE: ${carInfo}
WORKING DIAGNOSIS (NOT PHYSICALLY VERIFIED): ${diagnosis}
CONTEXT: ${historyText || "None"}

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

    const verificationNotes = toStringArray(parsed.verificationNotes);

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
              String(entry.searchQuery || "").trim() || `${carInfo} ${title}`.trim();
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
    });
  } catch (err) {
    console.error("DIY guide error:", err);
    res.status(503).json({ error: formatFriendlyError(err, GEMINI_MODEL) });
  }
});

// 3. MULTI-TURN + VISION INLINE "I GOT STUCK HERE" BREAKPOINT CHAT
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

// 4. MECHANIC FINDER (PARTNERS + HONEST CATEGORY MAP SEARCHES)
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
    `Mechanix backend running on http://0.0.0.0:${PORT} (text: ${GEMINI_MODEL}, vision: ${GEMINI_VISION_MODEL}, verifier: ${ENABLE_VERIFIER ? `${VERIFIER_MODEL || "same-as-draft"} [${VERIFIER_MODE}]` : "off"}, thinking: ${DRAFT_THINKING_LEVEL}/${VERIFIER_THINKING_LEVEL})`
  );
});