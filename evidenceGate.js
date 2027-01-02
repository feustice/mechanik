// evidenceGate.js — Zero-dependency ESM confidence & next-test gate for server.js.

const UNCERTAIN_RE =
  /\b(?:could(?:n'?t|\s+not)\s+tell|can'?t\s+tell|unsure|not\s+sure|unclear|skipped|unable|maybe|might|probably|i\s+think|guess|suspect|haven'?t\s+(?:checked|tested)|didn'?t\s+(?:check|test|do)|did\s+not\s+(?:check|test|do))\b|\?/i;
const COULDNT_COMPLETE_RE = /^\s*couldn'?t\s+complete\s+test\s*\([^)]+\)/i;
const TEST_RESULT_RE = /^\s*test\s+result\s*\(([^)]+)\)\s*:\s*([\s\S]+)$/i;

const MULTI_CAUSE_RE = /\b(?:or|and\/or)\b|\s\/\s/i;
const HEDGE_SUMMARY_RE =
  /\b(?:test\s+and\s+replace|diagnose\s+and\s+replace|inspect\s+and\s+replace|pinpoint\s+(?:whether|which|if)|confirm\s+(?:whether|which)|determine\s+(?:whether|which|if))\b/i;

// Rule 3: Rotor not spinning never condemns the cap, rotor, or coil.
const ROTOR_NOT_SPINNING_RE =
  /\brotor\s+(?:is\s+|was\s+)?(?:not|isn'?t|won'?t|doesn'?t|did(?:n'?t|\s+not))\s+(?:spin|spinning|turn|turning)\b/i;

// Rule 4: Replaced with no change caps at 60.
const REPLACED_NO_FIX_RE =
  /\b(?:(?:put|installed|replaced|swapped|changed)\b.{0,40}\b(?:still|no\s+(?:fix|change|luck|spark|start)|doesn'?t|didn'?t|won'?t|same\s+(?:issue|problem))|new\s+[\w\s]{1,24}\b(?:in|installed)\b.{0,30}\b(?:still|no\s+(?:fix|change|luck)|doesn'?t|didn'?t|won'?t))\b/i;

// Rule 2: Physical damage or direct test failure counts as FAILED on its own.
const DIRECT_FAIL_RE =
  /\b(?:cracked|burnt|burned|melted|fried|broken|snapped|severed|sheared|shredded|blown|leaking|leak|dripping|corroded|corrosion|loose\s+(?:or\s+corroded\s+)?(?:clamp|terminal)|fouled|carbon\s+track(?:ed|ing)?|arcing|shaft\s+play|seized|stuck|torn|split|frayed|bulging|swollen|board\s+damage|capacitor\s+damage|open\s+circuit|out\s+of\s+spec|short(?:ed|\s+circuit)|infinite\s+resistance|failed\s+(?:the\s+)?(?:test|resistance|continuity)|test(?:ed|s)?\s+bad|over\s+15(?:\.\d+)?\s*v|below\s+12(?:\.\d+)?\s*v)\b/i;

// Rule 1: Missing output only counts as FAILED when all required inputs are confirmed present.
const MISSING_OUTPUT_RE =
  /\b(?:no\s+(?:spark|pressure|prime|flow|spin|output|rpm(?:\s+signal)?|compression)|not\s+(?:charging|priming|spinning|turning|sparking|firing|working)|won'?t\s+(?:prime|spin|charge|spark|fire|turn)|(?:weak|orange|low)\s+(?:spark|pressure|flow)|under\s+13(?:\.\d+)?\s*v)\b/i;

const PASSED_RE =
  /\b(?:test(?:ed|s)?\s+(?:good|fine|ok|okay|normal|within\s+spec)|checks?\s+out|checked\s+out|within\s+spec|in\s+spec|good\s+spark|strong\s+blue\s+spark|spins?\s+normally|clean\s*(?:&|and)\s*spin|primes?\s*(?:&|and)\s*holds\s+(?:good\s+)?pressure|holds?\s+(?:good\s+)?(?:load|pressure|charge)|charging\s+normally|dry\s+with\s+no\s+shaft\s+play|look(?:s)?\s+good|belt\s+intact\s*(?:&|and)\s*cam\s+turns?|multimeter.{0,18}\b(?:good|ok|okay|fine|pass|within\s+spec|normal|works?)|(?:they|it|both|all)\s+work(?:s|ed)?)\b/i;

const NEGATION_BEFORE_RE =
  /\b(?:no|not|never|without|isn'?t|aren'?t|doesn'?t|didn'?t|wasn'?t|weren'?t|don'?t|zero|free\s+of)\s+(?:[\w']+\s+){0,2}$/i;
const ELLIPSIS_RE =
  /^\s*(?:same\s+(?:as|with|for)|as\s+well\s+as|and\s+(?:also|the\b)?|plus|too|likewise|also)\b/i;
const MISSED_TEST_EXPLAIN_RE =
  /\b(?:under\s+load|when\s+hot|heat[\s-]soak|intermittent|static\s+(?:test|check|resistance)|bench\s+test|doesn'?t\s+(?:always\s+)?rule\s+out|can\s+(?:still\s+)?miss|may\s+(?:still\s+)?miss|program(?:ming|med)?|relearn|flash|immobilizer|defective\s+new|doa\b|capacitors?)\b/i;
const SIGNAL_OR_WIRING_RE =
  /\b(?:trigger|signal|wiring|wire|harness|power|ground|feed|circuit|voltage|reference)\b/i;
const VISUAL_UNCLEAR_RE =
  /\b(?:unclear|glare|washout|blurry|can'?t\s+(?:see|tell)|not\s+visible|looks?\s+(?:fine|normal|ok|good|intact)|ok_seated)\b/i;
const VOLTAGE_RE =
  /(?:(under|below|over|above)\s+)?(\d{1,2}(?:\.\d+)?)\s*(?:v|volts?)\b(?!\s+power\b)/i;

const INPUT_TERMS = [
  ["power", /\b(?:12v|power|battery\s+voltage|feed|reference)\b/i],
  ["ground", /\b(?:ground(?:s|ed)?|earth|gnd)\b/i],
  ["trigger", /\b(?:trigger(?:\s+signal)?|pulse|switching\s+signal|rpm\s+signal|signal)\b/i],
  ["drive", /\b(?:belt|drive|rotor\s+(?:turns?|spinning)|cam(?:shaft)?\s+(?:turns?|spinning)|clean\s*(?:&|and)\s*spin)\b/i],
  ["input_spark", /\b(?:good\s+spark\s+out\s+of\s+coil|spark\s+leaves\s+coil)\b/i],
];
const INPUT_LABELS = {
  power: "12V power",
  ground: "ground",
  trigger: "trigger signal",
  drive: "belt/drive rotation",
  input_spark: "spark from the coil",
};
const ABSENCE_RE =
  /\b(?:no|missing|lost|without|not|zero|loose|slipping|broken|disconnected|bad|weak|low|dead|intermittent|open|short(?:ed)?|faulty|failed)\b/i;
const PRESENCE_RE =
  /\b(?:has|present|intact|good|ok|okay|solid|confirmed|normal|fine|turns?|spinning|clean\s*(?:&|and)\s*spin)\b/i;

const COIL_INPUT_TEST = {
  title: "Check Coil/Igniter Power & Trigger Signal",
  reason: "Confirms whether the coil or igniter is getting 12V power and switching trigger before replacing it.",
  quickResults: ["Power & trigger present", "No 12V power", "Power present, no trigger", "Could not tell"],
};

const TIMING_BELT_TEST = {
  title: "Inspect Timing Belt & Cam Rotation",
  reason: "A rotor that does not spin points to a timing belt, gear, or drive problem—check it before replacing the cap, rotor, or coil.",
  quickResults: ["Belt broken, shredded, or loose", "Rotor not spinning (belt not seen)", "Belt intact & cam turns", "Could not tell"],
};

const COMPONENT_SPECS = [
  {
    id: "ignition_coil",
    inputs: ["power", "trigger"],
    diagRe: /\b(?:ignition\s+coils?|coil\s+packs?|coil[\s-]on[\s-]plug|cop\b|coil(?!\s*springs?))\b/i,
    test: {
      title: "Test Ignition Coil",
      reason: "A coil gives no spark if power or trigger is missing; confirm inputs or inspect the coil directly before replacing it.",
      quickResults: [
        "Power & trigger present, no spark",
        "Coil cracked, burnt, or open circuit",
        "No spark out of coil",
        "Good spark out of coil",
        "Could not tell",
      ],
    },
    inputTest: COIL_INPUT_TEST,
    nextTestAfterPass: COIL_INPUT_TEST,
  },
  {
    id: "igniter",
    inputs: ["power", "ground", "trigger"],
    diagRe: /\b(?:igniters?|ignition\s+(?:control\s+)?modules?|icm\b)\b/i,
    test: {
      title: "Check Igniter Power, Ground & Trigger",
      reason: "Verifies all three igniter inputs before condemning the igniter itself.",
      quickResults: [
        "Power, ground & trigger present, no output",
        "Power, ground & trigger present",
        "Power present, no trigger",
        "Missing 12V power or ground",
        "Could not tell",
      ],
    },
    nextTestAfterPass: {
      title: "Check Crank/Cam Signal & Rotor Rotation",
      reason: "If the igniter checks out, verify the trigger signal and rotor movement next.",
      quickResults: [
        "Rotor turns, no trigger signal",
        "Rotor not spinning while cranking",
        "Trigger & rotor look normal",
        "Could not tell",
      ],
    },
  },
  {
    id: "distributor",
    inputs: ["input_spark", "drive"],
    diagRe: /\b(?:distributor(?:\s+cap|\s+rotor|\s+assembly)?|cap\s+and\s+rotor|rotor(?:\s+(?:button|tip|arm))?|dizzy)\b/i,
    test: {
      title: "Inspect Distributor Cap & Rotor",
      reason: "Checks for cracks, burns, carbon tracking, or whether the rotor turns while cranking.",
      quickResults: [
        "Cracked, burnt, or carbon tracked",
        "Rotor not spinning while cranking",
        "Cap & rotor clean & spin",
        "Could not tell",
      ],
    },
    nextTestAfterPass: {
      title: "Check Coil Output & Trigger Signal",
      reason: "If the cap and rotor are clean and spinning, check upstream coil output and trigger next.",
      quickResults: ["No spark out of coil", "No trigger signal", "Good spark out of coil", "Could not tell"],
    },
  },
  {
    id: "spark_plug",
    inputs: ["input_spark"],
    diagRe: /\b(?:spark\s+plugs?|plug\s+wires?|ignition\s+wires?|fouled\s+plugs?)\b/i,
    test: {
      title: "Inspect Spark Plugs & Wires",
      reason: "Checks for fouled plugs or cracked, arcing wire insulation.",
      quickResults: ["Plug fouled or worn", "Wire cracked or arcing", "Plugs & wires look good", "Could not tell"],
    },
  },
  {
    id: "crank_cam_sensor",
    inputs: ["power", "ground", "drive"],
    diagRe: /\b(?:crank(?:shaft)?\s+(?:position\s+)?sensor|ckp\b|cam(?:shaft)?\s+(?:position\s+)?sensor|cmp\b|pickup\s+coil)\b/i,
    test: {
      title: "Check Crank & Cam Sensor",
      reason: "Verifies sensor resistance or signal directly instead of guessing from a no-RPM symptom.",
      quickResults: [
        "Sensor out of spec or open circuit",
        "No RPM signal",
        "Sensor tests within spec",
        "Could not tell",
      ],
    },
    nextTestAfterPass: {
      title: "Check Sensor Wiring & Reference",
      reason: "When the sensor checks good, test its wiring and reference feeds next.",
      quickResults: ["Open circuit in wiring", "Missing power or ground", "Power & ground present", "Could not tell"],
    },
  },
  {
    id: "ecu",
    inputs: ["power", "ground", "trigger"],
    diagRe: /\b(?:ecu\b|ecm\b|pcm\b|engine\s+computer|engine\s+control\s+(?:unit|module)|powertrain\s+control)\b/i,
    test: {
      title: "Check ECU Power, Grounds & Trigger",
      reason: "Confirms feeds, grounds, and sensor inputs before replacing an ECU.",
      quickResults: [
        "Burnt board or leaking capacitor",
        "Power, ground & trigger present",
        "Missing power or ground",
        "Could not tell",
      ],
    },
    nextTestAfterPass: COIL_INPUT_TEST,
  },
  {
    id: "fuel_pump",
    inputs: ["power", "ground"],
    diagRe: /\b(?:fuel\s+pump|in[\s-]*tank\s+pump)\b/i,
    test: {
      title: "Test Fuel Pump Power & Pressure",
      reason: "A good pump will not prime without power and ground; confirm both before condemning it.",
      quickResults: [
        "Power & ground present, no prime",
        "No prime or pressure",
        "Primes & holds good pressure",
        "Could not tell",
      ],
    },
    nextTestAfterPass: {
      title: "Check Injector Pulse & Spark",
      reason: "When fuel pressure is good, check spark and injector pulse next.",
      quickResults: ["No spark", "No injector pulse", "Spark & pulse present", "Could not tell"],
    },
  },
  {
    id: "fuel_injector",
    inputs: ["power", "trigger"],
    diagRe: /\b(?:fuel\s+injectors?|injectors?)\b/i,
    test: {
      title: "Test Fuel Injector",
      reason: "Tests resistance and physical sealing separately from missing ECU pulse.",
      quickResults: [
        "Injector out of spec or open circuit",
        "Injector leaking or stuck",
        "No pulse at injector",
        "Clicks & within spec",
        "Could not tell",
      ],
    },
  },
  {
    id: "fuse_relay",
    inputs: [],
    diagRe: /\b(?:fuses?|relays?|fusible\s+link)\b/i,
    test: {
      title: "Check Fuse & Relay",
      reason: "Tests continuity directly across the fuse and relay contacts.",
      quickResults: ["Blown fuse or open circuit", "Fuse & relay test good", "Could not tell"],
    },
  },
  {
    id: "starter",
    inputs: ["power", "ground", "trigger"],
    diagRe: /\b(?:starter(?:\s+motor|\s+solenoid)?)\b/i,
    test: {
      title: "Test Starter Power, Ground & Trigger",
      reason: "A starter needs main power, engine ground, and START trigger before a no-spin condemns it.",
      quickResults: [
        "Power, ground & trigger present, no spin",
        "No spin",
        "Missing power, ground or trigger",
        "Starter spins normally",
        "Could not tell",
      ],
    },
    nextTestAfterPass: {
      title: "Check Battery & Grounds",
      reason: "When the starter tests good, check battery voltage and engine ground straps.",
      quickResults: ["Battery below 12.0V", "Loose or corroded ground", "Could not tell"],
    },
  },
  {
    id: "battery",
    inputs: [],
    diagRe: /\b(?:battery(?!\s+voltage\s+at)|terminals?|clamps?|battery\s+cables?)\b/i,
    test: {
      title: "Test Battery Voltage & Terminals",
      reason: "Measures resting voltage and terminal condition directly across the posts.",
      quickResults: ["Battery below 12.0V", "Loose or corroded clamp", "12.4V–12.7V & holds load", "Could not tell"],
    },
    nextTestAfterPass: {
      title: "Check Alternator & Starter",
      reason: "When the battery checks good, test alternator charging output next.",
      quickResults: ["Belt intact, under 13.5V running", "Could not tell"],
    },
  },
  {
    id: "alternator",
    inputs: ["drive"],
    diagRe: /\b(?:alternator(?!\s+(?:belt|pulley|bracket))|voltage\s+regulator)\b/i,
    test: {
      title: "Test Alternator Charging Voltage",
      reason: "Low charging voltage requires confirming the drive belt is intact before replacing the alternator.",
      quickResults: [
        "Belt intact, under 13.5V running",
        "Over 15.0V running",
        "Belt loose, slipping, or broken",
        "13.8V–14.6V charging normally",
        "Could not tell",
      ],
    },
    nextTestAfterPass: {
      title: "Check Battery Condition",
      reason: "When the alternator charges normally, check resting battery voltage next.",
      quickResults: ["Battery below 12.0V", "12.4V–12.7V & holds load", "Could not tell"],
    },
  },
  {
    id: "timing_belt",
    inputs: [],
    diagRe: /\b(?:timing\s+belt(?!\s+cover)|timing\s+chain(?!\s+cover)|jumped\s+timing|broken\s+timing)\b/i,
    test: TIMING_BELT_TEST,
  },
  {
    id: "water_pump",
    inputs: ["drive"],
    diagRe: /\bwater\s+pump(?!\s+(?:belt|pulley))\b/i,
    test: {
      title: "Inspect Water Pump & Weep Hole",
      reason: "Checks directly for weep-hole leaks or bearing shaft play.",
      quickResults: ["Leaking from weep hole or shaft play", "Dry with no shaft play", "Could not tell"],
    },
  },
];

const SPEC_BY_ID = Object.fromEntries(COMPONENT_SPECS.map((s) => [s.id, s]));

const STOP_TOKENS = new Set([
  "faulty", "failing", "failed", "bad", "broken", "dead", "worn", "leaking",
  "clogged", "stuck", "blown", "loose", "corroded", "damaged", "cracked",
  "issue", "problem", "failure", "fault", "assembly", "unit", "part",
  "component", "system", "the", "and", "for", "with", "from", "not", "low",
  "high", "missing", "possible", "suspected", "likely", "engine", "car",
  "vehicle", "internal", "external",
]);
const SUBSYSTEM_ONLY_TOKENS = new Set([
  "ignition", "fuel", "delivery", "electrical", "charging", "cooling",
  "braking", "brake", "starting", "steering", "suspension", "exhaust",
  "spark", "start", "crank", "power", "ground", "trigger", "signal", "circuit",
]);

const findSpecs = (text = "") => COMPONENT_SPECS.filter((s) => s.diagRe.test(text));
const extractTokens = (diag = "") =>
  (diag.toLowerCase().match(/[a-z0-9]+/g) || []).filter((w) => w.length >= 3 && !STOP_TOKENS.has(w));
const isSubsystemOnly = (diag) => {
  const toks = extractTokens(diag);
  return !toks.length || toks.every((t) => SUBSYSTEM_ONLY_TOKENS.has(t));
};
const isNegated = (text, idx) => NEGATION_BEFORE_RE.test(text.slice(Math.max(0, idx - 36), idx));
const allMatches = (re, text) => [...text.matchAll(new RegExp(re.source, "gi"))];
const sameTitle = (a, b) => {
  const x = String(a || "").trim().toLowerCase();
  return Boolean(x) && x === String(b || "").trim().toLowerCase();
};

function splitSegments(text) {
  return text
    .split(/(?<!\d)\.(?!\d)|[;!\n]+|\b(?:however|whereas|although|though|except|yet)\b|\s+\bbut\b\s+|,\s*(?=(?:no|not|missing|under|below|over|still|same)\b)/i)
    .map((s) => s.trim())
    .filter(Boolean);
}

function parseVoltage(seg) {
  const m = seg.match(VOLTAGE_RE);
  if (!m) return null;
  const op = (m[1] || "").toLowerCase();
  const v = Number(m[2]);
  if (/\b(?:alternator|charging|running)\b/i.test(seg)) {
    if (op === "over" || op === "above" || v > 15.0) return ["alternator", "DIRECT_FAIL"];
    if (op === "under" || op === "below" || v < 13.5) return ["alternator", "MISSING_OUTPUT"];
    if (v >= 13.6 && v <= 14.8) return ["alternator", "PASSED"];
  }
  if (/\bbattery\b/i.test(seg)) {
    if (op === "under" || op === "below" || v < 12.0) return ["battery", "DIRECT_FAIL"];
    if (v >= 12.4 && v <= 13.2) return ["battery", "PASSED"];
  }
  return null;
}

function parseInputs(seg) {
  const out = {};
  if (!seg || UNCERTAIN_RE.test(seg)) return out;
  const hasAbs = ABSENCE_RE.test(seg);
  const hasPres = PRESENCE_RE.test(seg);
  if (!hasAbs && !hasPres) return out;
  for (const [name, rx] of INPUT_TERMS) {
    if (!rx.test(seg)) continue;
    if (name === "input_spark") out[name] = true;
    else if (hasPres && !hasAbs) out[name] = true;
    else out[name] = false; // Pure absence or mixed/ambiguous wording stays unconfirmed.
  }
  return out;
}

function classifySegment(seg) {
  if (!seg || UNCERTAIN_RE.test(seg)) return null;
  if (REPLACED_NO_FIX_RE.test(seg)) return "REPLACED_NO_FIX";
  const dm = allMatches(DIRECT_FAIL_RE, seg);
  if (dm.length) return dm.some((m) => !isNegated(seg, m.index)) ? "DIRECT_FAIL" : "PASSED";
  const v = parseVoltage(seg);
  if (v) return v[1];
  if (MISSING_OUTPUT_RE.test(seg)) return "MISSING_OUTPUT";
  const pm = allMatches(PASSED_RE, seg);
  if (pm.length) return pm.some((m) => isNegated(seg, m.index)) ? "MISSING_OUTPUT" : "PASSED";
  return null;
}

function analyzeEvidence(userTexts) {
  const state = new Map();
  const generic = { directFail: [], passed: [], replaced: [], missingOutput: [] };
  let rotorNotSpinning = false;

  const get = (id) => {
    if (!state.has(id)) {
      state.set(id, { directFail: false, passed: false, replaced: false, missingOutput: false, inputs: {} });
    }
    return state.get(id);
  };

  for (const raw of userTexts) {
    const text = String(raw || "").trim();
    if (!text || COULDNT_COMPLETE_RE.test(text)) continue;

    const tr = text.match(TEST_RESULT_RE);
    const titleRaw = tr ? tr[1].trim() : "";
    const titleSpecs = tr ? findSpecs(titleRaw) : [];
    let body = tr ? tr[2].trim() : text;
    if (UNCERTAIN_RE.test(body)) continue;

    if (ROTOR_NOT_SPINNING_RE.test(body)) {
      rotorNotSpinning = true;
      get("distributor").inputs.drive = false;
      body = body.replace(ROTOR_NOT_SPINNING_RE, "").trim();
      if (!body) continue;
    }

    const bodyV = parseVoltage(body);
    const msgSpecs = titleSpecs.length
      ? titleSpecs
      : findSpecs(body).length
        ? findSpecs(body)
        : bodyV
          ? [SPEC_BY_ID[bodyV[0]]]
          : [];
    let activeSpecs = [...titleSpecs];
    let prevKind = null;

    for (const seg of splitSegments(body)) {
      if (UNCERTAIN_RE.test(seg)) {
        prevKind = null;
        continue;
      }
      const segSpecs = findSpecs(seg);
      const v = parseVoltage(seg);
      let targets;
      if (segSpecs.length) {
        activeSpecs = segSpecs;
        targets = segSpecs;
      } else if (v) {
        activeSpecs = [SPEC_BY_ID[v[0]]];
        targets = activeSpecs;
      } else {
        targets = activeSpecs.length ? activeSpecs : msgSpecs;
      }

      const inputs = parseInputs(seg);
      for (const t of targets) {
        const st = get(t.id);
        for (const [k, val] of Object.entries(inputs)) {
          if (k !== "input_spark") st.inputs[k] = val;
        }
      }
      if (inputs.input_spark) {
        get("distributor").inputs.input_spark = true;
        get("spark_plug").inputs.input_spark = true;
      }
      if (/\b(?:good\s+spark\s+out\s+of\s+coil|spark\s+leaves\s+coil)\b/i.test(seg)) {
        Object.assign(get("ignition_coil"), { passed: true, directFail: false, missingOutput: false });
      } else if (/\bno\s+spark\s+(?:out\s+of|from)\s+(?:the\s+)?coil\b/i.test(seg)) {
        get("distributor").inputs.input_spark = false;
        get("spark_plug").inputs.input_spark = false;
      }

      let kind = classifySegment(seg);
      if (!kind && prevKind && ELLIPSIS_RE.test(seg)) kind = prevKind;
      if (!kind) {
        if (!ELLIPSIS_RE.test(seg)) prevKind = null;
        continue;
      }
      prevKind = kind;

      const isWiringFault = /\b(?:wiring|harness|connector)\b/i.test(seg);
      const isBeltFault = /\bbelt\b.{0,24}\b(?:loose|slipping|broken|shredded)\b/i.test(seg);
      let appliedAny = false;

      for (const t of targets) {
        if (kind === "DIRECT_FAIL" && isWiringFault && t.id === "crank_cam_sensor") continue;
        if (kind === "DIRECT_FAIL" && isBeltFault && (t.id === "alternator" || t.id === "water_pump")) continue;
        const st = get(t.id);
        appliedAny = true;
        if (kind === "DIRECT_FAIL") {
          st.directFail = true;
          st.passed = false;
        } else if (kind === "PASSED") {
          st.passed = true;
          st.directFail = false;
          st.missingOutput = false;
        } else if (kind === "REPLACED_NO_FIX") {
          st.replaced = true;
          st.directFail = false;
        } else if (kind === "MISSING_OUTPUT") {
          st.missingOutput = true;
          st.passed = false;
        }
      }

      if (!targets.length && !appliedAny) {
        const label = titleRaw ? `${titleRaw}: ${seg}` : seg;
        const bucket =
          kind === "DIRECT_FAIL" ? "directFail" : kind === "PASSED" ? "passed" : kind === "REPLACED_NO_FIX" ? "replaced" : "missingOutput";
        generic[bucket].push(label);
      }
    }
  }

  const verdicts = {};
  for (const [id, st] of state.entries()) {
    if (st.replaced) verdicts[id] = "REPLACED_NO_FIX";
    else if (st.directFail) verdicts[id] = "FAILED";
    else if (st.passed) verdicts[id] = "PASSED";
    else if (st.missingOutput) {
      const req = SPEC_BY_ID[id].inputs;
      verdicts[id] = req.length && req.every((k) => st.inputs[k] === true) ? "FAILED" : "UNTESTED";
    } else {
      verdicts[id] = "UNTESTED";
    }
  }

  // Rule 3 hard guard: rotor not spinning never condemns distributor or coil without direct damage.
  if (rotorNotSpinning) {
    for (const id of ["distributor", "ignition_coil"]) {
      if (verdicts[id] === "FAILED" && !state.get(id)?.directFail) verdicts[id] = "UNTESTED";
    }
  }

  return { verdicts, state, generic, rotorNotSpinning };
}

function hasPhotoVerification(data, primary, targetSpecs) {
  const diag = primary.toLowerCase();
  if (data.fluidLevelStatus === "LOW" && /\blow\s+(?:coolant|oil|power\s+steering|brake|transmission|washer)?\s*fluid\b|\blow\s+(?:coolant|oil)\b/.test(diag)) return true;
  if (data.fluidLevelStatus === "HIGH" && /\b(?:overfill(?:ed)?|high\s+[\w\s]{0,16}fluid)\b/.test(diag)) return true;
  if (data.batteryCheckStatus === "CLAMP_OFF_OR_LOOSE" && /\b(?:loose|disconnected|unseated|off)\b.*\b(?:battery|terminal|clamp|cable)\b|\b(?:battery|terminal|clamp|cable)\b.*\b(?:loose|disconnected|unseated|off)\b/.test(diag)) return true;
  if (data.batteryCheckStatus === "CORRODED" && /\bcorrod(?:ed|ing|ion)\b.*\b(?:battery|terminal|clamp|cable)\b|\b(?:battery|terminal|clamp|cable)\b.*\bcorrod(?:ed|ing|ion)\b/.test(diag)) return true;

  const vis = String(data.visualSummary || "").trim();
  if (!vis || VISUAL_UNCLEAR_RE.test(vis)) return false;
  if (!allMatches(DIRECT_FAIL_RE, vis).some((m) => !isNegated(vis, m.index))) return false;
  if (targetSpecs.length) {
    const visIds = new Set(findSpecs(vis).map((s) => s.id));
    return targetSpecs.some((ts) => visIds.has(ts.id));
  }
  const toks = extractTokens(primary).filter((t) => !SUBSYSTEM_ONLY_TOKENS.has(t));
  return toks.length > 0 && toks.every((t) => vis.toLowerCase().includes(t));
}

function isMultiOrHedged(data) {
  const primary = String(data.primaryDiagnosis || "").trim();
  if (!primary || MULTI_CAUSE_RE.test(primary)) return true;
  const diy = String(data.diyOption?.workSummary || "");
  const mech = String(data.mechanicOption?.workSummary || "");
  return HEDGE_SUMMARY_RE.test(diy) || HEDGE_SUMMARY_RE.test(mech);
}

export function applyEvidenceGate(data, { userTexts = [], completedTestTitle = "" } = {}) {
  if (!data || typeof data !== "object") return false;
  if (data.isPartLocationHelp || data.diagnosticPhase === "INCONCLUSIVE_INSPECT_SHOP" || data.safetyLockActive) {
    return false;
  }

  const primary = String(data.primaryDiagnosis || "").trim();
  const targetSpecs = findSpecs(primary);
  const { verdicts, state, generic, rotorNotSpinning } = analyzeEvidence(userTexts);
  const explained = MISSED_TEST_EXPLAIN_RE.test(`${data.directAnswer || ""} ${data.whatsGoingOn || ""}`);

  if (Array.isArray(data.possibleProblems) && !explained) {
    data.possibleProblems = data.possibleProblems.filter((item) => {
      const text = String(item || "");
      return !findSpecs(text).some((sp) => {
        if (verdicts[sp.id] !== "PASSED" && verdicts[sp.id] !== "REPLACED_NO_FIX") return false;
        return !((sp.id === "ecu" || sp.id === "ignition_coil" || sp.id === "igniter") && SIGNAL_OR_WIRING_RE.test(text));
      });
    });
  }

  let status = "UNTESTED";
  if (targetSpecs.length) {
    const vs = targetSpecs.map((sp) => verdicts[sp.id] || "UNTESTED");
    if (vs.some((v) => v === "PASSED" || v === "REPLACED_NO_FIX")) status = "PASSED";
    else if (vs.includes("FAILED")) status = "FAILED";
  } else {
    const toks = extractTokens(primary).filter((t) => !SUBSYSTEM_ONLY_TOKENS.has(t));
    if (toks.length) {
      if ([...generic.replaced, ...generic.passed].some((c) => toks.every((t) => c.toLowerCase().includes(t)))) status = "PASSED";
      else if (generic.directFail.some((c) => toks.every((t) => c.toLowerCase().includes(t)))) status = "FAILED";
    }
  }

  const subsystemOnly = !targetSpecs.length && isSubsystemOnly(primary);
  if (hasPhotoVerification(data, primary, targetSpecs) && status !== "FAILED") status = "FAILED";
  if (status === "FAILED" && (subsystemOnly || isMultiOrHedged(data))) status = "UNTESTED";

  const leadSpec = targetSpecs[0] || null;
  const rotorRedirect =
    rotorNotSpinning &&
    verdicts.timing_belt !== "PASSED" &&
    verdicts.timing_belt !== "FAILED" &&
    (!leadSpec || ["distributor", "ignition_coil", "igniter", "timing_belt"].includes(leadSpec.id));

  const rawConf = Number(data.confidence ?? 0);
  const conf = Number.isFinite(rawConf) ? Math.max(0, Math.min(100, Math.round(rawConf))) : 0;
  let held = false;

  if (status === "PASSED") {
    if (conf > 60) {
      data.confidence = 60;
      held = true;
    }
    if (data.diagnosticPhase === "CONFIRMED") data.diagnosticPhase = "NARROWING_HYPOTHESES";
    if (!data.forceShowOptions) {
      if (rotorRedirect) {
        data.suggestedTest = { ...TIMING_BELT_TEST, autoOpenGuide: false };
      } else if (leadSpec?.nextTestAfterPass) {
        const cur = String(data.suggestedTest?.title || "");
        if (!data.suggestedTest || leadSpec.diagRe.test(cur) || sameTitle(cur, completedTestTitle)) {
          if (!sameTitle(leadSpec.nextTestAfterPass.title, completedTestTitle)) {
            data.suggestedTest = { ...leadSpec.nextTestAfterPass, autoOpenGuide: false };
          }
        }
      }
      if (!data.whatsNeeded?.length) {
        const next = data.suggestedTest?.title || "the shared power, ground, and trigger signal";
        data.whatsNeeded = [`Since that part tested good (or was replaced with no change), check ${next} before replacing it again.`];
      }
    }
    return held;
  }

  if (status === "UNTESTED") {
    if (conf > 74) {
      data.confidence = 74;
      held = true;
    }
    if (data.diagnosticPhase === "CONFIRMED") data.diagnosticPhase = "VERIFYING_LEAD_CAUSE";
    if (!data.forceShowOptions) {
      if (rotorRedirect) {
        if (!sameTitle(TIMING_BELT_TEST.title, completedTestTitle)) {
          data.suggestedTest = { ...TIMING_BELT_TEST, autoOpenGuide: false };
        }
        data.whatsNeeded = [
          "Since the rotor is not spinning while cranking, inspect the timing belt and cam/drive before blaming the cap, rotor, or coil.",
        ];
        return held;
      }

      if (!data.whatsNeeded?.length) {
        if (leadSpec && state.get(leadSpec.id)?.missingOutput) {
          const req = leadSpec.inputs.map((k) => INPUT_LABELS[k]).join(", ") || "required inputs";
          data.whatsNeeded = [
            `A missing output alone does not prove the part failed. Confirm ${req} at the part (or inspect it for physical damage) before replacing it.`,
          ];
        } else if (subsystemOnly) {
          data.whatsNeeded = [
            "We narrowed it to a system, not a single failed part yet. Confirm power, ground, and input signal first.",
          ];
        } else {
          const clean =
            primary.replace(/^(?:faulty|failing|failed|bad|broken|dead|worn|possible|suspected)\s+/i, "").trim() ||
            "that part";
          data.whatsNeeded = [
            `Before replacing ${clean}, confirm its required inputs are present or inspect/test ${clean} directly for physical damage or out-of-spec readings.`,
          ];
        }
      }

      const cur = String(data.suggestedTest?.title || "");
      if (!data.suggestedTest || sameTitle(cur, completedTestTitle)) {
        let candidate = null;
        if (leadSpec) {
          candidate = state.get(leadSpec.id)?.missingOutput && leadSpec.inputTest ? leadSpec.inputTest : leadSpec.test;
        } else if (subsystemOnly) {
          candidate = {
            title: "Check Shared Power, Ground & Inputs",
            reason: "Isolates one failed component before buying parts.",
            quickResults: ["Missing power or ground", "Missing trigger signal", "Power, ground & trigger present", "Could not tell"],
          };
        } else {
          const clean =
            primary.replace(/^(?:faulty|failing|failed|bad|broken|dead|worn|possible|suspected)\s+/i, "").trim() ||
            "Suspected Part";
          candidate = {
            title: `Test ${clean}`.slice(0, 120),
            reason: `Directly verifies whether ${clean} is damaged or out of spec before replacing it.`,
            quickResults: ["Cracked, burnt, or out of spec", "Tested good / within spec", "Could not tell"],
          };
        }
        if (candidate && !sameTitle(candidate.title, completedTestTitle)) {
          data.suggestedTest = { ...candidate, autoOpenGuide: false };
        }
      }
    }
  }

  return held;
}