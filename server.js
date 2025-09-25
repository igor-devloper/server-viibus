// server.js — OCR com crop agressivo, logs, Socket.IO e sem responseSchema (compatível com v1beta)

const fs = require("fs");
const path = require("path");
const http = require("http");
const express = require("express");
const multer = require("multer");
require("dotenv").config();

const { Server: SocketIO } = require("socket.io");
const { SerialPort } = require("serialport");
const { GoogleGenerativeAI } = require("@google/generative-ai");
const sharp = require("sharp");

// ================== CONFIG ==================
const PORT = parseInt(process.env.PORT || "5000", 10);
const GEMINI_MODEL = process.env.GEMINI_MODEL || "gemini-2.0-flash-lite";

const SERIAL_ENABLED = String(process.env.SERIAL_ENABLED || "false") === "true";
const SERIAL_PATH = process.env.SERIAL_PATH || "COM3";
const SERIAL_BAUD = parseInt(process.env.SERIAL_BAUD || "9600", 10);

const REQUEST_LOG = String(process.env.REQUEST_LOG || "true") === "true";
const DEBUG_GEMINI = String(process.env.DEBUG_GEMINI || "false") === "true";

const USE_WHITELIST = String(process.env.USE_WHITELIST || "false") === "true";
const VALID_BUS_CODES = (process.env.VALID_CODES || "")
  .split(",")
  .map((s) => s.trim())
  .filter(Boolean);

const CONFIDENCE_THRESHOLD = parseInt(process.env.CONFIDENCE_THRESHOLD || "3", 10);
const SAVE_ORIGINALS = String(process.env.SAVE_ORIGINALS || "true") === "true";

// Nomes amigáveis (ajuste à vontade). Chaves com 4 dígitos.
const NAME_MAP = {
  "0100": "Tambaú",
  "0150": "Altiplano",
  "0230": "Jaguaribe",
  "0302": "Mangabeira",
  "0601": "Valentina",
  "5100": "Circular",
  "1500": "Circular",
  "3207": "Bessa",
  "5683": "B. dos IPs",
  "0118": "Cristo",
  "5101": "Cabedelo",
  "1519": "Valentina",
};

// ================== APP/UPLOAD ==================
const app = express();
const server = http.createServer(app);
const io = new SocketIO(server, { cors: { origin: "*" } });

if (REQUEST_LOG) {
  app.use((req, _res, next) => {
    console.log(`${req.method} ${req.url}`);
    next();
  });
}

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 8 * 1024 * 1024 },
});

const pathAudios = path.join(process.cwd(), "audios");
app.use("/audios", express.static(pathAudios));
const cors = require("cors");
app.use(cors());
app.use(express.json());

let port = null;
if (SERIAL_ENABLED) {
  try {
    port = new SerialPort({ path: SERIAL_PATH, baudRate: SERIAL_BAUD, autoOpen: false });
    port.open((err) => {
      if (err) {
        console.log("Serial erro:", err.message);
        port = null;
      } else {
        console.log(`Serial aberta em ${SERIAL_PATH} @ ${SERIAL_BAUD}`);
      }
    });
    if (port) port.on("error", (e) => console.log("Serial error:", e.message));
  } catch (e) {
    console.log("Serial falhou:", e.message);
    port = null;
  }
}
function sendToArduino(num) {
  if (!port || !SERIAL_ENABLED) return false;
  try {
    port.write(`${num}\n`);
    return true;
  } catch {
    return false;
  }
}

const history = new Map();
let lastSent = null;

if (!process.env.GEMINI_API_KEY) {
  console.warn(">> Atenção: GEMINI_API_KEY não definida no .env");
}
const genai = new GoogleGenerativeAI(process.env.GEMINI_API_KEY || "invalid");
const getModel = () => genai.getGenerativeModel({ model: GEMINI_MODEL });

const toB64 = (buf) => buf.toString("base64");

function extractLeadingDigits(s) {
  if (!s) return "";
  let t = String(s)
    .trim()
    .replaceAll("O", "0")
    .replaceAll("o", "0")
    .replaceAll("S", "5")
    .replaceAll("I", "1")
    .replaceAll("|", "1")
    .replaceAll("B", "8");

  const m1 = t.match(/^\s*([0-9]{3,4})\b/);
  if (m1) return m1[1];
  const m2 = t.match(/^\s*([0-9]{3,4})\s*[- ]/);
  if (m2) return m2[1];
  const m3 = t.match(/([0-9]{3,4})/);
  return m3 ? m3[1] : "";
}

function nearestValid(code) {
  if (!VALID_BUS_CODES.length) return null;
  if (VALID_BUS_CODES.includes(code)) return code;

  const dist1 = (a, b) => {
    if (Math.abs(a.length - b.length) > 1) return 99;
    if (a.length === b.length) {
      let d = 0;
      for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) d++;
      return d;
    }
    const [s, t] = a.length < b.length ? [a, b] : [b, a];
    let i = 0,
      j = 0,
      m = 0;
    while (i < s.length && j < t.length) {
      if (s[i] === t[j]) {
        i++;
        j++;
      } else {
        m++;
        j++;
        if (m > 1) return 99;
      }
    }
    return m + (t.length - j);
  };

  let best = null,
    bd = 99;
  for (const v of VALID_BUS_CODES) {
    const d = dist1(code, v);
    if (d < bd) {
      bd = d;
      best = v;
    }
  }
  return bd <= 1 ? best : null;
}

function saveOriginal(buf) {
  if (!SAVE_ORIGINALS) return;
  try {
    const dir = path.join("debug_images", "originals");
    fs.mkdirSync(dir, { recursive: true });
    const ts = new Date().toISOString().replace(/[-:.TZ]/g, "").slice(0, 15);
    fs.writeFileSync(path.join(dir, `${ts}_original.jpg`), buf);
  } catch {}
}

async function cropLCDandFirstLine(buffer) {
  try {
    const base = sharp(buffer);
    const meta = await base.metadata();
    const W = meta.width || 1024,
      H = meta.height || 768;

    // 1) tentar achar área azul (downscale)
    const scale = 0.25;
    const w = Math.max(120, Math.floor(W * scale));
    const h = Math.max(90, Math.floor(H * scale));
    const small = await base
      .resize({ width: w, height: h })
      .raw()
      .toBuffer({ resolveWithObject: true });

    const mask = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) {
      const r = small.data[i * 3 + 0],
        g = small.data[i * 3 + 1],
        b = small.data[i * 3 + 2];
      if (g > 120 && b > 120 && r < 160 && g + b > 320) mask[i] = 1;
    }
    let minx = w,
      miny = h,
      maxx = 0,
      maxy = 0,
      count = 0;
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++)
        if (mask[y * w + x]) {
          count++;
          if (x < minx) minx = x;
          if (x > maxx) maxx = x;
          if (y < miny) miny = y;
          if (y > maxy) maxy = y;
        }

    let X1, Y1, X2, Y2;
    if (count >= 50) {
      const pad = Math.floor(0.03 * Math.min(W, H));
      X1 = Math.max(0, Math.floor(minx / scale) - pad);
      Y1 = Math.max(0, Math.floor(miny / scale) - pad);
      X2 = Math.min(W, Math.ceil(maxx / scale) + pad);
      Y2 = Math.min(H, Math.ceil(maxy / scale) + pad);
    } else {
      // 2) Fallback: central-inferior
      const fw = Math.floor(W * 0.75);
      const fh = Math.floor(H * 0.28);
      X1 = Math.floor((W - fw) / 2);
      Y1 = Math.floor(H * 0.55);
      X2 = X1 + fw;
      Y2 = Math.min(H, Y1 + fh);
    }

    const lcd = await sharp(buffer).extract({ left: X1, top: Y1, width: X2 - X1, height: Y2 - Y1 }).toBuffer();

    const m2 = await sharp(lcd).metadata();
    const w2 = m2.width || 600,
      h2 = m2.height || 200;
    const line1 = await sharp(lcd)
      .extract({ left: 0, top: 0, width: Math.floor(w2 * 0.7), height: Math.floor(h2 * 0.52) })
      .toBuffer();

    return { lcd, line1 };
  } catch (e) {
    console.log("[CROP ERROR]", e.message);
    return null;
  }
}

async function hardBinarize(buf) {
  try {
    return await sharp(buf).grayscale().normalise().linear(1.4, 0).gamma(0.7).threshold(150).sharpen().toBuffer();
  } catch {
    return buf;
  }
}

async function geminiOCR(buf, mime) {
  try {
    const model = getModel();
    const res = await model.generateContent({
      contents: [
        {
          role: "user",
          parts: [
            {
              text:
                'Extraia SOMENTE os dígitos iniciais (3 ou 4) da PRIMEIRA linha do LCD, antes do hífen ou nome.\n' +
                'Se possível responda em JSON {"number":"####"}. Se não, responda só os dígitos.',
            },
            { inlineData: { data: toB64(buf), mimeType: mime || "image/png" } },
          ],
        },
      ],
      generationConfig: {
        responseMimeType: "text/plain", // nada de responseSchema (evita 400)
      },
    });

    const raw = res.response.text().trim();
    if (DEBUG_GEMINI) console.log("[GEMINI OCR RAW]", raw);

    try {
      const j = JSON.parse(raw);
      const n = extractLeadingDigits(j?.number);
      if (n) return n;
    } catch {}

    const n2 = extractLeadingDigits(raw);
    return n2 || null;
  } catch (e) {
    console.log("[GEMINI ERROR OCR]", e.message);
    return null;
  }
}

async function geminiClassify(buf, mime) {
  if (!USE_WHITELIST || !VALID_BUS_CODES.length) return null;
  try {
    const model = getModel();
    const res = await model.generateContent({
      contents: [
        {
          role: "user",
          parts: [
            {
              text:
                `Escolha APENAS UM valor entre: ${VALID_BUS_CODES.join(", ")}.\n` +
                "Olhe o INÍCIO da PRIMEIRA linha do LCD. Responda só o número.",
            },
            { inlineData: { data: toB64(buf), mimeType: mime || "image/png" } },
          ],
        },
      ],
      generationConfig: { responseMimeType: "text/plain" },
    });

    const raw = res.response.text().trim();
    if (DEBUG_GEMINI) console.log("[GEMINI CLS RAW]", raw);
    const n = extractLeadingDigits(raw);
    if (!n) return null;
    return VALID_BUS_CODES.includes(n) ? n : null;
  } catch (e) {
    console.log("[GEMINI ERROR CLS]", e.message);
    return null;
  }
}

async function detectNumber(originalBuf, origMime) {
  const variants = [];

  variants.push({ buf: originalBuf, mime: origMime || "image/jpeg", tag: "orig" });

  const crop = await cropLCDandFirstLine(originalBuf);
  if (crop?.lcd) variants.push({ buf: crop.lcd, mime: "image/jpeg", tag: "lcd" });
  if (crop?.line1) variants.push({ buf: crop.line1, mime: "image/jpeg", tag: "line1" });

  const base = crop?.line1 || crop?.lcd || originalBuf;
  const bin = await hardBinarize(base);
  variants.push({ buf: bin, mime: "image/png", tag: "bin" });

  for (const v of variants) {
    const n = await geminiOCR(v.buf, v.mime);
    if (n) {
      if (USE_WHITELIST) {
        const valid = nearestValid(n);
        if (valid) return valid;
      } else {
        return n;
      }
    }
  }

  if (USE_WHITELIST) {
    for (const v of variants) {
      const n = await geminiClassify(v.buf, v.mime);
      if (n) return n;
    }
  }

  return null;
}

app.get("/health", (_req, res) => res.json({ ok: true }));

app.post("/upload", upload.any(), async (req, res) => {
  try {
    let file = null;
    if (req.files && req.files.length > 0) {
      file =
        req.files.find((f) => f.fieldname === "image" || f.fieldname === "file") ||
        req.files[0];
    }
    if (!file) return res.status(400).json({ error: "Nenhuma imagem encontrada" });

    console.log(`POST /upload ${file.size}B ${file.mimetype}`);
    const buf = file.buffer;

    if (SAVE_ORIGINALS) saveOriginal(buf);

    const number = await detectNumber(buf, file.mimetype);

    if (number) {
      console.log("DETECT:", number);

      const n4 = number.padStart(4, "0");
      const text = NAME_MAP[n4] ? `${number} – ${NAME_MAP[n4]}` : `${number}`;
      io.emit("say", { number, text });

      const count = (history.get(number) || 0) + 1;
      history.set(number, count);

      let sent = false;
      if (count >= CONFIDENCE_THRESHOLD && number !== lastSent) {
        sent = sendToArduino(number);
        if (sent) {
          history.clear();
          lastSent = number;
        }
      }

      return res.json({
        success: true,
        number,
        sent_to_arduino: sent,
        detections: Object.fromEntries(history),
        needed_detections: CONFIDENCE_THRESHOLD,
      });
    }

    return res.json({
      success: false,
      message: "Nenhum número detectado",
      detections: Object.fromEntries(history),
    });
  } catch (err) {
    console.log("[UPLOAD ERROR]", err?.message || err);
    return res.status(500).json({ error: String(err?.message || err) });
  }
});

app.get("/stats", (_req, res) => {
  res.json({
    detection_history: Object.fromEntries(history),
    last_sent_number: lastSent,
    whitelist_enabled: USE_WHITELIST,
    valid_codes: VALID_BUS_CODES,
    confidence_threshold: CONFIDENCE_THRESHOLD,
    model: GEMINI_MODEL,
  });
});

app.get("/reset", (_req, res) => {
  history.clear();
  lastSent = null;
  res.json({ success: true });
});

server.listen(PORT, () => {
  console.log(`Server up on port ${PORT}`);
  console.log(`Health:  http://localhost:${PORT}/health`);
  console.log(`Upload:  POST /upload (campo "image" ou "file")`);
  console.log(`Audios:  http://<SEU_IP>:${PORT}/audios/0001.mp3 (opcional)`);
});
