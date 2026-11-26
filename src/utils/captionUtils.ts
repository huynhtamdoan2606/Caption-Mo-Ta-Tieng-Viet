import type {
  ActiveTab,
  CaptionResult,
  CaptionStyle,
  HistoryItem,
  TrainingPoint,
} from '../types/caption';

export const DEFAULT_CUSTOM_ENDPOINT = 'https://htd2606-vietcaption-api.hf.space';

export const ALLOWED_IMAGE_MIME_TYPES = new Set([
  'image/jpeg',
  'image/jpg',
  'image/png',
  'image/webp',
  'image/gif',
]);

export const MAX_IMAGE_SIZE_BYTES = 10 * 1024 * 1024; // 10 MB

export const STYLE_LABELS: Record<CaptionStyle, { label: string; description: string }> = {
  natural: {
    label: 'Tự nhiên',
    description: 'Tập trung vào chủ thể, hành động và bối cảnh quan sát được',
  },
  detailed: {
    label: 'Chi tiết',
    description: 'Mô tả sâu hơn về bố cục, màu sắc, ánh sáng và không gian',
  },
  concise: {
    label: 'Ngắn gọn',
    description: 'Một câu ngắn súc tích, phù hợp làm văn bản thay thế (alt-text)',
  },
};

export function validateImageFile(file: {
  type: string;
  size: number;
  name: string;
}): { valid: true } | { valid: false; error: string } {
  const mime = (file.type || '').toLowerCase();
  const hasValidExt = /\.(jpe?g|png|webp|gif)$/i.test(file.name || '');

  if (!ALLOWED_IMAGE_MIME_TYPES.has(mime) && !hasValidExt) {
    return {
      valid: false,
      error: 'Định dạng tệp chưa được hỗ trợ. Vui lòng chọn ảnh JPG, PNG, WEBP hoặc GIF.',
    };
  }

  if (file.size <= 0) {
    return {
      valid: false,
      error: 'Tệp ảnh trống hoặc không đọc được dữ liệu.',
    };
  }

  if (file.size > MAX_IMAGE_SIZE_BYTES) {
    return {
      valid: false,
      error: `Dung lượng ảnh vượt quá giới hạn 10 MB (${formatFileSize(file.size)}). Vui lòng chọn ảnh nhẹ hơn.`,
    };
  }

  return { valid: true };
}

export function validateCustomEndpointUrl(rawUrl: string): {
  valid: boolean;
  normalized?: string;
  error?: string;
} {
  const trimmed = rawUrl.trim();
  if (!trimmed) {
    return {
      valid: false,
      error:
        'Vui lòng nhập URL Hugging Face Space hoặc máy chủ FastAPI (ví dụ: https://ten-ban-vietcaption.hf.space/predict).',
    };
  }

  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      return {
        valid: false,
        error: 'URL API phải bắt đầu bằng http:// hoặc https://.',
      };
    }
    // Auto-append /predict if user pasted only the base Hugging Face Space or tunnel origin
    if (parsed.pathname === '' || parsed.pathname === '/') {
      parsed.pathname = '/predict';
    }
    return { valid: true, normalized: parsed.toString() };
  } catch {
    return {
      valid: false,
      error:
        'Địa chỉ URL không hợp lệ. Vui lòng kiểm tra lại (ví dụ: https://ten-ban-vietcaption.hf.space/predict).',
    };
  }
}

export function resolveCustomEndpoint(storedEndpoint: string | null): string {
  const trimmed = (storedEndpoint || '').trim();
  if (trimmed && validateCustomEndpointUrl(trimmed).valid) {
    return trimmed;
  }
  return DEFAULT_CUSTOM_ENDPOINT;
}

export function resolveTabFromSearch(search: string): ActiveTab {
  try {
    const params = new URLSearchParams(search);
    const view = (params.get('view') || '').trim().toLowerCase();
    if (view === 'api') return 'api';
    if (view === 'architecture') return 'architecture';
    if (view === 'history') return 'history';
  } catch {
    // Fallback to studio
  }
  return 'studio';
}

export function extractEndpointHostLabel(rawUrl: string): string {
  try {
    return new URL(rawUrl.trim()).hostname;
  } catch {
    return '';
  }
}

export function parseApiJsonResponse(
  status: number,
  contentType: string | null,
  rawText: string
):
  | { ok: true; data: unknown }
  | { ok: false; error: string; retryable: boolean } {
  const trimmed = rawText.trim();
  const isRetryableStatus =
    status === 408 || status === 502 || status === 503 || status === 504;

  let parsed: unknown = null;
  let hasValidJson = false;

  if (trimmed) {
    try {
      parsed = JSON.parse(trimmed);
      hasValidJson = true;
    } catch {
      hasValidJson = false;
    }
  }

  if (status < 200 || status >= 300) {
    if (hasValidJson && parsed && typeof parsed === 'object') {
      const errMsg = (parsed as Record<string, unknown>).error;
      if (typeof errMsg === 'string' && errMsg.trim()) {
        return {
          ok: false,
          error: errMsg.trim(),
          retryable: isRetryableStatus,
        };
      }
    }
    if (isRetryableStatus) {
      return {
        ok: false,
        error: `Kết nối tới máy chủ tạm thời bị gián đoạn (HTTP ${status}). Vui lòng thử lại sau vài giây.`,
        retryable: true,
      };
    }
    return {
      ok: false,
      error: `Máy chủ trả về lỗi HTTP ${status}.`,
      retryable: false,
    };
  }

  const looksHtml =
    (contentType || '').toLowerCase().includes('text/html') ||
    trimmed.startsWith('<!DOCTYPE') ||
    trimmed.startsWith('<html');

  if (!hasValidJson || looksHtml) {
    return {
      ok: false,
      error:
        'Kết nối tới máy chủ web vừa bị ngắt tạm thời trong lúc chờ phản hồi (nhận dữ liệu không phải JSON). Vui lòng thử nhấn "Sinh mô tả ảnh" lại.',
      retryable: true,
    };
  }

  return { ok: true, data: parsed };
}

export function deriveCustomHealthUrl(rawUrl: string): string | null {
  const checked = validateCustomEndpointUrl(rawUrl);
  if (!checked.valid || !checked.normalized) return null;
  try {
    const parsed = new URL(checked.normalized);
    if (parsed.pathname.endsWith('/predict')) {
      parsed.pathname = parsed.pathname.slice(0, -'/predict'.length) + '/health';
    } else {
      parsed.pathname = '/health';
    }
    parsed.search = '';
    return parsed.toString();
  } catch {
    return null;
  }
}

export function formatFileSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return '0 B';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatDuration(ms: number): string {
  if (!Number.isFinite(ms) || ms < 0) return '0.00s';
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(2)}s`;
}

export function normalizeVietnameseSearch(input: string): string {
  return input
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/đ/g, 'd')
    .trim();
}

export function filterHistoryItems(
  items: HistoryItem[],
  query: string,
  styleFilter: CaptionStyle | 'all'
): HistoryItem[] {
  const normQuery = normalizeVietnameseSearch(query);
  return items.filter((item) => {
    if (styleFilter !== 'all' && item.style !== styleFilter) {
      return false;
    }
    if (!normQuery) return true;
    const haystack = normalizeVietnameseSearch(
      [
        item.imageName,
        item.caption,
        item.analysis.subject,
        item.analysis.action,
        item.analysis.setting,
        ...item.analysis.keywords,
      ].join(' ')
    );
    return haystack.includes(normQuery);
  });
}

export function computeMovingAverage(
  points: TrainingPoint[],
  windowSize: number
): TrainingPoint[] {
  const safeWindow = Math.max(1, Math.floor(windowSize));
  return points.map((pt, index) => {
    const start = Math.max(0, index - safeWindow + 1);
    const slice = points.slice(start, index + 1);
    const avg = slice.reduce((acc, item) => acc + item.loss, 0) / slice.length;
    return {
      step: pt.step,
      loss: Number(avg.toFixed(4)),
    };
  });
}

export function parseCaptionResponse(raw: unknown, fallbackStyle: CaptionStyle = 'natural'): CaptionResult {
  if (!raw || typeof raw !== 'object') {
    throw new Error('Phản hồi từ máy chủ không đúng định dạng JSON.');
  }
  const obj = raw as Record<string, unknown>;
  const caption = typeof obj.caption === 'string' ? obj.caption.trim() : '';
  if (!caption) {
    throw new Error('Máy chủ không trả về nội dung mô tả ảnh.');
  }

  const rawAnalysis = (obj.analysis && typeof obj.analysis === 'object'
    ? obj.analysis
    : {}) as Record<string, unknown>;

  const keywords = Array.isArray(rawAnalysis.keywords)
    ? rawAnalysis.keywords.filter((k): k is string => typeof k === 'string' && k.trim().length > 0)
    : [];

  const styleValue = obj.style;
  const style: CaptionStyle =
    styleValue === 'natural' || styleValue === 'detailed' || styleValue === 'concise'
      ? styleValue
      : fallbackStyle;

  return {
    caption,
    style,
    analysis: {
      subject: typeof rawAnalysis.subject === 'string' && rawAnalysis.subject.trim()
        ? rawAnalysis.subject.trim()
        : 'Chủ thể chính trong khung hình',
      action: typeof rawAnalysis.action === 'string' && rawAnalysis.action.trim()
        ? rawAnalysis.action.trim()
        : 'Trạng thái tĩnh / quan sát trực tiếp',
      setting: typeof rawAnalysis.setting === 'string' && rawAnalysis.setting.trim()
        ? rawAnalysis.setting.trim()
        : 'Bối cảnh trong ảnh',
      keywords,
    },
    engineUsed: obj.engineUsed === 'custom' ? 'custom' : 'cloud',
    modelLabel: typeof obj.modelLabel === 'string' && obj.modelLabel.trim()
      ? obj.modelLabel.trim()
      : 'Vision-Language AI',
    processingMs: typeof obj.processingMs === 'number' && Number.isFinite(obj.processingMs)
      ? Math.max(0, Math.round(obj.processingMs))
      : 0,
    createdAt: typeof obj.createdAt === 'string' ? obj.createdAt : new Date().toISOString(),
  };
}

export function buildApiSnippet(
  lang: 'curl' | 'python' | 'javascript',
  baseUrl: string,
  style: CaptionStyle
): string {
  const cleanBase = baseUrl.replace(/\/+$/, '');
  const endpoint = `${cleanBase}/api/caption`;

  if (lang === 'curl') {
    return `curl -X POST "${endpoint}" \\
  -F "image=@/duong/dan/anh_mau.jpg" \\
  -F "style=${style}"`;
  }

  if (lang === 'python') {
    return `import requests

url = "${endpoint}"
with open("anh_mau.jpg", "rb") as f:
    response = requests.post(
        url,
        files={"image": ("anh_mau.jpg", f, "image/jpeg")},
        data={"style": "${style}"},
        timeout=30,
    )

response.raise_for_status()
data = response.json()
print("Mô tả:", data["caption"])`;
  }

  return `const formData = new FormData();
formData.append("image", fileInput.files[0]);
formData.append("style", "${style}");

const response = await fetch("${endpoint}", {
  method: "POST",
  body: formData,
});

const data = await response.json();
console.log("Mô tả:", data.caption);`;
}

export function stripDataUrlPrefix(dataUrl: string): { mimeType: string; base64: string } {
  const match = /^data:([^;]+);base64,(.+)$/i.exec(dataUrl.trim());
  if (!match) {
    return { mimeType: 'image/jpeg', base64: dataUrl.trim() };
  }
  return { mimeType: match[1].toLowerCase(), base64: match[2] };
}

export async function copyTextToClipboard(text: string): Promise<boolean> {
  if (!text) return false;
  try {
    if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // Fallback below for iframe/non-clipboard-permission environments
  }
  try {
    const textarea = document.createElement('textarea');
    textarea.value = text;
    textarea.setAttribute('readonly', '');
    textarea.style.position = 'fixed';
    textarea.style.opacity = '0';
    document.body.appendChild(textarea);
    textarea.select();
    const ok = document.execCommand('copy');
    document.body.removeChild(textarea);
    return ok;
  } catch {
    return false;
  }
}

export function isGradioSpaceUrl(rawUrl: string): boolean {
  try {
    const parsed = new URL(rawUrl.trim());
    return (
      parsed.hostname.endsWith('.hf.space') ||
      parsed.hostname.endsWith('.gradio.live')
    );
  } catch {
    return false;
  }
}

export function parseGradioSseOutput(
  rawText: string
):
  | { ok: true; caption: string }
  | { ok: false; error: string; isQuotaError?: boolean; isConnectionDrop?: boolean } {
  const blocks = rawText
    .replace(/\r\n/g, '\n')
    .split('\n\n')
    .map((block) => block.trim())
    .filter(Boolean);

  let lastEvent = '';
  let lastData = '';

  for (const block of blocks) {
    let eventName = '';
    const dataLines: string[] = [];
    for (const line of block.split('\n')) {
      if (line.startsWith('event:')) {
        eventName = line.slice('event:'.length).trim();
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice('data:'.length).trim());
      }
    }
    const payload = dataLines.join('\n').trim();
    if (eventName === 'error') {
      let msg = payload || 'Lỗi thực thi trên Hugging Face ZeroGPU Space.';
      try {
        const parsed = JSON.parse(payload);
        if (typeof parsed === 'string') {
          msg = parsed;
        } else if (parsed && typeof parsed === 'object') {
          if (typeof parsed.error === 'string' && parsed.error.trim()) {
            msg = parsed.error.trim();
          } else if (typeof parsed.message === 'string' && parsed.message.trim()) {
            msg = parsed.message.trim();
          }
        }
      } catch {
        // Keep raw payload string
      }
      if (/zerogpu|quota exceeded|runs limit/i.test(msg)) {
        return {
          ok: false,
          isQuotaError: true,
          error:
            'Hugging Face ZeroGPU đã tạm chạm hạn mức GPU miễn phí theo khung giờ. Hãy đảm bảo Space đang dùng tệp app.py có chế độ CPU dự phòng hoặc thử lại sau ít phút.',
        };
      }
      return { ok: false, error: msg };
    }
    if (eventName === 'complete' && payload) {
      try {
        const parsed = JSON.parse(payload);
        if (Array.isArray(parsed) && typeof parsed[0] === 'string' && parsed[0].trim()) {
          return { ok: true, caption: parsed[0].trim() };
        }
        if (typeof parsed === 'string' && parsed.trim()) {
          return { ok: true, caption: parsed.trim() };
        }
        return {
          ok: false,
          error: 'Hugging Face Space hoàn tất nhưng trả về mô tả trống. Vui lòng thử lại.',
        };
      } catch {
        if (payload !== 'null') {
          return { ok: true, caption: payload };
        }
      }
    }
    if (eventName) lastEvent = eventName;
    if (payload) lastData = payload;
  }

  if (!rawText.trim() || lastEvent === 'heartbeat' || lastEvent === 'generating') {
    return {
      ok: false,
      isConnectionDrop: true,
      error:
        'Kết nối tới Hugging Face Space bị ngắt giữa chừng khi mô hình đang sinh mô tả. Vui lòng thử lại sau vài giây.',
    };
  }

  return {
    ok: false,
    error: lastData
      ? `Không đọc được kết quả từ luồng Gradio (${lastEvent || 'unknown'}): ${lastData.slice(0, 160)}`
      : 'Hugging Face Space không trả về câu mô tả hợp lệ.',
  };
}

export function finalizeVietnameseCaption(raw: string): string {
  const cleaned = raw.replace(/\s+/g, ' ').trim();
  if (!cleaned) return '';

  // Already ends cleanly with sentence-ending punctuation (optionally followed by closing quote)
  if (/[.!?…]["”’)]*$/.test(cleaned)) {
    return cleaned;
  }

  // Find the last complete sentence boundary (ignore decimals like 3.5 or 2.5B)
  const boundaryMatches = [...cleaned.matchAll(/[.!?…]["”’)]*(?=\s+|$)/g)];
  if (boundaryMatches.length > 0) {
    const lastMatch = boundaryMatches[boundaryMatches.length - 1];
    const endIdx = (lastMatch.index ?? 0) + lastMatch[0].length;
    const candidate = cleaned.slice(0, endIdx).trim();
    if (candidate.length >= 25 || candidate.length >= cleaned.length * 0.35) {
      return candidate;
    }
  }

  // Fallback for single-sentence output missing terminal punctuation:
  // remove dangling punctuation/conjunctions only at punctuation boundaries, keep wording intact.
  const withoutTrailingPunct = cleaned.replace(/[,;:\-–—]+$/u, '').trim();
  return withoutTrailingPunct ? `${withoutTrailingPunct}.` : cleaned;
}

export function splitTextForTts(rawText: string, maxChars = 180): string[] {
  const normalized = rawText.replace(/\s+/g, ' ').trim();
  if (!normalized) return [];
  const limit = Math.max(40, Math.floor(maxChars));
  if (normalized.length <= limit) return [normalized];

  const chunks: string[] = [];
  const sentences = normalized
    .split(/(?<=[.!?…])\s+/)
    .map((s) => s.trim())
    .filter(Boolean);

  const pushLongSegment = (segment: string) => {
    // Split on clause boundaries first, then words
    const clauses = segment
      .split(/(?<=[,;:\-–—])\s+/)
      .map((c) => c.trim())
      .filter(Boolean);

    let buf = '';
    for (const clause of clauses) {
      if (clause.length <= limit) {
        if (!buf) {
          buf = clause;
        } else if (buf.length + 1 + clause.length <= limit) {
          buf = `${buf} ${clause}`;
        } else {
          chunks.push(buf);
          buf = clause;
        }
      } else {
        if (buf) {
          chunks.push(buf);
          buf = '';
        }
        const words = clause.split(/\s+/);
        let wordBuf = '';
        for (const word of words) {
          if (!wordBuf) {
            if (word.length <= limit) {
              wordBuf = word;
            } else {
              for (let i = 0; i < word.length; i += limit) {
                chunks.push(word.slice(i, i + limit));
              }
            }
          } else if (wordBuf.length + 1 + word.length <= limit) {
            wordBuf = `${wordBuf} ${word}`;
          } else {
            chunks.push(wordBuf);
            wordBuf = word;
          }
        }
        if (wordBuf) {
          chunks.push(wordBuf);
        }
      }
    }
    if (buf) {
      chunks.push(buf);
    }
  };

  let current = '';
  for (const sentence of sentences) {
    if (sentence.length > limit) {
      if (current) {
        chunks.push(current);
        current = '';
      }
      pushLongSegment(sentence);
      continue;
    }
    if (!current) {
      current = sentence;
    } else if (current.length + 1 + sentence.length <= limit) {
      current = `${current} ${sentence}`;
    } else {
      chunks.push(current);
      current = sentence;
    }
  }
  if (current) {
    chunks.push(current);
  }
  return chunks;
}

export function selectVietnameseSpeechVoice<
  T extends { lang?: string; name?: string; localService?: boolean },
>(voices: readonly T[]): T | null {
  const candidates = voices.filter((voice) => {
    const lang = (voice.lang || '').toLowerCase().replace(/_/g, '-');
    const name = (voice.name || '').toLowerCase();
    return (
      lang === 'vi' ||
      lang.startsWith('vi-') ||
      name.includes('vietnam') ||
      name.includes('tiếng việt') ||
      name.includes('hoaimy') ||
      name.includes('namminh')
    );
  });

  if (candidates.length === 0) return null;

  const scoreVoice = (voice: T): number => {
    const name = (voice.name || '').toLowerCase();
    let score = 0;
    if (name.includes('natural') || name.includes('neural')) score += 40;
    if (name.includes('hoaimy') || name.includes('namminh')) score += 30;
    if (name.includes('google')) score += 25;
    if (name.includes('microsoft')) score += 15;
    if ((voice.lang || '').toLowerCase().replace(/_/g, '-') === 'vi-vn') score += 10;
    return score;
  };

  return [...candidates].sort((a, b) => scoreVoice(b) - scoreVoice(a))[0];
}




