import 'dotenv/config';
import express from 'express';
import multer from 'multer';
import path from 'path';
import fs from 'fs';
import { fileURLToPath } from 'url';
import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';
import { createServer as createViteServer } from 'vite';
import {
  FASTAPI_INFERENCE_SCRIPT,
  HF_SPACES_APP_PY,
  HF_SPACES_DOCKERFILE,
  HF_SPACES_REQUIREMENTS,
} from './src/data/inferenceTemplate';
import {
  ALLOWED_IMAGE_MIME_TYPES,
  MAX_IMAGE_SIZE_BYTES,
  deriveCustomHealthUrl,
  finalizeVietnameseCaption,
  isGradioSpaceUrl,
  parseGradioSseOutput,
  stripDataUrlPrefix,
  validateCustomEndpointUrl,
} from './src/utils/captionUtils';
import type { CaptionStyle } from './src/types/caption';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;

const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: MAX_IMAGE_SIZE_BYTES,
  },
});

function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error(
      'Hệ thống chưa được cấu hình GEMINI_API_KEY trong biến môi trường máy chủ.'
    );
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

function buildVietnamesePrompt(style: CaptionStyle): string {
  const base =
    'Bạn là hệ thống thị giác máy tính kết hợp xử lý ngôn ngữ tự nhiên chuyên sinh câu mô tả hình ảnh tiếng Việt tự nhiên, chính xác, khách quan và chỉ mô tả những gì thực sự quan sát được trong ảnh (không suy đoán vô căn cứ).';

  if (style === 'concise') {
    return `${base}
Yêu cầu phong cách NGẮN GỌN:
- Trường "caption": đúng 1 câu tiếng Việt súc tích (khoảng 12–22 từ), giàu thông tin, phù hợp làm mô tả ảnh (alt-text).
- Trả về đầy đủ các trường phân tích subject (chủ thể chính), action (hành động/trạng thái), setting (bối cảnh/không gian), và keywords (4–5 từ khóa tiếng Việt ngắn gọn).`;
  }

  if (style === 'detailed') {
    return `${base}
Yêu cầu phong cách CHI TIẾT:
- Trường "caption": 2 đến 3 câu tiếng Việt mạch lạc, tự nhiên (khoảng 45–80 từ), mô tả rõ chủ thể, hành động, chi tiết trang phục/đồ vật nổi bật, ánh sáng, màu sắc và không gian xung quanh.
- Trả về đầy đủ các trường phân tích subject, action, setting và keywords (5–6 từ khóa tiếng Việt cụ thể).`;
  }

  return `${base}
Yêu cầu phong cách TỰ NHIÊN (chuẩn COCO tiếng Việt):
- Mô tả hình ảnh bằng tiếng Việt, tập trung vào chủ thể, hành động và bối cảnh quan sát được.
- Trường "caption": 1 đến 2 câu tiếng Việt tự nhiên, chuẩn xác (khoảng 20–40 từ).
- Trả về đầy đủ các trường phân tích subject, action, setting và keywords (4–6 từ khóa tiếng Việt cụ thể).`;
}

function isTransientOverloadError(error: unknown): boolean {
  const msg = error instanceof Error ? error.message : String(error ?? '');
  return (
    msg.includes('503') ||
    msg.includes('UNAVAILABLE') ||
    msg.includes('high demand') ||
    msg.includes('429') ||
    msg.includes('RESOURCE_EXHAUSTED')
  );
}

function formatVietnameseApiError(error: unknown): string {
  const msg = error instanceof Error ? error.message : String(error ?? '');
  if (msg.includes('503') || msg.includes('UNAVAILABLE') || msg.includes('high demand')) {
    return 'Máy chủ AI hiện đang quá tải tạm thời (lỗi 503). Hệ thống đã tự động thử lại nhưng vẫn chưa phản hồi — vui lòng đợi vài giây rồi nhấn "Sinh mô tả ảnh" lần nữa.';
  }
  if (msg.includes('429') || msg.includes('RESOURCE_EXHAUSTED')) {
    return 'Hệ thống đang tạm chạm giới hạn lượt gọi API (lỗi 429). Vui lòng thử lại sau ít phút.';
  }
  if (msg.includes('API_KEY_INVALID') || msg.includes('PERMISSION_DENIED')) {
    return 'Khóa API chưa hợp lệ hoặc thiếu quyền truy cập. Vui lòng kiểm tra cấu hình trong mục Settings > Secrets.';
  }
  return msg || 'Đã xảy ra lỗi không xác định khi sinh mô tả ảnh.';
}

async function sleep(ms: number): Promise<void> {
  await new Promise((resolve) => setTimeout(resolve, ms));
}

async function generateWithGemini(
  imageBuffer: Buffer,
  mimeType: string,
  style: CaptionStyle
) {
  const ai = getGeminiClient();
  const startedAt = Date.now();
  const base64Image = imageBuffer.toString('base64');
  const promptText = buildVietnamesePrompt(style);

  const schema = {
    type: Type.OBJECT,
    properties: {
      caption: {
        type: Type.STRING,
        description: 'Câu mô tả hình ảnh bằng tiếng Việt tự nhiên.',
      },
      subject: {
        type: Type.STRING,
        description: 'Chủ thể chính xuất hiện trong ảnh (ngắn gọn bằng tiếng Việt).',
      },
      action: {
        type: Type.STRING,
        description: 'Hành động hoặc trạng thái nổi bật của chủ thể.',
      },
      setting: {
        type: Type.STRING,
        description: 'Bối cảnh, không gian và ánh sáng trong ảnh.',
      },
      keywords: {
        type: Type.ARRAY,
        items: { type: Type.STRING },
        description: 'Danh sách 4 đến 6 từ khóa tiếng Việt đặc trưng cho ảnh.',
      },
    },
    required: ['caption', 'subject', 'action', 'setting', 'keywords'],
  };

  const attempts: {
    model: string;
    thinkingLevel: ThinkingLevel;
    label: string;
    delayBeforeMs: number;
    timeoutMs: number;
  }[] = [
    {
      model: 'gemini-4-hydrogen',
      thinkingLevel: ThinkingLevel.LOW,
      label: 'Vision-Language AI (Tiếng Việt)',
      delayBeforeMs: 0,
      timeoutMs: 12_000,
    },
    {
      model: 'gemini-3.1-flash-lite',
      thinkingLevel: ThinkingLevel.MINIMAL,
      label: 'Vision-Language AI · Flash Lite (Tiếng Việt)',
      delayBeforeMs: 300,
      timeoutMs: 15_000,
    },
    {
      model: 'gemini-3.1-flash-lite',
      thinkingLevel: ThinkingLevel.MINIMAL,
      label: 'Vision-Language AI · Flash Lite (Tiếng Việt)',
      delayBeforeMs: 1200,
      timeoutMs: 15_000,
    },
  ];

  let responseText = '';
  let usedLabel = attempts[0].label;
  let lastError: unknown = null;

  for (const attempt of attempts) {
    if (attempt.delayBeforeMs > 0) {
      await sleep(attempt.delayBeforeMs);
    }
    try {
      const response = await Promise.race([
        ai.models.generateContent({
          model: attempt.model,
          contents: {
            parts: [
              {
                inlineData: {
                  mimeType,
                  data: base64Image,
                },
              },
              {
                text: promptText,
              },
            ],
          },
          config: {
            thinkingConfig: { thinkingLevel: attempt.thinkingLevel },
            responseMimeType: 'application/json',
            responseSchema: schema,
          },
        }),
        new Promise<never>((_, reject) =>
          setTimeout(
            () => reject(new Error('503 UNAVAILABLE: timeout waiting for model')),
            attempt.timeoutMs
          )
        ),
      ]);

      const raw = (response.text ?? '').trim();
      if (raw) {
        responseText = raw;
        usedLabel = attempt.label;
        lastError = null;
        break;
      }
      lastError = new Error('Mô hình không trả về dữ liệu mô tả. Vui lòng thử lại.');
    } catch (err) {
      lastError = err;
      if (!isTransientOverloadError(err)) {
        break;
      }
    }
  }

  if (!responseText) {
    throw new Error(formatVietnameseApiError(lastError));
  }

  let parsed: {
    caption?: string;
    subject?: string;
    action?: string;
    setting?: string;
    keywords?: string[];
  };
  try {
    parsed = JSON.parse(responseText);
  } catch {
    parsed = {
      caption: responseText,
      subject: 'Chủ thể quan sát được',
      action: 'Trạng thái trong khung hình',
      setting: 'Bối cảnh ảnh',
      keywords: [],
    };
  }

  return {
    caption: (parsed.caption ?? '').trim(),
    style,
    analysis: {
      subject: (parsed.subject ?? '').trim() || 'Chủ thể chính',
      action: (parsed.action ?? '').trim() || 'Quan sát trực tiếp',
      setting: (parsed.setting ?? '').trim() || 'Không gian trong ảnh',
      keywords: Array.isArray(parsed.keywords) ? parsed.keywords.slice(0, 6) : [],
    },
    engineUsed: 'cloud' as const,
    modelLabel: usedLabel,
    processingMs: Date.now() - startedAt,
    createdAt: new Date().toISOString(),
  };
}

async function invokeGradioPredictEndpoint(
  spaceOrigin: string,
  endpointName: 'predict' | 'predict_cpu',
  remotePath: string,
  style: CaptionStyle,
  signal: AbortSignal
): Promise<
  | { ok: true; caption: string }
  | { ok: false; error: string; isQuotaError?: boolean; status?: number }
> {
  const callRes = await fetch(`${spaceOrigin}/gradio_api/call/${endpointName}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      data: [
        {
          path: remotePath,
          meta: { _type: 'gradio.FileData' },
        },
        style,
      ],
    }),
    signal,
  });
  if (!callRes.ok) {
    const errText = await callRes.text().catch(() => '');
    return {
      ok: false,
      status: callRes.status,
      error: `Không gọi được hàm /${endpointName} trên Space (HTTP ${callRes.status})${errText ? `: ${errText.slice(0, 160)}` : ''}`,
    };
  }
  const callData = (await callRes.json()) as { event_id?: string };
  if (!callData.event_id) {
    return {
      ok: false,
      error: `Hugging Face Space không trả về event_id cho /${endpointName}.`,
    };
  }

  const streamRes = await fetch(
    `${spaceOrigin}/gradio_api/call/${endpointName}/${callData.event_id}`,
    {
      method: 'GET',
      headers: { Accept: 'text/event-stream' },
      signal,
    }
  );
  if (!streamRes.ok) {
    const errText = await streamRes.text().catch(() => '');
    return {
      ok: false,
      status: streamRes.status,
      error: `Lỗi đọc kết quả từ /${endpointName} (HTTP ${streamRes.status})${errText ? `: ${errText.slice(0, 160)}` : ''}`,
    };
  }
  const rawSse = await streamRes.text();
  return parseGradioSseOutput(rawSse);
}

async function generateWithGradioSpace(
  spaceOrigin: string,
  imageBuffer: Buffer,
  mimeType: string,
  fileName: string,
  style: CaptionStyle
) {
  const startedAt = Date.now();
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 150_000);

  try {
    // Step 1: Upload image file to Gradio Space (/gradio_api/upload)
    const uploadForm = new FormData();
    const uint8 = new Uint8Array(imageBuffer);
    const blob = new Blob([uint8], { type: mimeType });
    uploadForm.append('files', blob, fileName || 'image.jpg');

    const uploadRes = await fetch(`${spaceOrigin}/gradio_api/upload`, {
      method: 'POST',
      body: uploadForm,
      signal: controller.signal,
    });
    if (!uploadRes.ok) {
      const errText = await uploadRes.text().catch(() => '');
      throw new Error(
        `Không thể tải ảnh lên Hugging Face Space (HTTP ${uploadRes.status})${errText ? `: ${errText.slice(0, 160)}` : ''}`
      );
    }
    const uploadedPaths = (await uploadRes.json()) as unknown;
    const remotePath =
      Array.isArray(uploadedPaths) && typeof uploadedPaths[0] === 'string'
        ? uploadedPaths[0]
        : '';
    if (!remotePath) {
      throw new Error('Hugging Face Space không trả về đường dẫn tệp sau khi tải ảnh lên.');
    }

    // Step 2: Try fast ZeroGPU endpoint first (/gradio_api/call/predict)
    let usedCpuFallback = false;
    let parsedSse = await invokeGradioPredictEndpoint(
      spaceOrigin,
      'predict',
      remotePath,
      style,
      controller.signal
    );

    // Step 3: If ZeroGPU hits hourly free quota, seamlessly fall back to unlimited CPU (/predict_cpu)
    if (!parsedSse.ok && parsedSse.isQuotaError) {
      const cpuResult = await invokeGradioPredictEndpoint(
        spaceOrigin,
        'predict_cpu',
        remotePath,
        style,
        controller.signal
      );
      if (cpuResult.ok) {
        parsedSse = cpuResult;
        usedCpuFallback = true;
      } else {
        // Space still runs older app.py without /predict_cpu (Gradio 6 returns 404 or 500)
        throw new Error(parsedSse.error);
      }
    }

    if (!parsedSse.ok) {
      throw new Error(parsedSse.error);
    }

    return {
      caption: finalizeVietnameseCaption(parsedSse.caption),
      style,
      analysis: {
        subject: 'Sinh trực tiếp từ checkpoint CLIP + Qwen2.5',
        action: usedCpuFallback
          ? 'Giải mã tự hồi quy trên CPU dự phòng (HF Space)'
          : 'Giải mã tự hồi quy trên Hugging Face ZeroGPU',
        setting: 'Đầu vào chuẩn hóa 336×336',
        keywords: usedCpuFallback
          ? ['CLIP ViT-L/14', 'Qwen2.5-1.5B', 'LoRA', 'HF CPU']
          : ['CLIP ViT-L/14', 'Qwen2.5-1.5B', 'LoRA', 'ZeroGPU'],
      },
      engineUsed: 'custom' as const,
      modelLabel: usedCpuFallback
        ? 'CLIP ViT-L/14-336 + Qwen2.5-1.5B LoRA (HF Space CPU · không giới hạn)'
        : 'CLIP ViT-L/14-336 + Qwen2.5-1.5B LoRA (ZeroGPU)',
      processingMs: Date.now() - startedAt,
      createdAt: new Date().toISOString(),
    };
  } catch (err) {
    if (err instanceof Error && err.name === 'AbortError') {
      throw new Error(
        'Kết nối tới Hugging Face Space quá thời gian chờ (150 giây). Space có thể đang khởi động lại, vui lòng thử lại.'
      );
    }
    throw err;
  } finally {
    clearTimeout(timeoutId);
  }
}

async function generateWithCustomEndpoint(
  endpointUrl: string,
  imageBuffer: Buffer,
  mimeType: string,
  fileName: string,
  style: CaptionStyle
) {
  const urlCheck = validateCustomEndpointUrl(endpointUrl);
  if (!urlCheck.valid || !urlCheck.normalized) {
    throw new Error(urlCheck.error || 'URL API tùy chỉnh không hợp lệ.');
  }

  const parsedUrl = new URL(urlCheck.normalized);
  if (isGradioSpaceUrl(urlCheck.normalized)) {
    return generateWithGradioSpace(parsedUrl.origin, imageBuffer, mimeType, fileName, style);
  }

  const startedAt = Date.now();
  const formData = new FormData();
  const uint8 = new Uint8Array(imageBuffer);
  const blob = new Blob([uint8], { type: mimeType });
  formData.append('file', blob, fileName || 'image.jpg');
  formData.append('style', style);

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 95_000);

  try {
    const upstream = await fetch(urlCheck.normalized, {
      method: 'POST',
      headers: {
        'ngrok-skip-browser-warning': 'true',
      },
      body: formData,
      signal: controller.signal,
    });

    if (!upstream.ok) {
      const errBody = await upstream.text().catch(() => '');
      throw new Error(
        `Máy chủ checkpoint phản hồi lỗi HTTP ${upstream.status}${errBody ? `: ${errBody.slice(0, 180)}` : ''}`
      );
    }

    const data = (await upstream.json()) as Record<string, unknown>;
    const rawCaption = typeof data.caption === 'string' ? data.caption.trim() : '';
    const caption = finalizeVietnameseCaption(rawCaption);
    if (!caption) {
      throw new Error('Máy chủ checkpoint không trả về trường "caption" hợp lệ.');
    }

    const rawAnalysis =
      data.analysis && typeof data.analysis === 'object'
        ? (data.analysis as Record<string, unknown>)
        : {};

    return {
      caption,
      style,
      analysis: {
        subject:
          typeof rawAnalysis.subject === 'string' && rawAnalysis.subject.trim()
            ? rawAnalysis.subject.trim()
            : 'Sinh trực tiếp từ checkpoint CLIP + Qwen2.5',
        action:
          typeof rawAnalysis.action === 'string' && rawAnalysis.action.trim()
            ? rawAnalysis.action.trim()
            : 'Giải mã tự hồi quy (greedy decoding)',
        setting:
          typeof rawAnalysis.setting === 'string' && rawAnalysis.setting.trim()
            ? rawAnalysis.setting.trim()
            : 'Đầu vào chuẩn hóa 336×336',
        keywords: Array.isArray(rawAnalysis.keywords)
          ? rawAnalysis.keywords.filter((item): item is string => typeof item === 'string')
          : ['CLIP ViT-L/14', 'Qwen2.5-1.5B', 'LoRA'],
      },
      engineUsed: 'custom' as const,
      modelLabel:
        typeof data.modelLabel === 'string' && data.modelLabel.trim()
          ? data.modelLabel.trim()
          : 'CLIP ViT-L/14-336 + Qwen2.5-1.5B LoRA',
      processingMs:
        typeof data.processingMs === 'number' ? data.processingMs : Date.now() - startedAt,
      createdAt: new Date().toISOString(),
    };
  } catch (err) {
    if (err instanceof Error && err.name === 'AbortError') {
      throw new Error(
        'Kết nối tới máy chủ checkpoint quá thời gian chờ (95 giây). Nếu máy chủ vừa khởi động, vui lòng thử lại.'
      );
    }
    throw err;
  } finally {
    clearTimeout(timeoutId);
  }
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '15mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({
      status: 'ok',
      service: 'vietcaption-api',
      supportedStyles: ['natural', 'detailed', 'concise'],
      cloudEngineReady: Boolean(process.env.GEMINI_API_KEY),
    });
  });

  app.get('/api/inference-template', (_req, res) => {
    res.setHeader('Content-Type', 'text/x-python; charset=utf-8');
    res.setHeader('Content-Disposition', 'attachment; filename="inference_api.py"');
    res.send(FASTAPI_INFERENCE_SCRIPT);
  });

  app.get('/api/hf-template/:file', (req, res) => {
    const file = req.params.file;
    const files: Record<string, { content: string; contentType: string; filename: string }> = {
      'app.py': {
        content: HF_SPACES_APP_PY,
        contentType: 'text/x-python; charset=utf-8',
        filename: 'app.py',
      },
      Dockerfile: {
        content: HF_SPACES_DOCKERFILE,
        contentType: 'text/plain; charset=utf-8',
        filename: 'Dockerfile',
      },
      'requirements.txt': {
        content: HF_SPACES_REQUIREMENTS,
        contentType: 'text/plain; charset=utf-8',
        filename: 'requirements.txt',
      },
    };
    const match = files[file];
    if (!match) {
      res.status(404).json({ error: 'Không tìm thấy tệp mẫu triển khai Hugging Face Spaces.' });
      return;
    }
    res.setHeader('Content-Type', match.contentType);
    res.setHeader('Content-Disposition', `attachment; filename="${match.filename}"`);
    res.send(match.content);
  });

  app.post('/api/check-custom-endpoint', async (req, res) => {
    const rawUrl = typeof req.body?.customEndpoint === 'string' ? req.body.customEndpoint : '';
    const checked = validateCustomEndpointUrl(rawUrl);
    if (!checked.valid || !checked.normalized) {
      res.status(400).json({ ok: false, error: checked.error || 'URL API không hợp lệ.' });
      return;
    }

    const parsed = new URL(checked.normalized);
    const isGradio = isGradioSpaceUrl(checked.normalized);
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 15_000);

    try {
      if (isGradio) {
        const infoRes = await fetch(`${parsed.origin}/gradio_api/info`, {
          method: 'GET',
          signal: controller.signal,
        });
        if (infoRes.ok) {
          const info = (await infoRes.json().catch(() => ({}))) as {
            named_endpoints?: Record<string, unknown>;
          };
          const hasPredict = Boolean(info?.named_endpoints && info.named_endpoints['/predict']);
          const hasCpuFallback = Boolean(
            info?.named_endpoints && info.named_endpoints['/predict_cpu']
          );
          res.json({
            ok: true,
            status: 'ready',
            device:
              hasPredict && hasCpuFallback
                ? 'ZeroGPU + CPU dự phòng (không giới hạn lượt)'
                : hasPredict
                  ? 'ZeroGPU (Gradio API /predict)'
                  : 'ZeroGPU (Gradio Space)',
            predictUrl: parsed.origin,
          });
          return;
        }
        res.status(502).json({
          ok: false,
          predictUrl: parsed.origin,
          error: `Hugging Face Space phản hồi HTTP ${infoRes.status}. Nếu Space đang khởi động hoặc đang nạp mô hình, hãy đợi 1–2 phút rồi thử lại.`,
        });
        return;
      }

      const healthUrl = deriveCustomHealthUrl(checked.normalized);
      if (!healthUrl) {
        res.status(400).json({ ok: false, error: 'Không thể xác định địa chỉ /health từ URL đã nhập.' });
        return;
      }

      const upstream = await fetch(healthUrl, {
        method: 'GET',
        headers: {
          'ngrok-skip-browser-warning': 'true',
        },
        signal: controller.signal,
      });
      if (!upstream.ok) {
        res.status(502).json({
          ok: false,
          predictUrl: checked.normalized,
          error: `Máy chủ phản hồi HTTP ${upstream.status}. Nếu máy chủ đang khởi động, hãy đợi thêm 1–2 phút.`,
        });
        return;
      }
      const data = (await upstream.json().catch(() => ({}))) as Record<string, unknown>;
      const status = typeof data.status === 'string' ? data.status : 'ready';
      res.json({
        ok: true,
        status,
        device: typeof data.device === 'string' ? data.device : undefined,
        errorDetail: typeof data.error === 'string' ? data.error : undefined,
        predictUrl: checked.normalized,
      });
    } catch (err) {
      const msg =
        err instanceof Error && err.name === 'AbortError'
          ? 'Quá thời gian chờ phản hồi từ máy chủ (15 giây). Space có thể đang ngủ hoặc đang khởi động.'
          : 'Không thể kết nối tới địa chỉ đã nhập. Hãy kiểm tra Space đã ở trạng thái Running (Public) hay chưa.';
      res.status(502).json({ ok: false, predictUrl: isGradio ? parsed.origin : checked.normalized, error: msg });
    } finally {
      clearTimeout(timeoutId);
    }
  });

  app.post('/api/caption', upload.single('image'), async (req, res) => {
    try {
      let imageBuffer: Buffer | null = null;
      let mimeType = 'image/jpeg';
      let fileName = 'upload.jpg';

      if (req.file) {
        imageBuffer = req.file.buffer;
        mimeType = req.file.mimetype || 'image/jpeg';
        fileName = req.file.originalname || 'upload.jpg';
      } else if (req.body && typeof req.body.imageBase64 === 'string') {
        const stripped = stripDataUrlPrefix(req.body.imageBase64);
        mimeType =
          typeof req.body.mimeType === 'string' && req.body.mimeType
            ? req.body.mimeType.toLowerCase()
            : stripped.mimeType;
        imageBuffer = Buffer.from(stripped.base64, 'base64');
        fileName = typeof req.body.fileName === 'string' ? req.body.fileName : 'upload.jpg';
      }

      if (!imageBuffer || imageBuffer.length === 0) {
        res.status(400).json({
          error: 'Thiếu dữ liệu hình ảnh. Vui lòng gửi tệp qua trường "image" hoặc "imageBase64".',
        });
        return;
      }

      if (imageBuffer.length > MAX_IMAGE_SIZE_BYTES) {
        res.status(413).json({
          error: 'Dung lượng ảnh vượt quá giới hạn tối đa 10 MB.',
        });
        return;
      }

      if (!ALLOWED_IMAGE_MIME_TYPES.has(mimeType.toLowerCase())) {
        res.status(400).json({
          error: `Định dạng ảnh "${mimeType}" không được hỗ trợ. Hỗ trợ: JPG, PNG, WEBP, GIF.`,
        });
        return;
      }

      const rawStyle = req.body?.style;
      const style: CaptionStyle =
        rawStyle === 'detailed' || rawStyle === 'concise' || rawStyle === 'natural'
          ? rawStyle
          : 'natural';

      const engine = req.body?.engine === 'custom' ? 'custom' : 'cloud';
      const customEndpoint =
        typeof req.body?.customEndpoint === 'string' ? req.body.customEndpoint.trim() : '';

      if (engine === 'custom') {
        const result = await generateWithCustomEndpoint(
          customEndpoint,
          imageBuffer,
          mimeType,
          fileName,
          style
        );
        res.json(result);
        return;
      }

      const result = await generateWithGemini(imageBuffer, mimeType, style);
      res.json(result);
    } catch (error) {
      const message =
        error instanceof Error
          ? error.message
          : 'Đã xảy ra lỗi không xác định khi sinh mô tả ảnh.';
      const status =
        message.includes('URL') || message.includes('không hợp lệ') ? 400 : 500;
      res.status(status).json({ error: message });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      const indexHtml = path.join(distPath, 'index.html');
      if (fs.existsSync(indexHtml)) {
        res.sendFile(indexHtml);
      } else {
        res.status(404).send('Build output not found.');
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`ViệtCaption server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start ViệtCaption server:', err);
  process.exit(1);
});
