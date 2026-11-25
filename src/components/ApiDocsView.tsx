import { useState } from 'react';
import { Check, Copy, Download, Play } from 'lucide-react';
import type { CaptionStyle } from '../types/caption';
import { SAMPLE_IMAGES } from '../data/samples';
import {
  FASTAPI_INFERENCE_SCRIPT,
  HF_SPACES_APP_PY,
  HF_SPACES_DOCKERFILE,
  HF_SPACES_REQUIREMENTS,
} from '../data/inferenceTemplate';
import { buildApiSnippet, copyTextToClipboard } from '../utils/captionUtils';

type CodeLang = 'curl' | 'python' | 'javascript';
type DeployFileKey = 'app.py' | 'Dockerfile' | 'requirements.txt' | 'inference_api.py';

const DEPLOY_FILES: Record<
  DeployFileKey,
  {
    label: string;
    subtitle: string;
    downloadUrl: string;
    content: string;
  }
> = {
  'app.py': {
    label: 'app.py',
    subtitle:
      'ZeroGPU fp16 + LoRA/Norm/Projector fp32 (không gộp, sát Kaggle), CPU dự phòng bf16 gộp LoRA giữ nguyên độ dài tối đa 256 token & tự kiểm chứng SHA-256',
    downloadUrl: '/api/hf-template/app.py',
    content: HF_SPACES_APP_PY,
  },
  'requirements.txt': {
    label: 'requirements.txt',
    subtitle: 'Tương thích Gradio 6.32 & ZeroGPU (Transformers 5+, PEFT, Accelerate, Safetensors — tránh xung đột huggingface-hub)',
    downloadUrl: '/api/hf-template/requirements.txt',
    content: HF_SPACES_REQUIREMENTS,
  },
  'inference_api.py': {
    label: 'inference_api.py (GPU)',
    subtitle: 'Bản FastAPI QLoRA 4-bit NF4 khớp 100% Kaggle (giữ nguyên prompt gốc, max 256 token, trả SHA-256 ở /health)',
    downloadUrl: '/api/inference-template',
    content: FASTAPI_INFERENCE_SCRIPT,
  },
  Dockerfile: {
    label: 'Dockerfile (tùy chọn)',
    subtitle: 'Chỉ dùng nếu bạn triển khai Docker riêng trên VPS/Cloud',
    downloadUrl: '/api/hf-template/Dockerfile',
    content: HF_SPACES_DOCKERFILE,
  },
};

const HF_STEPS = [
  {
    num: '01',
    title: 'Tạo Space Gradio · ZeroGPU (Miễn phí)',
    detail:
      'Vào huggingface.co/new-space → đặt tên (ví dụ vietcaption-api) → chọn Space SDK là Gradio (Blank) → giữ phần cứng ZeroGPU (Free) → để chế độ Public.',
  },
  {
    num: '02',
    title: 'Tải 2 tệp app.py và requirements.txt',
    detail:
      'Không cần Dockerfile. Bấm tải 2 tệp app.py và requirements.txt ngay bên trên rồi upload vào mục Files của Space.',
  },
  {
    num: '03',
    title: 'Tải 3 tệp trọng số vào thư mục checkpoint/',
    detail:
      'Tải đúng 3 tệp adapter_model.safetensors, adapter_config.json và projector.pt (bỏ qua training_state.pt) vào thư mục checkpoint/ trên Space.',
  },
  {
    num: '04',
    title: 'Dán URL Space vào ViMM-Cap',
    detail:
      'Đợi Space báo Running (2–3 phút). Dán https://<user>-<ten-space>.hf.space vào mục Checkpoint API và bấm Kiểm tra kết nối.',
  },
];

export function ApiDocsView() {
  const [lang, setLang] = useState<CodeLang>('curl');
  const [style, setStyle] = useState<CaptionStyle>('natural');
  const [activeDeployFile, setActiveDeployFile] = useState<DeployFileKey>('app.py');
  const [copiedSnippet, setCopiedSnippet] = useState(false);
  const [copiedDeployFile, setCopiedDeployFile] = useState(false);
  const [isTesting, setIsTesting] = useState(false);
  const [liveResponse, setLiveResponse] = useState<string | null>(null);
  const [testError, setTestError] = useState<string | null>(null);

  const origin =
    typeof window !== 'undefined' && window.location?.origin
      ? window.location.origin
      : 'http://localhost:3000';

  const snippet = buildApiSnippet(lang, origin, style);
  const currentDeployFile = DEPLOY_FILES[activeDeployFile];

  const handleCopySnippet = async () => {
    const ok = await copyTextToClipboard(snippet);
    if (ok) {
      setCopiedSnippet(true);
      window.setTimeout(() => setCopiedSnippet(false), 1800);
    }
  };

  const handleDownloadFile = (filename: string, content: string) => {
    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const handleCopyDeployFile = async () => {
    const ok = await copyTextToClipboard(currentDeployFile.content);
    if (ok) {
      setCopiedDeployFile(true);
      window.setTimeout(() => setCopiedDeployFile(false), 1800);
    }
  };

  const handleRunLiveApiTest = async () => {
    setIsTesting(true);
    setTestError(null);
    try {
      const sample = SAMPLE_IMAGES[1];
      const imgRes = await fetch(sample.src);
      if (!imgRes.ok) {
        throw new Error('Không thể tải ảnh mẫu để gửi thử nghiệm.');
      }
      const blob = await imgRes.blob();
      const formData = new FormData();
      formData.append('image', blob, sample.fileName);
      formData.append('style', style);

      const apiRes = await fetch('/api/caption', {
        method: 'POST',
        body: formData,
      });
      const json = await apiRes.json();
      if (!apiRes.ok) {
        throw new Error(json.error || `Lỗi HTTP ${apiRes.status}`);
      }
      setLiveResponse(JSON.stringify(json, null, 2));
    } catch (err) {
      setTestError(
        err instanceof Error ? err.message : 'Không thể gọi thử API lúc này.'
      );
    } finally {
      setIsTesting(false);
    }
  };

  return (
    <div className="space-y-12">
      <div className="max-w-3xl space-y-2">
        <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-[#111318]">
          Tài liệu REST API & Triển khai Hugging Face Spaces
        </h1>
        <p className="text-sm sm:text-base text-neutral-600 leading-relaxed">
          Tích hợp trực tiếp API sinh mô tả ảnh tiếng Việt vào ứng dụng khác, hoặc triển khai miễn phí 24/7 checkpoint CLIP + Qwen2.5-1.5B của bạn lên Hugging Face Spaces (Gradio SDK · ZeroGPU miễn phí).
        </p>
      </div>

      {/* Section 1: Hugging Face Spaces Free 24/7 Deployment Kit */}
      <section
        aria-label="Bộ tệp triển khai Hugging Face Spaces"
        className="bg-white border border-neutral-200 rounded-2xl p-6 sm:p-8 space-y-6"
      >
        <div className="flex flex-col lg:flex-row lg:items-start justify-between gap-4">
          <div className="space-y-1.5 max-w-2xl">
            <p className="text-xs font-medium text-[#1D4ED8]">
              Miễn phí 100% · Gradio SDK + ZeroGPU · Không cần giữ Notebook mở
            </p>
            <h2 className="text-xl font-semibold text-[#111318]">
              Bộ tệp triển khai Hugging Face Spaces (Gradio SDK · ZeroGPU Free)
            </h2>
            <p className="text-sm text-neutral-600 leading-relaxed">
              Chỉ cần tải lên 2 tệp <span className="font-mono text-xs">app.py</span> và <span className="font-mono text-xs">requirements.txt</span> cùng thư mục <span className="font-mono text-xs">checkpoint/</span>. Tệp <span className="font-mono text-xs">app.py</span> chạy chuẩn <span className="font-mono text-xs">@spaces.GPU</span> trên ZeroGPU miễn phí và tự kết nối qua Gradio API với website ViMM-Cap.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => handleDownloadFile('app.py', HF_SPACES_APP_PY)}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-white bg-[#1D4ED8] hover:bg-[#1E40AF] rounded-lg transition-colors whitespace-nowrap cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Tải app.py</span>
            </button>
            <button
              type="button"
              onClick={() => handleDownloadFile('requirements.txt', HF_SPACES_REQUIREMENTS)}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-[#111318] border border-neutral-300 hover:bg-neutral-50 rounded-lg transition-colors whitespace-nowrap cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Tải requirements.txt</span>
            </button>
          </div>
        </div>

        {/* 4 Concise Deployment Steps */}
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 pt-2 border-t border-neutral-100">
          {HF_STEPS.map((step) => (
            <div key={step.num} className="space-y-1.5 pt-2">
              <p className="text-xs font-mono font-medium text-[#1D4ED8]">{step.num}.</p>
              <h3 className="text-sm font-semibold text-[#111318]">{step.title}</h3>
              <p className="text-xs text-neutral-600 leading-relaxed">{step.detail}</p>
            </div>
          ))}
        </div>

        {/* File Preview Tabs */}
        <div className="space-y-3 pt-4 border-t border-neutral-100">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div
              role="group"
              aria-label="Chọn tệp triển khai để xem mã nguồn"
              className="inline-flex flex-wrap items-center gap-1 p-1 bg-neutral-100 rounded-lg"
            >
              {(Object.keys(DEPLOY_FILES) as DeployFileKey[]).map((key) => {
                const active = activeDeployFile === key;
                return (
                  <button
                    key={key}
                    type="button"
                    onClick={() => setActiveDeployFile(key)}
                    aria-pressed={active}
                    className={`px-3 py-1.5 text-xs font-mono font-medium rounded-md transition-colors whitespace-nowrap cursor-pointer ${
                      active
                        ? 'bg-white text-[#111318] shadow-xs'
                        : 'text-neutral-600 hover:text-[#111318]'
                    }`}
                  >
                    {DEPLOY_FILES[key].label}
                  </button>
                );
              })}
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handleCopyDeployFile}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-neutral-700 bg-neutral-100 hover:bg-neutral-200 rounded-lg transition-colors whitespace-nowrap cursor-pointer"
              >
                {copiedDeployFile ? (
                  <>
                    <Check className="w-3.5 h-3.5 text-emerald-600" aria-hidden="true" />
                    <span>Đã sao chép</span>
                  </>
                ) : (
                  <>
                    <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Sao chép tệp này</span>
                  </>
                )}
              </button>
              <button
                type="button"
                onClick={() => handleDownloadFile(activeDeployFile, currentDeployFile.content)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-[#111318] hover:bg-neutral-800 rounded-lg transition-colors whitespace-nowrap cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Tải tệp</span>
              </button>
            </div>
          </div>

          <p className="text-xs text-neutral-500">{currentDeployFile.subtitle}</p>

          <pre className="p-4 rounded-xl bg-[#111318] text-neutral-200 text-xs font-mono leading-relaxed overflow-x-auto max-h-96">
            <code>{currentDeployFile.content}</code>
          </pre>
        </div>
      </section>

      {/* Section 2: Live Web REST API */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
        <div className="lg:col-span-5 bg-white border border-neutral-200 rounded-2xl p-6 space-y-5">
          <div className="space-y-1.5">
            <p className="text-xs font-mono text-[#1D4ED8] font-medium">
              POST /api/caption
            </p>
            <h2 className="text-lg font-semibold text-[#111318]">
              Điểm cuối REST API của website
            </h2>
            <p className="text-sm text-neutral-600 leading-relaxed">
              Hỗ trợ gửi trực tiếp tệp ảnh qua <span className="font-mono text-xs">multipart/form-data</span> hoặc chuỗi Base64 qua <span className="font-mono text-xs">application/json</span>.
            </p>
          </div>

          <div className="border-t border-neutral-100 pt-4">
            <h3 className="text-xs font-semibold text-neutral-500 mb-3">
              Tham số đầu vào
            </h3>
            <dl className="space-y-3 text-sm">
              <div className="flex items-start justify-between gap-4">
                <dt className="font-mono text-xs text-[#111318]">image</dt>
                <dd className="text-xs text-neutral-600 text-right">
                  Tệp ảnh JPG/PNG/WEBP (≤ 10 MB)
                </dd>
              </div>
              <div className="flex items-start justify-between gap-4">
                <dt className="font-mono text-xs text-[#111318]">style</dt>
                <dd className="text-xs text-neutral-600 text-right">
                  natural · detailed · concise
                </dd>
              </div>
              <div className="flex items-start justify-between gap-4">
                <dt className="font-mono text-xs text-[#111318]">engine</dt>
                <dd className="text-xs text-neutral-600 text-right">
                  cloud (mặc định) · custom
                </dd>
              </div>
              <div className="flex items-start justify-between gap-4">
                <dt className="font-mono text-xs text-[#111318]">customEndpoint</dt>
                <dd className="text-xs text-neutral-600 text-right">
                  URL Hugging Face Space / FastAPI
                </dd>
              </div>
            </dl>
          </div>

          <div className="border-t border-neutral-100 pt-4 space-y-3">
            <button
              type="button"
              onClick={handleRunLiveApiTest}
              disabled={isTesting}
              className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 text-sm font-medium text-white bg-[#1D4ED8] hover:bg-[#1E40AF] disabled:bg-neutral-300 rounded-xl transition-colors cursor-pointer"
            >
              <Play className="w-4 h-4" aria-hidden="true" />
              <span>
                {isTesting
                  ? 'Đang gửi yêu cầu tới /api/caption...'
                  : 'Gửi thử yêu cầu trực tiếp (Ảnh Cà phê Hà Nội)'}
              </span>
            </button>
            {testError ? (
              <p role="alert" className="text-xs text-red-600">
                {testError}
              </p>
            ) : null}
          </div>
        </div>

        <div className="lg:col-span-7 bg-white border border-neutral-200 rounded-2xl p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div
              role="group"
              aria-label="Chọn ngôn ngữ lập trình mẫu"
              className="inline-flex items-center gap-1 p-1 bg-neutral-100 rounded-lg"
            >
              {(['curl', 'python', 'javascript'] as CodeLang[]).map((item) => (
                <button
                  key={item}
                  type="button"
                  onClick={() => setLang(item)}
                  aria-pressed={lang === item}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer ${
                    lang === item
                      ? 'bg-white text-[#111318] shadow-xs'
                      : 'text-neutral-600 hover:text-[#111318]'
                  }`}
                >
                  {item === 'curl' ? 'cURL' : item === 'python' ? 'Python' : 'JavaScript'}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-2">
              <label htmlFor="api-style-select" className="text-xs text-neutral-500">
                Phong cách:
              </label>
              <select
                id="api-style-select"
                value={style}
                onChange={(e) => setStyle(e.target.value as CaptionStyle)}
                className="text-xs bg-neutral-50 border border-neutral-200 rounded-lg px-2.5 py-1.5 text-[#111318]"
              >
                <option value="natural">natural</option>
                <option value="detailed">detailed</option>
                <option value="concise">concise</option>
              </select>
              <button
                type="button"
                onClick={handleCopySnippet}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-neutral-700 bg-neutral-100 hover:bg-neutral-200 rounded-lg transition-colors whitespace-nowrap cursor-pointer"
              >
                {copiedSnippet ? (
                  <>
                    <Check className="w-3.5 h-3.5 text-emerald-600" aria-hidden="true" />
                    <span>Đã chép</span>
                  </>
                ) : (
                  <>
                    <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Sao chép</span>
                  </>
                )}
              </button>
            </div>
          </div>

          <pre className="p-4 rounded-xl bg-[#111318] text-neutral-100 text-xs font-mono leading-relaxed overflow-x-auto">
            <code>{snippet}</code>
          </pre>

          {liveResponse ? (
            <div className="space-y-2 pt-2">
              <p className="text-xs font-medium text-neutral-600">
                Phản hồi JSON trực tiếp từ máy chủ:
              </p>
              <pre
                data-testid="live-api-response"
                className="p-4 rounded-xl bg-neutral-50 border border-neutral-200 text-[#111318] text-xs font-mono leading-relaxed overflow-x-auto max-h-72"
              >
                <code>{liveResponse}</code>
              </pre>
            </div>
          ) : null}
        </div>
      </section>
    </div>
  );
}
