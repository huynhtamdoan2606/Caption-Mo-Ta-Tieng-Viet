import { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  Camera,
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  Download,
  Image as ImageIcon,
  Maximize2,
  RefreshCw,
  Trash2,
  Upload,
  Volume2,
  VolumeX,
} from 'lucide-react';
import type {
  CaptionResult,
  CaptionStyle,
  SampleImage,
  SelectedImage,
} from '../types/caption';
import { SAMPLE_IMAGES } from '../data/samples';
import {
  STYLE_LABELS,
  copyTextToClipboard,
  extractEndpointHostLabel,
  formatDuration,
  formatFileSize,
  selectVietnameseSpeechVoice,
  validateCustomEndpointUrl,
} from '../utils/captionUtils';

interface CaptionStudioProps {
  selectedImage: SelectedImage | null;
  style: CaptionStyle;
  customEndpoint: string;
  isGenerating: boolean;
  result: CaptionResult | null;
  error: string | null;
  autoReadEnabled: boolean;
  latestGeneratedAt: string | null;
  onSelectFile: (file: File) => void;
  onSelectSample: (sample: SampleImage) => void;
  onClearImage: () => void;
  onChangeStyle: (style: CaptionStyle) => void;
  onChangeCustomEndpoint: (url: string) => void;
  onGenerate: () => void;
  onOpenLightbox: () => void;
  fileInputRef: React.RefObject<HTMLInputElement | null>;
  cameraInputRef: React.RefObject<HTMLInputElement | null>;
  speechCommandRef: React.MutableRefObject<{ toggle: () => void; stop: () => void } | null>;
}

const STYLES: CaptionStyle[] = ['natural', 'detailed', 'concise'];

export function CaptionStudio({
  selectedImage,
  style,
  customEndpoint,
  isGenerating,
  result,
  error,
  autoReadEnabled,
  latestGeneratedAt,
  onSelectFile,
  onSelectSample,
  onClearImage,
  onChangeStyle,
  onChangeCustomEndpoint,
  onGenerate,
  onOpenLightbox,
  fileInputRef,
  cameraInputRef,
  speechCommandRef,
}: CaptionStudioProps) {
  const [isDragging, setIsDragging] = useState(false);
  const [copied, setCopied] = useState(false);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [isLoadingSpeech, setIsLoadingSpeech] = useState(false);
  const [speechNotice, setSpeechNotice] = useState<string | null>(null);
  const [showEnginePanel, setShowEnginePanel] = useState(false);
  const [isCheckingEndpoint, setIsCheckingEndpoint] = useState(false);
  const [endpointStatus, setEndpointStatus] = useState<{
    kind: 'ready' | 'loading' | 'error';
    message: string;
  } | null>(null);
  const [brokenThumbs, setBrokenThumbs] = useState<Record<string, boolean>>({});
  const [mainImageBroken, setMainImageBroken] = useState(false);
  const copyTimerRef = useRef<number | null>(null);
  const checkRequestIdRef = useRef(0);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const audioCacheRef = useRef<{ text: string; url: string } | null>(null);
  const speechAbortRef = useRef<AbortController | null>(null);
  const lastAutoReadStampRef = useRef<string | null>(null);

  useEffect(() => {
    setEndpointStatus(null);
  }, [customEndpoint]);

  const handleCheckCustomEndpoint = async () => {
    const reqId = ++checkRequestIdRef.current;
    setIsCheckingEndpoint(true);
    setEndpointStatus(null);
    try {
      const res = await fetch('/api/check-custom-endpoint', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ customEndpoint }),
      });
      if (reqId !== checkRequestIdRef.current) return;
      const data = await res.json().catch(() => ({}));
      if (!res.ok || !data.ok) {
        setEndpointStatus({
          kind: 'error',
          message:
            typeof data.error === 'string'
              ? data.error
              : `Không kết nối được tới máy chủ (HTTP ${res.status}).`,
        });
        return;
      }
      if (data.predictUrl && data.predictUrl !== customEndpoint.trim()) {
        onChangeCustomEndpoint(data.predictUrl);
      }
      if (data.status === 'loading') {
        setEndpointStatus({
          kind: 'loading',
          message:
            'Đã kết nối thành công · Mô hình đang nạp trọng số vào RAM trên Hugging Face Spaces (đợi 1–2 phút rồi kiểm tra lại).',
        });
      } else if (data.status === 'error') {
        setEndpointStatus({
          kind: 'error',
          message: `Space đã phản hồi nhưng báo lỗi nạp mô hình: ${data.errorDetail || 'Kiểm tra log trên Hugging Face Spaces.'}`,
        });
      } else {
        setEndpointStatus({
          kind: 'ready',
          message: `Kết nối thành công · Mô hình đã sẵn sàng${data.device ? ` (${data.device})` : ''}.`,
        });
      }
    } catch {
      if (reqId !== checkRequestIdRef.current) return;
      setEndpointStatus({
        kind: 'error',
        message: 'Không thể gửi yêu cầu kiểm tra kết nối lúc này.',
      });
    } finally {
      if (reqId === checkRequestIdRef.current) {
        setIsCheckingEndpoint(false);
      }
    }
  };

  useEffect(() => {
    if (
      showEnginePanel &&
      !endpointStatus &&
      !isCheckingEndpoint &&
      validateCustomEndpointUrl(customEndpoint).valid
    ) {
      void handleCheckCustomEndpoint();
    }
    // Only auto-check when the user opens the panel for an already-configured checkpoint endpoint
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [showEnginePanel]);

  useEffect(() => {
    setMainImageBroken(false);
  }, [selectedImage?.id, selectedImage?.src]);

  // Clipboard paste support (Ctrl+V) for quick image upload
  useEffect(() => {
    const handlePaste = (event: ClipboardEvent) => {
      const items = event.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.type.startsWith('image/')) {
          const file = item.getAsFile();
          if (file) {
            event.preventDefault();
            onSelectFile(file);
            break;
          }
        }
      }
    };
    window.addEventListener('paste', handlePaste);
    return () => window.removeEventListener('paste', handlePaste);
  }, [onSelectFile]);

  const stopActiveSpeech = () => {
    if (speechAbortRef.current) {
      speechAbortRef.current.abort();
      speechAbortRef.current = null;
    }
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.currentTime = 0;
      audioRef.current = null;
    }
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
    setIsLoadingSpeech(false);
    setIsSpeaking(false);
  };

  // Cleanup audio and speech synthesis on unmount or caption change
  useEffect(() => {
    return () => {
      stopActiveSpeech();
      if (audioCacheRef.current) {
        URL.revokeObjectURL(audioCacheRef.current.url);
        audioCacheRef.current = null;
      }
      if (copyTimerRef.current) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    stopActiveSpeech();
    setSpeechNotice(null);
    if (audioCacheRef.current && audioCacheRef.current.text !== result?.caption) {
      URL.revokeObjectURL(audioCacheRef.current.url);
      audioCacheRef.current = null;
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [result?.caption]);

  const handleCopyCaption = async () => {
    if (!result?.caption) return;
    const ok = await copyTextToClipboard(result.caption);
    if (ok) {
      setCopied(true);
      if (copyTimerRef.current) window.clearTimeout(copyTimerRef.current);
      copyTimerRef.current = window.setTimeout(() => setCopied(false), 2000);
    }
  };

  const speakWithVietnameseBrowserVoice = (text: string): boolean => {
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) {
      return false;
    }
    const viVoice = selectVietnameseSpeechVoice(window.speechSynthesis.getVoices());
    if (!viVoice) {
      return false;
    }
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.voice = viVoice;
    utterance.lang = viVoice.lang || 'vi-VN';
    utterance.rate = 0.96;
    utterance.onend = () => setIsSpeaking(false);
    utterance.onerror = () => setIsSpeaking(false);
    setIsSpeaking(true);
    window.speechSynthesis.speak(utterance);
    return true;
  };

  const handleToggleSpeech = async () => {
    if (!result?.caption || typeof window === 'undefined') {
      return;
    }
    if (isSpeaking || isLoadingSpeech) {
      stopActiveSpeech();
      return;
    }

    const captionText = result.caption;
    setSpeechNotice(null);

    try {
      let audioUrl =
        audioCacheRef.current && audioCacheRef.current.text === captionText
          ? audioCacheRef.current.url
          : '';

      if (!audioUrl) {
        setIsLoadingSpeech(true);
        const controller = new AbortController();
        speechAbortRef.current = controller;

        const res = await fetch('/api/tts', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text: captionText }),
          signal: controller.signal,
        });

        if (!res.ok) {
          throw new Error(`HTTP ${res.status}`);
        }
        const blob = await res.blob();
        if (blob.size === 0) {
          throw new Error('Empty audio');
        }
        if (audioCacheRef.current) {
          URL.revokeObjectURL(audioCacheRef.current.url);
        }
        audioUrl = URL.createObjectURL(blob);
        audioCacheRef.current = { text: captionText, url: audioUrl };
        speechAbortRef.current = null;
        setIsLoadingSpeech(false);
      }

      const audio = new Audio(audioUrl);
      audioRef.current = audio;
      audio.onended = () => {
        if (audioRef.current === audio) {
          audioRef.current = null;
        }
        setIsSpeaking(false);
      };
      audio.onerror = () => {
        if (audioRef.current === audio) {
          audioRef.current = null;
        }
        setIsSpeaking(false);
      };
      setIsSpeaking(true);
      await audio.play();
    } catch (err) {
      setIsLoadingSpeech(false);
      speechAbortRef.current = null;
      if (err instanceof Error && err.name === 'AbortError') {
        return;
      }
      // Only fall back to browser speech synthesis if an actual Vietnamese voice is installed
      if (!speakWithVietnameseBrowserVoice(captionText)) {
        setSpeechNotice(
          'Không tải được giọng đọc tiếng Việt lúc này và thiết bị chưa cài giọng tiếng Việt. Vui lòng thử lại.'
        );
      }
    }
  };

  // Expose toggle/stop handlers to global keyboard shortcuts (Alt+R / Escape)
  useEffect(() => {
    speechCommandRef.current = {
      toggle: () => {
        void handleToggleSpeech();
      },
      stop: () => {
        stopActiveSpeech();
      },
    };
    return () => {
      speechCommandRef.current = null;
    };
  });

  // Automatically read freshly generated Vietnamese captions when Auto-Read mode is enabled
  useEffect(() => {
    if (
      autoReadEnabled &&
      result?.caption &&
      latestGeneratedAt &&
      result.createdAt === latestGeneratedAt &&
      lastAutoReadStampRef.current !== latestGeneratedAt
    ) {
      lastAutoReadStampRef.current = latestGeneratedAt;
      void handleToggleSpeech();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [autoReadEnabled, latestGeneratedAt, result?.createdAt]);

  const handleExportJson = () => {
    if (!result || !selectedImage) return;
    const payload = {
      image: selectedImage.name,
      ...result,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: 'application/json;charset=utf-8',
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `${selectedImage.name.replace(/\.[^.]+$/, '')}_caption.json`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const handleDrop = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);
    const file = event.dataTransfer.files?.[0];
    if (file) {
      onSelectFile(file);
    }
  };

  return (
    <div className="space-y-7">
      {/* Editorial Header */}
      <section className="max-w-3xl space-y-2">
        <p className="text-xs font-medium text-[#1D4ED8] tracking-wide">
          Thị giác máy tính · Xử lý ngôn ngữ tự nhiên tiếng Việt
        </p>
        <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-[#111318] leading-[1.18]">
          Sinh mô tả ảnh tiếng Việt tự nhiên từ khung hình
        </h1>
        <p className="text-sm sm:text-[15px] text-neutral-600 leading-relaxed max-w-2xl">
          Tải ảnh từ thiết bị hoặc chọn ảnh mẫu để phân tích chủ thể, hành động và bối cảnh thành câu mô tả tiếng Việt mạch lạc bằng mô hình học sâu đa phương thức CLIP + Qwen2.5-1.5B.
        </p>
      </section>

      {/* Main 12-Column Split Studio */}
      <section
        aria-label="Không gian tải ảnh và sinh mô tả"
        className="grid grid-cols-1 lg:grid-cols-12 gap-6 lg:gap-8 items-stretch"
      >
        {/* Left Column (7 cols): Photography Canvas & Sample Selector */}
        <div className="lg:col-span-7 flex flex-col gap-5">
          <div className="bg-white border border-neutral-200 rounded-2xl p-5 flex-1 flex flex-col justify-between gap-4">
            {!selectedImage ? (
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setIsDragging(true);
                }}
                onDragLeave={() => setIsDragging(false)}
                onDrop={handleDrop}
                className={`flex-1 min-h-[290px] sm:min-h-[320px] rounded-xl border border-dashed transition-colors flex flex-col items-center justify-center text-center px-6 py-8 ${
                  isDragging
                    ? 'border-[#1D4ED8] bg-[#1D4ED8]/[0.04]'
                    : 'border-neutral-300 bg-[#FAFAFA]'
                }`}
              >
                <div className="w-12 h-12 rounded-xl bg-white border border-neutral-200 flex items-center justify-center mb-4 text-neutral-700">
                  <Upload className="w-5 h-5" aria-hidden="true" />
                </div>
                <h2 className="text-lg font-semibold text-[#111318]">
                  Kéo thả ảnh vào đây hoặc chọn từ máy tính
                </h2>
                <p className="text-sm text-neutral-500 mt-1.5 max-w-md">
                  Hỗ trợ định dạng JPG, PNG, WEBP, GIF tối đa 10 MB. Bạn cũng có thể dán trực tiếp ảnh từ bộ nhớ tạm bằng tổ hợp Ctrl + V.
                </p>
                <div className="mt-6 flex flex-wrap items-center justify-center gap-3">
                  <button
                    type="button"
                    onClick={() => fileInputRef.current?.click()}
                    className="inline-flex items-center gap-2 px-5 py-2.5 text-sm font-medium text-white bg-[#1D4ED8] hover:bg-[#1E40AF] rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    <Upload className="w-4 h-4" aria-hidden="true" />
                    <span>Chọn tệp ảnh</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => cameraInputRef.current?.click()}
                    className="inline-flex items-center gap-2 px-4 py-2.5 text-sm font-medium text-neutral-700 bg-white border border-neutral-200 hover:bg-neutral-50 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    <Camera className="w-4 h-4" aria-hidden="true" />
                    <span>Chụp ảnh</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => onSelectSample(SAMPLE_IMAGES[0])}
                    className="inline-flex items-center gap-2 px-4 py-2.5 text-sm font-medium text-neutral-700 bg-white border border-neutral-200 hover:bg-neutral-50 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    <ImageIcon className="w-4 h-4" aria-hidden="true" />
                    <span>Dùng ảnh mẫu</span>
                  </button>
                </div>
              </div>
            ) : (
              <div className="flex flex-col gap-4 flex-1">
                <div className="relative rounded-xl overflow-hidden bg-[#111318] aspect-[4/3] w-full flex items-center justify-center">
                  {mainImageBroken ? (
                    <div className="w-full h-full flex flex-col items-center justify-center gap-2 text-neutral-300 p-6">
                      <ImageIcon className="w-8 h-8" aria-hidden="true" />
                      <p className="text-sm">{selectedImage.name}</p>
                    </div>
                  ) : (
                    <img
                      src={selectedImage.src}
                      alt={selectedImage.name}
                      referrerPolicy="no-referrer"
                      onError={() => setMainImageBroken(true)}
                      className="w-full h-full object-contain"
                    />
                  )}
                  <div className="absolute top-3 right-3 flex items-center gap-2">
                    <button
                      type="button"
                      onClick={onOpenLightbox}
                      aria-label="Phóng to ảnh đang chọn"
                      className="inline-flex items-center justify-center w-9 h-9 rounded-lg bg-black/65 hover:bg-black/80 text-white transition-colors cursor-pointer"
                    >
                      <Maximize2 className="w-4 h-4" aria-hidden="true" />
                    </button>
                    <button
                      type="button"
                      onClick={onClearImage}
                      aria-label="Xóa ảnh đang chọn"
                      className="inline-flex items-center justify-center w-9 h-9 rounded-lg bg-black/65 hover:bg-red-600 text-white transition-colors cursor-pointer"
                    >
                      <Trash2 className="w-4 h-4" aria-hidden="true" />
                    </button>
                  </div>
                </div>

                {/* Unboxed file metadata strip */}
                <div className="flex flex-wrap items-center justify-between gap-3 pt-1 text-xs text-neutral-500">
                  <div className="flex flex-wrap items-center gap-2 min-w-0">
                    <span className="font-medium text-neutral-800 truncate max-w-[220px]">
                      {selectedImage.name}
                    </span>
                    {selectedImage.width && selectedImage.height ? (
                      <>
                        <span aria-hidden="true">·</span>
                        <span className="font-mono tabular-nums">
                          {selectedImage.width} × {selectedImage.height}px
                        </span>
                      </>
                    ) : null}
                    {selectedImage.sizeBytes > 0 ? (
                      <>
                        <span aria-hidden="true">·</span>
                        <span className="font-mono tabular-nums">
                          {formatFileSize(selectedImage.sizeBytes)}
                        </span>
                      </>
                    ) : null}
                    {selectedImage.sampleLocation ? (
                      <>
                        <span aria-hidden="true">·</span>
                        <span>{selectedImage.sampleLocation}</span>
                      </>
                    ) : null}
                  </div>
                  <div className="flex items-center gap-3 shrink-0">
                    <button
                      type="button"
                      onClick={() => cameraInputRef.current?.click()}
                      className="text-xs font-medium text-neutral-700 hover:text-[#111318] hover:underline whitespace-nowrap cursor-pointer"
                    >
                      Chụp ảnh
                    </button>
                    <button
                      type="button"
                      onClick={() => fileInputRef.current?.click()}
                      className="text-xs font-medium text-[#1D4ED8] hover:underline whitespace-nowrap cursor-pointer"
                    >
                      Đổi ảnh khác
                    </button>
                  </div>
                </div>
              </div>
            )}

            {/* Curated Vietnamese sample photos strip */}
            <div className="pt-5 border-t border-neutral-100">
              <div className="flex items-center justify-between gap-2 mb-3">
                <p className="text-xs font-medium text-neutral-600">
                  Hoặc chọn nhanh ảnh mẫu để kiểm thử
                </p>
                <span className="text-xs text-neutral-400 tabular-nums">4 ảnh mẫu</span>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                {SAMPLE_IMAGES.map((sample) => {
                  const isActive = selectedImage?.id === sample.id;
                  return (
                    <button
                      key={sample.id}
                      type="button"
                      onClick={() => onSelectSample(sample)}
                      aria-pressed={isActive}
                      className={`group text-left rounded-xl overflow-hidden border transition-all cursor-pointer ${
                        isActive
                          ? 'border-[#1D4ED8] ring-2 ring-[#1D4ED8]/20'
                          : 'border-neutral-200 hover:border-neutral-400'
                      }`}
                    >
                      <div className="aspect-[4/3] bg-neutral-100 overflow-hidden">
                        {brokenThumbs[sample.id] ? (
                          <div className="w-full h-full flex items-center justify-center text-neutral-400 text-xs">
                            {sample.title}
                          </div>
                        ) : (
                          <img
                            src={sample.src}
                            alt={sample.alt}
                            referrerPolicy="no-referrer"
                            onError={() =>
                              setBrokenThumbs((prev) => ({ ...prev, [sample.id]: true }))
                            }
                            className="w-full h-full object-cover group-hover:scale-[1.03] transition-transform duration-200"
                          />
                        )}
                      </div>
                      <div className="px-2.5 py-2 bg-white">
                        <p className="text-xs font-medium text-[#111318] truncate">
                          {sample.title}
                        </p>
                        <p className="text-[11px] text-neutral-500 truncate">
                          {sample.location}
                        </p>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        </div>

        {/* Right Column (5 cols): Controls & Vietnamese Caption Output */}
        <div className="lg:col-span-5 flex flex-col">
          <div className="bg-white border border-neutral-200 rounded-2xl p-5 sm:p-6 flex-1 flex flex-col justify-between gap-6">
            <div className="space-y-6">
              {/* Style selector (interactive segmented control) */}
              <div className="space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm font-semibold text-[#111318]">
                    Phong cách mô tả
                  </span>
                  <span className="text-xs text-neutral-500">Tiếng Việt</span>
                </div>
                <div
                  role="group"
                  aria-label="Chọn phong cách mô tả ảnh"
                  className="grid grid-cols-3 gap-1 p-1 bg-neutral-100 rounded-xl"
                >
                  {STYLES.map((item) => {
                    const active = style === item;
                    return (
                      <button
                        key={item}
                        type="button"
                        onClick={() => onChangeStyle(item)}
                        aria-pressed={active}
                        className={`py-2 px-3 text-xs sm:text-sm font-medium rounded-lg transition-colors whitespace-nowrap cursor-pointer ${
                          active
                            ? 'bg-white text-[#111318] shadow-xs'
                            : 'text-neutral-600 hover:text-[#111318]'
                        }`}
                      >
                        {STYLE_LABELS[item].label}
                      </button>
                    );
                  })}
                </div>
                <p className="text-xs text-neutral-500 leading-relaxed">
                  {STYLE_LABELS[style].description}
                </p>
              </div>

              {/* Primary Generation CTA */}
              <button
                type="button"
                onClick={onGenerate}
                disabled={!selectedImage || isGenerating}
                className="w-full inline-flex items-center justify-center gap-2 py-3 px-5 text-sm font-semibold text-white bg-[#1D4ED8] hover:bg-[#1E40AF] disabled:bg-neutral-300 disabled:text-neutral-500 disabled:cursor-not-allowed rounded-xl transition-colors cursor-pointer"
              >
                <RefreshCw
                  className={`w-4 h-4 ${isGenerating ? 'animate-spin' : ''}`}
                  aria-hidden="true"
                />
                <span>
                  {isGenerating
                    ? 'Đang phân tích hình ảnh...'
                    : result
                      ? 'Sinh lại mô tả ảnh'
                      : 'Sinh mô tả ảnh'}
                </span>
              </button>

              {/* Validation or API Error Alert (explicit icon + text, never hue-only) */}
              {error ? (
                <div
                  role="alert"
                  className="rounded-xl border border-red-200 bg-red-50 px-4 py-3 flex items-start gap-3 text-sm text-red-800"
                >
                  <AlertCircle className="w-4 h-4 mt-0.5 shrink-0 text-red-600" aria-hidden="true" />
                  <p className="leading-relaxed">{error}</p>
                </div>
              ) : null}

              {/* Result / Loading / Empty State */}
              <div className="pt-5 border-t border-neutral-100 space-y-5">
                <div className="flex items-center justify-between gap-2">
                  <h2 className="text-sm font-semibold text-[#111318]">
                    Kết quả mô tả tiếng Việt
                  </h2>
                  {result ? (
                    <div className="flex items-center gap-1">
                      <button
                        type="button"
                        onClick={handleToggleSpeech}
                        aria-label={
                          isSpeaking || isLoadingSpeech
                            ? 'Dừng đọc mô tả'
                            : 'Nghe đọc mô tả tiếng Việt'
                        }
                        className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-neutral-600 hover:text-[#111318] hover:bg-neutral-100 rounded-lg transition-colors whitespace-nowrap cursor-pointer"
                      >
                        {isLoadingSpeech ? (
                          <>
                            <RefreshCw className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />
                            <span>Đang tải...</span>
                          </>
                        ) : isSpeaking ? (
                          <>
                            <VolumeX className="w-3.5 h-3.5" aria-hidden="true" />
                            <span>Dừng</span>
                          </>
                        ) : (
                          <>
                            <Volume2 className="w-3.5 h-3.5" aria-hidden="true" />
                            <span>Nghe</span>
                          </>
                        )}
                      </button>
                      <button
                        type="button"
                        onClick={handleCopyCaption}
                        aria-label="Sao chép câu mô tả"
                        className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-neutral-600 hover:text-[#111318] hover:bg-neutral-100 rounded-lg transition-colors whitespace-nowrap cursor-pointer"
                      >
                        {copied ? (
                          <>
                            <Check className="w-3.5 h-3.5 text-emerald-600" aria-hidden="true" />
                            <span className="text-emerald-700">Đã sao chép</span>
                          </>
                        ) : (
                          <>
                            <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                            <span>Sao chép</span>
                          </>
                        )}
                      </button>
                      <button
                        type="button"
                        onClick={handleExportJson}
                        aria-label="Tải kết quả dưới dạng JSON"
                        className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-neutral-600 hover:text-[#111318] hover:bg-neutral-100 rounded-lg transition-colors whitespace-nowrap cursor-pointer"
                      >
                        <Download className="w-3.5 h-3.5" aria-hidden="true" />
                        <span>JSON</span>
                      </button>
                    </div>
                  ) : null}
                </div>

                {isGenerating ? (
                  <div
                    aria-live="polite"
                    aria-busy="true"
                    className="space-y-4 animate-pulse"
                  >
                    <div className="space-y-2.5">
                      <div className="h-5 bg-neutral-200 rounded w-full" />
                      <div className="h-5 bg-neutral-200 rounded w-11/12" />
                      <div className="h-5 bg-neutral-200 rounded w-3/4" />
                    </div>
                    <div className="pt-4 border-t border-neutral-100 space-y-3">
                      <div className="h-3.5 bg-neutral-100 rounded w-2/3" />
                      <div className="h-3.5 bg-neutral-100 rounded w-1/2" />
                      <div className="h-3.5 bg-neutral-100 rounded w-3/5" />
                    </div>
                  </div>
                ) : result ? (
                  <div
                    className="space-y-5"
                    data-testid="caption-result"
                    aria-live="polite"
                  >
                    {speechNotice ? (
                      <p role="status" className="text-xs text-amber-700 leading-relaxed">
                        {speechNotice}
                      </p>
                    ) : null}
                    <p className="text-base sm:text-[17px] leading-[1.7] text-[#111318] font-medium">
                      {result.caption}
                    </p>

                    {/* Structured Visual Breakdown — unboxed key-value typography */}
                    <dl className="pt-4 border-t border-neutral-100 space-y-2.5 text-sm">
                      <div className="grid grid-cols-12 gap-2">
                        <dt className="col-span-4 text-neutral-500">Chủ thể chính</dt>
                        <dd className="col-span-8 text-[#111318]">{result.analysis.subject}</dd>
                      </div>
                      <div className="grid grid-cols-12 gap-2">
                        <dt className="col-span-4 text-neutral-500">Hành động</dt>
                        <dd className="col-span-8 text-[#111318]">{result.analysis.action}</dd>
                      </div>
                      <div className="grid grid-cols-12 gap-2">
                        <dt className="col-span-4 text-neutral-500">Bối cảnh</dt>
                        <dd className="col-span-8 text-[#111318]">{result.analysis.setting}</dd>
                      </div>
                      {result.analysis.keywords.length > 0 ? (
                        <div className="grid grid-cols-12 gap-2">
                          <dt className="col-span-4 text-neutral-500">Từ khóa</dt>
                          <dd className="col-span-8 text-neutral-700">
                            {result.analysis.keywords.join(' · ')}
                          </dd>
                        </div>
                      ) : null}
                    </dl>

                    {/* Quiet unboxed execution metadata */}
                    <div className="pt-3 border-t border-neutral-100 flex flex-wrap items-center gap-2 text-xs text-neutral-500 tabular-nums">
                      <span>{result.modelLabel}</span>
                      <span aria-hidden="true">·</span>
                      <span>{STYLE_LABELS[result.style].label}</span>
                      <span aria-hidden="true">·</span>
                      <span>{formatDuration(result.processingMs)}</span>
                    </div>
                  </div>
                ) : (
                  <div className="py-6 text-sm text-neutral-500 leading-relaxed">
                    {selectedImage
                      ? 'Ảnh đã sẵn sàng. Chọn phong cách mong muốn và nhấn "Sinh mô tả ảnh" để nhận câu mô tả tiếng Việt tự nhiên.'
                      : 'Chưa có ảnh được chọn. Hãy tải ảnh lên từ thiết bị hoặc chọn một trong 4 ảnh mẫu ở bên trái để bắt đầu.'}
                  </div>
                )}
              </div>
            </div>

            {/* Collapsible Checkpoint API Endpoint Panel */}
            <div className="pt-4 border-t border-neutral-100">
              <button
                type="button"
                aria-expanded={showEnginePanel}
                onClick={() => setShowEnginePanel((prev) => !prev)}
                className="w-full flex items-center justify-between text-xs font-medium text-neutral-600 hover:text-[#111318] py-1 cursor-pointer"
              >
                <span className="truncate pr-2 text-left">
                  Nguồn suy luận:{' '}
                  <strong className="font-semibold text-[#111318]">
                    {extractEndpointHostLabel(customEndpoint)
                      ? `Checkpoint API (${extractEndpointHostLabel(customEndpoint)})`
                      : 'Checkpoint API (CLIP + Qwen2.5)'}
                  </strong>
                </span>
                {showEnginePanel ? (
                  <ChevronUp className="w-4 h-4 shrink-0" aria-hidden="true" />
                ) : (
                  <ChevronDown className="w-4 h-4 shrink-0" aria-hidden="true" />
                )}
              </button>

              {showEnginePanel ? (
                <div className="mt-3 space-y-2.5 pt-3 border-t border-neutral-100">
                  <label
                    htmlFor="custom-endpoint-input"
                    className="block text-xs font-medium text-neutral-700"
                  >
                    URL Checkpoint API (Hugging Face Space hoặc FastAPI)
                  </label>
                  <div className="flex flex-col sm:flex-row gap-2">
                    <input
                      id="custom-endpoint-input"
                      type="url"
                      value={customEndpoint}
                      onChange={(e) => onChangeCustomEndpoint(e.target.value)}
                      placeholder="https://htd2606-vietcaption-api.hf.space"
                      className="flex-1 min-w-0 px-3 py-2 text-xs font-mono bg-[#FAFAFA] border border-neutral-300 rounded-lg text-[#111318] placeholder:text-neutral-400"
                    />
                    <button
                      type="button"
                      onClick={handleCheckCustomEndpoint}
                      disabled={isCheckingEndpoint}
                      className="px-3 py-2 text-xs font-medium text-[#111318] bg-white border border-neutral-300 hover:bg-neutral-50 disabled:opacity-60 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                    >
                      {isCheckingEndpoint ? 'Đang kiểm tra...' : 'Kiểm tra kết nối'}
                    </button>
                  </div>

                  {endpointStatus ? (
                    <p
                      role="status"
                      className={`text-xs leading-relaxed ${
                        endpointStatus.kind === 'ready'
                          ? 'text-emerald-700'
                          : endpointStatus.kind === 'loading'
                            ? 'text-amber-700'
                            : 'text-red-700'
                      }`}
                    >
                      {endpointStatus.message}
                    </p>
                  ) : null}

                  <p className="text-[11px] text-neutral-500 leading-relaxed">
                    Kết nối trực tiếp tới mô hình CLIP ViT-L/14-336 + MLP Projector + Qwen2.5-1.5B LoRA đã huấn luyện.
                  </p>
                </div>
              ) : null}
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
