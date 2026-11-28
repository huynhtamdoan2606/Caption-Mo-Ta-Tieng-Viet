import { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  Camera,
  FolderOpen,
  Loader2,
  RefreshCw,
  SwitchCamera,
  X,
} from 'lucide-react';
import {
  type CameraFacingMode,
  buildCameraConstraints,
  createCapturedPhotoFilename,
  mapCameraErrorMessage,
  shouldRetryWithBasicVideoConstraints,
} from '../utils/cameraUtils';

interface CameraCaptureModalProps {
  onCapture: (file: File) => void;
  onClose: () => void;
  onFallbackUpload: () => void;
  onAnnounce?: (message: string) => void;
}

export function CameraCaptureModal({
  onCapture,
  onClose,
  onFallbackUpload,
  onAnnounce,
}: CameraCaptureModalProps) {
  const [facingMode, setFacingMode] = useState<CameraFacingMode>('environment');
  const [isStarting, setIsStarting] = useState(true);
  const [isVideoReady, setIsVideoReady] = useState(false);
  const [isCapturing, setIsCapturing] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [retryCount, setRetryCount] = useState(0);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const shutterBtnRef = useRef<HTMLButtonElement | null>(null);

  const stopStream = useCallback(() => {
    const stream = streamRef.current;
    if (stream) {
      stream.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  }, []);

  useEffect(() => {
    let cancelled = false;

    const startCamera = async () => {
      stopStream();
      setIsStarting(true);
      setIsVideoReady(false);
      setCameraError(null);

      if (
        typeof navigator === 'undefined' ||
        !navigator.mediaDevices ||
        typeof navigator.mediaDevices.getUserMedia !== 'function'
      ) {
        const msg = mapCameraErrorMessage(
          null,
          typeof window !== 'undefined' ? window.isSecureContext : true
        );
        setCameraError(msg);
        setIsStarting(false);
        onAnnounce?.(msg);
        return;
      }

      try {
        let stream: MediaStream;
        try {
          stream = await navigator.mediaDevices.getUserMedia(
            buildCameraConstraints(facingMode)
          );
        } catch (firstErr) {
          if (shouldRetryWithBasicVideoConstraints(firstErr)) {
            stream = await navigator.mediaDevices.getUserMedia({
              video: true,
              audio: false,
            });
          } else {
            throw firstErr;
          }
        }

        if (cancelled) {
          stream.getTracks().forEach((track) => track.stop());
          return;
        }

        streamRef.current = stream;
        const video = videoRef.current;
        if (video) {
          video.srcObject = stream;
          await video.play().catch(() => {
            // Autoplay promise may reject briefly before metadata loads
          });
        }
        setIsStarting(false);
        onAnnounce?.(
          'Camera đã mở sẵn sàng. Nhấn nút Chụp ảnh hoặc phím Space để chụp.'
        );
      } catch (err) {
        if (cancelled) return;
        const msg = mapCameraErrorMessage(
          err,
          typeof window !== 'undefined' ? window.isSecureContext : true
        );
        setCameraError(msg);
        setIsStarting(false);
        onAnnounce?.(msg);
      }
    };

    void startCamera();

    return () => {
      cancelled = true;
      stopStream();
    };
  }, [facingMode, retryCount, stopStream, onAnnounce]);

  const handleCapture = useCallback(() => {
    const video = videoRef.current;
    if (!video || !isVideoReady || isCapturing) return;

    const width = video.videoWidth;
    const height = video.videoHeight;
    if (!width || !height) {
      setCameraError('Khung hình camera chưa sẵn sàng. Vui lòng chờ một giây rồi thử lại.');
      return;
    }

    setIsCapturing(true);
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      setIsCapturing(false);
      setCameraError('Không thể xử lý khung hình từ camera.');
      return;
    }

    ctx.drawImage(video, 0, 0, width, height);
    canvas.toBlob(
      (blob) => {
        setIsCapturing(false);
        if (!blob) {
          setCameraError('Không thể lưu ảnh chụp từ camera. Vui lòng thử lại.');
          return;
        }
        const file = new File([blob], createCapturedPhotoFilename(), {
          type: 'image/jpeg',
        });
        stopStream();
        onCapture(file);
        onClose();
      },
      'image/jpeg',
      0.92
    );
  }, [isCapturing, isVideoReady, onCapture, onClose, stopStream]);

  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        stopStream();
        onClose();
      } else if (
        (event.key === ' ' || event.key === 'Spacebar') &&
        isVideoReady &&
        !cameraError
      ) {
        const tag = (event.target as HTMLElement | null)?.tagName;
        if (tag !== 'BUTTON') {
          event.preventDefault();
          handleCapture();
        }
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [cameraError, handleCapture, isVideoReady, onClose, stopStream]);

  useEffect(() => {
    if (isVideoReady) {
      shutterBtnRef.current?.focus();
    }
  }, [isVideoReady]);

  const handleToggleFacing = () => {
    setFacingMode((prev) => (prev === 'environment' ? 'user' : 'environment'));
  };

  const handleFallbackClick = () => {
    stopStream();
    onClose();
    onFallbackUpload();
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="camera-modal-title"
      className="fixed inset-0 z-50 bg-black/75 backdrop-blur-xs flex items-center justify-center p-4"
      onClick={() => {
        stopStream();
        onClose();
      }}
    >
      <div
        className="w-full max-w-2xl bg-white border border-neutral-200 rounded-2xl overflow-hidden shadow-xl"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="px-5 py-4 border-b border-neutral-200 flex items-center justify-between gap-3">
          <div className="flex items-center gap-2.5 min-w-0">
            <Camera className="w-5 h-5 text-[#1D4ED8] shrink-0" aria-hidden="true" />
            <div className="min-w-0">
              <h2
                id="camera-modal-title"
                className="text-base font-semibold text-[#111318] truncate"
              >
                Chụp ảnh trực tiếp từ camera
              </h2>
              <p className="text-xs text-neutral-500">
                {facingMode === 'environment' ? 'Camera sau (mặc định)' : 'Camera trước'} · Nhấn Space để chụp nhanh
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => {
              stopStream();
              onClose();
            }}
            aria-label="Đóng cửa sổ camera"
            className="inline-flex items-center justify-center w-9 h-9 rounded-lg text-neutral-600 hover:text-[#111318] hover:bg-neutral-100 transition-colors cursor-pointer shrink-0"
          >
            <X className="w-4 h-4" aria-hidden="true" />
          </button>
        </div>

        {/* Live Viewfinder */}
        <div className="relative bg-[#111318] aspect-[4/3] w-full flex items-center justify-center overflow-hidden">
          {!cameraError ? (
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              onLoadedMetadata={() => setIsVideoReady(true)}
              className={`w-full h-full object-cover ${
                facingMode === 'user' ? '-scale-x-100' : ''
              }`}
            />
          ) : null}

          {isStarting && !cameraError ? (
            <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 bg-[#111318] text-white px-6 text-center">
              <Loader2 className="w-7 h-7 animate-spin text-white/90" aria-hidden="true" />
              <p className="text-sm font-medium">Đang kết nối camera...</p>
              <p className="text-xs text-neutral-300 max-w-sm">
                Nếu trình duyệt hiện thông báo xin quyền, hãy chọn Cho phép (Allow).
              </p>
            </div>
          ) : null}

          {cameraError ? (
            <div
              role="alert"
              className="w-full h-full flex flex-col items-center justify-center gap-4 px-6 py-8 text-center bg-[#FAFAFA] text-[#111318]"
            >
              <div className="w-11 h-11 rounded-xl bg-red-50 border border-red-200 flex items-center justify-center text-red-600">
                <AlertCircle className="w-5 h-5" aria-hidden="true" />
              </div>
              <div className="space-y-1.5 max-w-md">
                <p className="text-sm font-semibold text-[#111318]">
                  Không mở được camera trực tiếp
                </p>
                <p className="text-xs sm:text-sm text-neutral-600 leading-relaxed">
                  {cameraError}
                </p>
              </div>
              <div className="flex flex-wrap items-center justify-center gap-2.5 pt-1">
                <button
                  type="button"
                  onClick={() => setRetryCount((c) => c + 1)}
                  className="inline-flex items-center gap-1.5 px-4 py-2 text-xs sm:text-sm font-medium text-white bg-[#1D4ED8] hover:bg-[#1E40AF] rounded-lg transition-colors cursor-pointer"
                >
                  <RefreshCw className="w-4 h-4" aria-hidden="true" />
                  <span>Thử mở lại camera</span>
                </button>
                <button
                  type="button"
                  onClick={handleFallbackClick}
                  className="inline-flex items-center gap-1.5 px-4 py-2 text-xs sm:text-sm font-medium text-neutral-700 bg-white border border-neutral-300 hover:bg-neutral-50 rounded-lg transition-colors cursor-pointer"
                >
                  <FolderOpen className="w-4 h-4" aria-hidden="true" />
                  <span>Chọn ảnh từ thiết bị</span>
                </button>
              </div>
            </div>
          ) : null}
        </div>

        {/* Controls Footer */}
        <div className="px-5 py-4 bg-white border-t border-neutral-200 flex flex-wrap items-center justify-between gap-3">
          <button
            type="button"
            onClick={handleToggleFacing}
            disabled={isStarting || Boolean(cameraError)}
            className="inline-flex items-center gap-2 px-3.5 py-2.5 text-xs sm:text-sm font-medium text-neutral-700 bg-white border border-neutral-200 hover:bg-neutral-50 disabled:opacity-50 disabled:cursor-not-allowed rounded-lg transition-colors cursor-pointer"
          >
            <SwitchCamera className="w-4 h-4" aria-hidden="true" />
            <span>Đổi camera</span>
          </button>

          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={() => {
                stopStream();
                onClose();
              }}
              className="px-4 py-2.5 text-xs sm:text-sm font-medium text-neutral-700 bg-white border border-neutral-200 hover:bg-neutral-50 rounded-lg transition-colors cursor-pointer"
            >
              Hủy
            </button>
            <button
              ref={shutterBtnRef}
              type="button"
              onClick={handleCapture}
              disabled={!isVideoReady || isCapturing || Boolean(cameraError)}
              className="inline-flex items-center gap-2 px-5 py-2.5 text-xs sm:text-sm font-semibold text-white bg-[#1D4ED8] hover:bg-[#1E40AF] disabled:bg-neutral-300 disabled:text-neutral-500 disabled:cursor-not-allowed rounded-lg transition-colors cursor-pointer"
            >
              <Camera className="w-4 h-4" aria-hidden="true" />
              <span>{isCapturing ? 'Đang lưu ảnh...' : 'Chụp ảnh ngay'}</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
