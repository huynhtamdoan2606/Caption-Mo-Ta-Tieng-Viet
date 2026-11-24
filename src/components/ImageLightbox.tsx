import { useEffect } from 'react';
import { X } from 'lucide-react';

interface ImageLightboxProps {
  src: string;
  alt: string;
  title: string;
  caption?: string;
  onClose: () => void;
}

export function ImageLightbox({
  src,
  alt,
  title,
  caption,
  onClose,
}: ImageLightboxProps) {
  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [onClose]);

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={`Xem toàn màn hình ảnh ${title}`}
      className="fixed inset-0 z-50 bg-[#0B0D12]/90 backdrop-blur-sm flex items-center justify-center p-4 sm:p-8"
      onClick={onClose}
    >
      <div
        className="relative max-w-5xl w-full max-h-[90vh] flex flex-col items-center"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="w-full flex items-center justify-between gap-4 mb-3 text-white">
          <p className="text-sm font-medium truncate">{title}</p>
          <button
            type="button"
            onClick={onClose}
            aria-label="Đóng xem ảnh toàn màn hình"
            className="inline-flex items-center justify-center w-10 h-10 rounded-lg bg-white/10 hover:bg-white/20 text-white transition-colors cursor-pointer shrink-0"
          >
            <X className="w-5 h-5" aria-hidden="true" />
          </button>
        </div>

        <div className="relative w-full overflow-hidden rounded-xl bg-black flex items-center justify-center">
          <img
            src={src}
            alt={alt}
            referrerPolicy="no-referrer"
            className="max-h-[76vh] w-auto object-contain"
          />
          {caption ? (
            <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/85 via-black/50 to-transparent px-6 pt-12 pb-5">
              <p className="text-sm sm:text-base text-white leading-relaxed max-w-3xl">
                {caption}
              </p>
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
}
