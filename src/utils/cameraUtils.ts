export type CameraFacingMode = 'environment' | 'user';

export function buildCameraConstraints(facingMode: CameraFacingMode): MediaStreamConstraints {
  return {
    audio: false,
    video: {
      facingMode: { ideal: facingMode },
      width: { ideal: 1280 },
      height: { ideal: 720 },
    },
  };
}

export function shouldRetryWithBasicVideoConstraints(error: unknown): boolean {
  if (!error || typeof error !== 'object') return false;
  const name = 'name' in error ? String((error as { name?: unknown }).name || '') : '';
  return name === 'OverconstrainedError' || name === 'ConstraintNotSatisfiedError';
}

export function mapCameraErrorMessage(error: unknown, isSecureContext = true): string {
  if (!isSecureContext) {
    return 'Trình duyệt chỉ cho phép mở camera trên kết nối bảo mật HTTPS. Bạn vẫn có thể chọn ảnh từ thiết bị.';
  }

  const name =
    error && typeof error === 'object' && 'name' in error
      ? String((error as { name?: unknown }).name || '')
      : '';

  switch (name) {
    case 'NotAllowedError':
    case 'PermissionDeniedError':
    case 'SecurityError':
      return 'Trình duyệt đang chặn quyền truy cập camera. Hãy bấm biểu tượng ổ khóa trên thanh địa chỉ để cho phép Camera rồi thử lại.';
    case 'NotFoundError':
    case 'DevicesNotFoundError':
      return 'Không tìm thấy camera trên thiết bị này. Hãy kiểm tra webcam hoặc dùng nút chọn ảnh từ thiết bị.';
    case 'NotReadableError':
    case 'TrackStartError':
    case 'AbortError':
      return 'Camera đang được ứng dụng khác sử dụng (như Zoom, Meet hoặc Zalo). Hãy tắt ứng dụng kia rồi bấm Thử lại.';
    case 'OverconstrainedError':
    case 'ConstraintNotSatisfiedError':
      return 'Camera không hỗ trợ độ phân giải hoặc chế độ ống kính vừa chọn. Hãy thử đổi camera hoặc tải lại.';
    default:
      return 'Không thể khởi động camera trực tiếp trên trình duyệt này. Bạn có thể thử lại hoặc mở thư viện/camera hệ thống.';
  }
}

export function createCapturedPhotoFilename(date: Date = new Date()): string {
  const pad = (n: number) => String(n).padStart(2, '0');
  const stamp = [
    date.getFullYear(),
    pad(date.getMonth() + 1),
    pad(date.getDate()),
    '-',
    pad(date.getHours()),
    pad(date.getMinutes()),
    pad(date.getSeconds()),
  ].join('');
  return `chup-anh-${stamp}.jpg`;
}
