import { useMemo } from 'react';
import {
  CHECKPOINT_ARTIFACTS,
  MODEL_SPECS,
  REAL_TRAINING_LOSS_LOG,
} from '../data/samples';
import { computeMovingAverage } from '../utils/captionUtils';

const PIPELINE_STAGES = [
  {
    index: '01',
    title: 'Tiền xử lý ảnh đầu vào',
    detail: 'Chuẩn hóa hướng EXIF, chuyển hệ màu RGB và đệm vuông theo giá trị trung bình kênh ảnh (image_mean) về lưới 336×336.',
    spec: 'PIL ImageOps · Square Pad · 336×336',
  },
  {
    index: '02',
    title: 'Bộ mã hóa thị giác (Frozen)',
    detail: 'Trích xuất đặc trưng không gian từ tầng ẩn thứ -2 của CLIP ViT-L/14-336, loại bỏ token CLS để giữ nguyên lưới patch thị giác.',
    spec: 'openai/clip-vit-large-patch14-336 · Hidden[-2]',
  },
  {
    index: '03',
    title: 'Cầu nối đa phương thức MLP',
    detail: 'Ánh xạ đặc trưng thị giác từ không gian 1024 chiều sang không gian nhúng ngôn ngữ 1536 chiều của Qwen2.5 bằng mạng 2 tầng GELU.',
    spec: 'Linear(1024→1536) · GELU · Linear(1536→1536)',
  },
  {
    index: '04',
    title: 'Mô hình ngôn ngữ QLoRA',
    detail: 'Ghép chuỗi tiền tố ảnh và câu lệnh tiếng Việt vào Qwen2.5-1.5B lượng tử hóa 4-bit NF4 kết hợp 7 lớp LoRA (r=32, α=64) để giải mã tự hồi quy.',
    spec: 'Qwen2.5-1.5B · 4-bit NF4 · LoRA r=32, α=64',
  },
];

export function ModelArchitectureView() {
  const smoothed = useMemo(
    () => computeMovingAverage(REAL_TRAINING_LOSS_LOG, 6),
    []
  );

  // SVG chart coordinate math
  const width = 760;
  const height = 260;
  const pad = { top: 20, right: 24, bottom: 36, left: 48 };
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;

  const minStep = REAL_TRAINING_LOSS_LOG[0].step;
  const maxStep = REAL_TRAINING_LOSS_LOG[REAL_TRAINING_LOSS_LOG.length - 1].step;
  const minLoss = 0.65;
  const maxLoss = 1.7;

  const xScale = (step: number) =>
    pad.left + ((step - minStep) / (maxStep - minStep)) * innerW;
  const yScale = (loss: number) =>
    pad.top + (1 - (loss - minLoss) / (maxLoss - minLoss)) * innerH;

  const rawPath = REAL_TRAINING_LOSS_LOG.map(
    (p, idx) => `${idx === 0 ? 'M' : 'L'} ${xScale(p.step).toFixed(1)} ${yScale(p.loss).toFixed(1)}`
  ).join(' ');

  const smoothPath = smoothed
    .map(
      (p, idx) =>
        `${idx === 0 ? 'M' : 'L'} ${xScale(p.step).toFixed(1)} ${yScale(p.loss).toFixed(1)}`
    )
    .join(' ');

  const yTicks = [0.8, 1.0, 1.2, 1.4, 1.6];
  const xTicks = [19720, 20000, 20400, 20800, 21140];

  return (
    <div className="space-y-10">
      <div className="max-w-3xl space-y-2">
        <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-[#111318]">
          Kiến trúc mô hình & Nhật ký huấn luyện
        </h1>
        <p className="text-sm sm:text-base text-neutral-600 leading-relaxed">
          Tổng quan kỹ thuật hệ thống thị giác – ngôn ngữ tiếng Việt được huấn luyện phân tán trên 2 GPU Tesla T4 (DDP, độ chính xác bfloat16) từ tập dữ liệu COCO tiếng Việt.
        </p>
      </div>

      {/* Key Quantitative Summary Strip */}
      <section className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white border border-neutral-200 rounded-2xl p-5 space-y-1">
          <p className="text-xs text-neutral-500">Ảnh huấn luyện (Manifest)</p>
          <p className="text-2xl font-bold text-[#111318] font-mono tabular-nums">
            {MODEL_SPECS.trainImages.toLocaleString('vi-VN')}
          </p>
          <p className="text-xs text-neutral-500">COCO 2017 tiếng Việt</p>
        </div>
        <div className="bg-white border border-neutral-200 rounded-2xl p-5 space-y-1">
          <p className="text-xs text-neutral-500">Tham số huấn luyện (MLP + LoRA)</p>
          <p className="text-2xl font-bold text-[#111318] font-mono tabular-nums">
            {(MODEL_SPECS.trainableParams / 1_000_000).toFixed(2)}M
          </p>
          <p className="text-xs text-neutral-500">
            {MODEL_SPECS.trainableParams.toLocaleString('vi-VN')} tham số
          </p>
        </div>
        <div className="bg-white border border-neutral-200 rounded-2xl p-5 space-y-1">
          <p className="text-xs text-neutral-500">Validation Loss (Epoch 2)</p>
          <p className="text-2xl font-bold text-[#1D4ED8] font-mono tabular-nums">
            {MODEL_SPECS.bestValLoss.toFixed(5)}
          </p>
          <p className="text-xs text-neutral-500 tabular-nums">
            Giảm từ {MODEL_SPECS.prevBestValLoss.toFixed(5)}
          </p>
        </div>
        <div className="bg-white border border-neutral-200 rounded-2xl p-5 space-y-1">
          <p className="text-xs text-neutral-500">Checkpoint tốt nhất</p>
          <p className="text-2xl font-bold text-[#111318] font-mono tabular-nums">
            Step 21,144
          </p>
          <p className="text-xs text-neutral-500">2 × Tesla T4 · bfloat16</p>
        </div>
      </section>

      {/* 4-Stage Pipeline Breakdown */}
      <section className="space-y-4">
        <h2 className="text-lg font-semibold text-[#111318]">
          Quy trình xử lý ảnh sang câu mô tả tiếng Việt
        </h2>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
          {PIPELINE_STAGES.map((stage) => (
            <div
              key={stage.index}
              className="bg-white border border-neutral-200 rounded-2xl p-5 flex flex-col justify-between gap-4"
            >
              <div className="space-y-2">
                <p className="text-xs font-mono font-medium text-[#1D4ED8]">
                  {stage.index}.
                </p>
                <h3 className="text-sm font-semibold text-[#111318]">
                  {stage.title}
                </h3>
                <p className="text-xs text-neutral-600 leading-relaxed">
                  {stage.detail}
                </p>
              </div>
              <p className="pt-3 border-t border-neutral-100 text-[11px] font-mono text-neutral-500">
                {stage.spec}
              </p>
            </div>
          ))}
        </div>
      </section>

      {/* Real Training Loss SVG Curve */}
      <section className="bg-white border border-neutral-200 rounded-2xl p-6 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <h2 className="text-lg font-semibold text-[#111318]">
              Đường cong hàm mất mát huấn luyện (Epoch 2 · Step 19,720 – 21,140)
            </h2>
            <p className="text-xs text-neutral-500 mt-0.5">
              Dữ liệu ghi nhận trực tiếp từ phiên chạy DDP trên 2 GPU Tesla T4, kèm đường trung bình trượt 6 bước và mốc kiểm định tại Step 21,144.
            </p>
          </div>
          <div className="flex items-center gap-4 text-xs text-neutral-600 shrink-0">
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3 h-0.5 bg-neutral-300 inline-block" aria-hidden="true" />
              Loss từng bước
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3 h-0.5 bg-[#1D4ED8] inline-block" aria-hidden="true" />
              Trung bình trượt
            </span>
          </div>
        </div>

        <div className="w-full overflow-x-auto">
          <svg
            viewBox={`0 0 ${width} ${height}`}
            role="img"
            aria-label="Biểu đồ hàm mất mát huấn luyện từ bước 19720 đến 21140"
            className="w-full min-w-[540px] h-auto"
          >
            {yTicks.map((tick) => {
              const y = yScale(tick);
              return (
                <g key={tick}>
                  <line
                    x1={pad.left}
                    y1={y}
                    x2={width - pad.right}
                    y2={y}
                    stroke="#F3F4F6"
                    strokeWidth="1"
                  />
                  <text
                    x={pad.left - 10}
                    y={y + 4}
                    textAnchor="end"
                    fontSize="11"
                    fill="#6B7280"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {tick.toFixed(1)}
                  </text>
                </g>
              );
            })}

            {xTicks.map((tick) => {
              const x = xScale(tick);
              return (
                <text
                  key={tick}
                  x={x}
                  y={height - 10}
                  textAnchor="middle"
                  fontSize="11"
                  fill="#6B7280"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {tick.toLocaleString('en-US')}
                </text>
              );
            })}

            {/* Best Validation reference line */}
            <line
              x1={pad.left}
              y1={yScale(MODEL_SPECS.bestValLoss)}
              x2={width - pad.right}
              y2={yScale(MODEL_SPECS.bestValLoss)}
              stroke="#16A34A"
              strokeWidth="1"
              strokeDasharray="4 4"
            />
            <text
              x={width - pad.right}
              y={yScale(MODEL_SPECS.bestValLoss) - 6}
              textAnchor="end"
              fontSize="10"
              fill="#15803D"
              fontFamily="JetBrains Mono, monospace"
            >
              Val Loss tốt nhất: 1.16932
            </text>

            {/* Raw step loss line */}
            <path
              d={rawPath}
              fill="none"
              stroke="#CBD5E1"
              strokeWidth="1.5"
              strokeLinejoin="round"
            />

            {/* Moving average line */}
            <path
              d={smoothPath}
              fill="none"
              stroke="#1D4ED8"
              strokeWidth="2.25"
              strokeLinejoin="round"
            />
          </svg>
        </div>
      </section>

      {/* Checkpoint Artifacts & LoRA Config Table */}
      <section className="bg-white border border-neutral-200 rounded-2xl overflow-hidden">
        <div className="px-6 py-5 border-b border-neutral-200 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <h2 className="text-lg font-semibold text-[#111318]">
              Tệp trọng số Checkpoint ({MODEL_SPECS.checkpointName})
            </h2>
            <p className="text-xs text-neutral-500 mt-0.5">
              Các tệp đã kiểm chứng tính toàn vẹn bằng mã băm SHA-256 trong checksums.json.
            </p>
          </div>
          <p className="text-xs font-mono text-neutral-500 tabular-nums">
            LoRA r={MODEL_SPECS.loraRank} · α={MODEL_SPECS.loraAlpha} · dropout={MODEL_SPECS.loraDropout}
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-neutral-200 bg-[#FAFAFA] text-xs font-medium text-neutral-500">
                <th className="py-3 px-6">Tên tệp</th>
                <th className="py-3 px-4">Vai trò trong hệ thống</th>
                <th className="py-3 px-4">SHA-256 (rút gọn)</th>
                <th className="py-3 px-6 text-right">Dung lượng</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-neutral-100 text-sm">
              {CHECKPOINT_ARTIFACTS.map((item) => (
                <tr key={item.fileName} className="hover:bg-neutral-50/70">
                  <td className="py-3.5 px-6 font-mono text-xs font-medium text-[#111318] whitespace-nowrap">
                    {item.fileName}
                  </td>
                  <td className="py-3.5 px-4 text-xs text-neutral-600">
                    {item.role}
                  </td>
                  <td className="py-3.5 px-4 font-mono text-xs text-neutral-500 tabular-nums whitespace-nowrap">
                    {item.sha256.slice(0, 16)}…
                  </td>
                  <td className="py-3.5 px-6 font-mono text-xs text-[#111318] text-right tabular-nums whitespace-nowrap">
                    {item.sizeLabel}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
