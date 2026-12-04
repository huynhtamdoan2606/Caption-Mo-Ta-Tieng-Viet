[README (1).md](https://github.com/user-attachments/files/35871454/README.1.md)
# ViMM-Cap — Hệ thống Sinh Mô Tả Ảnh Tiếng Việt Đa Phương Thức

Ứng dụng web toàn ngăn xếp (full-stack) giúp phân tích hình ảnh và sinh mô tả tiếng Việt tự nhiên bằng mô hình thị giác – ngôn ngữ đa phương thức (**CLIP ViT-L/14-336 + MLP Projector + Qwen2.5-1.5B LoRA**), đồng thời tối ưu trải nghiệm trợ năng cho người khiếm thị và thị lực kém.

---

## Tính năng chính

- **Đa dạng nguồn ảnh đầu vào**
  - Chọn tệp trực tiếp từ thiết bị, kéo-thả vào vùng tải ảnh, hoặc dán nhanh từ clipboard (`Ctrl + V`).
  - **Chụp ảnh trực tiếp từ camera**: hỗ trợ chuyển camera trước/sau, chụp nhanh bằng phím `Space`, và tự động gợi ý chuyển sang tải tệp nếu trình duyệt chưa cấp quyền camera.
  - Kèm sẵn **4 ảnh mẫu Việt Nam** (Phố cổ Hội An, Cà phê phin Hà Nội, Chợ nổi Cái Răng, Ruộng bậc thang Sa Pa).
  - Hỗ trợ định dạng `JPG`, `PNG`, `WEBP`, `GIF` với dung lượng tối đa `10 MB`.

- **3 chế độ độ dài mô tả**
  - **Tự nhiên (`natural`)**: cân bằng giữa chủ thể, hành động và bối cảnh quan sát được.
  - **Chi tiết (`detailed`)**: mô tả sâu hơn về bố cục, màu sắc, ánh sáng và không gian.
  - **Ngắn gọn (`concise`)**: súc tích, phù hợp làm văn bản thay thế (`alt-text`).
  - Giữ nguyên câu lệnh gốc khi huấn luyện để tránh lệch phân phối LoRA, kết hợp hậu xử lý tiếng Việt để câu kết thúc trọn vẹn.

- **Trợ năng cho người khiếm thị & thị lực kém**
  - **Tự động đọc mô tả tiếng Việt**: phát âm thanh trực tiếp qua endpoint `/api/tts` và tự động dự phòng bằng `speechSynthesis` giọng tiếng Việt của trình duyệt khi cần.
  - **Chế độ chữ lớn** và **Độ tương phản cao** lưu tự động vào `localStorage`.
  - Hỗ trợ trình đọc màn hình (`NVDA`, `VoiceOver`, `TalkBack`) qua Skip Link và vùng thông báo `aria-live="assertive"`.
  - Hệ thống phím tắt toàn cục:
    - `Alt + U`: Tải ảnh lên
    - `Alt + G`: Sinh mô tả ảnh
    - `Alt + R`: Nghe hoặc dừng đọc mô tả
    - `Alt + A`: Mở hoặc đóng bảng cài đặt Trợ năng
    - `Esc`: Dừng đọc giọng nói hoặc đóng hộp thoại đang mở

- **Lịch sử mô tả cục bộ**
  - Lưu tối đa 30 kết quả gần nhất trên trình duyệt (`localStorage`), tìm kiếm không phân biệt dấu tiếng Việt, lọc theo phong cách, sao chép nhanh hoặc mở lại trực tiếp trong Studio.

- **Kết nối Checkpoint linh hoạt & Sẵn sàng triển khai**
  - Kết nối mặc định tới Hugging Face Space (`https://htd2606-vietcaption-api.hf.space`) thông qua Gradio API (`/predict` trên ZeroGPU và tự động chuyển sang `/predict_cpu` không giới hạn lượt khi hết quota ZeroGPU).
  - Hỗ trợ nhập URL máy chủ suy luận tùy chỉnh (Hugging Face Spaces hoặc FastAPI GPU riêng qua `/predict` và `/health`).
  - Cung cấp sẵn các tệp mẫu triển khai (`app.py`, `requirements.txt`, `Dockerfile`, `inference_api.py`) tải trực tiếp từ backend.

---

## Kiến trúc mô hình & Huấn luyện

Hệ thống sử dụng kiến trúc nối ghép thị giác – ngôn ngữ gồm 4 bước:

1. **Tiền xử lý ảnh**: Chuẩn hóa hướng EXIF, chuyển RGB và đệm vuông theo giá trị trung bình kênh (`image_mean`) về kích thước `336×336`.
2. **Bộ mã hóa thị giác (Frozen)**: `openai/clip-vit-large-patch14-336`, trích xuất đặc trưng từ tầng ẩn thứ `-2` và loại bỏ token `CLS`.
3. **Cầu nối đa phương thức (MLP Projector)**: `Linear(1024 → 1536) · GELU · Linear(1536 → 1536)` ánh xạ đặc trưng ảnh sang không gian nhúng của mô hình ngôn ngữ.
4. **Mô hình ngôn ngữ (LoRA)**: `Qwen/Qwen2.5-1.5B` kết hợp adapter LoRA (`r = 32`, `lora_alpha = 64`, `lora_dropout = 0.05` trên 7 lớp chiếu `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).

**Thông số huấn luyện ghi nhận:**
- Tập dữ liệu: `47.888` ảnh COCO 2017 tiếng Việt.
- Tham số huấn luyện (MLP + LoRA): `40.864.768` tham số.
- Phần cứng huấn luyện: `2 × NVIDIA Tesla T4 (DDP · bfloat16)`.
- Checkpoint tốt nhất: `step-000021144-epoch-002-batch-000000` (Validation Loss: `1.16932`).

---

## Công nghệ sử dụng

- **Frontend**: React 19, TypeScript, Vite 8, Tailwind CSS v4, Lucide React, Motion.
- **Backend**: Node.js, Express 4, Multer 2 (xử lý upload ảnh trên bộ nhớ RAM và proxy tới máy chủ suy luận / TTS).

---

## Yêu cầu hệ thống & Cài đặt

- **Node.js**: phiên bản 20 trở lên (khuyến nghị Node.js 22).
- **npm**: đi kèm Node.js.

### 1. Cài đặt thư viện

```bash
npm install
```

### 2. Cấu hình biến môi trường (tùy chọn)

Ứng dụng chạy được ngay với Hugging Face Space mặc định mà không cần cấu hình thêm. Nếu muốn ghi đè cổng hoặc endpoint mặc định, tạo tệp `.env` với các biến sau:

```env
PORT=3000
CUSTOM_CHECKPOINT_ENDPOINT=https://htd2606-vietcaption-api.hf.space
```

### 3. Chạy ở chế độ phát triển (Development)

```bash
npm run dev
```

Máy chủ Express kết hợp Vite middleware sẽ khởi động tại `http://localhost:3000`.

### 4. Build và chạy sản phẩm (Production)

```bash
npm run build
npm start
```

### 5. Kiểm tra kiểu TypeScript & Unit Test

```bash
# Kiểm tra kiểu tĩnh TypeScript
npm run lint

# Chạy các bài kiểm thử đơn vị (Node test runner + tsx)
npx tsx --test src/utils/*.test.ts
```

---

## Điều hướng giao diện

- `/` hoặc `/?view=studio`: **Studio mô tả** (tải ảnh, chụp camera, chọn phong cách, sinh mô tả và nghe đọc).
- `/?view=history`: **Lịch sử** (tra cứu và quản lý các câu mô tả đã sinh).
- `/?view=api`: **Tài liệu API & Triển khai** (code mẫu `cURL` / `Python` / `JavaScript` và tải nhanh bộ tệp `app.py`, `requirements.txt`, `Dockerfile`, `inference_api.py`).
- `/?view=architecture`: **Kiến trúc mô hình & Nhật ký huấn luyện** (biểu đồ loss và danh sách tệp checkpoint kèm mã SHA-256).

---

## Tài liệu API Backend

| Phương thức | Đường dẫn | Mô tả |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Kiểm tra trạng thái dịch vụ và endpoint suy luận mặc định. |
| `POST` | `/api/caption` | Nhận ảnh qua `multipart/form-data` (trường `image`) hoặc JSON (`imageBase64`, `mimeType`, `fileName`), kèm `style` (`natural` \| `detailed` \| `concise`) và tùy chọn `customEndpoint`. |
| `POST` | `/api/check-custom-endpoint` | Kiểm tra kết nối tới Hugging Face Space (`/gradio_api/info`) hoặc máy chủ FastAPI (`/health`). |
| `POST` | `/api/tts` | Chuyển văn bản mô tả tiếng Việt (`text`, tối đa 2000 ký tự) thành dữ liệu âm thanh `audio/mpeg`. |
| `GET` | `/api/inference-template` | Tải tệp `inference_api.py` để triển khai FastAPI QLoRA 4-bit trên máy chủ GPU riêng. |
| `GET` | `/api/hf-template/:file` | Tải từng tệp mẫu triển khai Hugging Face Spaces (`app.py`, `requirements.txt`, `Dockerfile`). |

---

## Triển khai mô hình lên Hugging Face Spaces (ZeroGPU)

1. Tạo một Space mới trên Hugging Face với SDK **Gradio (Blank)**, phần cứng **ZeroGPU (Free)** và chế độ **Public**.
2. Tải 2 tệp `app.py` và `requirements.txt` từ `GET /api/hf-template/app.py` và `GET /api/hf-template/requirements.txt` (hoặc từ trang `/?view=api`), sau đó upload vào thư mục gốc của Space.
3. Tạo thư mục `checkpoint/` trên Space và tải lên 3 tệp trọng số:
   - `adapter_model.safetensors`
   - `adapter_config.json`
   - `projector.pt`
4. Đợi Space chuyển sang trạng thái **Running**, sau đó dán URL dạng `https://<user>-<ten-space>.hf.space` vào mục **Checkpoint API** trong Studio và bấm kiểm tra kết nối.

---

## Cấu trúc thư mục

```text
.
├── index.html                        # HTML entry point & cấu hình metadata trang
├── metadata.json                     # Thông tin định danh ứng dụng
├── package.json                      # Scripts và danh sách thư viện dự án
├── server.ts                         # Máy chủ Express: API suy luận, kiểm tra endpoint, TTS & phục vụ SPA
├── tsconfig.json                     # Cấu hình TypeScript
├── vite.config.ts                    # Cấu hình Vite & Tailwind CSS
└── src/
    ├── App.tsx                       # Component gốc, quản lý trạng thái, phím tắt và trợ năng
    ├── main.tsx                      # Điểm khởi chạy React
    ├── index.css                     # Stylesheet toàn cục & chế độ trợ năng (chữ lớn, tương phản cao)
    ├── assets/                       # Ảnh mẫu và tài nguyên tĩnh giao diện
    ├── components/
    │   ├── TopNav.tsx                # Thanh điều hướng, bảng cài đặt Trợ năng & nút tải ảnh
    │   ├── CaptionStudio.tsx         # Không gian làm việc chính: tải ảnh, cấu hình endpoint, sinh & đọc mô tả
    │   ├── CameraCaptureModal.tsx    # Hộp thoại chụp ảnh trực tiếp từ camera thiết bị
    │   ├── HistoryView.tsx           # Giao diện tra cứu, lọc và quản lý lịch sử mô tả
    │   ├── ImageLightbox.tsx         # Xem ảnh phóng to kèm mô tả
    │   ├── ApiDocsView.tsx           # Tài liệu API & tải mẫu triển khai Hugging Face / FastAPI
    │   └── ModelArchitectureView.tsx # Sơ đồ kiến trúc mô hình, biểu đồ loss & bảng checkpoint
    ├── data/
    │   ├── inferenceTemplate.ts      # Mã nguồn mẫu triển khai FastAPI & Hugging Face Spaces
    │   └── samples.ts                # Dữ liệu ảnh mẫu Việt Nam, thông số mô hình & log huấn luyện
    ├── types/
    │   └── caption.ts                # Định nghĩa kiểu TypeScript dùng chung
    └── utils/
        ├── accessibilityUtils.ts     # Tiện ích trợ năng, phím tắt & thông báo trình đọc màn hình
        ├── accessibilityUtils.test.ts
        ├── cameraUtils.ts            # Tiện ích cấu hình ràng buộc & xử lý lỗi camera
        ├── cameraUtils.test.ts
        ├── captionUtils.ts           # Chuẩn hóa URL endpoint, hậu xử lý caption, lọc lịch sử & Gradio SSE
        └── captionUtils.test.ts
```
