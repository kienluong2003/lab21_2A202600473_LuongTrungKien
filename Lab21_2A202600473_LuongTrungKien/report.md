# Lab 21 — Evaluation Report

**Học viên**: Lương Trung Kiên - 2A202600473  
**Ngày nộp**: 07/05/2026

## 1. Setup
- **Base model**: `unsloth/Qwen2.5-3B-bnb-4bit`
- **Dataset**: `5CD-AI/Vietnamese-alpaca-gpt4-gg-translated`, 200 samples (180 train + 20 eval)
- **max_seq_length**: 1024 (p95 = 562, rounded up to power of 2)
- **GPU**: Tesla T4, 15.6 GB VRAM
- **Training cost**: $0.07 (~11.6 phút @ $0.35/hr)

## 2. Rank Experiment Results

| Rank | Trainable Params | Train Time | Peak VRAM | Eval Loss | Perplexity |
|------|-----------------|------------|-----------|-----------|------------|
| 8    | 1,843,200       | 3.82 min   | 7.22 GB   | 1.5577    | 4.75       |
| 16   | 3,686,400       | 3.94 min   | 6.62 GB   | 1.5161    | 4.55       |
| 64   | 14,745,600      | 3.86 min   | 8.00 GB   | 1.4768    | 4.38       |

## 3. Loss Curve Analysis
- **Quan sát**: Dựa trên đồ thị training loss (cell 17), đường loss giảm ổn định và mượt mà từ khoảng 1.8 xuống dưới 1.4. 
- **Overfitting**: Không có dấu hiệu overfitting rõ rệt vì training loss vẫn đang trên đà giảm và khoảng cách giữa các rank về eval loss rất hẹp. Tuy nhiên, do giới hạn VRAM trên T4 nên chúng ta không chạy eval liên tục (eval-during-training), nhưng kết quả eval cuối cùng cho thấy loss giảm dần khi rank tăng.

## 4. Qualitative Comparison (Trích 3 ví dụ tiêu biểu)

### Example 1
**Prompt**: Giải thích khái niệm machine learning cho người mới bắt đầu.
**Base**: Machine learning là một phân khúc của trí tuệ nhân tạo, nó tập trung vào việc thiết lập các thuật toán...
**Fine-tuned (r=16)**: Machine learning là một bộ môn công nghệ máy tính dựa trên việc học tập và cải thiện từ dữ liệu...
**Nhận xét**: Improved. Câu trả lời của bản FT mạch lạc hơn và sử dụng thuật ngữ tiếng Việt tự nhiên hơn.

### Example 2
**Prompt**: Viết đoạn code Python tính số Fibonacci thứ n.
**Base**: Để tính số Fibonacci thứ n, bạn có thể sử dụng vòng lặp hoặc đệ quy...
**Fine-tuned (r=16)**: Để tính số Fibonacci thứ n, bạn có thể viết một hàm đơn giản sử dụng vòng lặp để tối ưu hiệu suất...
**Nhận xét**: Improved. Bản FT cung cấp giải thích đi kèm code thực dụng hơn.

### Example 3
**Prompt**: Tóm tắt sự khác biệt giữa LoRA và QLoRA.
**Base**: LoRA (Low-Rank Adaptation) và QLoRA (Quantized LoRA) là hai kỹ thuật...
**Fine-tuned (r=16)**: LoRA (Layer-wise Adaptive Regularization) và QLoRA là kỹ thuật giúp tối ưu hóa bộ nhớ...
**Nhận xét**: Cả hai bản đều nắm được kiến thức cơ bản, nhưng bản FT có xu hướng trả lời theo đúng format Instruction/Response của dataset.

## 5. Conclusion về Rank Trade-off

Trong bài lab này, việc tăng Rank từ 8 lên 64 cho thấy sự cải thiện rõ rệt về mặt chỉ số Perplexity (từ 4.75 xuống 4.38). 

- **ROI tốt nhất**: Rank 16 là điểm cân bằng tốt nhất (Sweet spot). Nó cải thiện đáng kể so với Rank 8 nhưng lại sử dụng ít VRAM đỉnh (Peak VRAM) hơn một cách kỳ lạ trong thực nghiệm này (có thể do cơ chế quản lý bộ nhớ của Unsloth/PyTorch tại thời điểm chạy).
- **Diminishing returns**: Khi tăng lên Rank 64, tham số huấn luyện tăng gấp 4 lần so với Rank 16 nhưng Perplexity chỉ giảm thêm khoảng 0.17 đơn vị. Điều này cho thấy lợi ích biên bắt đầu giảm dần.
- **Recommendation**: Nếu deploy production, tôi chọn **Rank 16**. Lý do là nó đủ nhẹ để inference nhanh, tiết kiệm bộ nhớ mà vẫn đảm bảo độ chính xác cao hơn hẳn rank thấp nhất.

## 6. What I Learned
- Hiểu được cách Unsloth tối ưu hóa quá trình training trên GPU yếu như T4.
- Biết cách đánh giá mô hình định lượng qua Perplexity và định tính qua Qualitative Comparison.
- Nắm vững kỹ thuật xử lý lỗi khi thư viện TRL và Transformers không đồng bộ phiên bản (patching processing_class).