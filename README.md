# CO5085 — Học sâu và ứng dụng trong thị giác máy tính

**Huỳnh Thành Đạt · 2570161 · Học kỳ 261 (2026–2027)**

Bài làm cá nhân gồm năm notebook thực nghiệm, ba báo cáo và ba bộ slide. [Trang học phần](https://dathuynh1108.github.io/CO5085-deep-learning/) trình bày từng bước từ dữ liệu đến phân tích lỗi.

| Phần | Notebook | Báo cáo | Slide | Đề |
|---|---|---|---|---|
| E1–E3: phân loại Fashion-MNIST bằng softmax, MLP, CNN, attention, LSTM và GRU | [E1](notebooks/E1.ipynb) · [E2](notebooks/E2.ipynb) · [E3](notebooks/E3.ipynb) | [PDF](reports/exercises/exercises.pdf) | [PDF](slides/exercises.pdf) · [LaTeX](slides/exercises.tex) | [PDF](assignments/exercise-vne.pdf) |
| A1: ResNet18 và Swin-T trên Food-101 | [A1](notebooks/A1.ipynb) | [PDF](reports/assignment1/assignment1.pdf) | [PDF](slides/assignment1.pdf) · [LaTeX](slides/assignment1.tex) | [PDF](assignments/assignment1-vne.pdf) |
| A2: PIDNet-S và giám sát theo biên trên CamVid | [A2](notebooks/A2.ipynb) | [PDF](reports/assignment2/assignment2.pdf) · [Video trình bày](https://youtu.be/2FmpBPymwqk) · [Demo CamVid](reports/assignment2/demo.mp4) | [PDF](slides/assignment2.pdf) · [LaTeX](slides/assignment2.tex) | [PDF](assignments/assignment2-vne.pdf) |

Ba bộ slide dùng LaTeX Beamer và chung [theme.tex](slides/theme.tex). Từ thư mục `slides/`, chạy `tectonic assignment2.tex` để tạo PDF của A2. Hai bộ còn lại dùng `exercises.tex` và `assignment1.tex`.

Mỗi notebook là một thực nghiệm độc lập, viết bằng tiếng Anh và chứa đầy đủ mã chuẩn bị dữ liệu, mô hình, huấn luyện, đánh giá và trực quan hóa. Có thể mở riêng từng notebook trên Jupyter hoặc Google Colab rồi chạy lần lượt các ô từ đầu đến cuối. E3 tự huấn luyện các đối chứng MLP và CNN cùng với LSTM và GRU.

Môi trường thực nghiệm dùng Python 3.12 và PyTorch 2.10. Có thể mở notebook trên Colab hoặc khởi động JupyterLab tại thư mục gốc.

```bash
python -m pip install jupyterlab
python -m jupyter lab
```

Mở notebook cần chạy và chọn **Run all**. Chọn môi trường GPU cho các lượt huấn luyện đầy đủ. Các bảng và hình hiển thị ngay trong notebook. Dữ liệu được tải và chia tập trong notebook. Tập test được đánh giá sau khi hoàn tất huấn luyện và lựa chọn checkpoint bằng validation.

E1–E3 sử dụng Fashion-MNIST. A1 nghiên cứu ResNet18 và Swin-T trên bản mặc định của Food-101 từ Hugging Face. Tập test chính thức giữ đủ 25.250 ảnh. Tập phát triển được xử lý ảnh trùng trước khi tách validation nội bộ. A2 giữ nguyên kiến trúc PIDNet-S, gồm ba nhánh P/I/D, Pag, PAPPM và Light-Bag, trên CamVid 960×720. Hai biến thể giữ nguyên kiến trúc, so sánh việc dùng đủ loss của tác giả với việc bỏ riêng BAS-Loss.

Phạm vi hỗ trợ AI được trình bày trong [AI_USE_REPORT.md](AI_USE_REPORT.md).
