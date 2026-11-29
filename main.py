import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
from PIL import Image, ImageTk

# Đăng ký plugin đọc ảnh .avif (Web) và .heic/.heif (iPhone/iOS)
try:
    import pillow_avif
except ImportError:
    pass

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

from modules.image_io import save_image
from modules.batch_processor import MAX_BATCH_SIZE, inspect_image_info, process_single_image


class ArtConverterApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Phần mềm Chuyển Ảnh Thành Tranh Vẽ (Xử Lý Ảnh - Đề tài 4)")
        self.root.geometry("1200x770")
        self.root.configure(bg="#f4f6f9")

        self.imported_items = []
        self.converted_results = []
        self.current_idx = 0

        self.brush_mode = tk.StringVar(value="none")
        self.active_variant = tk.StringVar(value="color")  # "sketch" hoặc "color" đối với ảnh RGB
        self.rect_start = None
        self.current_rect_id = None
        self.display_scale = 1.0

        self.main_container = tk.Frame(self.root, bg="#f4f6f9")
        self.main_container.pack(fill=tk.BOTH, expand=True)

        self.build_import_screen()

    # =========================================================================
    # MÀN HÌNH 1: IMPORT IMAGE & LƯỚI PREVIEW (CÓ NÚT ×, NÚT + VÀ CONVERT IMAGE)
    # =========================================================================
    def build_import_screen(self):
        self.clear_container()

        header = tk.Frame(self.main_container, bg="#2c3e50", height=60)
        header.pack(fill=tk.X)
        tk.Label(
            header, text="CHUYỂN ĐỔI ẢNH THÀNH TRANH VẼ NGHỆ THUẬT",
            font=("Segoe UI", 15, "bold"), fg="white", bg="#2c3e50"
        ).pack(pady=14)

        top_bar = tk.Frame(self.main_container, bg="#f4f6f9")
        top_bar.pack(fill=tk.X, padx=30, pady=(15, 5))

        self.lbl_count = tk.Label(
            top_bar, text=f"Đã chọn: {len(self.imported_items)} / {MAX_BATCH_SIZE} ảnh",
            font=("Segoe UI", 11, "bold"), fg="#34495e", bg="#f4f6f9"
        )
        self.lbl_count.pack(side=tk.LEFT)

        tk.Label(
            top_bar,
            text="Quy tắc tự động: Ảnh Đen trắng -> 1 bản Chì | Ảnh Màu -> 2 bản (Chì đen trắng + Chì màu)",
            font=("Segoe UI", 9, "italic"), fg="#2980b9", bg="#f4f6f9"
        ).pack(side=tk.RIGHT)

        self.preview_area = tk.Frame(self.main_container, bg="white", bd=1, relief=tk.SOLID)
        self.preview_area.pack(fill=tk.BOTH, expand=True, padx=30, pady=10)

        bottom_bar = tk.Frame(self.main_container, bg="#f4f6f9", height=70)
        bottom_bar.pack(fill=tk.X, padx=30, pady=(5, 20))

        self.btn_convert = tk.Button(
            bottom_bar, text="Convert Image (Chuyển đổi hàng loạt)",
            font=("Segoe UI", 12, "bold"), bg="#27ae60", fg="white",
            activebackground="#219150", activeforeground="white",
            padx=25, pady=10, cursor="hand2", bd=0,
            command=self.run_batch_conversion
        )

        self.refresh_preview_grid()

    def refresh_preview_grid(self):
        for widget in self.preview_area.winfo_children():
            widget.destroy()

        count = len(self.imported_items)
        self.lbl_count.config(text=f"Đã chọn: {count} / {MAX_BATCH_SIZE} ảnh")

        if count == 0:
            self.btn_convert.pack_forget()
            center_box = tk.Frame(self.preview_area, bg="white")
            center_box.place(relx=0.5, rely=0.5, anchor=tk.CENTER)

            tk.Label(
                center_box,
                text="Hỗ trợ JPG, PNG, JPE, WEBP, AVIF, HEIC, TIFF, BMP... (Tối đa 10 ảnh/lần)",
                font=("Segoe UI", 11), fg="#7f8c8d", bg="white"
            ).pack(pady=(0, 15))

            tk.Button(
                center_box, text="Import Image",
                font=("Segoe UI", 13, "bold"), bg="#2980b9", fg="white",
                activebackground="#1f6391", activeforeground="white",
                padx=35, pady=14, cursor="hand2", bd=0,
                command=self.select_images
            ).pack()
            return

        self.btn_convert.pack(side=tk.RIGHT)

        grid_frame = tk.Frame(self.preview_area, bg="white")
        grid_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        cols = 5
        for idx, item in enumerate(self.imported_items):
            r, c = divmod(idx, cols)
            card = tk.Frame(grid_frame, bg="#f8f9fa", bd=1, relief=tk.SOLID, width=190, height=220)
            card.grid(row=r, column=c, padx=10, pady=10)
            card.pack_propagate(False)

            card_top = tk.Frame(card, bg="#f8f9fa", height=24)
            card_top.pack(fill=tk.X)
            btn_del = tk.Button(
                card_top, text="×", font=("Segoe UI", 10, "bold"),
                bg="#e74c3c", fg="white", activebackground="#c0392b", activeforeground="white",
                bd=0, width=3, cursor="hand2",
                command=lambda i=idx: self.remove_image(i)
            )
            btn_del.pack(side=tk.RIGHT)

            img_box = tk.Frame(card, bg="#f8f9fa", height=130)
            img_box.pack(fill=tk.X)
            img_box.pack_propagate(False)

            thumb = Image.fromarray(item["img_np"])
            thumb.thumbnail((155, 125))
            tk_thumb = ImageTk.PhotoImage(thumb)
            lbl_img = tk.Label(img_box, image=tk_thumb, bg="#f8f9fa")
            lbl_img.image = tk_thumb
            lbl_img.pack(expand=True)

            short_name = item["file_name"] if len(item["file_name"]) <= 20 else item["file_name"][:17] + "..."
            tk.Label(card, text=short_name, font=("Segoe UI", 9, "bold"), bg="#f8f9fa").pack(pady=(2, 0))

            badge_color = "#7f8c8d" if item["is_gray"] else "#d35400"
            tk.Label(card, text=item["src_type"], font=("Segoe UI", 8, "bold"), fg=badge_color, bg="#f8f9fa").pack()

        if count < MAX_BATCH_SIZE:
            r, c = divmod(count, cols)
            add_card = tk.Frame(grid_frame, bg="#ecf0f1", bd=1, relief=tk.GROOVE, width=190, height=220)
            add_card.grid(row=r, column=c, padx=10, pady=10)
            add_card.pack_propagate(False)

            btn_plus = tk.Button(
                add_card, text="+\nThêm ảnh", font=("Segoe UI", 14, "bold"),
                fg="#2980b9", bg="#ecf0f1", activebackground="#dfe6e9",
                bd=0, cursor="hand2", command=self.select_images
            )
            btn_plus.pack(fill=tk.BOTH, expand=True)

    def select_images(self):
        remaining = MAX_BATCH_SIZE - len(self.imported_items)
        if remaining <= 0:
            messagebox.showwarning("Giới hạn", f"Bạn đã chọn tối đa {MAX_BATCH_SIZE} ảnh!")
            return

        paths = filedialog.askopenfilenames(
            title=f"Chọn ảnh (Còn thêm được tối đa {remaining} ảnh)",
            filetypes=[
                (
                    "All Supported Images",
                    "*.jpg *.jpeg *.jpe *.jfif *.png *.webp *.avif *.heic *.heif *.bmp *.tif *.tiff *.gif *.ico"
                ),
                ("JPEG / PNG", "*.jpg *.jpeg *.jpe *.jfif *.png"),
                ("Modern Web & Mobile (AVIF, HEIC, WEBP)", "*.avif *.heic *.heif *.webp"),
                ("All files", "*.*")
            ]
        )
        if not paths:
            return

        if len(paths) > remaining:
            messagebox.showinfo(
                "Thông báo",
                f"Hệ thống chỉ lấy {remaining} ảnh đầu tiên để đảm bảo tổng không quá {MAX_BATCH_SIZE} ảnh."
            )
            paths = paths[:remaining]

        failed_files = []
        for p in paths:
            info = inspect_image_info(p, max_dim=500)
            if info:
                self.imported_items.append(info)
            else:
                failed_files.append(os.path.basename(p))

        if failed_files:
            messagebox.showwarning(
                "Không thể đọc một số file",
                "Các file sau không hợp lệ hoặc thiếu plugin giải mã:\n- " + "\n- ".join(failed_files)
            )

        self.refresh_preview_grid()

    def remove_image(self, index):
        self.imported_items.pop(index)
        self.refresh_preview_grid()

    # =========================================================================
    # CHUYỂN ĐỔI HÀNG LOẠT -> TẠO 2 BẢN CHO ẢNH MÀU & 1 BẢN CHO ẢNH ĐEN TRẮNG
    # =========================================================================
    def _create_variant_state(self, art_img, style_label, mode_key, h, w):
        return {
            "initial_img": art_img.copy(),
            "committed_img": art_img.copy(),
            "result_img": art_img,
            "style_label": style_label,
            "mode": mode_key,
            "detail_mask": np.zeros((h, w), dtype=np.float32),
            "clean_mask": np.zeros((h, w), dtype=np.float32),
            "rois": []
        }

    def run_batch_conversion(self):
        if not self.imported_items:
            return

        self.converted_results = []
        self.btn_convert.config(text="Đang xử lý ảnh...", state=tk.DISABLED)
        self.root.update()

        for item in self.imported_items:
            img_np = item["img_np"]
            h, w = img_np.shape[:2]
            is_gray = item["is_gray"]

            # Mọi ảnh đều có bản Phác thảo chì đen trắng
            sketch_img, src_label, _ = process_single_image(img_np, mode="sketch")
            variants = {
                "sketch": self._create_variant_state(sketch_img, "Tranh Phác Thảo Chì (Đen Trắng)", "sketch", h, w)
            }

            # Nếu là Ảnh Màu (RGB) -> Tạo thêm bản Tranh Chì Màu song song
            if not is_gray:
                color_img, _, _ = process_single_image(img_np, mode="color")
                variants["color"] = self._create_variant_state(color_img, "Tranh Chì Màu (Colored Sketch)", "color", h, w)
                default_var = "color"
            else:
                default_var = "sketch"

            self.converted_results.append({
                "file_name": item["file_name"],
                "original_img": img_np,
                "is_gray": is_gray,
                "src_type": src_label,
                "variants": variants,
                "selected_variant": default_var
            })

        self.current_idx = 0
        self.build_editor_screen()

    # =========================================================================
    # MÀN HÌNH 2: XEM KẾT QUẢ, CHỌN LOẠI TRANH (NẾU LÀ ẢNH MÀU), SLIDER & ROI
    # =========================================================================
    def build_editor_screen(self):
        self.clear_container()

        top_nav = tk.Frame(self.main_container, bg="#2c3e50", height=55)
        top_nav.pack(fill=tk.X)

        tk.Button(
            top_nav, text="← Quay lại chọn ảnh", font=("Segoe UI", 10, "bold"),
            bg="#34495e", fg="white", bd=0, padx=12, pady=6, cursor="hand2",
            command=self.build_import_screen
        ).pack(side=tk.LEFT, padx=15, pady=10)

        nav_center = tk.Frame(top_nav, bg="#2c3e50")
        nav_center.pack(side=tk.LEFT, expand=True)

        tk.Button(
            nav_center, text="◀ Ảnh trước", font=("Segoe UI", 10, "bold"),
            bg="#2980b9", fg="white", bd=0, padx=10, pady=5, cursor="hand2",
            command=self.prev_image
        ).pack(side=tk.LEFT, padx=10)

        self.lbl_nav_info = tk.Label(
            nav_center, text="", font=("Segoe UI", 11, "bold"), fg="white", bg="#2c3e50"
        )
        self.lbl_nav_info.pack(side=tk.LEFT, padx=10)

        tk.Button(
            nav_center, text="Ảnh sau ▶", font=("Segoe UI", 10, "bold"),
            bg="#2980b9", fg="white", bd=0, padx=10, pady=5, cursor="hand2",
            command=self.next_image
        ).pack(side=tk.LEFT, padx=10)

        tk.Button(
            top_nav, text="Lưu tất cả kết quả (outputs/)", font=("Segoe UI", 10, "bold"),
            bg="#27ae60", fg="white", bd=0, padx=14, pady=6, cursor="hand2",
            command=self.save_all_results
        ).pack(side=tk.RIGHT, padx=15, pady=10)

        work_area = tk.Frame(self.main_container, bg="#f4f6f9")
        work_area.pack(fill=tk.BOTH, expand=True, padx=15, pady=10)

        # --- KHUNG HIỂN THỊ 2 ẢNH CẠNH NHAU ---
        img_panel = tk.Frame(work_area, bg="white", bd=1, relief=tk.SOLID)
        img_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

        left_img_box = tk.Frame(img_panel, bg="white")
        left_img_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.lbl_orig_title = tk.Label(left_img_box, text="Ảnh gốc", font=("Segoe UI", 10, "bold"), bg="white")
        self.lbl_orig_title.pack(pady=(0, 5))
        self.canvas_orig = tk.Canvas(left_img_box, bg="#ecf0f1", highlightthickness=0)
        self.canvas_orig.pack(fill=tk.BOTH, expand=True)

        right_img_box = tk.Frame(img_panel, bg="white")
        right_img_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Thanh tiêu đề bên phải + Nút chuyển loại tranh (chỉ hiện khi là Ảnh Màu)
        res_header = tk.Frame(right_img_box, bg="white")
        res_header.pack(fill=tk.X, pady=(0, 5))

        self.lbl_res_title = tk.Label(res_header, text="Tranh vẽ kết quả", font=("Segoe UI", 10, "bold"), bg="white")
        self.lbl_res_title.pack(side=tk.LEFT)

        self.variant_switch_frame = tk.Frame(res_header, bg="white")
        self.btn_var_sketch = tk.Button(
            self.variant_switch_frame, text="Chì Đen Trắng", font=("Segoe UI", 8, "bold"),
            bd=1, padx=8, pady=2, cursor="hand2",
            command=lambda: self.switch_variant("sketch")
        )
        self.btn_var_sketch.pack(side=tk.LEFT, padx=2)

        self.btn_var_color = tk.Button(
            self.variant_switch_frame, text="Chì Màu", font=("Segoe UI", 8, "bold"),
            bd=1, padx=8, pady=2, cursor="hand2",
            command=lambda: self.switch_variant("color")
        )
        self.btn_var_color.pack(side=tk.LEFT, padx=2)

        self.canvas_res = tk.Canvas(right_img_box, bg="#ecf0f1", highlightthickness=0, cursor="crosshair")
        self.canvas_res.pack(fill=tk.BOTH, expand=True)

        self.canvas_res.bind("<ButtonPress-1>", self.on_mouse_down)
        self.canvas_res.bind("<B1-Motion>", self.on_mouse_drag)
        self.canvas_res.bind("<ButtonRelease-1>", self.on_mouse_up)

        # --- BẢNG ĐIỀU KHIỂN SLIDER & KHOANH VÙNG CỤC BỘ ---
        ctrl_panel = tk.Frame(work_area, bg="white", bd=1, relief=tk.SOLID, width=320)
        ctrl_panel.pack(side=tk.RIGHT, fill=tk.Y)
        ctrl_panel.pack_propagate(False)

        tk.Label(ctrl_panel, text="TINH CHỈNH THAM SỐ (SLIDER)", font=("Segoe UI", 10, "bold"), bg="#ecf0f1", pady=6).pack(fill=tk.X)

        tk.Label(ctrl_panel, text="Độ đậm nét chì (Gamma):", font=("Segoe UI", 9), bg="white").pack(anchor=tk.W, padx=15, pady=(5, 0))
        self.slider_darkness = tk.Scale(ctrl_panel, from_=1.0, to=3.2, resolution=0.1, orient=tk.HORIZONTAL, bg="white")
        self.slider_darkness.set(1.8)
        self.slider_darkness.pack(fill=tk.X, padx=15)

        tk.Label(ctrl_panel, text="Độ rõ nét viền (Sobel Weight):", font=("Segoe UI", 9), bg="white").pack(anchor=tk.W, padx=15, pady=(4, 0))
        self.slider_edge = tk.Scale(ctrl_panel, from_=0.0, to=0.7, resolution=0.05, orient=tk.HORIZONTAL, bg="white")
        self.slider_edge.set(0.35)
        self.slider_edge.pack(fill=tk.X, padx=15)

        tk.Label(ctrl_panel, text="Độ sâu bóng đổ (5 mức xám):", font=("Segoe UI", 9), bg="white").pack(anchor=tk.W, padx=15, pady=(4, 0))
        self.slider_shading = tk.Scale(ctrl_panel, from_=0.0, to=0.6, resolution=0.05, orient=tk.HORIZONTAL, bg="white")
        self.slider_shading.set(0.25)
        self.slider_shading.pack(fill=tk.X, padx=15)

        tk.Label(ctrl_panel, text="Độ mịn mảng màu (Bilateral Sigma):", font=("Segoe UI", 9), bg="white").pack(anchor=tk.W, padx=15, pady=(4, 0))
        self.slider_color_sigma = tk.Scale(ctrl_panel, from_=15.0, to=80.0, resolution=5.0, orient=tk.HORIZONTAL, bg="white")
        self.slider_color_sigma.set(45.0)
        self.slider_color_sigma.pack(fill=tk.X, padx=15)

        tk.Label(ctrl_panel, text="KHOANH VÙNG XỬ LÝ CỤC BỘ", font=("Segoe UI", 10, "bold"), bg="#ecf0f1", pady=6).pack(fill=tk.X, pady=(8, 2))
        tk.Label(
            ctrl_panel,
            text="Khoanh vùng -> chỉnh Slider -> bấm Cập nhật\n(Chỉ vùng đang chọn mới đổi theo Slider)",
            font=("Segoe UI", 8, "italic"), fg="#7f8c8d", bg="white", justify=tk.LEFT
        ).pack(anchor=tk.W, padx=15)

        tk.Radiobutton(
            ctrl_panel, text="Chỉ xem ảnh (Chỉnh toàn ảnh)", variable=self.brush_mode, value="none", bg="white"
        ).pack(anchor=tk.W, padx=15, pady=1)

        tk.Radiobutton(
            ctrl_panel, text="Khoanh vùng LÀM RÕ NÉT (Viền xanh)", variable=self.brush_mode, value="detail", fg="#27ae60", font=("Segoe UI", 9, "bold"), bg="white"
        ).pack(anchor=tk.W, padx=15, pady=1)

        tk.Radiobutton(
            ctrl_panel, text="Khoanh vùng LÀM SẠCH NHIỄU (Viền đỏ)", variable=self.brush_mode, value="clean", fg="#c0392b", font=("Segoe UI", 9, "bold"), bg="white"
        ).pack(anchor=tk.W, padx=15, pady=1)

        tk.Button(
            ctrl_panel, text="Cập nhật vùng đang chọn", font=("Segoe UI", 10, "bold"),
            bg="#2980b9", fg="white", bd=0, pady=7, cursor="hand2",
            command=self.reprocess_current_image
        ).pack(fill=tk.X, padx=15, pady=(6, 3))

        tk.Button(
            ctrl_panel, text="Chốt vùng này & Khoanh vùng mới", font=("Segoe UI", 9, "bold"),
            bg="#8e44ad", fg="white", bd=0, pady=5, cursor="hand2",
            command=self.commit_current_rois
        ).pack(fill=tk.X, padx=15, pady=3)

        tk.Button(
            ctrl_panel, text="Khôi phục bản gốc ban đầu", font=("Segoe UI", 9),
            bg="#ecf0f1", bd=0, pady=5, cursor="hand2",
            command=self.reset_to_initial
        ).pack(fill=tk.X, padx=15, pady=3)

        tk.Button(
            ctrl_panel, text="Lưu riêng bản đang xem...", font=("Segoe UI", 10, "bold"),
            bg="#16a085", fg="white", bd=0, pady=7, cursor="hand2",
            command=self.save_current_image
        ).pack(fill=tk.X, padx=15, pady=(5, 4))

        self.root.after(100, self.render_current_pair)

    def get_active_variant_state(self):
        item = self.converted_results[self.current_idx]
        var_key = item["selected_variant"]
        return item, item["variants"][var_key]

    def switch_variant(self, var_key):
        item = self.converted_results[self.current_idx]
        if var_key in item["variants"]:
            item["selected_variant"] = var_key
            self.render_current_pair()

    def render_current_pair(self):
        if not self.converted_results:
            return

        item, var_state = self.get_active_variant_state()
        total = len(self.converted_results)
        self.lbl_nav_info.config(text=f"Ảnh {self.current_idx + 1} / {total}: {item['file_name']}")
        self.lbl_orig_title.config(text=f"Ảnh gốc [{item['src_type']}]")
        self.lbl_res_title.config(text=f"Kết quả: {var_state['style_label']}")

        # Nếu là Ảnh Màu -> Hiển thị nút chuyển đổi qua lại giữa "Chì Đen Trắng" và "Chì Màu"
        if not item["is_gray"]:
            self.variant_switch_frame.pack(side=tk.RIGHT)
            if item["selected_variant"] == "sketch":
                self.btn_var_sketch.config(bg="#2c3e50", fg="white")
                self.btn_var_color.config(bg="#ecf0f1", fg="#2c3e50")
            else:
                self.btn_var_color.config(bg="#d35400", fg="white")
                self.btn_var_sketch.config(bg="#ecf0f1", fg="#2c3e50")
        else:
            self.variant_switch_frame.pack_forget()

        cw = max(350, self.canvas_res.winfo_width())
        ch = max(350, self.canvas_res.winfo_height())

        orig_pil = Image.fromarray(item["original_img"])
        res_pil = Image.fromarray(var_state["result_img"])

        ow, oh = orig_pil.size
        scale = min(cw / ow, ch / oh, 1.0)
        self.display_scale = scale
        nw, nh = int(ow * scale), int(oh * scale)

        orig_disp = ImageTk.PhotoImage(orig_pil.resize((nw, nh), Image.Resampling.LANCZOS))
        res_disp = ImageTk.PhotoImage(res_pil.resize((nw, nh), Image.Resampling.LANCZOS))

        self.canvas_orig.delete("all")
        self.canvas_orig.create_image(0, 0, anchor=tk.NW, image=orig_disp)
        self.canvas_orig.image = orig_disp

        self.canvas_res.delete("all")
        self.canvas_res.create_image(0, 0, anchor=tk.NW, image=res_disp)
        self.canvas_res.image = res_disp

        for roi in var_state["rois"]:
            x1, y1, x2, y2, r_type = roi
            color = "#27ae60" if r_type == "detail" else "#e74c3c"
            self.canvas_res.create_rectangle(
                x1 * scale, y1 * scale, x2 * scale, y2 * scale,
                outline=color, width=2, dash=(4, 2)
            )

    def on_mouse_down(self, event):
        if self.brush_mode.get() == "none":
            return
        self.rect_start = (event.x, event.y)
        color = "#27ae60" if self.brush_mode.get() == "detail" else "#e74c3c"
        self.current_rect_id = self.canvas_res.create_rectangle(
            event.x, event.y, event.x, event.y, outline=color, width=2
        )

    def on_mouse_drag(self, event):
        if self.rect_start and self.current_rect_id:
            self.canvas_res.coords(self.current_rect_id, self.rect_start[0], self.rect_start[1], event.x, event.y)

    def on_mouse_up(self, event):
        if not self.rect_start or self.brush_mode.get() == "none":
            return

        x1_disp, y1_disp = self.rect_start
        x2_disp, y2_disp = event.x, event.y
        self.rect_start = None

        s = self.display_scale if self.display_scale > 0 else 1.0
        item, var_state = self.get_active_variant_state()
        h, w = item["original_img"].shape[:2]

        x1 = int(np.clip(min(x1_disp, x2_disp) / s, 0, w))
        x2 = int(np.clip(max(x1_disp, x2_disp) / s, 0, w))
        y1 = int(np.clip(min(y1_disp, y2_disp) / s, 0, h))
        y2 = int(np.clip(max(y1_disp, y2_disp) / s, 0, h))

        if (x2 - x1) < 5 or (y2 - y1) < 5:
            return

        mode = self.brush_mode.get()
        if mode == "detail":
            var_state["detail_mask"][y1:y2, x1:x2] = 1.0
            var_state["clean_mask"][y1:y2, x1:x2] = 0.0
        elif mode == "clean":
            var_state["clean_mask"][y1:y2, x1:x2] = 1.0
            var_state["detail_mask"][y1:y2, x1:x2] = 0.0

        var_state["rois"].append((x1, y1, x2, y2, mode))
        self.reprocess_current_image()

    def commit_current_rois(self):
        _, var_state = self.get_active_variant_state()
        var_state["committed_img"] = var_state["result_img"].copy()
        var_state["detail_mask"].fill(0.0)
        var_state["clean_mask"].fill(0.0)
        var_state["rois"].clear()
        self.render_current_pair()

    def reset_to_initial(self):
        _, var_state = self.get_active_variant_state()
        var_state["detail_mask"].fill(0.0)
        var_state["clean_mask"].fill(0.0)
        var_state["rois"].clear()
        var_state["committed_img"] = var_state["initial_img"].copy()
        var_state["result_img"] = var_state["initial_img"].copy()
        self.render_current_pair()

    def reprocess_current_image(self):
        item, var_state = self.get_active_variant_state()
        sketch_p = {
            "blur_size": 9,
            "blur_sigma": 2.5,
            "stroke_darkness": self.slider_darkness.get(),
            "edge_weight": self.slider_edge.get(),
            "shading_depth": self.slider_shading.get()
        }
        color_p = {
            "smooth_radius": 4,
            "color_sigma": self.slider_color_sigma.get(),
            "color_levels": 14,
            "stroke_darkness": self.slider_darkness.get(),
            "edge_weight": self.slider_edge.get()
        }

        if not var_state["rois"]:
            art_img, _, _ = process_single_image(
                item["original_img"],
                mode=var_state["mode"],
                sketch_params=sketch_p,
                color_params=color_p
            )
            var_state["committed_img"] = art_img.copy()
            var_state["result_img"] = art_img
            self.render_current_pair()
            return

        new_full_art, _, _ = process_single_image(
            item["original_img"],
            mode=var_state["mode"],
            sketch_params=sketch_p,
            color_params=color_p,
            detail_mask=var_state["detail_mask"],
            clean_mask=var_state["clean_mask"]
        )

        h, w = item["original_img"].shape[:2]
        roi_mask = np.zeros((h, w), dtype=bool)
        for (x1, y1, x2, y2, _) in var_state["rois"]:
            roi_mask[y1:y2, x1:x2] = True

        updated_img = var_state["committed_img"].copy()
        updated_img[roi_mask] = new_full_art[roi_mask]

        var_state["result_img"] = updated_img
        self.render_current_pair()

    def prev_image(self):
        if self.current_idx > 0:
            self.current_idx -= 1
            self.render_current_pair()

    def next_image(self):
        if self.current_idx < len(self.converted_results) - 1:
            self.current_idx += 1
            self.render_current_pair()

    def save_current_image(self):
        item, var_state = self.get_active_variant_state()
        base_name = os.path.splitext(item["file_name"])[0]
        prefix = "sketch" if item["selected_variant"] == "sketch" else "colored_sketch"
        save_path = filedialog.asksaveasfilename(
            initialfile=f"{prefix}_{base_name}.png",
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png"), ("JPEG Image", "*.jpg"), ("WEBP Image", "*.webp")]
        )
        if save_path:
            save_image(var_state["result_img"], save_path)
            messagebox.showinfo("Thành công", f"Đã lưu ảnh tại:\n{save_path}")

    def save_all_results(self):
        out_dir = "outputs"
        if not os.path.exists(out_dir):
            os.makedirs(out_dir)

        total_saved = 0
        for item in self.converted_results:
            base_name = os.path.splitext(item["file_name"])[0]
            for var_key, var_state in item["variants"].items():
                prefix = "sketch" if var_key == "sketch" else "colored_sketch"
                out_path = os.path.join(out_dir, f"{prefix}_{base_name}.png")
                save_image(var_state["result_img"], out_path)
                total_saved += 1

        messagebox.showinfo(
            "Hoàn tất",
            f"Đã lưu toàn bộ {total_saved} tác phẩm (gồm cả bản chì đen trắng & chì màu) vào thư mục '{out_dir}/'!"
        )

    def clear_container(self):
        for widget in self.main_container.winfo_children():
            widget.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = ArtConverterApp(root)
    root.mainloop()