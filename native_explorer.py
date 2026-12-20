import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image, ImageTk

from room_analysis import load_room_data


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

FEATURE_FOLDER = ROOT / "features"
GRID_FOLDER = ROOT / "grid_orders"

PAGE_SIZE = 20

FURNITURE_COLUMNS = 4
ROOM_COLUMNS = 3

IMAGE_SIZE = (150, 135)
DETAIL_IMAGE_SIZE = (260, 210)
ROOM_IMAGE_SIZE = (760, 330)


# ============================================================
# 2. DESIGN COLOURS
# ============================================================

COLORS = {
    "cream": "#F6F3EC",
    "white": "#FFFFFF",
    "forest": "#173E32",
    "green": "#315D48",
    "sage": "#DCE6D9",
    "light_sage": "#EDF1EA",
    "ink": "#27372F",
    "muted": "#718078",
    "border": "#E3E7DF",
    "accent": "#C18B62",
    "soft": "#F0EEE7"
}

FONT = "Segoe UI"


# ============================================================
# 3. FEATURE CONFIGURATION
# ============================================================

FEATURE_CONFIG = {

    "Colour Histogram": (
        "colour_histograms.npy",
        "feature_metadata.csv"
    ),

    "HOG": (
        "hog_features.npy",
        "feature_metadata.csv"
    ),

    "CLIP": (
        "clip_embeddings.npy",
        "clip_metadata.csv"
    )
}

feature_cache = {}


# ============================================================
# 4. GENERAL HELPER FUNCTIONS
# ============================================================

def clean_text(value, fallback="Not specified"):

    if pd.isna(value):
        return fallback

    value = str(value).strip()

    if value.lower() in ["", "nan", "none"]:
        return fallback

    return value


# ============================================================
# 5. SCROLLABLE FRAME
# ============================================================

class ScrollableFrame(tk.Frame):

    instances = []
    wheel_binding_created = False

    def __init__(self, parent, bg):

        super().__init__(
            parent,
            bg=bg
        )

        self.instances.append(self)

        self.canvas = tk.Canvas(
            self,
            bg=bg,
            highlightthickness=0,
            yscrollincrement=25
        )

        self.scrollbar = ttk.Scrollbar(
            self,
            orient="vertical",
            command=self.canvas.yview
        )

        self.inner = tk.Frame(
            self.canvas,
            bg=bg
        )

        self.window_id = self.canvas.create_window(
            (0, 0),
            window=self.inner,
            anchor="nw"
        )

        self.inner.bind(
            "<Configure>",
            self.update_scroll_region
        )

        self.canvas.bind(
            "<Configure>",
            self.resize_inner
        )

        self.canvas.configure(
            yscrollcommand=self.scrollbar.set
        )

        self.canvas.pack(
            side="left",
            fill="both",
            expand=True
        )

        self.scrollbar.pack(
            side="right",
            fill="y"
        )

        # Bind mouse wheel once for the entire application.

        if not ScrollableFrame.wheel_binding_created:

            root = self.winfo_toplevel()

            root.bind_all(
                "<MouseWheel>",
                ScrollableFrame.handle_mousewheel,
                add="+"
            )

            root.bind_all(
                "<Button-4>",
                ScrollableFrame.handle_mousewheel,
                add="+"
            )

            root.bind_all(
                "<Button-5>",
                ScrollableFrame.handle_mousewheel,
                add="+"
            )

            ScrollableFrame.wheel_binding_created = True

    def update_scroll_region(self, event=None):

        self.canvas.configure(
            scrollregion=self.canvas.bbox("all")
        )

    def resize_inner(self, event):

        self.canvas.itemconfigure(
            self.window_id,
            width=event.width
        )

    @classmethod
    def handle_mousewheel(cls, event):

        # Only scroll the currently visible tab.

        visible_frames = [
            frame
            for frame in cls.instances
            if frame.winfo_exists() and frame.winfo_viewable()
        ]

        if not visible_frames:
            return

        frame = visible_frames[-1]

        if getattr(event, "num", None) == 4:

            amount = -3

        elif getattr(event, "num", None) == 5:

            amount = 3

        else:

            amount = int(-event.delta / 120 * 3)

            if amount == 0:

                amount = -1 if event.delta > 0 else 1

        frame.canvas.yview_scroll(
            amount,
            "units"
        )

        return "break"


# ============================================================
# 6. MAIN APPLICATION
# ============================================================

class FurnitureExplorer:

    def __init__(self, root):

        self.root = root

        self.root.title(
            "Furniture Intelligence Explorer"
        )

        self.root.geometry("1500x950")
        self.root.minsize(1150, 750)

        self.root.configure(
            bg=COLORS["cream"]
        )

        # ----------------------------------------------------
        # FURNITURE STATE
        # ----------------------------------------------------

        self.page = 0

        self.selected_product = None

        self.current_view = pd.DataFrame()

        self.similar_results = None

        self.showing_similar = False

        self.image_references = []

        # ----------------------------------------------------
        # ROOM STATE
        # ----------------------------------------------------

        self.selected_room_path = None

        self.room_selected_product = None

        # ----------------------------------------------------
        # FILTER VARIABLES
        # ----------------------------------------------------

        self.arrangement_var = tk.StringVar(
            value="Original"
        )

        self.category_var = tk.StringVar(
            value="All categories"
        )

        self.search_var = tk.StringVar()

        self.method_var = tk.StringVar(
            value="CLIP"
        )

        self.room_var = tk.StringVar()

        self.room_category_var = tk.StringVar(
            value="All categories"
        )

        self.room_search_var = tk.StringVar()

        # ----------------------------------------------------
        # LOAD DATA
        # ----------------------------------------------------

        try:

            self.load_data()

        except Exception as e:

            messagebox.showerror(
                "Data Loading Error",
                str(e)
            )

            self.root.destroy()

            return

        # ----------------------------------------------------
        # BUILD APPLICATION
        # ----------------------------------------------------

        self.configure_styles()

        self.build_interface()

        self.load_gallery()

        if self.room_names:

            self.room_var.set(
                self.room_names[0]
            )

            self.selected_room_path = (
                self.room_name_to_path[self.room_names[0]]
            )

            self.update_room_display()

    # ========================================================
    # 7. LOAD DATA
    # ========================================================

    def load_data(self):

        # Product data

        self.products = pd.read_csv(
            ROOT / "prepared_products.csv",
            dtype={"product_id": str}
        )

        self.products = self.products.drop_duplicates(
            subset=["product_id"]
        ).copy()

        required_columns = [
            "name",
            "category",
            "color",
            "size",
            "description",
            "thumbnail_path"
        ]

        for column in required_columns:

            if column not in self.products.columns:

                self.products[column] = ""

            self.products[column] = (
                self.products[column]
                .fillna("")
                .astype(str)
            )

        self.product_lookup = self.products.set_index(
            "product_id",
            drop=False
        )

        # Grid arrangements

        self.arrangements = {

            "Original": pd.read_csv(
                GRID_FOLDER / "original_order.csv",
                dtype={"product_id": str}
            ),

            "Random": pd.read_csv(
                GRID_FOLDER / "random_order.csv",
                dtype={"product_id": str}
            ),

            "Similarity-based": pd.read_csv(
                GRID_FOLDER / "similarity_order.csv",
                dtype={"product_id": str}
            )
        }

        # Room data

        self.rooms, self.room_products = load_room_data()

        self.room_products = self.room_products.copy()

        self.room_products["product_id"] = (
            self.room_products["product_id"].astype(str)
        )

        self.room_lookup = self.rooms.set_index(
            "room_path"
        ).to_dict("index")

        # Room names

        self.room_names = []

        self.room_name_to_path = {}

        for _, row in self.rooms.iterrows():

            room_path = str(row["room_path"])

            room_name = str(
                row.get("room_name", Path(room_path).stem)
            )

            self.room_names.append(room_name)

            self.room_name_to_path[room_name] = room_path

        # Categories

        self.categories = sorted(
            self.products["category"].dropna().unique().tolist()
        )

    # ========================================================
    # 8. STYLING
    # ========================================================

    def configure_styles(self):

        style = ttk.Style()

        style.theme_use("clam")

        style.configure(
            "TFrame",
            background=COLORS["cream"]
        )

        style.configure(
            "TLabel",
            background=COLORS["cream"],
            foreground=COLORS["ink"],
            font=(FONT, 10)
        )

        style.configure(
            "Heading.TLabel",
            background=COLORS["cream"],
            foreground=COLORS["forest"],
            font=(FONT, 17, "bold")
        )

        style.configure(
            "Subheading.TLabel",
            background=COLORS["cream"],
            foreground=COLORS["forest"],
            font=(FONT, 11, "bold")
        )

        style.configure(
            "TCombobox",
            fieldbackground=COLORS["white"],
            background=COLORS["white"],
            foreground=COLORS["forest"],
            padding=7
        )

        style.map(
            "TCombobox",
            fieldbackground=[
                ("readonly", COLORS["white"])
            ],
            foreground=[
                ("readonly", COLORS["forest"])
            ]
        )

        style.configure(
            "TNotebook",
            background=COLORS["cream"],
            borderwidth=0
        )

        style.configure(
            "TNotebook.Tab",
            background=COLORS["sage"],
            foreground=COLORS["forest"],
            padding=(20, 11),
            font=(FONT, 10, "bold")
        )

        style.map(
            "TNotebook.Tab",
            background=[
                ("selected", COLORS["forest"])
            ],
            foreground=[
                ("selected", COLORS["white"])
            ]
        )

    def make_button(
        self,
        parent,
        text,
        command,
        primary=True,
        width=None
    ):

        if primary:

            background = COLORS["green"]
            hover = COLORS["forest"]
            foreground = COLORS["white"]

        else:

            background = COLORS["sage"]
            hover = "#C9D9C9"
            foreground = COLORS["forest"]

        button = tk.Button(
            parent,
            text=text,
            command=command,
            bg=background,
            fg=foreground,
            activebackground=hover,
            activeforeground=foreground,
            relief="flat",
            borderwidth=0,
            cursor="hand2",
            font=(FONT, 9, "bold"),
            padx=13,
            pady=8,
            width=width
        )

        button.bind(
            "<Enter>",
            lambda event: button.config(bg=hover)
        )

        button.bind(
            "<Leave>",
            lambda event: button.config(bg=background)
        )

        return button

    def make_heading(self, parent, text):

        return tk.Label(
            parent,
            text=text,
            bg=COLORS["cream"],
            fg=COLORS["forest"],
            font=(FONT, 16, "bold")
        )

    def make_caption(self, parent, text):

        return tk.Label(
            parent,
            text=text,
            bg=COLORS["cream"],
            fg=COLORS["muted"],
            font=(FONT, 9)
        )

    # ========================================================
    # 9. BUILD MAIN INTERFACE
    # ========================================================

    def build_interface(self):

        # ----------------------------------------------------
        # HERO HEADER
        # ----------------------------------------------------

        header = tk.Frame(
            self.root,
            bg=COLORS["forest"],
            height=150
        )

        header.pack(
            fill="x"
        )

        header.pack_propagate(False)

        header_content = tk.Frame(
            header,
            bg=COLORS["forest"]
        )

        header_content.pack(
            fill="both",
            expand=True,
            padx=35,
            pady=23
        )

        tk.Label(
            header_content,
            text="VISUAL INTELLIGENCE STUDIO",
            bg=COLORS["forest"],
            fg="#C6D8C9",
            font=(FONT, 9, "bold")
        ).pack(anchor="w")

        tk.Label(
            header_content,
            text="Furniture Intelligence Explorer",
            bg=COLORS["forest"],
            fg=COLORS["white"],
            font=(FONT, 24, "bold")
        ).pack(anchor="w", pady=(5, 3))

        tk.Label(
            header_content,
            text=(
                "Discover furniture  •  Explore visual similarities  "
                "•  Understand interior spaces"
            ),
            bg=COLORS["forest"],
            fg="#E4EDE5",
            font=(FONT, 10)
        ).pack(anchor="w")

        # ----------------------------------------------------
        # NOTEBOOK TABS
        # ----------------------------------------------------

        self.notebook = ttk.Notebook(
            self.root
        )

        self.notebook.pack(
            fill="both",
            expand=True,
            padx=18,
            pady=15
        )

        self.furniture_tab = tk.Frame(
            self.notebook,
            bg=COLORS["cream"]
        )

        self.room_tab = tk.Frame(
            self.notebook,
            bg=COLORS["cream"]
        )

        self.about_tab = tk.Frame(
            self.notebook,
            bg=COLORS["cream"]
        )

        self.notebook.add(
            self.furniture_tab,
            text="  Furniture Explorer  "
        )

        self.notebook.add(
            self.room_tab,
            text="  Room Explorer  "
        )

        self.notebook.add(
            self.about_tab,
            text="  About the Project  "
        )

        # ----------------------------------------------------
        # FULL-PAGE SCROLLING
        # ----------------------------------------------------

        self.furniture_page_scroll = ScrollableFrame(
            self.furniture_tab,
            COLORS["cream"]
        )

        self.furniture_page_scroll.pack(
            fill="both",
            expand=True
        )

        self.furniture_content = (
            self.furniture_page_scroll.inner
        )

        self.room_page_scroll = ScrollableFrame(
            self.room_tab,
            COLORS["cream"]
        )

        self.room_page_scroll.pack(
            fill="both",
            expand=True
        )

        self.room_content = (
            self.room_page_scroll.inner
        )

        self.about_page_scroll = ScrollableFrame(
            self.about_tab,
            COLORS["cream"]
        )

        self.about_page_scroll.pack(
            fill="both",
            expand=True
        )

        self.about_content = (
            self.about_page_scroll.inner
        )

        # ----------------------------------------------------
        # BUILD ALL THREE INTERFACES
        # ----------------------------------------------------

        self.build_furniture_tab()

        self.build_room_tab()

        self.build_about_tab()

        # ----------------------------------------------------
        # FOOTER
        # ----------------------------------------------------

        footer = tk.Frame(
            self.root,
            bg=COLORS["cream"],
            height=32
        )

        footer.pack(
            fill="x"
        )

        tk.Label(
            footer,
            text=(
                "Furniture Intelligence Explorer  |  "
                "Visual Intelligence Studio Mini Project"
            ),
            bg=COLORS["cream"],
            fg=COLORS["muted"],
            font=(FONT, 8)
        ).pack(pady=7)

    # ========================================================
    # 10. FURNITURE EXPLORER TAB
    # ========================================================

    def build_furniture_tab(self):

        tab = self.furniture_content

        # TITLE

        title_area = tk.Frame(
            tab,
            bg=COLORS["cream"]
        )

        title_area.pack(
            fill="x",
            padx=18,
            pady=(15, 8)
        )

        self.make_heading(
            title_area,
            "Explore IKEA Furniture"
        ).pack(anchor="w")

        self.make_caption(
            title_area,
            "Browse the collection and experiment with visual similarity."
        ).pack(anchor="w", pady=3)

        # FILTER BAR

        filters = tk.Frame(
            tab,
            bg=COLORS["white"],
            highlightbackground=COLORS["border"],
            highlightthickness=1
        )

        filters.pack(
            fill="x",
            padx=18,
            pady=8
        )

        tk.Label(
            filters,
            text="Arrangement",
            bg=COLORS["white"],
            fg=COLORS["muted"],
            font=(FONT, 9, "bold")
        ).pack(
            side="left",
            padx=(12, 5)
        )

        arrangement_box = ttk.Combobox(
            filters,
            textvariable=self.arrangement_var,
            values=[
                "Original",
                "Random",
                "Similarity-based"
            ],
            state="readonly",
            width=17
        )

        arrangement_box.pack(
            side="left",
            padx=5,
            pady=12
        )

        arrangement_box.bind(
            "<<ComboboxSelected>>",
            self.filter_changed
        )

        tk.Label(
            filters,
            text="Category",
            bg=COLORS["white"],
            fg=COLORS["muted"],
            font=(FONT, 9, "bold")
        ).pack(
            side="left",
            padx=(12, 5)
        )

        category_box = ttk.Combobox(
            filters,
            textvariable=self.category_var,
            values=["All categories"] + self.categories,
            state="readonly",
            width=22
        )

        category_box.pack(
            side="left",
            padx=5,
            pady=12
        )

        category_box.bind(
            "<<ComboboxSelected>>",
            self.filter_changed
        )

        tk.Label(
            filters,
            text="Search",
            bg=COLORS["white"],
            fg=COLORS["muted"],
            font=(FONT, 9, "bold")
        ).pack(
            side="left",
            padx=(12, 5)
        )

        search_entry = ttk.Entry(
            filters,
            textvariable=self.search_var,
            width=22
        )

        search_entry.pack(
            side="left",
            padx=5,
            pady=12
        )

        search_entry.bind(
            "<Return>",
            self.filter_changed
        )

        self.make_button(
            filters,
            "Search",
            self.filter_changed
        ).pack(
            side="left",
            padx=5
        )

        self.make_button(
            filters,
            "Clear",
            self.clear_filters,
            primary=False
        ).pack(
            side="left",
            padx=5
        )

        # MAIN CONTENT

        content = tk.Frame(
            tab,
            bg=COLORS["cream"]
        )

        content.pack(
            fill="x",
            expand=True,
            padx=18,
            pady=8
        )

        # DETAILS PANEL

        self.details_panel = tk.Frame(
            content,
            bg=COLORS["white"],
            width=325,
            highlightbackground=COLORS["border"],
            highlightthickness=1
        )

        self.details_panel.pack(
            side="right",
            fill="y",
            padx=(15, 0)
        )

        self.details_panel.pack_propagate(False)

        self.build_furniture_details_panel()

        # GALLERY PANEL

        gallery_panel = tk.Frame(
            content,
            bg=COLORS["cream"]
        )

        gallery_panel.pack(
            side="left",
            fill="both",
            expand=True
        )

        self.gallery_status = tk.Label(
            gallery_panel,
            text="Furniture Collection",
            bg=COLORS["cream"],
            fg=COLORS["forest"],
            font=(FONT, 12, "bold")
        )

        self.gallery_status.pack(
            anchor="w",
            pady=10
        )

        self.gallery_grid = tk.Frame(
            gallery_panel,
            bg=COLORS["cream"]
        )

        self.gallery_grid.pack(
            fill="x",
            expand=False
        )

        # PAGINATION

        pagination = tk.Frame(
            gallery_panel,
            bg=COLORS["cream"]
        )

        pagination.pack(
            pady=14
        )

        self.make_button(
            pagination,
            "← Previous",
            self.previous_page,
            primary=False
        ).pack(
            side="left",
            padx=7
        )

        self.page_label = tk.Label(
            pagination,
            text="Page 1",
            bg=COLORS["cream"],
            fg=COLORS["forest"],
            font=(FONT, 9, "bold")
        )

        self.page_label.pack(
            side="left",
            padx=15
        )

        self.make_button(
            pagination,
            "Next →",
            self.next_page
        ).pack(
            side="left",
            padx=7
        )

    # ========================================================
    # 11. FURNITURE DETAILS PANEL
    # ========================================================

    def build_furniture_details_panel(self):

        panel = self.details_panel

        tk.Label(
            panel,
            text="PRODUCT DETAILS",
            bg=COLORS["white"],
            fg=COLORS["forest"],
            font=(FONT, 10, "bold")
        ).pack(
            anchor="w",
            padx=15,
            pady=(16, 5)
        )

        self.detail_image = tk.Label(
            panel,
            text="Select a product",
            bg=COLORS["light_sage"],
            fg=COLORS["muted"],
            height=11
        )

        self.detail_image.pack(
            fill="x",
            padx=13,
            pady=8
        )

        self.detail_name = tk.Label(
            panel,
            text="No product selected",
            bg=COLORS["white"],
            fg=COLORS["forest"],
            font=(FONT, 12, "bold"),
            wraplength=275,
            justify="left"
        )

        self.detail_name.pack(
            anchor="w",
            padx=15,
            pady=5
        )

        self.detail_text = tk.Text(
            panel,
            width=32,
            height=11,
            wrap="word",
            font=(FONT, 9),
            bg=COLORS["white"],
            fg=COLORS["ink"],
            relief="flat",
            padx=10,
            pady=5,
            state="disabled"
        )

        self.detail_text.pack(
            fill="x",
            padx=8,
            pady=5
        )

        tk.Label(
            panel,
            text="VISUAL SIMILARITY",
            bg=COLORS["white"],
            fg=COLORS["forest"],
            font=(FONT, 9, "bold")
        ).pack(
            anchor="w",
            padx=15,
            pady=(15, 5)
        )

        tk.Label(
            panel,
            text="Similarity method",
            bg=COLORS["white"],
            fg=COLORS["muted"],
            font=(FONT, 9)
        ).pack(
            anchor="w",
            padx=15
        )

        self.method_box = ttk.Combobox(
            panel,
            textvariable=self.method_var,
            values=list(FEATURE_CONFIG.keys()),
            state="readonly",
            width=27
        )

        self.method_box.pack(
            fill="x",
            padx=13,
            pady=5
        )

        self.make_button(
            panel,
            "Find Similar Products",
            self.find_similar
        ).pack(
            fill="x",
            padx=13,
            pady=7
        )

        self.make_button(
            panel,
            "← Back to Full Gallery",
            self.back_to_gallery,
            primary=False
        ).pack(
            fill="x",
            padx=13,
            pady=5
        )

        tk.Label(
            panel,
            text="Similarity results use cosine similarity.",
            bg=COLORS["white"],
            fg=COLORS["muted"],
            font=(FONT, 8),
            wraplength=260
        ).pack(
            anchor="w",
            padx=15,
            pady=5
        )

    # ========================================================
    # 12. FURNITURE FILTERING
    # ========================================================

    def filter_changed(self, event=None):

        self.selected_product = None

        self.showing_similar = False

        self.similar_results = None

        self.page = 0

        self.load_gallery()

        self.update_furniture_details()

    def clear_filters(self):

        self.arrangement_var.set("Original")

        self.category_var.set("All categories")

        self.search_var.set("")

        self.filter_changed()

    def back_to_gallery(self):

        self.selected_product = None

        self.showing_similar = False

        self.similar_results = None

        self.page = 0

        self.load_gallery()

        self.update_furniture_details()

    # ========================================================
    # 13. GET FURNITURE DATA
    # ========================================================

    def get_furniture_data(self):

        if self.showing_similar:

            if self.similar_results is None:

                return pd.DataFrame()

            df = self.similar_results.copy()

        else:

            arrangement = self.arrangement_var.get()

            order_df = self.arrangements[arrangement]

            ids = (
                order_df["product_id"]
                .astype(str)
                .tolist()
            )

            valid_ids = [
                pid for pid in ids
                if pid in self.product_lookup.index
            ]

            df = self.product_lookup.loc[
                valid_ids
            ].copy()

            df = df.reset_index(drop=True)

        # Category filter

        category = self.category_var.get()

        if category != "All categories":

            df = df[
                df["category"] == category
            ]

        # Search filter

        query = self.search_var.get().strip()

        if query:

            mask = pd.Series(
                False,
                index=df.index
            )

            for column in [
                "product_id",
                "name",
                "category",
                "color",
                "description"
            ]:

                if column in df.columns:

                    mask |= df[column].astype(str).str.contains(
                        query,
                        case=False,
                        regex=False,
                        na=False
                    )

            df = df[mask]

        return df.reset_index(drop=True)

    # ========================================================
    # 14. LOAD GALLERY
    # ========================================================

    def load_gallery(self):

        self.current_view = self.get_furniture_data()

        self.render_gallery()

    # ========================================================
    # 15. RENDER GALLERY
    # ========================================================

    def render_gallery(self):

        frame = self.gallery_grid

        for widget in frame.winfo_children():
            widget.destroy()

        self.image_references = []

        total = len(self.current_view)

        total_pages = max(
            1,
            (total + PAGE_SIZE - 1) // PAGE_SIZE
        )

        self.page = min(
            self.page,
            total_pages - 1
        )

        start = self.page * PAGE_SIZE

        end = start + PAGE_SIZE

        visible = self.current_view.iloc[start:end]

        for column in range(FURNITURE_COLUMNS):

            frame.columnconfigure(
                column,
                weight=1
            )

        for position, (_, product) in enumerate(
            visible.iterrows()
        ):

            grid_row = position // FURNITURE_COLUMNS

            grid_col = position % FURNITURE_COLUMNS

            self.create_furniture_card(
                frame,
                product,
                grid_row,
                grid_col
            )

        if self.showing_similar:

            heading = "Visually Similar Products"

        else:

            heading = self.arrangement_var.get() + " Arrangement"

        self.gallery_status.config(
            text=(
                f"{heading}  |  "
                f"{len(visible)} of {total} products"
            )
        )

        self.page_label.config(
            text=f"Page {self.page + 1} of {total_pages}"
        )

    # ========================================================
    # 16. CREATE FURNITURE CARD
    # ========================================================

    def create_furniture_card(
        self,
        parent,
        product,
        row,
        col
    ):

        card = tk.Frame(
            parent,
            bg=COLORS["white"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
            width=205,
            height=290
        )

        card.grid(
            row=row,
            column=col,
            padx=6,
            pady=6,
            sticky="nsew"
        )

        card.grid_propagate(False)

        photo = self.load_thumbnail(
            product.get("thumbnail_path"),
            IMAGE_SIZE
        )

        image_label = tk.Label(
            card,
            image=photo if photo else "",
            text="Image unavailable" if photo is None else "",
            bg=COLORS["light_sage"],
            fg=COLORS["muted"]
        )

        image_label.image = photo

        image_label.pack(
            fill="x",
            padx=10,
            pady=(10, 6)
        )

        if photo is not None:

            self.image_references.append(photo)

        tk.Label(
            card,
            text=clean_text(product.get("name")),
            bg=COLORS["white"],
            fg=COLORS["forest"],
            font=(FONT, 9, "bold"),
            wraplength=180,
            justify="center"
        ).pack(
            fill="x",
            padx=8,
            pady=3
        )

        tk.Label(
            card,
            text=clean_text(product.get("category")),
            bg=COLORS["white"],
            fg=COLORS["muted"],
            font=(FONT, 8),
            wraplength=180
        ).pack(pady=2)

        tk.Label(
            card,
            text=f"ID: {product['product_id']}",
            bg=COLORS["white"],
            fg=COLORS["muted"],
            font=(FONT, 8)
        ).pack(pady=2)

        if "similarity" in product.index:

            tk.Label(
                card,
                text=f"Similarity: {product['similarity']:.4f}",
                bg=COLORS["white"],
                fg=COLORS["green"],
                font=(FONT, 8, "bold")
            ).pack(pady=2)

        self.make_button(
            card,
            "View Product",
            lambda p=product: self.select_product(p)
        ).pack(
            fill="x",
            padx=10,
            pady=(5, 10)
        )

    # ========================================================
    # 17. IMAGE LOADING
    # ========================================================

    def get_image_path(self, relative_path):

        if relative_path is None:
            return None

        relative_path = str(relative_path).strip()

        if relative_path.lower() in ["", "nan", "none"]:
            return None

        path = Path(relative_path)

        if not path.is_absolute():

            path = ROOT / path

        return path if path.is_file() else None

    def load_thumbnail(
        self,
        relative_path,
        size
    ):

        path = self.get_image_path(relative_path)

        if path is None:
            return None

        try:

            with Image.open(path) as img:

                img = img.convert("RGB")

                img.thumbnail(
                    size,
                    Image.Resampling.LANCZOS
                )

                canvas = Image.new(
                    "RGB",
                    size,
                    COLORS["white"]
                )

                x = (size[0] - img.width) // 2

                y = (size[1] - img.height) // 2

                canvas.paste(
                    img,
                    (x, y)
                )

                return ImageTk.PhotoImage(canvas)

        except Exception:

            return None

    # ========================================================
    # 18. SELECT FURNITURE PRODUCT
    # ========================================================

    def select_product(self, product):

        self.selected_product = product.copy()

        self.update_furniture_details()

    # ========================================================
    # 19. UPDATE FURNITURE DETAILS
    # ========================================================

    def update_furniture_details(self):

        product = self.selected_product

        if product is None:

            self.detail_image.config(
                image="",
                text="Select a product",
                bg=COLORS["light_sage"]
            )

            self.detail_image.image = None

            self.detail_name.config(
                text="No product selected"
            )

            self.set_text(
                self.detail_text,
                "Choose a product from the gallery to view its details."
            )

            return

        photo = self.load_thumbnail(
            product.get("thumbnail_path"),
            DETAIL_IMAGE_SIZE
        )

        self.detail_image.config(
            image=photo if photo else "",
            text="Image unavailable" if photo is None else "",
            bg=COLORS["light_sage"]
        )

        self.detail_image.image = photo

        self.detail_name.config(
            text=clean_text(product.get("name"))
        )

        information = (
            f"Product ID: {product['product_id']}\n\n"
            f"Category: {clean_text(product.get('category'))}\n\n"
            f"Colour: {clean_text(product.get('color'))}\n\n"
            f"Size: {clean_text(product.get('size'))}\n\n"
            f"Description:\n"
            f"{clean_text(product.get('description'), 'Not available.')}"
        )

        self.set_text(
            self.detail_text,
            information
        )

    def set_text(self, widget, text):

        widget.config(state="normal")

        widget.delete("1.0", tk.END)

        widget.insert(
            tk.END,
            text
        )

        widget.config(state="disabled")

    # ========================================================
    # 20. LOAD FEATURE DATA
    # ========================================================

    def get_features(self, method):

        if method in feature_cache:

            return feature_cache[method]

        feature_file, metadata_file = FEATURE_CONFIG[method]

        features = np.load(
            FEATURE_FOLDER / feature_file
        )

        metadata = pd.read_csv(
            FEATURE_FOLDER / metadata_file,
            dtype={"product_id": str}
        )

        if len(features) != len(metadata):

            raise ValueError(
                f"{method}: feature and metadata lengths do not match."
            )

        metadata["product_id"] = (
            metadata["product_id"].astype(str)
        )

        norms = np.linalg.norm(
            features,
            axis=1,
            keepdims=True
        )

        features = features / np.maximum(
            norms,
            1e-12
        )

        feature_cache[method] = (
            features,
            metadata
        )

        return feature_cache[method]

    # ========================================================
    # 21. SIMILARITY SEARCH
    # ========================================================

    def find_similar(self):

        if self.selected_product is None:

            messagebox.showinfo(
                "Select a Product",
                "Please select a product before searching for similar furniture."
            )

            return

        method = self.method_var.get()

        product_id = str(
            self.selected_product["product_id"]
        )

        try:

            self.root.config(cursor="watch")

            self.root.update_idletasks()

            features, metadata = self.get_features(method)

            matches = np.where(
                metadata["product_id"].values == product_id
            )[0]

            if len(matches) == 0:

                raise ValueError(
                    "The selected product was not found in the feature data."
                )

            query_index = matches[0]

            scores = (
                features @ features[query_index]
            )

            scores[query_index] = -np.inf

            top_indices = np.argsort(scores)[::-1][:20]

            result_ids = (
                metadata.iloc[top_indices]["product_id"]
                .astype(str)
                .tolist()
            )

            score_values = scores[top_indices]

            score_map = dict(
                zip(result_ids, score_values)
            )

            results = self.products[
                self.products["product_id"].isin(result_ids)
            ].copy()

            results["similarity"] = (
                results["product_id"].map(score_map)
            )

            results = results.sort_values(
                "similarity",
                ascending=False
            )

            self.similar_results = results.reset_index(drop=True)

            self.showing_similar = True

            self.page = 0

            self.load_gallery()

            self.root.config(cursor="")

        except Exception as e:

            self.root.config(cursor="")

            messagebox.showerror(
                "Similarity Search Error",
                str(e)
            )

    # ========================================================
    # 22. FURNITURE PAGINATION
    # ========================================================

    def previous_page(self):

        if self.page > 0:

            self.page -= 1

            self.render_gallery()

    def next_page(self):

        total_pages = max(
            1,
            (len(self.current_view) + PAGE_SIZE - 1) // PAGE_SIZE
        )

        if self.page < total_pages - 1:

            self.page += 1

            self.render_gallery()

    # ========================================================
    # 23. ROOM EXPLORER TAB
    # ========================================================

    def build_room_tab(self):

        tab = self.room_content

        # TITLE

        title_area = tk.Frame(
            tab,
            bg=COLORS["cream"]
        )

        title_area.pack(
            fill="x",
            padx=18,
            pady=(15, 8)
        )

        self.make_heading(
            title_area,
            "Explore Interior Spaces"
        ).pack(anchor="w")

        self.make_caption(
            title_area,
            "Explore IKEA room scenes and discover their associated furniture."
        ).pack(anchor="w", pady=3)

        # ROOM SELECTOR

        selector = tk.Frame(
            tab,
            bg=COLORS["white"],
            highlightbackground=COLORS["border"],
            highlightthickness=1
        )

        selector.pack(
            fill="x",
            padx=18,
            pady=8
        )

        tk.Label(
            selector,
            text="Choose an Interior",
            bg=COLORS["white"],
            fg=COLORS["forest"],
            font=(FONT, 9, "bold")
        ).pack(
            side="left",
            padx=12,
            pady=12
        )

        self.room_box = ttk.Combobox(
            selector,
            textvariable=self.room_var,
            values=self.room_names,
            state="readonly",
            width=48
        )

        self.room_box.pack(
            side="left",
            padx=8,
            pady=10
        )

        self.room_box.bind(
            "<<ComboboxSelected>>",
            self.room_changed
        )

        # ROOM PREVIEW

        preview = tk.Frame(
            tab,
            bg=COLORS["white"],
            highlightbackground=COLORS["border"],
            highlightthickness=1
        )

        preview.pack(
            fill="x",
            padx=18,
            pady=8
        )

        preview_left = tk.Frame(
            preview,
            bg=COLORS["white"]
        )

        preview_left.pack(
            side="left",
            fill="both",
            expand=True,
            padx=12,
            pady=12
        )

        self.room_image_label = tk.Label(
            preview_left,
            text="Select an interior",
            bg=COLORS["light_sage"],
            fg=COLORS["muted"]
        )

        self.room_image_label.pack(
            fill="both",
            expand=True
        )

        preview_right = tk.Frame(
            preview,
            bg=COLORS["white"],
            width=240
        )

        preview_right.pack(
            side="right",
            fill="y",
            padx=18,
            pady=15
        )

        preview_right.pack_propagate(False)

        tk.Label(
            preview_right,
            text="ROOM INFORMATION",
            bg=COLORS["white"],
            fg=COLORS["forest"],
            font=(FONT, 10, "bold")
        ).pack(
            anchor="w",
            pady=(5, 15)
        )

        self.room_name_label = tk.Label(
            preview_right,
            text="Select an interior",
            bg=COLORS["white"],
            fg=COLORS["forest"],
            font=(FONT, 11, "bold"),
            wraplength=210,
            justify="left"
        )

        self.room_name_label.pack(
            anchor="w",
            pady=5
        )

        self.room_products_metric = self.create_room_metric(
            preview_right,
            "Associated Products"
        )

        self.room_categories_metric = self.create_room_metric(
            preview_right,
            "Unique Categories"
        )

        self.room_display_metric = self.create_room_metric(
            preview_right,
            "Products Displayed"
        )

        tk.Label(
            preview_right,
            text="Based on recorded dataset relationships.",
            bg=COLORS["white"],
            fg=COLORS["muted"],
            font=(FONT, 8),
            wraplength=210,
            justify="left"
        ).pack(
            anchor="w",
            pady=12
        )

        # ROOM FILTERS

        room_filters = tk.Frame(
            tab,
            bg=COLORS["white"],
            highlightbackground=COLORS["border"],
            highlightthickness=1
        )

        room_filters.pack(
            fill="x",
            padx=18,
            pady=8
        )

        tk.Label(
            room_filters,
            text="Category",
            bg=COLORS["white"],
            fg=COLORS["muted"],
            font=(FONT, 9, "bold")
        ).pack(
            side="left",
            padx=(12, 5)
        )

        self.room_category_box = ttk.Combobox(
            room_filters,
            textvariable=self.room_category_var,
            values=["All categories"],
            state="readonly",
            width=23
        )

        self.room_category_box.pack(
            side="left",
            padx=5,
            pady=10
        )

        self.room_category_box.bind(
            "<<ComboboxSelected>>",
            self.render_room_gallery
        )

        tk.Label(
            room_filters,
            text="Search",
            bg=COLORS["white"],
            fg=COLORS["muted"],
            font=(FONT, 9, "bold")
        ).pack(
            side="left",
            padx=(12, 5)
        )

        self.room_search_entry = ttk.Entry(
            room_filters,
            textvariable=self.room_search_var,
            width=24
        )

        self.room_search_entry.pack(
            side="left",
            padx=5,
            pady=10
        )

        self.room_search_entry.bind(
            "<Return>",
            self.render_room_gallery
        )

        self.make_button(
            room_filters,
            "Search",
            self.render_room_gallery
        ).pack(
            side="left",
            padx=5
        )

        self.make_button(
            room_filters,
            "Clear",
            self.clear_room_filters,
            primary=False
        ).pack(
            side="left",
            padx=5
        )

        # ROOM GALLERY AND DETAILS

        content = tk.Frame(
            tab,
            bg=COLORS["cream"]
        )

        content.pack(
            fill="x",
            expand=True,
            padx=18,
            pady=8
        )

        self.room_detail_panel = tk.Frame(
            content,
            bg=COLORS["white"],
            width=325,
            highlightbackground=COLORS["border"],
            highlightthickness=1
        )

        self.room_detail_panel.pack(
            side="right",
            fill="y",
            padx=(15, 0)
        )

        self.room_detail_panel.pack_propagate(False)

        self.build_room_details_panel()

        gallery = tk.Frame(
            content,
            bg=COLORS["cream"]
        )

        gallery.pack(
            side="left",
            fill="both",
            expand=True
        )

        self.room_gallery_status = tk.Label(
            gallery,
            text="Furniture in this interior",
            bg=COLORS["cream"],
            fg=COLORS["forest"],
            font=(FONT, 11, "bold")
        )

        self.room_gallery_status.pack(
            anchor="w",
            pady=8
        )

        self.room_gallery_grid = tk.Frame(
            gallery,
            bg=COLORS["cream"]
        )

        self.room_gallery_grid.pack(
            fill="x",
            expand=False
        )

    # ========================================================
    # 24. ROOM METRICS
    # ========================================================

    def create_room_metric(self, parent, title):

        frame = tk.Frame(
            parent,
            bg=COLORS["light_sage"],
            padx=12,
            pady=9
        )

        frame.pack(
            fill="x",
            pady=5
        )

        tk.Label(
            frame,
            text=title,
            bg=COLORS["light_sage"],
            fg=COLORS["muted"],
            font=(FONT, 8)
        ).pack(anchor="w")

        value = tk.Label(
            frame,
            text="0",
            bg=COLORS["light_sage"],
            fg=COLORS["forest"],
            font=(FONT, 16, "bold")
        )

        value.pack(anchor="w")

        return value

    # ========================================================
    # 25. ROOM DETAILS PANEL
    # ========================================================

    def build_room_details_panel(self):

        panel = self.room_detail_panel

        tk.Label(
            panel,
            text="PRODUCT DETAILS",
            bg=COLORS["white"],
            fg=COLORS["forest"],
            font=(FONT, 10, "bold")
        ).pack(
            anchor="w",
            padx=15,
            pady=(16, 5)
        )

        self.room_detail_image = tk.Label(
            panel,
            text="Select furniture",
            bg=COLORS["light_sage"],
            fg=COLORS["muted"],
            height=11
        )

        self.room_detail_image.pack(
            fill="x",
            padx=12,
            pady=10
        )

        self.room_detail_name = tk.Label(
            panel,
            text="No product selected",
            bg=COLORS["white"],
            fg=COLORS["forest"],
            font=(FONT, 12, "bold"),
            wraplength=275,
            justify="left"
        )

        self.room_detail_name.pack(
            anchor="w",
            padx=15,
            pady=5
        )

        self.room_detail_text = tk.Text(
            panel,
            width=32,
            height=13,
            wrap="word",
            font=(FONT, 9),
            bg=COLORS["white"],
            fg=COLORS["ink"],
            relief="flat",
            padx=10,
            pady=5,
            state="disabled"
        )

        self.room_detail_text.pack(
            fill="x",
            padx=8,
            pady=5
        )

        self.make_button(
            panel,
            "Close Details",
            self.close_room_details,
            primary=False
        ).pack(
            fill="x",
            padx=13,
            pady=12
        )

    # ========================================================
    # 26. ROOM SELECTION
    # ========================================================

    def room_changed(self, event=None):

        room_name = self.room_var.get()

        self.selected_room_path = (
            self.room_name_to_path.get(room_name)
        )

        self.room_selected_product = None

        self.room_category_var.set(
            "All categories"
        )

        self.room_search_var.set("")

        self.update_room_display()

    # ========================================================
    # 27. UPDATE ROOM DISPLAY
    # ========================================================

    def update_room_display(self):

        if not self.selected_room_path:
            return

        path = self.selected_room_path

        room = self.room_lookup[path]

        photo = self.load_thumbnail(
            path,
            ROOM_IMAGE_SIZE
        )

        self.room_image_label.config(
            image=photo if photo else "",
            text="Room image unavailable" if photo is None else ""
        )

        self.room_image_label.image = photo

        self.room_name_label.config(
            text=room.get("room_name", "Interior")
        )

        room_items = self.room_products[
            self.room_products["room_path"] == path
        ]

        self.room_products_metric.config(
            text=str(len(room_items))
        )

        self.room_categories_metric.config(
            text=str(room_items["category"].nunique())
        )

        self.room_display_metric.config(
            text=str(len(room_items))
        )

        categories = sorted(
            room_items["category"].dropna().unique().tolist()
        )

        self.room_category_box["values"] = [
            "All categories"
        ] + categories

        self.render_room_gallery()

        self.update_room_details()

    # ========================================================
    # 28. GET ROOM PRODUCTS
    # ========================================================

    def get_room_items(self):

        if not self.selected_room_path:

            return pd.DataFrame()

        df = self.room_products[
            self.room_products["room_path"] == self.selected_room_path
        ].copy()

        category = self.room_category_var.get()

        if category != "All categories":

            df = df[
                df["category"] == category
            ]

        query = self.room_search_var.get().strip()

        if query:

            mask = pd.Series(
                False,
                index=df.index
            )

            for column in [
                "product_id",
                "name",
                "category",
                "color"
            ]:

                if column in df.columns:

                    mask |= df[column].astype(str).str.contains(
                        query,
                        case=False,
                        regex=False,
                        na=False
                    )

            df = df[mask]

        return df.reset_index(drop=True)

    # ========================================================
    # 29. RENDER ROOM GALLERY
    # ========================================================

    def render_room_gallery(self, event=None):

        frame = self.room_gallery_grid

        for widget in frame.winfo_children():
            widget.destroy()

        items = self.get_room_items()

        # Clear the selected product when filters hide it.

        if self.room_selected_product is not None:

            selected_id = str(
                self.room_selected_product["product_id"]
            )

            visible_ids = (
                items["product_id"].astype(str).tolist()
            )

            if selected_id not in visible_ids:

                self.room_selected_product = None

                self.update_room_details()

        total = len(items)

        self.room_gallery_status.config(
            text=f"Furniture in this interior  |  {total} products"
        )

        for column in range(ROOM_COLUMNS):

            frame.columnconfigure(
                column,
                weight=1
            )

        for position, (_, product) in enumerate(
            items.iterrows()
        ):

            row = position // ROOM_COLUMNS

            col = position % ROOM_COLUMNS

            self.create_room_card(
                frame,
                product,
                row,
                col
            )

        self.room_display_metric.config(
            text=str(total)
        )

    # ========================================================
    # 30. CREATE ROOM PRODUCT CARD
    # ========================================================

    def create_room_card(
        self,
        parent,
        product,
        row,
        col
    ):

        card = tk.Frame(
            parent,
            bg=COLORS["white"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
            width=205,
            height=290
        )

        card.grid(
            row=row,
            column=col,
            padx=6,
            pady=6,
            sticky="nsew"
        )

        card.grid_propagate(False)

        photo = self.load_thumbnail(
            product.get("thumbnail_path"),
            IMAGE_SIZE
        )

        image_label = tk.Label(
            card,
            image=photo if photo else "",
            text="Image unavailable" if photo is None else "",
            bg=COLORS["light_sage"],
            fg=COLORS["muted"]
        )

        image_label.image = photo

        image_label.pack(
            fill="x",
            padx=10,
            pady=(10, 6)
        )

        if photo is not None:

            self.image_references.append(photo)

        tk.Label(
            card,
            text=clean_text(product.get("name")),
            bg=COLORS["white"],
            fg=COLORS["forest"],
            font=(FONT, 9, "bold"),
            wraplength=180,
            justify="center"
        ).pack(pady=3)

        tk.Label(
            card,
            text=clean_text(product.get("category")),
            bg=COLORS["white"],
            fg=COLORS["muted"],
            font=(FONT, 8)
        ).pack(pady=2)

        tk.Label(
            card,
            text=f"ID: {product['product_id']}",
            bg=COLORS["white"],
            fg=COLORS["muted"],
            font=(FONT, 8)
        ).pack(pady=2)

        self.make_button(
            card,
            "View Details",
            lambda p=product: self.select_room_product(p)
        ).pack(
            fill="x",
            padx=10,
            pady=(5, 10)
        )

    # ========================================================
    # 31. SELECT ROOM PRODUCT
    # ========================================================

    def select_room_product(self, product):

        self.room_selected_product = product.copy()

        self.update_room_details()

    # ========================================================
    # 32. UPDATE ROOM PRODUCT DETAILS
    # ========================================================

    def update_room_details(self):

        product = self.room_selected_product

        if product is None:

            self.room_detail_image.config(
                image="",
                text="Select furniture",
                bg=COLORS["light_sage"]
            )

            self.room_detail_image.image = None

            self.room_detail_name.config(
                text="No product selected"
            )

            self.set_text(
                self.room_detail_text,
                "Choose a furniture item from the gallery to view its details here."
            )

            return

        photo = self.load_thumbnail(
            product.get("thumbnail_path"),
            DETAIL_IMAGE_SIZE
        )

        self.room_detail_image.config(
            image=photo if photo else "",
            text="Image unavailable" if photo is None else ""
        )

        self.room_detail_image.image = photo

        self.room_detail_name.config(
            text=clean_text(product.get("name"))
        )

        information = (
            f"Product ID: {product['product_id']}\n\n"
            f"Category: {clean_text(product.get('category'))}\n\n"
            f"Colour: {clean_text(product.get('color'))}\n\n"
            f"Size: {clean_text(product.get('size'))}\n\n"
            f"Description:\n"
            f"{clean_text(product.get('description'), 'Not available.')}"
        )

        self.set_text(
            self.room_detail_text,
            information
        )

    # ========================================================
    # 33. CLOSE ROOM DETAILS
    # ========================================================

    def close_room_details(self):

        self.room_selected_product = None

        self.update_room_details()

    # ========================================================
    # 34. CLEAR ROOM FILTERS
    # ========================================================

    def clear_room_filters(self):

        self.room_category_var.set(
            "All categories"
        )

        self.room_search_var.set("")

        self.room_selected_product = None

        self.render_room_gallery()

        self.update_room_details()

    # ========================================================
    # 35. ABOUT THE PROJECT
    # ========================================================

    def build_about_tab(self):

        tab = self.about_content

        heading = tk.Frame(
            tab,
            bg=COLORS["cream"]
        )

        heading.pack(
            fill="x",
            padx=25,
            pady=(22, 10)
        )

        self.make_heading(
            heading,
            "About Furniture Intelligence Explorer"
        ).pack(anchor="w")

        self.make_caption(
            heading,
            "A visual exploration of the IKEA Interior Design Dataset."
        ).pack(anchor="w", pady=5)

        # DATASET STATISTICS

        stats = tk.Frame(
            tab,
            bg=COLORS["cream"]
        )

        stats.pack(
            fill="x",
            padx=25,
            pady=15
        )

        statistics = [
            ("2,191", "Product Records"),
            ("2,187", "Available Product Images"),
            ("215", "Available Room Images")
        ]

        for value, label in statistics:

            card = tk.Frame(
                stats,
                bg=COLORS["white"],
                highlightbackground=COLORS["border"],
                highlightthickness=1
            )

            card.pack(
                side="left",
                fill="both",
                expand=True,
                padx=6
            )

            tk.Label(
                card,
                text=value,
                bg=COLORS["white"],
                fg=COLORS["forest"],
                font=(FONT, 23, "bold")
            ).pack(pady=(15, 3))

            tk.Label(
                card,
                text=label,
                bg=COLORS["white"],
                fg=COLORS["muted"],
                font=(FONT, 9)
            ).pack(pady=(3, 15))

        # FEATURE EXTRACTION

        self.make_heading(
            tab,
            "Feature Extraction Methods"
        ).pack(
            anchor="w",
            padx=25,
            pady=(15, 8)
        )

        feature_area = tk.Frame(
            tab,
            bg=COLORS["cream"]
        )

        feature_area.pack(
            fill="x",
            padx=25
        )

        feature_cards = [

            (
                "COLOUR HISTOGRAM",
                "Represents the distribution of colours within furniture images."
            ),

            (
                "HOG",
                "Captures edges, shapes and structural information."
            ),

            (
                "CLIP - ViT-B-32",
                "Uses pretrained image embeddings to represent higher-level visual characteristics."
            )

        ]

        for title, description in feature_cards:

            card = tk.Frame(
                feature_area,
                bg=COLORS["white"],
                highlightbackground=COLORS["border"],
                highlightthickness=1
            )

            card.pack(
                side="left",
                fill="both",
                expand=True,
                padx=6,
                pady=5
            )

            tk.Label(
                card,
                text=title,
                bg=COLORS["white"],
                fg=COLORS["forest"],
                font=(FONT, 10, "bold")
            ).pack(
                anchor="w",
                padx=15,
                pady=(16, 8)
            )

            tk.Label(
                card,
                text=description,
                bg=COLORS["white"],
                fg=COLORS["muted"],
                font=(FONT, 9),
                wraplength=250,
                justify="left"
            ).pack(
                anchor="w",
                padx=15,
                pady=(0, 16)
            )

        # OTHER PROJECT INFORMATION

        sections = [

            (
                "SIMILARITY CALCULATION",
                "Cosine similarity compares feature vectors to retrieve visually similar furniture."
            ),

            (
                "GRID ARRANGEMENTS",
                "Original/raster order, random order and a CLIP-based nearest-neighbour sequence."
            ),

            (
                "ROOM EXPLORATION",
                "The original room-product relationships connect interior photographs with furniture."
            ),

            (
                "RESPONSIBLE DATASET USE",
                "The original dataset README states that IKEA photographs are permitted for non-commercial use only. Check applicable permissions before redistribution."
            )

        ]

        for title, description in sections:

            card = tk.Frame(
                tab,
                bg=COLORS["white"],
                highlightbackground=COLORS["border"],
                highlightthickness=1
            )

            card.pack(
                fill="x",
                padx=31,
                pady=5
            )

            tk.Label(
                card,
                text=title,
                bg=COLORS["white"],
                fg=COLORS["forest"],
                font=(FONT, 9, "bold")
            ).pack(
                anchor="w",
                padx=15,
                pady=(10, 3)
            )

            tk.Label(
                card,
                text=description,
                bg=COLORS["white"],
                fg=COLORS["muted"],
                font=(FONT, 9),
                wraplength=1100,
                justify="left"
            ).pack(
                anchor="w",
                padx=15,
                pady=(3, 10)
            )


# ============================================================
# 36. RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = FurnitureExplorer(root)

    root.mainloop()