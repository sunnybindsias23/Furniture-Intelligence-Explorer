import gradio as gr
import pandas as pd
import numpy as np

from pathlib import Path

from visual_analysis import find_similar_products
from room_analysis import load_room_data


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parent

FEATURE_FOLDER = ROOT / "features"
GRID_FOLDER = ROOT / "grid_orders"

PAGE_SIZE = 20
FURNITURE_COLUMNS = 5
ROOM_COLUMNS = 4


# =====================================================
# 2. LOAD PRODUCT DATA
# =====================================================

products = pd.read_csv(
    ROOT / "prepared_products.csv",
    dtype={"product_id": str}
)

products = products.drop_duplicates(
    subset=["product_id"]
).copy()

products["product_id"] = products["product_id"].astype(str)

STRING_COLUMNS = [
    "name",
    "category",
    "color",
    "size",
    "description",
    "thumbnail_path",
    "resolved_image_path"
]

for column in STRING_COLUMNS:

    if column not in products.columns:
        products[column] = ""

    products[column] = (
        products[column].fillna("").astype(str)
    )


# Product lookup
product_lookup = {
    row["product_id"]: row
    for row in products.to_dict("records")
}


# =====================================================
# 3. LOAD GRID ARRANGEMENTS
# =====================================================

ORDER_FILES = {
    "Original": "original_order.csv",
    "Random": "random_order.csv",
    "Similarity-based": "similarity_order.csv"
}

grid_orders = {}

for arrangement, filename in ORDER_FILES.items():

    file_path = GRID_FOLDER / filename

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Grid file not found: {filename}"
        )

    df = pd.read_csv(
        file_path,
        dtype={"product_id": str}
    )

    grid_orders[arrangement] = (
        df["product_id"].astype(str).tolist()
    )


# =====================================================
# 4. LOAD ROOM DATA
# =====================================================

rooms, room_products = load_room_data()

for column in ["room_path", "room_name"]:

    rooms[column] = (
        rooms[column].fillna("").astype(str)
    )

ROOM_PRODUCT_COLUMNS = [
    "room_path",
    "room_name",
    "product_id",
    "name",
    "category",
    "color",
    "description",
    "image_path",
    "thumbnail_path"
]

for column in ROOM_PRODUCT_COLUMNS:

    if column not in room_products.columns:
        room_products[column] = ""

    room_products[column] = (
        room_products[column].fillna("").astype(str)
    )


room_choices = [
    (
        f"{row['room_name']} "
        f"({row['matched_product_count']} products)",
        row["room_path"]
    )
    for _, row in rooms.iterrows()
]

if not room_choices:
    raise ValueError("No accessible room images found.")

room_categories = sorted(
    room_products["category"].unique().tolist()
)


# =====================================================
# 5. HELPER FUNCTIONS
# =====================================================

def get_image_path(relative_path):

    if not relative_path:
        return None

    path = ROOT / str(relative_path)

    if path.is_file():
        return str(path)

    return None


def clean_value(value, default="Not specified"):

    if value is None:
        return default

    if pd.isna(value):
        return default

    value = str(value).strip()

    if not value or value.lower() == "nan":
        return default

    return value


def get_selected_index(evt, columns):

    index = evt.index

    if isinstance(index, (tuple, list)):

        if len(index) >= 2:
            return int(index[0]) * columns + int(index[1])

        return int(index[0])

    return int(index)


def product_details_text(product):

    name = clean_value(product.get("name"), "Unknown")

    product_id = clean_value(
        product.get("product_id"), "Unknown"
    )

    category = clean_value(
        product.get("category"), "Unknown"
    )

    color = clean_value(
        product.get("color")
    )

    size = clean_value(
        product.get("size")
    )

    description = clean_value(
        product.get("description"),
        "No description available."
    )

    return f"""
## {name}

**Product ID:** {product_id}

**Category:** {category}

**Colour:** {color}

**Size:** {size}

### Description

{description}
"""


# =====================================================
# 6. FURNITURE FILTERING
# =====================================================

def filter_furniture(
    arrangement,
    category,
    search_query
):

    ids = grid_orders[arrangement]

    records = [
        product_lookup[pid].copy()
        for pid in ids
        if pid in product_lookup
    ]

    df = pd.DataFrame(records)

    if category != "All categories":

        df = df[
            df["category"] == category
        ]

    query = str(search_query or "").strip()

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

            mask |= df[column].str.contains(
                query,
                case=False,
                regex=False,
                na=False
            )

        df = df[mask]

    return df.to_dict("records")


# =====================================================
# 7. GENERATE FURNITURE GALLERY
# =====================================================

def generate_furniture_gallery(records, page):

    start = page * PAGE_SIZE
    end = start + PAGE_SIZE

    gallery_items = []
    visible_records = []

    for product in records[start:end]:

        image_path = get_image_path(
            product.get("thumbnail_path", "")
        )

        if image_path is None:
            continue

        caption = (
            f"{product['name']} | "
            f"{product['category']} | "
            f"{product['product_id']}"
        )

        if "similarity" in product:

            caption += (
                f" | Similarity: "
                f"{float(product['similarity']):.4f}"
            )

        gallery_items.append(
            (image_path, caption)
        )

        visible_records.append(product)

    return gallery_items, visible_records


def get_furniture_page_label(records, page):

    total_pages = max(
        1,
        (len(records) + PAGE_SIZE - 1) // PAGE_SIZE
    )

    return f"Page {page + 1} of {total_pages}"


# =====================================================
# 8. LOAD FURNITURE GALLERY
# =====================================================

def load_furniture(
    arrangement,
    category,
    search_query
):

    records = filter_furniture(
        arrangement,
        category,
        search_query
    )

    gallery, visible = generate_furniture_gallery(
        records,
        0
    )

    status = (
        f"Showing {len(visible)} products "
        f"out of {len(records)}."
    )

    return (
        gallery,
        records,
        visible,
        0,
        status,
        get_furniture_page_label(records, 0),
        "Select a product to inspect its details.",
        None,
        ""
    )


# =====================================================
# 9. FURNITURE PAGINATION
# =====================================================

def change_furniture_page(
    records,
    current_page,
    direction
):

    records = records or []

    current_page = int(current_page or 0)

    total_pages = max(
        1,
        (len(records) + PAGE_SIZE - 1) // PAGE_SIZE
    )

    new_page = max(
        0,
        min(current_page + direction, total_pages - 1)
    )

    gallery, visible = generate_furniture_gallery(
        records,
        new_page
    )

    start = new_page * PAGE_SIZE

    end = min(
        start + PAGE_SIZE,
        len(records)
    )

    status = (
        f"Showing products {start + 1}–{end} "
        f"out of {len(records)}."
    )

    return (
        gallery,
        visible,
        new_page,
        status,
        get_furniture_page_label(records, new_page)
    )


# =====================================================
# 10. SELECT FURNITURE PRODUCT
# =====================================================

def select_furniture(visible_records, evt: gr.SelectData):

    if not visible_records:

        return (
            "No product selected.",
            None,
            ""
        )

    try:

        index = get_selected_index(
            evt,
            FURNITURE_COLUMNS
        )

        if index < 0 or index >= len(visible_records):
            raise IndexError("Invalid gallery selection.")

        product = visible_records[index]

        return (
            product_details_text(product),
            get_image_path(product["thumbnail_path"]),
            str(product["product_id"])
        )

    except Exception as error:

        return (
            f"Selection error: {error}",
            None,
            ""
        )


# =====================================================
# 11. SELECT PRODUCT USING ID
# =====================================================

def load_product_by_id(product_id):

    product_id = str(product_id or "").strip()

    if not product_id:
        raise gr.Error("Please enter a product ID.")

    product = product_lookup.get(product_id)

    if product is None:
        raise gr.Error(
            f"Product ID {product_id} was not found."
        )

    return (
        product_details_text(product),
        get_image_path(product["thumbnail_path"]),
        product_id
    )


# =====================================================
# 12. FIND SIMILAR PRODUCTS
# =====================================================

def find_similar_furniture(
    selected_id,
    method,
    top_n
):

    selected_id = str(selected_id or "").strip()

    if not selected_id:
        raise gr.Error(
            "Please select a product or enter its product ID."
        )

    if selected_id not in product_lookup:
        raise gr.Error(
            f"Product ID {selected_id} does not exist."
        )

    method_mapping = {
        "Colour Histogram": "colour",
        "HOG": "hog",
        "CLIP": "clip"
    }

    try:

        selected, results = find_similar_products(
            product_id=selected_id,
            method=method_mapping[method],
            top_n=int(top_n)
        )

        records = []

        for _, result in results.iterrows():

            product_id = str(result["product_id"])

            product = product_lookup.get(product_id)

            if product is None:
                continue

            product = product.copy()

            product["similarity"] = float(
                result["similarity"]
            )

            records.append(product)

        gallery, visible = generate_furniture_gallery(
            records,
            0
        )

        if not gallery:
            raise ValueError(
                "No similar product images were available."
            )

        status = (
            f"Found {len(visible)} similar products "
            f"using {method}."
        )

        return (
            gallery,
            records,
            visible,
            0,
            status,
            get_furniture_page_label(records, 0)
        )

    except gr.Error:
        raise

    except Exception as error:
        raise gr.Error(
            f"Similarity search failed: {error}"
        )


# =====================================================
# 13. ROOM EXPLORER
# =====================================================

def load_room(
    room_path,
    category,
    search_query
):

    if not room_path:
        raise gr.Error("Please select a room.")

    room_matches = rooms[
        rooms["room_path"] == room_path
    ]

    if room_matches.empty:
        raise gr.Error("Room not found.")

    room = room_matches.iloc[0]

    room_items = room_products[
        room_products["room_path"] == room_path
    ].copy()

    if category != "All categories":

        room_items = room_items[
            room_items["category"] == category
        ]

    query = str(search_query or "").strip()

    if query:

        mask = pd.Series(
            False,
            index=room_items.index
        )

        for column in [
            "product_id",
            "name",
            "category",
            "color",
            "description"
        ]:

            mask |= room_items[column].str.contains(
                query,
                case=False,
                regex=False,
                na=False
            )

        room_items = room_items[mask]

    records = room_items.to_dict("records")

    gallery_items = []
    visible_records = []

    for product in records:

        image_path = get_image_path(
            product["thumbnail_path"]
        )

        if image_path is None:
            continue

        caption = (
            f"{product['name']} | "
            f"{product['category']} | "
            f"{product['product_id']}"
        )

        gallery_items.append(
            (image_path, caption)
        )

        visible_records.append(product)

    summary = f"""
## {room['room_name']}

**Matched products:** {room['matched_product_count']}

**Products displayed:** {len(visible_records)}

Furniture shown here is connected through the dataset's
ground-truth room-product relationships.
"""

    return (
        get_image_path(room_path),
        summary,
        gallery_items,
        visible_records,
        f"Showing {len(visible_records)} associated products.",
        "Select a furniture item to inspect its details.",
        None
    )


# =====================================================
# 14. SELECT ROOM FURNITURE
# =====================================================

def select_room_product(visible_records, evt: gr.SelectData):

    if not visible_records:
        return "No product selected.", None

    try:

        index = get_selected_index(
            evt,
            ROOM_COLUMNS
        )

        if index < 0 or index >= len(visible_records):
            raise IndexError("Invalid room gallery selection.")

        product = visible_records[index]

        return (
            product_details_text(product),
            get_image_path(product["thumbnail_path"])
        )

    except Exception as error:

        return (
            f"Selection error: {error}",
            None
        )


# =====================================================
# 15. INITIAL DATA
# =====================================================

initial_records = filter_furniture(
    "Original",
    "All categories",
    ""
)

initial_gallery, initial_visible = (
    generate_furniture_gallery(initial_records, 0)
)


# =====================================================
# 16. VISUAL DESIGN
# =====================================================

CSS = """

/* GLOBAL */

.gradio-container {
    max-width: 1550px !important;
    background: #F6F3EC !important;
    color: #26372E !important;
    font-family: "Segoe UI", Arial, sans-serif !important;
}


/* HERO BANNER */

.hero-banner {
    background: linear-gradient(
        115deg,
        #173E32,
        #315D48 65%,
        #55765D
    );

    padding: 40px 44px;
    border-radius: 20px;
    margin: 10px 0 25px 0;
    color: white;

    box-shadow: 0 8px 25px rgba(31, 62, 45, 0.12);
}

.hero-eyebrow {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    color: #D9C9A6;
    margin-bottom: 14px;
}

.hero-banner h1 {
    font-size: 36px;
    font-weight: 750;
    color: white;
    margin: 0 0 12px 0;
}

.hero-banner p {
    font-size: 15px;
    color: #E8EFE8;
    max-width: 750px;
    line-height: 1.7;
}

.hero-tags {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 22px;
}

.hero-tags span {
    background: rgba(255,255,255,0.13);
    border: 1px solid rgba(255,255,255,0.2);
    padding: 8px 14px;
    border-radius: 20px;
    color: white;
    font-size: 12px;
}


/* TABS */

.gradio-container button[role="tab"] {
    font-weight: 650 !important;
    padding: 13px 20px !important;
}

.gradio-container button[role="tab"][aria-selected="true"] {
    color: #1C513B !important;
    border-bottom: 3px solid #315D48 !important;
}


/* BUTTONS */

.gradio-container button {
    border-radius: 10px !important;
    transition: all 0.2s ease !important;
}

.gradio-container button.primary {
    background: #28543D !important;
    color: white !important;
    border: 1px solid #28543D !important;
    font-weight: 650 !important;
}

.gradio-container button.primary:hover {
    background: #193F2D !important;
}


/* INPUTS */

.gradio-container input,
.gradio-container textarea {
    border-radius: 9px !important;
}


/* GALLERY */

.product-gallery {
    background: #FFFFFF !important;
    border-radius: 15px !important;
    padding: 12px !important;
    border: 1px solid #E7E1D5 !important;
}


/* DETAIL PANEL */

.detail-card {
    background: #FFFFFF;
    border: 1px solid #E7E1D5;
    border-radius: 14px;
    padding: 16px;
}


/* ROOM PANEL */

.room-panel {
    background: #FFFFFF;
    padding: 16px;
    border-radius: 15px;
    border: 1px solid #E7E1D5;
}


/* HEADINGS */

.gradio-container h2,
.gradio-container h3 {
    color: #244B37 !important;
}


/* FOOTER */

footer {
    display: none !important;
}

"""


# =====================================================
# 17. BUILD APPLICATION
# =====================================================

with gr.Blocks(
    title="Furniture Intelligence Explorer"
) as demo:

    # HERO SECTION

    gr.HTML("""
    <div class="hero-banner">

        <div class="hero-eyebrow">
            VISUAL INTELLIGENCE STUDIO · IKEA COLLECTION
        </div>

        <h1>Furniture Intelligence Explorer</h1>

        <p>
            Discover furniture through visual similarity,
            explore interior spaces and uncover design relationships.
        </p>

        <div class="hero-tags">
            <span>2,187 Product Images</span>
            <span>215 Room Scenes</span>
            <span>3 Similarity Methods</span>
        </div>

    </div>
    """)


    with gr.Tabs():

        # =========================================
        # FURNITURE EXPLORER
        # =========================================

        with gr.Tab("Furniture Explorer"):

            records_state = gr.State(initial_records)

            visible_state = gr.State(initial_visible)

            page_state = gr.State(0)

            selected_id_state = gr.State("")

            with gr.Row():

                arrangement = gr.Dropdown(
                    choices=list(ORDER_FILES.keys()),
                    value="Original",
                    label="Grid Arrangement"
                )

                furniture_category = gr.Dropdown(
                    choices=[
                        "All categories"
                    ] + sorted(
                        products["category"].unique().tolist()
                    ),
                    value="All categories",
                    label="Furniture Category",
                    filterable=True
                )

                furniture_search = gr.Textbox(
                    label="Search Furniture",
                    placeholder="Search by name, ID or category"
                )

                apply_button = gr.Button(
                    "Apply Filters",
                    variant="primary"
                )

            with gr.Row():

                with gr.Column(
                    scale=1,
                    min_width=280
                ):

                    gr.Markdown(
                        "## Selected Product",
                        elem_classes=["detail-card"]
                    )

                    selected_details = gr.Markdown(
                        "Select a product from the gallery.",
                        elem_classes=["detail-card"]
                    )

                    selected_image = gr.Image(
                        label="Product Image",
                        type="filepath",
                        height=230
                    )

                    selected_id_input = gr.Textbox(
                        label="Product ID",
                        placeholder="Example: 500.210.76"
                    )

                    load_id_button = gr.Button(
                        "Load Product ID"
                    )

                    gr.Markdown("### Similarity Search")

                    similarity_method = gr.Dropdown(
                        choices=[
                            "CLIP",
                            "HOG",
                            "Colour Histogram"
                        ],
                        value="CLIP",
                        label="Feature Method"
                    )

                    top_n = gr.Slider(
                        minimum=5,
                        maximum=30,
                        value=10,
                        step=5,
                        label="Number of Results"
                    )

                    similar_button = gr.Button(
                        "Find Similar Products",
                        variant="primary"
                    )

                    back_button = gr.Button(
                        "Back to Full Gallery"
                    )

                with gr.Column(scale=3):

                    furniture_status = gr.Markdown(
                        f"Showing {len(initial_visible)} "
                        f"of {len(initial_records)} products."
                    )

                    furniture_gallery = gr.Gallery(
                        value=initial_gallery,
                        label="Furniture Collection",
                        columns=5,
                        height=750,
                        object_fit="contain",
                        allow_preview=True,
                        elem_classes=["product-gallery"]
                    )

                    with gr.Row():

                        previous_button = gr.Button(
                            "← Previous"
                        )

                        page_label = gr.Markdown("Page 1")

                        next_button = gr.Button(
                            "Next →"
                        )


            # FURNITURE EVENTS

            furniture_outputs = [
                furniture_gallery,
                records_state,
                visible_state,
                page_state,
                furniture_status,
                page_label,
                selected_details,
                selected_image,
                selected_id_input
            ]

            furniture_inputs = [
                arrangement,
                furniture_category,
                furniture_search
            ]

            apply_button.click(
                fn=load_furniture,
                inputs=furniture_inputs,
                outputs=furniture_outputs
            )

            furniture_search.submit(
                fn=load_furniture,
                inputs=furniture_inputs,
                outputs=furniture_outputs
            )

            back_button.click(
                fn=load_furniture,
                inputs=furniture_inputs,
                outputs=furniture_outputs
            )

            furniture_gallery.select(
                fn=select_furniture,
                inputs=visible_state,
                outputs=[
                    selected_details,
                    selected_image,
                    selected_id_input
                ]
            )

            load_id_button.click(
                fn=load_product_by_id,
                inputs=selected_id_input,
                outputs=[
                    selected_details,
                    selected_image,
                    selected_id_input
                ]
            )

            similar_button.click(
                fn=find_similar_furniture,
                inputs=[
                    selected_id_input,
                    similarity_method,
                    top_n
                ],
                outputs=[
                    furniture_gallery,
                    records_state,
                    visible_state,
                    page_state,
                    furniture_status,
                    page_label
                ]
            )

            previous_button.click(
                fn=lambda records, page:
                    change_furniture_page(records, page, -1),
                inputs=[
                    records_state,
                    page_state
                ],
                outputs=[
                    furniture_gallery,
                    visible_state,
                    page_state,
                    furniture_status,
                    page_label
                ]
            )

            next_button.click(
                fn=lambda records, page:
                    change_furniture_page(records, page, 1),
                inputs=[
                    records_state,
                    page_state
                ],
                outputs=[
                    furniture_gallery,
                    visible_state,
                    page_state,
                    furniture_status,
                    page_label
                ]
            )


        # =========================================
        # ROOM EXPLORER
        # =========================================

        with gr.Tab("Room Explorer"):

            room_records_state = gr.State([])

            gr.Markdown(
                "## Explore Interior Spaces"
            )

            gr.Markdown(
                "Discover furniture associated with different IKEA room scenes."
            )

            with gr.Row():

                room_dropdown = gr.Dropdown(
                    choices=room_choices,
                    value=room_choices[0][1],
                    label="Select a Room",
                    scale=3
                )

                room_category = gr.Dropdown(
                    choices=[
                        "All categories"
                    ] + room_categories,
                    value="All categories",
                    label="Furniture Category",
                    filterable=True,
                    scale=2
                )

                room_search = gr.Textbox(
                    label="Search Furniture",
                    placeholder="Search by name or ID",
                    scale=2
                )

            room_load_button = gr.Button(
                "Explore Room",
                variant="primary"
            )

            room_status = gr.Markdown()

            with gr.Row():

                with gr.Column(scale=3):

                    room_image = gr.Image(
                        label="Room Photograph",
                        type="filepath",
                        height=420,
                        elem_classes=["room-panel"]
                    )

                    room_summary = gr.Markdown(
                        elem_classes=["detail-card"]
                    )

                with gr.Column(scale=2):

                    room_details = gr.Markdown(
                        "Select a furniture item from the gallery.",
                        elem_classes=["detail-card"]
                    )

                    room_product_image = gr.Image(
                        label="Selected Furniture",
                        type="filepath",
                        height=250
                    )

            room_gallery = gr.Gallery(
                label="Furniture Associated with This Room",
                columns=4,
                height=550,
                object_fit="contain",
                allow_preview=True,
                elem_classes=["product-gallery"]
            )

            room_inputs = [
                room_dropdown,
                room_category,
                room_search
            ]

            room_outputs = [
                room_image,
                room_summary,
                room_gallery,
                room_records_state,
                room_status,
                room_details,
                room_product_image
            ]

            room_load_button.click(
                fn=load_room,
                inputs=room_inputs,
                outputs=room_outputs
            )

            room_dropdown.change(
                fn=load_room,
                inputs=room_inputs,
                outputs=room_outputs
            )

            room_category.change(
                fn=load_room,
                inputs=room_inputs,
                outputs=room_outputs
            )

            room_search.submit(
                fn=load_room,
                inputs=room_inputs,
                outputs=room_outputs
            )

            room_gallery.select(
                fn=select_room_product,
                inputs=room_records_state,
                outputs=[
                    room_details,
                    room_product_image
                ]
            )

            demo.load(
                fn=load_room,
                inputs=room_inputs,
                outputs=room_outputs
            )


        # =========================================
        # ABOUT THE PROJECT
        # =========================================

        with gr.Tab("About the Project"):

            gr.Markdown(
                """
                # About Furniture Intelligence Explorer

                This project explores the IKEA Interior Design Dataset
                through visual feature extraction, similarity analysis
                and room-product relationships.

                ---

                ## Dataset Overview

                | Component | Available data |
                |---|---:|
                | Product records | 2,191 |
                | Accessible product photographs | 2,187 |
                | Accessible room photographs | 215 |
                | Room-product relationships | 2,638 |

                ---

                ## Feature Extraction Methods

                **Colour Histogram**

                Represents the distribution of colours in furniture images.

                **HOG – Histogram of Oriented Gradients**

                Captures edges, shapes and structural patterns.

                **CLIP – ViT-B-32**

                Uses pretrained image embeddings to represent
                higher-level visual characteristics.

                ---

                ## Similarity Calculation

                Cosine similarity is used to compare feature vectors.

                ---

                ## Grid Arrangements

                1. Original/raster order.
                2. Random order.
                3. Similarity-based nearest-neighbour sequence.

                ---

                ## Room Exploration

                The Room Explorer uses the original dataset's
                ground-truth relationships to connect room photographs
                with furniture products.

                ---

                ## Responsible Dataset Use

                The original dataset README states that IKEA photographs
                are permitted for non-commercial use only.

                Original images should not be redistributed publicly
                without checking the applicable permissions.
                """
            )


# =====================================================
# 18. LAUNCH APPLICATION
# =====================================================

if __name__ == "__main__":

    demo.launch(
        inbrowser=True,
        theme=gr.themes.Soft(
            primary_hue="green",
            secondary_hue="orange",
            neutral_hue="slate"
        ),
        css=CSS
    )