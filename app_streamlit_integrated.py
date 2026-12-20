import streamlit as st
import pandas as pd

from pathlib import Path

from visual_analysis import find_similar_products
from room_analysis import load_room_data


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Furniture Intelligence Explorer",
    page_icon="🪑",
    layout="wide",
    initial_sidebar_state="collapsed"
)

ROOT = Path(__file__).resolve().parent

GRID_FOLDER = ROOT / "grid_orders"

PAGE_SIZE = 20


# ============================================================
# 2. VISUAL DESIGN
# ============================================================

st.html("""
<style>

:root {
    --cream: #F6F3EC;
    --white: #FFFFFF;
    --forest: #173E32;
    --green: #315D48;
    --sage: #DCE6D9;
    --light-sage: #EDF1EA;
    --ink: #27372F;
    --muted: #718078;
    --border: #E3E7DF;
}

/* Main background */

.stApp {
    background-color: var(--cream);
    color: var(--ink);
}

[data-testid="stAppViewContainer"] {
    background-color: var(--cream);
}

.block-container {
    max-width: 1480px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Typography */

h1, h2, h3, h4 {
    color: var(--forest) !important;
    font-weight: 700 !important;
}

[data-testid="stCaptionContainer"] {
    color: var(--muted);
}

/* Main header */

.fie-hero {
    position: relative;
    overflow: hidden;

    background: linear-gradient(
        120deg,
        #15382E 0%,
        #244E3B 55%,
        #50745B 100%
    );

    padding: 42px 46px;
    border-radius: 22px;
    margin-bottom: 30px;

    box-shadow: 0 10px 30px rgba(23, 62, 50, 0.13);
}

.fie-hero::after {
    content: "";
    position: absolute;
    width: 300px;
    height: 300px;
    right: -100px;
    top: -130px;

    border: 1px solid rgba(255,255,255,0.14);
    border-radius: 50%;

    box-shadow:
        0 0 0 35px rgba(255,255,255,0.035),
        0 0 0 75px rgba(255,255,255,0.025);
}

.fie-kicker {
    color: #C6D8C9;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 12px;
}

.fie-hero h1 {
    color: #FFFFFF !important;
    font-size: 2.45rem;
    line-height: 1.2;
    margin-bottom: 12px;
}

.fie-hero p {
    color: #E4EDE5 !important;
    font-size: 1.05rem;
    max-width: 700px;
    line-height: 1.7;
}

.fie-tags {
    margin-top: 23px;
}

.fie-pill {
    display: inline-block;
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.20);
    color: #FFFFFF;
    border-radius: 30px;
    padding: 8px 15px;
    margin: 4px 5px 4px 0;
    font-size: 0.80rem;
}

/* Section labels */

.section-label {
    color: var(--green);
    font-size: 0.75rem;
    text-transform: uppercase;
    font-weight: 700;
    letter-spacing: 1.5px;
    margin-bottom: 7px;
}

/* Tabs */

.stTabs [data-baseweb="tab-list"] {
    gap: 9px;
    background: #EAEDE5;
    border-radius: 13px;
    padding: 6px;
    border-bottom: none;
}

.stTabs [data-baseweb="tab"] {
    background-color: #EAEDE5 !important;
    border-radius: 9px;
    padding: 12px 18px;
    color: #173E32 !important;
    font-weight: 700 !important;
    border: none;
    opacity: 1 !important;
}

.stTabs [data-baseweb="tab"] * {
    color: #173E32 !important;
    -webkit-text-fill-color: #173E32 !important;
    opacity: 1 !important;
}

.stTabs [data-baseweb="tab"][aria-selected="true"] {
    background-color: #173E32 !important;
    color: #FFFFFF !important;
}

.stTabs [data-baseweb="tab"][aria-selected="true"] * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

.stTabs [data-baseweb="tab"]:hover {
    background-color: #DCE6D9 !important;
}

/* Buttons */

div[data-testid="stButton"] button {
    background-color: #315D48 !important;
    color: #FFFFFF !important;
    border: 1px solid #315D48 !important;
    border-radius: 9px;
    font-weight: 700 !important;
    opacity: 1 !important;
    transition: all 0.2s ease;
}

div[data-testid="stButton"] button * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    font-weight: 700 !important;
    opacity: 1 !important;
}

div[data-testid="stButton"] button:hover {
    background-color: #173E32 !important;
    border-color: #173E32 !important;
}

div[data-testid="stButton"] button:disabled {
    background-color: #DDE3DB !important;
    color: #617166 !important;
    border-color: #DDE3DB !important;
}

div[data-testid="stButton"] button:disabled * {
    color: #617166 !important;
    -webkit-text-fill-color: #617166 !important;
}

/* Product cards */

div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF;
    border: 1px solid #E3E7DF;
    border-radius: 15px;
    padding: 10px;
    box-shadow: 0 3px 12px rgba(35,55,43,0.045);
}

div[data-testid="stImage"] img {
    border-radius: 10px;
}

/* Metrics */

div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E3E7DF;
    border-radius: 13px;
    padding: 17px;
}

div[data-testid="stMetricLabel"] {
    color: #718078;
}

div[data-testid="stMetricValue"] {
    color: #173E32;
    font-weight: 700;
}

/* Inputs */

.stTextInput input {
    background-color: white;
    border-radius: 9px;
    border: 1px solid #E3E7DF;
}

.stSelectbox [data-baseweb="select"] > div {
    background-color: white;
    border-radius: 9px;
}

/* Room details panel */

.fie-detail-heading {
    color: #173E32;
    font-size: 1.2rem;
    font-weight: 700;
    margin-bottom: 5px;
}

.fie-detail-subtitle {
    color: #718078;
    font-size: 0.85rem;
    margin-bottom: 15px;
}

.fie-empty-panel {
    background: #EDF1EA;
    border: 1px dashed #B8C7B7;
    border-radius: 14px;
    padding: 28px 18px;
    text-align: center;
    color: #718078;
}

/* Page counter */

.fie-page-counter {
    text-align: center;
    color: #315D48;
    background-color: #EDF1EA;
    border-radius: 9px;
    padding: 10px;
    font-weight: 600;
}

/* Footer */

.fie-footer {
    text-align: center;
    color: #718078;
    font-size: 0.85rem;
    padding: 25px 10px;
    line-height: 1.8;
}

.fie-footer strong {
    color: #173E32;
    font-size: 0.95rem;
}

hr {
    border-color: #DCE2D8;
}

</style>
""")


# ============================================================
# 3. LOAD PRODUCT DATA
# ============================================================

@st.cache_data
def load_products():

    df = pd.read_csv(
        ROOT / "prepared_products.csv",
        dtype={"product_id": str}
    )

    df = df.drop_duplicates(
        subset=["product_id"]
    ).copy()

    columns = [
        "name",
        "category",
        "color",
        "size",
        "description",
        "thumbnail_path"
    ]

    for column in columns:

        if column not in df.columns:
            df[column] = ""

        df[column] = (
            df[column]
            .fillna("")
            .astype(str)
        )

    return df


# ============================================================
# 4. LOAD GRID ARRANGEMENTS
# ============================================================

@st.cache_data
def load_grid_order(arrangement):

    filenames = {
        "Original": "original_order.csv",
        "Random": "random_order.csv",
        "Similarity-based": "similarity_order.csv"
    }

    df = pd.read_csv(
        GRID_FOLDER / filenames[arrangement],
        dtype={"product_id": str}
    )

    return df["product_id"].tolist()


# ============================================================
# 5. LOAD ROOM DATA
# ============================================================

@st.cache_data
def load_rooms():

    return load_room_data()


products = load_products()

rooms, room_products = load_rooms()

# Keep IDs consistent for comparisons.

products["product_id"] = products["product_id"].astype(str)

room_products = room_products.copy()

room_products["product_id"] = (
    room_products["product_id"].astype(str)
)

product_lookup = products.set_index(
    "product_id",
    drop=False
)

room_lookup = rooms.set_index(
    "room_path"
).to_dict("index")


# ============================================================
# 6. SIMILARITY SEARCH
# ============================================================

@st.cache_data
def get_similar_products(product_id, method, top_n):

    methods = {
        "CLIP": "clip",
        "HOG": "hog",
        "Colour Histogram": "colour"
    }

    selected, results = find_similar_products(
        product_id=str(product_id),
        method=methods[method],
        top_n=int(top_n)
    )

    output = []

    for _, result in results.iterrows():

        pid = str(result["product_id"])

        if pid not in product_lookup.index:
            continue

        product = product_lookup.loc[pid].to_dict()

        product["similarity"] = float(
            result["similarity"]
        )

        output.append(product)

    return pd.DataFrame(output)


# ============================================================
# 7. SESSION STATE
# ============================================================

defaults = {
    "selected_id": None,
    "similar_results": None,
    "similar_view": False,
    "furniture_page": 0,

    "room_selected_id": None,
    "current_room": None
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# 8. HELPER FUNCTIONS
# ============================================================

def clean_value(value, fallback="Not specified"):

    if pd.isna(value):
        return fallback

    value = str(value).strip()

    if value.lower() in ["", "nan", "none"]:
        return fallback

    return value


def get_image_path(relative_path):

    if pd.isna(relative_path):
        return None

    relative_path = str(relative_path).strip()

    if not relative_path:
        return None

    path = Path(relative_path)

    if not path.is_absolute():
        path = ROOT / path

    return path if path.is_file() else None


def show_section_label(text):

    st.html(
        f'<div class="section-label">{text}</div>'
    )


def reset_furniture_gallery():

    st.session_state.selected_id = None

    st.session_state.similar_results = None

    st.session_state.similar_view = False

    st.session_state.furniture_page = 0


def clear_room_selection():

    st.session_state.room_selected_id = None


def filter_furniture(
    arrangement,
    category,
    search_query
):

    ids = load_grid_order(arrangement)

    valid_ids = [
        pid for pid in ids
        if pid in product_lookup.index
    ]

    df = product_lookup.loc[
        valid_ids
    ].copy().reset_index(drop=True)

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

    return df.reset_index(drop=True)


def product_information(product):

    st.markdown(
        f"### {clean_value(product.get('name'))}"
    )

    st.write(
        "**Product ID:**",
        clean_value(product.get("product_id"))
    )

    st.write(
        "**Category:**",
        clean_value(product.get("category"))
    )

    st.write(
        "**Colour:**",
        clean_value(product.get("color"))
    )

    st.write(
        "**Size:**",
        clean_value(product.get("size"))
    )

    st.write(
        "**Description:**",
        clean_value(
            product.get("description"),
            "Not available."
        )
    )


# ============================================================
# 9. APPLICATION HEADER
# ============================================================

st.html("""
<div class="fie-hero">

    <div class="fie-kicker">
        VISUAL INTELLIGENCE STUDIO
    </div>

    <h1>Furniture Intelligence Explorer</h1>

    <p>
        Discover furniture, explore visual similarities
        and uncover the relationships between products
        and interior spaces.
    </p>

    <div class="fie-tags">
        <span class="fie-pill">2,191 Product Records</span>
        <span class="fie-pill">CLIP · HOG · Colour</span>
        <span class="fie-pill">Interior Design Explorer</span>
    </div>

</div>
""")


# ============================================================
# 10. MAIN TABS
# ============================================================

furniture_tab, room_tab, about_tab = st.tabs(
    [
        "🪑 Furniture Explorer",
        "🏠 Room Explorer",
        "ℹ️ About the Project"
    ]
)


# ============================================================
# TAB 1: FURNITURE EXPLORER
# ============================================================

with furniture_tab:

    show_section_label("DISCOVER THE COLLECTION")

    st.header("Explore IKEA Furniture")

    st.caption(
        "Browse products, experiment with different grid arrangements "
        "and discover visually similar furniture."
    )

    # --------------------------------------------------------
    # FILTERS
    # --------------------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        arrangement = st.selectbox(
            "Grid Arrangement",
            [
                "Original",
                "Random",
                "Similarity-based"
            ],
            key="furniture_arrangement"
        )

    with col2:

        categories = sorted(
            products["category"].unique().tolist()
        )

        category = st.selectbox(
            "Furniture Category",
            ["All categories"] + categories,
            key="furniture_category"
        )

    with col3:

        search_query = st.text_input(
            "Search Furniture",
            placeholder="Name, ID, category or colour",
            key="furniture_search"
        )

    # --------------------------------------------------------
    # DISPLAY DATA
    # --------------------------------------------------------

    if st.session_state.similar_view:

        gallery_data = (
            st.session_state.similar_results.copy()
            if st.session_state.similar_results is not None
            else pd.DataFrame()
        )

        if not gallery_data.empty:

            if category != "All categories":

                gallery_data = gallery_data[
                    gallery_data["category"] == category
                ]

            if search_query.strip():

                query = search_query.strip()

                mask = pd.Series(
                    False,
                    index=gallery_data.index
                )

                for column in [
                    "product_id",
                    "name",
                    "category",
                    "color"
                ]:

                    if column in gallery_data.columns:

                        mask |= gallery_data[column].astype(str).str.contains(
                            query,
                            case=False,
                            regex=False,
                            na=False
                        )

                gallery_data = gallery_data[mask]

    else:

        gallery_data = filter_furniture(
            arrangement,
            category,
            search_query
        )

    gallery_data = gallery_data.reset_index(drop=True)

    # --------------------------------------------------------
    # SELECTED PRODUCT DETAILS
    # --------------------------------------------------------

    if st.session_state.selected_id:

        selected_id = str(
            st.session_state.selected_id
        )

        if selected_id in product_lookup.index:

            selected = product_lookup.loc[selected_id]

            st.divider()

            show_section_label("PRODUCT INFORMATION")

            st.subheader("Selected Product")

            image_col, details_col = st.columns([1, 2])

            with image_col:

                image_path = get_image_path(
                    selected["thumbnail_path"]
                )

                if image_path:

                    st.image(
                        str(image_path),
                        use_container_width=True
                    )

                else:

                    st.info("Product image unavailable.")

            with details_col:

                with st.container(border=True):

                    product_information(selected)

            # ------------------------------------------------
            # SIMILARITY CONTROLS
            # ------------------------------------------------

            st.markdown("#### Find Similar Products")

            st.caption(
                "Compare this product with other furniture "
                "using different visual feature representations."
            )

            method_col, count_col, button_col = st.columns(
                [2, 1, 1]
            )

            with method_col:

                similarity_method = st.selectbox(
                    "Similarity Method",
                    [
                        "CLIP",
                        "HOG",
                        "Colour Histogram"
                    ],
                    key="furniture_similarity_method"
                )

            with count_col:

                top_n = st.selectbox(
                    "Number of Results",
                    [5, 10, 15, 20, 30],
                    index=1,
                    key="furniture_top_n"
                )

            with button_col:

                st.write("")

                find_button = st.button(
                    "Find Similar",
                    type="primary",
                    use_container_width=True,
                    key="find_similar_button"
                )

            if find_button:

                with st.spinner(
                    "Calculating visual similarity..."
                ):

                    try:

                        results = get_similar_products(
                            selected_id,
                            similarity_method,
                            top_n
                        )

                        st.session_state.similar_results = results

                        st.session_state.similar_view = True

                        st.session_state.furniture_page = 0

                        st.rerun()

                    except Exception as e:

                        st.error(
                            f"Similarity search failed: {e}"
                        )

            # ------------------------------------------------
            # BACK BUTTON - CORRECTED
            # ------------------------------------------------

            if st.button(
                "← Back to Furniture Gallery",
                key="back_to_furniture_button",
                use_container_width=True
            ):

                reset_furniture_gallery()

                st.rerun()

    # --------------------------------------------------------
    # FURNITURE GALLERY
    # --------------------------------------------------------

    st.divider()

    if st.session_state.similar_view:

        show_section_label("SIMILARITY RESULTS")

        st.subheader("Visually Similar Products")

    else:

        show_section_label("PRODUCT COLLECTION")

        st.subheader("Furniture Collection")

    st.caption(
        f"{len(gallery_data):,} products available."
    )

    total_products = len(gallery_data)

    total_pages = max(
        1,
        (total_products + PAGE_SIZE - 1) // PAGE_SIZE
    )

    # Ensure the current page remains valid after filtering.

    st.session_state.furniture_page = min(
        st.session_state.furniture_page,
        total_pages - 1
    )

    page = st.session_state.furniture_page

    start = page * PAGE_SIZE

    end = min(
        start + PAGE_SIZE,
        total_products
    )

    visible = gallery_data.iloc[start:end]

    if visible.empty:

        st.warning(
            "No products found. Try changing your filters."
        )

    else:

        columns = st.columns(5)

        for index, (_, product) in enumerate(
            visible.iterrows()
        ):

            with columns[index % 5]:

                with st.container(border=True):

                    image_path = get_image_path(
                        product["thumbnail_path"]
                    )

                    if image_path:

                        st.image(
                            str(image_path),
                            use_container_width=True
                        )

                    else:

                        st.info("Image unavailable")

                    st.markdown(
                        f"**{product['name']}**"
                    )

                    st.caption(
                        product["category"]
                    )

                    st.caption(
                        f"ID: {product['product_id']}"
                    )

                    if "similarity" in product.index:

                        st.caption(
                            f"Similarity: {product['similarity']:.4f}"
                        )

                    if st.button(
                        "View Product",
                        key=f"furniture_{product['product_id']}",
                        use_container_width=True
                    ):

                        st.session_state.selected_id = str(
                            product["product_id"]
                        )

                        st.rerun()

    # --------------------------------------------------------
    # PAGINATION
    # --------------------------------------------------------

    st.divider()

    previous_col, page_col, next_col = st.columns(
        [1, 2, 1]
    )

    with previous_col:

        if st.button(
            "← Previous",
            disabled=(page == 0),
            use_container_width=True,
            key="furniture_previous"
        ):

            st.session_state.furniture_page -= 1

            st.rerun()

    with page_col:

        st.html(
            f"""
            <div class="fie-page-counter">
                Page {page + 1} of {total_pages}
            </div>
            """
        )

    with next_col:

        if st.button(
            "Next →",
            disabled=(page >= total_pages - 1),
            use_container_width=True,
            key="furniture_next"
        ):

            st.session_state.furniture_page += 1

            st.rerun()


# ============================================================
# TAB 2: ROOM EXPLORER
# ============================================================

with room_tab:

    show_section_label("EXPLORE INTERIOR SPACES")

    st.header("Discover Interior Designs")

    st.caption(
        "Explore IKEA room scenes and investigate the furniture "
        "associated with each interior."
    )

    # --------------------------------------------------------
    # ROOM SELECTION
    # --------------------------------------------------------

    room_options = rooms["room_path"].tolist()

    if not room_options:

        st.warning("No room images are available.")

    else:

        selected_room = st.selectbox(
            "Choose an Interior",
            room_options,
            format_func=lambda path: room_lookup[path]["room_name"],
            key="selected_room_path"
        )

        # Reset selected furniture when the room changes.

        if st.session_state.current_room != selected_room:

            st.session_state.current_room = selected_room

            clear_room_selection()

        room = room_lookup[selected_room]

        # ----------------------------------------------------
        # ROOM IMAGE AND INFORMATION
        # ----------------------------------------------------

        room_items = room_products[
            room_products["room_path"] == selected_room
        ].copy()

        image_path = get_image_path(selected_room)

        image_col, info_col = st.columns([3, 1])

        with image_col:

            if image_path:

                st.image(
                    str(image_path),
                    caption=room["room_name"],
                    use_container_width=True
                )

            else:

                st.warning("Room image unavailable.")

        with info_col:

            st.metric(
                "Associated Products",
                room.get("matched_product_count", 0)
            )

            st.metric(
                "Unique Categories",
                room_items["category"].nunique()
            )

            st.metric(
                "Products Displayed",
                len(room_items)
            )

        st.caption(
            "Furniture is associated with each interior through "
            "the dataset's original ground-truth relationships."
        )

        st.divider()

        # ----------------------------------------------------
        # ROOM FILTERS
        # ----------------------------------------------------

        room_col1, room_col2 = st.columns(2)

        with room_col1:

            room_category_options = [
                "All categories"
            ] + sorted(
                room_items["category"].dropna().unique().tolist()
            )

            room_category = st.selectbox(
                "Furniture Category",
                room_category_options,
                key="room_category"
            )

        with room_col2:

            room_search = st.text_input(
                "Search Furniture",
                placeholder="Product name or ID",
                key="room_search"
            )

        # Category filter

        if room_category != "All categories":

            room_items = room_items[
                room_items["category"] == room_category
            ]

        # Search filter

        if room_search.strip():

            query = room_search.strip()

            mask = pd.Series(
                False,
                index=room_items.index
            )

            for column in [
                "product_id",
                "name",
                "category",
                "color"
            ]:

                if column in room_items.columns:

                    mask |= room_items[column].astype(str).str.contains(
                        query,
                        case=False,
                        regex=False,
                        na=False
                    )

            room_items = room_items[mask]

        room_items = room_items.reset_index(drop=True)

        # ----------------------------------------------------
        # ROOM GALLERY + SIDE DETAILS PANEL
        # ----------------------------------------------------

        st.subheader("Furniture in This Interior")

        st.caption(
            f"{len(room_items)} products match your selection."
        )

        gallery_col, detail_col = st.columns(
            [2.7, 1.3],
            gap="large"
        )

        # ====================================================
        # LEFT SIDE: FURNITURE GALLERY
        # ====================================================

        with gallery_col:

            if room_items.empty:

                st.info(
                    "No matching furniture found. "
                    "Try changing your filters."
                )

            else:

                room_columns = st.columns(3)

                for index, (_, product) in enumerate(
                    room_items.iterrows()
                ):

                    with room_columns[index % 3]:

                        with st.container(border=True):

                            product_image = get_image_path(
                                product["thumbnail_path"]
                            )

                            if product_image:

                                st.image(
                                    str(product_image),
                                    use_container_width=True
                                )

                            else:

                                st.info("Image unavailable")

                            st.markdown(
                                f"**{product['name']}**"
                            )

                            st.caption(
                                product["category"]
                            )

                            st.caption(
                                f"ID: {product['product_id']}"
                            )

                            if st.button(
                                "View Details",
                                key=f"room_{product['product_id']}_{index}",
                                use_container_width=True
                            ):

                                st.session_state.room_selected_id = str(
                                    product["product_id"]
                                )

                                st.rerun()

        # ====================================================
        # RIGHT SIDE: SELECTED PRODUCT DETAILS
        # ====================================================

        with detail_col:

            st.markdown(
                '<div class="fie-detail-heading">Product Details</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="fie-detail-subtitle">'
                'Selected furniture from this interior'
                '</div>',
                unsafe_allow_html=True
            )

            selected_pid = st.session_state.room_selected_id

            if selected_pid:

                selected_items = room_products[
                    (room_products["room_path"] == selected_room) &
                    (room_products["product_id"].astype(str) == str(selected_pid))
                ]

                if not selected_items.empty:

                    selected_product = selected_items.iloc[0]

                    with st.container(border=True):

                        # Product image

                        product_image = get_image_path(
                            selected_product["thumbnail_path"]
                        )

                        if product_image:

                            st.image(
                                str(product_image),
                                use_container_width=True
                            )

                        else:

                            st.info("Image unavailable")

                        st.markdown(
                            f"### {clean_value(selected_product.get('name'))}"
                        )

                        st.caption(
                            f"Product ID: "
                            f"{clean_value(selected_product.get('product_id'))}"
                        )

                        st.divider()

                        st.write(
                            "**Category**"
                        )

                        st.write(
                            clean_value(selected_product.get("category"))
                        )

                        st.write(
                            "**Colour**"
                        )

                        st.write(
                            clean_value(selected_product.get("color"))
                        )

                        st.write(
                            "**Description**"
                        )

                        st.write(
                            clean_value(
                                selected_product.get("description"),
                                "Not available."
                            )
                        )

                        st.divider()

                        if st.button(
                            "✕ Close Details",
                            key="close_room_details",
                            use_container_width=True
                        ):

                            clear_room_selection()

                            st.rerun()

                else:

                    st.warning(
                        "The selected product is not available "
                        "for this room."
                    )

                    if st.button(
                        "Clear Selection",
                        key="clear_invalid_room_selection"
                    ):

                        clear_room_selection()

                        st.rerun()

            else:

                st.html("""
                <div class="fie-empty-panel">
                    <div style="font-size: 2rem;">🪑</div>
                    <br>
                    <strong>No product selected</strong>
                    <br><br>
                    Choose a furniture item from the gallery
                    to view its details here.
                </div>
                """)


# ============================================================
# TAB 3: ABOUT THE PROJECT
# ============================================================

with about_tab:

    show_section_label("PROJECT OVERVIEW")

    st.header("About Furniture Intelligence Explorer")

    st.markdown(
        """
        This project explores the IKEA Interior Design Dataset
        through visual feature extraction, similarity analysis
        and room-product relationships.

        The aim is to understand how different visual
        representations can change the way furniture is explored.
        """
    )

    st.divider()

    # --------------------------------------------------------
    # DATASET OVERVIEW
    # --------------------------------------------------------

    st.subheader("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Product Records", "2,191")

    col2.metric("Available Product Images", "2,187")

    col3.metric("Available Room Images", "215")

    st.divider()

    # --------------------------------------------------------
    # FEATURE EXTRACTION
    # --------------------------------------------------------

    st.subheader("Feature Extraction Methods")

    feature_col1, feature_col2, feature_col3 = st.columns(3)

    with feature_col1:

        with st.container(border=True):

            st.markdown("### 🎨 Colour Histogram")

            st.write(
                "Represents the distribution of colours "
                "within furniture images."
            )

            st.caption(
                "Focus: Colour characteristics"
            )

    with feature_col2:

        with st.container(border=True):

            st.markdown("### ◈ HOG")

            st.write(
                "Histogram of Oriented Gradients captures "
                "edges, shapes and structural information."
            )

            st.caption(
                "Focus: Shapes and structure"
            )

    with feature_col3:

        with st.container(border=True):

            st.markdown("### ✦ CLIP")

            st.write(
                "ViT-B-32 uses pretrained image embeddings "
                "to represent higher-level visual characteristics."
            )

            st.caption(
                "Focus: Higher-level visual features"
            )

    st.divider()

    # --------------------------------------------------------
    # SIMILARITY CALCULATION
    # --------------------------------------------------------

    st.subheader("Similarity Calculation")

    st.write(
        "Cosine similarity is used to compare feature vectors "
        "and retrieve visually similar products."
    )

    st.divider()

    # --------------------------------------------------------
    # GRID ARRANGEMENTS
    # --------------------------------------------------------

    st.subheader("Grid Arrangements")

    grid_col1, grid_col2, grid_col3 = st.columns(3)

    with grid_col1:

        with st.container(border=True):

            st.markdown("### 01 · Original")

            st.write(
                "Displays products in their original "
                "dataset order."
            )

    with grid_col2:

        with st.container(border=True):

            st.markdown("### 02 · Random")

            st.write(
                "Displays products in a randomly "
                "shuffled arrangement."
            )

    with grid_col3:

        with st.container(border=True):

            st.markdown("### 03 · Similarity")

            st.write(
                "Uses a nearest-neighbour sequence based "
                "on CLIP image embeddings."
            )

    st.divider()

    # --------------------------------------------------------
    # ROOM EXPLORATION
    # --------------------------------------------------------

    st.subheader("Room Exploration")

    st.write(
        "The Room Explorer uses the dataset's original "
        "room-product relationships to connect interior "
        "photographs with furniture."
    )

    st.info(
        "The furniture associations come from the dataset's "
        "recorded relationships. The application does not "
        "independently detect furniture inside room images."
    )

    st.divider()

    # --------------------------------------------------------
    # RESPONSIBLE DATASET USE
    # --------------------------------------------------------

    st.subheader("Responsible Dataset Use")

    st.write(
        "The original dataset README states that IKEA "
        "photographs are permitted for non-commercial use only."
    )

    st.caption(
        "Original images should not be redistributed publicly "
        "without checking the applicable permissions."
    )


# ============================================================
# 11. FOOTER
# ============================================================

st.html("""
<div class="fie-footer">

    <strong>Furniture Intelligence Explorer</strong>

    <br>

    Visual Intelligence Studio · IKEA Interior Design Dataset

</div>
""")