# Furniture Intelligence Explorer

### Visual AI | Visual Intelligence Studio Mini Project

An interactive visual exploration project using the IKEA Interior Design Dataset. The project explores how different feature extraction methods identify similarities between furniture products and how different image arrangements reveal patterns in a collection.

**Student:** Sunny Bind  
**Project:** Furniture Intelligence Explorer  
**Dataset:** IKEA Interior Design Dataset  
**Language:** Python

---

## 1. Project Overview

The aim of this project is to explore furniture images using computer vision and visual similarity methods.

I developed an interactive application that allows users to browse IKEA furniture, search for products, view product details and find visually similar items.

The project also includes a Room Explorer, where users can select room photographs and explore the furniture associated with each room.

Three versions of the application were developed:

- Native Python using Tkinter.
- Gradio.
- Streamlit.

## 2. Dataset

**Dataset:** IKEA Interior Design Dataset

**Source:** https://github.com/IvonaTau/ikea

The dataset contains furniture product images, room photographs, product descriptions, categories and relationships between furniture items and rooms.

The processed dataset used in this project contains:

| Dataset information | Count |
|---|---:|
| Product records | 2,191 |
| Available product images | 2,187 |
| Available room images | 215 |
| Room-product relationships | 2,638 |

The original dataset images belong to IKEA.com and are provided for non-commercial use. The original image dataset is not included in this repository. Users must obtain the dataset separately and follow its terms of use.

## 3. Feature Extraction Methods

I used three methods to extract visual information from product images.

**Colour Histogram:** Represents the distribution of colours in an image using 512 features.

**HOG (Histogram of Oriented Gradients):** Captures edges and structural information using 8,100 features.

**CLIP (ViT-B-32):** Uses a pretrained model to generate 512-dimensional image embeddings that represent broader visual characteristics.

Cosine similarity is used to compare feature representations.

## 4. Main Features

### Furniture Explorer
- Browse furniture products using an image gallery.
- Search products using product information.
- Filter products by category.
- View product details.
- Retrieve similar products using Colour Histogram, HOG and CLIP.

### Grid Arrangements
Three arrangements are supported:

1. Original or raster order.
2. Random order.
3. Similarity-based order using CLIP embeddings.

### Room Explorer
- Browse interior photographs.
- View furniture associated with selected rooms.
- Explore product information and details.

The room-furniture relationships are taken from the original dataset metadata.

## 5. Experiments and Findings

### Similarity Method Comparison

I compared Colour Histogram, HOG and CLIP using three query products: MLA, NORRKER Chair and RISSLA Box File.

The results showed that different methods identify different types of similarity.

- HOG performed particularly well for the NORRKER Chair.
- CLIP performed particularly well for the RISSLA Box File when comparing broader product families.
- Colour Histogram mainly focused on colour distribution.

### Broader Product Family Matching

| Query product | Colour Histogram | HOG | CLIP |
|---|---:|---:|---:|
| NORRKER Chair | 50% | 100% | 90% |
| RISSLA Box File | 0% | 50% | 100% |
![Broader Product Family Comparison](experiments/charts/broader_product_family_comparison.png)

### Grid Arrangement Comparison

| Arrangement | Mean neighbouring similarity | Same-category neighbours |
|---|---:|---:|
| Original | 0.5103 | 3.34% |
| Random | 0.4439 | 0.41% |
| Similarity-based | 0.7997 | 41.26% |
![Grid Arrangement Comparison](experiments/charts/grid_arrangement_comparison.png)

![Category Consistency](experiments/charts/category_consistency.png)

The similarity-based arrangement produced the highest mean neighbouring similarity.

These experiments helped me understand how feature extraction and image arrangement affect visual exploration.

## 6. Project Structure

```text
Furniture-Intelligence-Explorer/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── native_explorer.py
├── app_gradio_integrated.py
├── app_streamlit_integrated.py
│
├── visual_analysis.py
├── grid_generator.py
├── room_analysis.py
│
├── prepare_dataset.py
├── prepare_room_data.py
├── generate_thumbnails.py
├── extract_features.py
├── extract_clip_features.py
│
├── compare_similarity_methods.py
├── compare_grid_arrangements.py
├── analyze_product_families.py
├── generate_experiment_charts.py
├── generate_family_chart.py
│
├── experiments/
│   ├── charts/
│   └── experiment result CSV files
│
└── grid_orders/
    ├── original_order.csv
    ├── random_order.csv
    └── similarity_order.csv
```

## 7. Requirements

- Python 3.12
- NumPy
- Pandas
- Pillow
- Matplotlib
- Scikit-learn
- Scikit-image
- PyTorch
- Torchvision
- OpenCLIP
- Gradio
- Streamlit

Install the required packages using:

```bash
pip install -r requirements.txt
```

## 8. Setup Instructions

### Step 1: Download the Dataset

Download the IKEA Interior Design Dataset from:

https://github.com/IvonaTau/ikea

Extract the dataset and place the `images` and `text_data` folders in the project directory.

Do not upload the original dataset files to this repository.

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

For Windows PowerShell:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Prepare the Dataset and Features

Run the preparation scripts from the project directory:

```bash
python prepare_dataset.py
python generate_thumbnails.py
python extract_features.py
python extract_clip_features.py
python prepare_room_data.py
```

These scripts prepare the product metadata, thumbnails, feature representations and room-product relationships required by the applications.

## 9. Running the Applications

### Native Python

```bash
python native_explorer.py
```

### Gradio

```bash
python app_gradio_integrated.py
```

### Streamlit

```bash
streamlit run app_streamlit_integrated.py
```

## 10. Running the Experiments

The experiment scripts can be executed after preparing the dataset and feature files.

```bash
python compare_similarity_methods.py
python compare_grid_arrangements.py
python analyze_product_families.py
python generate_experiment_charts.py
python generate_family_chart.py
```

The generated experiment results and charts are saved in the `experiments` directory.

## 11. References

1. Tautkute, I., et al. (2017). *What Looks Good with my Sofa: Multimodal Search Engine for Interior Design*. FedCSIS. DOI: 10.15439/2017F56.
2. IvonaTau. *Interior Design Dataset – IKEA*. https://github.com/IvonaTau/ikea
3. Radford, A., et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision*. ICML.
4. LAION. *CLIP ViT-B/32, LAION-2B pretrained checkpoint*. https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K

## 12. AI Usage Disclosure

ChatGPT was used to assist with understanding the dataset, explaining feature extraction methods, debugging Python code, improving application interfaces and preparing experiment scripts.

The code was run and tested locally. Experiment results were checked using generated CSV files and charts.

---
## Project Report
[View the Furniture Intelligence Explorer – Visual Data Exploration Report](report/Furniture_Intelligence_Explorer_Report.pdf)

## Project Showcase Video
[Watch the Furniture Intelligence Explorer – Project Showcase](https://youtu.be/g_4LIj9U68w)