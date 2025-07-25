import streamlit as st
from PIL import Image
import requests
import io

# --- Page Configuration ---
st.set_page_config(layout="wide", page_title="Virtual Try-On Prototype")

# --- Backend API URL ---
# This is the address of the FastAPI server we have running.
BACKEND_URL = "http://127.0.0.1:8000/try-on/"

# --- Main Title ---
st.markdown("<h1 style='text-align: center; color: #2B3467;'>Virtual Try-On</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Upload a photo of a person and a piece of clothing to see the magic.</p>", unsafe_allow_html=True)

st.write("---") 

# --- UI for Uploads ---
col1, col2 = st.columns(2)

with col1:
    st.markdown("<h3 style='text-align: center;'>Step 1: Upload Your Photo</h3>", unsafe_allow_html=True)
    person_image_file = st.file_uploader(
        "Upload an image of a person (full body is best!)", 
        type=["jpg", "jpeg", "png"],
        key="person_uploader"
    )
    if person_image_file:
        st.image(person_image_file, caption="This is you!", use_column_width=True)

with col2:
    st.markdown("<h3 style='text-align: center;'>Step 2: Upload Clothing</h3>", unsafe_allow_html=True)
    cloth_image_file = st.file_uploader(
        "Upload a photo of a single clothing item or a full outfit", 
        type=["jpg", "jpeg", "png"],
        key="cloth_uploader"
    )
    if cloth_image_file:
        st.image(cloth_image_file, caption="Your chosen item.", use_column_width=True)

st.write("---")

# --- Options and Generation ---
st.markdown("<h3 style='text-align: center;'>Step 3: Select Options & Generate</h3>", unsafe_allow_html=True)

col_center1, col_center2, col_center3 = st.columns([1, 1.5, 1])

with col_center2:
    # Map the user-friendly names to the categories the model might expect
    category_mapping = {
        'Upper Body (e.g., Shirt, Jacket)': 'upper',
        'Lower Body (e.g., Pants, Skirt)': 'lower',
        'Full Outfit (Upper & Lower)': 'both'
    }
    display_category = st.radio(
        "What type of clothing is this?",
        list(category_mapping.keys()),
        horizontal=False,
        key="try_on_type"
    )
    
    # Get the short category name to send to the backend
    selected_category = category_mapping[display_category]

    st.write("") 

    if person_image_file and cloth_image_file:
        if st.button("✨ Generate Virtual Try-On", use_container_width=True):
            with st.spinner('Sending images to the AI model... This might take a moment.'):
                # --- Prepare data for the API request ---
                # The 'files' parameter takes a dictionary where keys are the field names
                # expected by the FastAPI endpoint ('person_image', 'cloth_image').
                files = {
                    'person_image': (person_image_file.name, person_image_file.getvalue(), person_image_file.type),
                    'cloth_image': (cloth_image_file.name, cloth_image_file.getvalue(), cloth_image_file.type)
                }
                # The 'data' parameter sends the other form fields.
                payload = {'category': selected_category}

                try:
                    # --- Make the API Call ---
                    response = requests.post(BACKEND_URL, files=files, data=payload, timeout=300)

                    # --- Process the Response ---
                    if response.status_code == 200:
                        # If successful, the backend returns the image file.
                        # We read the image from the response content.
                        final_image = Image.open(io.BytesIO(response.content))
                        
                        st.success("Done! Here's your virtual try-on.")
                        st.write("---")
                        st.markdown("<h2 style='text-align: center;'>Your Result</h2>", unsafe_allow_html=True)
                        st.image(final_image, caption="Your new look!", use_column_width=True)
                    else:
                        # If the backend returned an error, display it.
                        st.error(f"Error from backend: {response.status_code} - {response.text}")

                except requests.exceptions.RequestException as e:
                    st.error(f"Failed to connect to the backend: {e}")
    else:
        st.info("Please upload both a person and a clothing image to enable generation.")

# --- Instructions and Tips ---
with st.expander("💡 Tips for Best Results"):
    st.markdown("""
        - **Person Image:** Use a clear, full-body photo where your arms are slightly away from your body (A-pose).
        - **Clothing Image:** Use a photo of the clothing item laid flat on a neutral, non-busy background.
        - **Lighting:** Good, even lighting in both photos works best!
    """)
