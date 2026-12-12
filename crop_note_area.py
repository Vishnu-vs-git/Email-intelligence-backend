
from PIL import Image

image = Image.open(
    "pdf_inspection_output/page_143_300dpi.png"
)

# Crop the area containing the four missing note references.
crop = image.crop((
    800,   # Left
    900,   # Top
    1150,  # Right
    1520   # Bottom
))

# Enlarge for easier inspection.
crop = crop.resize(
    (crop.width * 3, crop.height * 3)
)

crop.save("pdf_inspection_output/missing_notes_crop.png")

print("Crop saved successfully.")
