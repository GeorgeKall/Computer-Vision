import cairosvg
from PIL import Image
import io

png_data = cairosvg.svg2png(
    url="assets/logo.svg",
    output_width=256,
    output_height=256
)

image = Image.open(io.BytesIO(png_data))
image.save("assets/logo.ico", format="ICO",
           sizes=[(16, 16), (32, 32), (48, 48), (256, 256)])