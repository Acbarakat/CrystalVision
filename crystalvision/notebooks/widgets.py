from ipywidgets import widgets, HBox, VBox
from io import BytesIO


def image2widget(im) -> widgets.Image:
    buffer = BytesIO()
    im.save(buffer, format="jpeg")

    w, h = im.size  # ← Pillow image size

    img = widgets.Image(value=buffer.getvalue(), format="jpeg")
    img.layout = widgets.Layout(
        width=f"{w}px", height=f"{h}px", flex="0 0 auto"  # 🔑 prevents squishing
    )
    return img


def makeImageHBox(*images) -> HBox:
    widgets_list = []

    for im in images:
        widgets_list.append(image2widget(im))

    return HBox(widgets_list)


def cardImageGrid(ds, rows, cols) -> VBox:
    result = []
    for x in range(rows):
        result.append(
            makeImageHBox(*[c["image"] for c in ds.skip(x * cols).select(range(cols))])
        )
    return VBox(result)
