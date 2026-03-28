from ipywidgets import widgets, HBox, VBox, GridBox, Layout
from markdown import markdown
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


def makeOutputGrid(image, text) -> GridBox:
    buffer = BytesIO()
    image.save(buffer, format="JPEG")

    img = widgets.Image(
        value=buffer.getvalue(),
        format="jpeg",
        width=image.size[0],
        height=image.size[1],
    )
    merged = widgets.HTML(markdown(text))

    grid = GridBox(
        children=[img, merged],
        layout=Layout(
            grid_template_columns="1fr 1fr 1fr",
            grid_template_rows="auto",
            grid_gap="10px",
        ),
    )

    img.layout.grid_column = "1"
    merged.layout.grid_column = "2 / 3"  # span column 2 and 3

    return grid
