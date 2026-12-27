"""Export complete plot bounds without the redundant figure headings."""


def save_plot(path, **kwargs):
    """Keep axes, offset notation, legends and annotations in the tight bounds.

    ROBERT's headings use either Axes titles or Text with the explicit title gid.
    Hiding those artists before measuring avoids guessing a pixel crop from an
    image whose size varies with tick labels, scientific notation and legends.
    """
    from matplotlib import pyplot as plt

    figure = plt.gcf()
    titles = []
    if figure._suptitle is not None:
        titles.append(figure._suptitle)
    for axes in figure.axes:
        titles.extend((axes.title, axes._left_title, axes._right_title))
        titles.extend(text for text in axes.texts if text.get_gid() == 'robert-plot-title')
    visibility = [(title, title.get_visible()) for title in titles]
    try:
        for title, _ in visibility:
            title.set_visible(False)
        kwargs.setdefault('bbox_inches', 'tight')
        kwargs.setdefault('pad_inches', 0.1)
        figure.savefig(path, **kwargs)
    finally:
        for title, visible in visibility:
            title.set_visible(visible)
