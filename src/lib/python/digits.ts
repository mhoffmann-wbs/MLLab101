/** Where the deployed site serves `static/data/`. */
export const DATA_BASE_URL = 'https://mhoffmann-wbs.github.io/MLLab101/data/';
export const DIGITS_URL = `${DATA_BASE_URL}digits14.csv`;

/**
 * Python that loads the app's 600 digits (MNIST, shrunk to 14×14, see `scripts/gen_digits.py`). The snippets download
 * the same table the app bundles, from the deployed site, both in Pyodide and in a normal install. Needs `io` and
 * `numpy as np` imported.
 */
export const loadDigitsPython = `def load_digits14():
    # the app's 600 digits: MNIST shrunk to 14x14, 60 per digit, shuffled
    url = "${DIGITS_URL}"
    try:
        from pyodide.http import open_url  # in the browser (Pyodide)
        text = open_url(url).read()
    except ImportError:  # in a normal Python install
        from urllib.request import urlopen
        text = urlopen(url).read().decode()
    table = np.loadtxt(io.StringIO(text), delimiter=",", dtype=int)
    return table[:, 1:], table[:, 0]  # 196 pixels 0-16 (row by row), labels 0-9`;
