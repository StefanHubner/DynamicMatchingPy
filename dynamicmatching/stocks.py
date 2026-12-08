import numpy as np
import pandas as pd


def couple_stock_table(observed, fitted, years, population, start):
    """January couple counts on the historical path, at observed population sizes."""
    period = slice(start, len(observed))
    adults = np.asarray(population, dtype=float)[period]
    counts = {}
    for source, masses in (("Data", observed), ("Model", fitted)):
        mu = np.asarray(masses[period], dtype=float)
        # Couple cells count pairs once. The final row and column contain singles.
        counts["Married couples", source] = adults * mu[:, 1:-1, 1:-1].sum(axis=(1, 2))
        counts["Cohabiting couples", source] = adults * mu[:, 0, 0]
    columns = pd.MultiIndex.from_product([["Married couples", "Cohabiting couples"],
                                          ["Data", "Model"]])
    index = pd.Index(years[period], name="Year")
    return pd.DataFrame(counts, index=index, columns=columns).round().astype("int64")


def couple_stock_latex(table, spec):
    caption = (f"January stocks of couples for {spec}. Counts use the observed adult "
               f"population each year. The model starts from the observed {table.index[0]} stocks.")
    styled = table.rename_axis(index=None, columns=[None, "Year"]).style.format(thousands=",")
    return styled.to_latex(caption=caption, label=f"tab:{spec}-couple-stocks", hrules=True,
                           position="htbp", position_float="centering", multicol_align="c")
