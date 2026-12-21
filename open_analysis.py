import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import numpy as np
    import altair as alt
    from scipy import stats

    return alt, mo, np, pd, stats


@app.cell
def _(mo, pd):
    url = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-07-07/coffee_ratings.csv"

    raw_df = pd.read_csv(url)
    coffees_intro = mo.md(
        f"""
        ## Tab 1 — The coffees

        We explore specialty-coffee ratings and ask: **What makes a great coffee?**

        **Data source:** [TidyTuesday — Coffee Ratings (7 July 2020)]({url})

        The original dataset contains **{len(raw_df):,}** coffee records.
        """
    )
    return coffees_intro, raw_df


@app.cell
def _(mo, np, pd, raw_df):
    # Keep Arabica only: Robusta was graded with a different form.
    df = raw_df.loc[raw_df["species"].eq("Arabica")].copy()
    arabica_count = len(df)

    # The numeric mean-altitude field is used because the free-text altitude
    # column contains mixed formats (ranges, units and typographical errors).
    df["altitude_m"] = pd.to_numeric(df["altitude_mean_meters"], errors="coerce")
    too_high = df["altitude_m"].gt(3000).sum()
    too_low = df["altitude_m"].lt(100).sum()
    missing_altitude = df["altitude_m"].isna().sum()
    df = df.loc[df["altitude_m"].isna() | df["altitude_m"].between(100, 3000)].copy()

    zero_points = df["total_cup_points"].eq(0).sum()
    df = df.loc[df["total_cup_points"].gt(0)].copy()

    moisture_zeros = df["moisture"].eq(0).sum()
    df.loc[df["moisture"].eq(0), "moisture"] = np.nan

    # Keep missing processing information as an explicit category.
    process_map = {
        "Washed / Wet": "Washed",
        "Natural / Dry": "Natural",
        "Pulped natural / honey": "Honey",
        "Semi-washed / Semi-pulped": "Semi-washed",
        "Other": "Other",
    }
    df["processing"] = df["processing_method"].map(process_map).fillna("Unknown")

    # Harvest year is inconsistent free text. Extract the year from grading_date.
    df["grading_year"] = pd.to_numeric(
        df["grading_date"].astype(str).str.extract(r"(\d{4})\s*$")[0],
        errors="coerce",
    ).astype("Int64")

    cleaning_summary = pd.DataFrame(
        {
            "Cleaning step": [
                "Original records",
                "Arabica records kept",
                "Altitude above 3,000 m removed",
                "Altitude below 100 m removed",
                "Altitude missing (retained)",
                "Zero-point coffees removed",
                "Moisture zeros changed to missing",
            ],
            "Count": [
                len(raw_df),
                arabica_count,
                int(too_high),
                int(too_low),
                int(missing_altitude),
                int(zero_points),
                int(moisture_zeros),
            ],
        }
    )
    mo.md("## Data cleaning")
    cleaning_table = mo.ui.table(cleaning_summary)
    return cleaning_table, df


@app.cell
def _(cleaning_table, mo):
    coffees_cleaning = mo.vstack(
        [
            mo.md("## Data cleaning"),
            mo.md(
                """
                - Keep Arabica only because Robusta coffees used a different grading form.
                - Remove implausible altitude records outside 100–3,000 metres.
                - Remove the record with zero total points.
                - Treat zero moisture values as missing, not as real measurements.
                - Preserve missing processing method as **Unknown**.
                - Use the year in `grading_date` instead of the inconsistent free-text harvest year.
                """
            ),
            cleaning_table,
        ]
    )
    return (coffees_cleaning,)


@app.cell
def _(mo, pd):
    variable_table = pd.DataFrame(
        [
            ("country_of_origin", "Country where the coffee was grown", "Country name"),
            ("total_cup_points", "Overall cup-quality score", "Points (0–100)"),
            ("altitude_m", "Mean growing altitude", "Metres above sea level"),
            ("processing", "Post-harvest processing method", "Category"),
            ("moisture", "Moisture content of the green coffee", "Proportion"),
            ("grading_year", "Year the coffee was graded", "Year"),
            ("aroma", "Aroma tasting score", "Points (0–10)"),
            ("flavor", "Flavor tasting score", "Points (0–10)"),
            ("aftertaste", "Aftertaste tasting score", "Points (0–10)"),
            ("acidity", "Acidity tasting score", "Points (0–10)"),
            ("body", "Body tasting score", "Points (0–10)"),
            ("balance", "Balance tasting score", "Points (0–10)"),
            ("uniformity", "Uniformity tasting score", "Points (0–10)"),
            ("clean_cup", "Clean-cup tasting score", "Points (0–10)"),
            ("sweetness", "Sweetness tasting score", "Points (0–10)"),
            ("cupper_points", "Cupper's overall evaluation", "Points (0–10)"),
            ("category_one_defects", "Number of category-one defects", "Count"),
            ("category_two_defects", "Number of category-two defects", "Count"),
        ],
        columns=["Variable name", "Meaning", "Unit"],
    )
    coffees_variables = mo.vstack([mo.md("## Variables used"), mo.ui.table(variable_table)])
    return (coffees_variables,)


@app.cell
def _(alt, df, mo):
    points_chart = (
        alt.Chart(df[["total_cup_points"]])
        .mark_bar()
        .encode(
            x=alt.X("total_cup_points:Q", bin=alt.Bin(maxbins=30), title="Total cup points"),
            y=alt.Y("count():Q", title="Number of coffees"),
            tooltip=[alt.Tooltip("count():Q", title="Coffees")],
        )
        .properties(title="Distribution of coffee points", height=300)  
    )
    coffees_points = mo.vstack(
        [
            mo.md("## Distribution of points"),
            points_chart,
            mo.md(
                f"After cleaning, the analysis contains **{len(df):,} Arabica coffees**. "
                f"The mean score is **{df['total_cup_points'].mean():.2f}** points "
                f"(median **{df['total_cup_points'].median():.2f}**)."
            ),
        ]
    )
    return (coffees_points,)


@app.cell
def _(alt, df, mo):
    country_counts = df["country_of_origin"].value_counts()
    selected_countries = country_counts[country_counts >= 25].index.tolist()
    country_df = df[df["country_of_origin"].isin(selected_countries)].copy()
    country_order = (
        country_df.groupby("country_of_origin")["total_cup_points"]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )

    country_dropdown = mo.ui.dropdown(
        options=["All countries"] + sorted(selected_countries),
        value="All countries",
        label="Highlight a country",
    )
    base = alt.Chart(country_df[["country_of_origin", "total_cup_points"]]).encode(
        x=alt.X("country_of_origin:N", sort=country_order, title="Country"),
        y=alt.Y("total_cup_points:Q", title="Total cup points", scale=alt.Scale(zero=False)),
        tooltip=[
            alt.Tooltip("country_of_origin:N", title="Country"),
            alt.Tooltip("total_cup_points:Q", title="Points", format=".2f"),
        ],
    )
    country_bars = base.mark_boxplot(size=32)
    country_means = (
        alt.Chart(country_df[["country_of_origin", "total_cup_points"]])
        .mark_point(filled=True, size=55, color="#d95f02")
        .encode(
            x=alt.X("country_of_origin:N", sort=country_order),
            y="mean_points:Q",
            tooltip=["country_of_origin:N", alt.Tooltip("mean_points:Q", format=".2f")],
        )
        .transform_aggregate(
            mean_points="mean(total_cup_points)", groupby=["country_of_origin"]
        )
    )
    country_chart = (country_bars + country_means).properties(
        title="Points by country (countries with at least 25 coffees)",
        height=380,
    )
    coffees_countries =mo.vstack(
        [
            mo.md("## Coffee points by country"),
            mo.hstack([country_dropdown]),
            country_chart,
            mo.md(
                f"**{len(selected_countries)} countries** have at least 25 coffees "
                f"after cleaning. The boxplots show the spread; orange points show country means."
            ),
        ]
    )
    return coffees_countries, country_df, country_dropdown


@app.cell
def _(alt, country_df, country_dropdown, mo):
    # A country selector highlights the chosen country's box/mean in the chart.
    if country_dropdown.value == "All countries":
        highlighted = country_df.assign(selected="All countries")
        selected_note = "All qualifying countries are shown."
    else:
        highlighted = country_df.assign(
            selected=country_df["country_of_origin"].eq(country_dropdown.value).map(
                {True: "Selected country", False: "Other countries"}
            )
        )
        selected_note = f"Highlighted country: **{country_dropdown.value}**."
    highlight_chart = (
        alt.Chart(highlighted[["country_of_origin", "total_cup_points", "selected"]])
        .mark_circle(size=48, opacity=0.55)
        .encode(
            x=alt.X("country_of_origin:N", title="Country", sort="-y"),
            y=alt.Y("total_cup_points:Q", title="Total cup points"),
            color=alt.Color(
                "selected:N",
                scale=alt.Scale(
                    domain=["Selected country", "Other countries", "All countries"],
                    range=["#d95f02", "#b8c2cc", "#4c78a8"],
                ),
                legend=None,
            ),
            tooltip=["country_of_origin:N", alt.Tooltip("total_cup_points:Q", format=".2f")],
        )
        .properties(title="Country comparison — selected country highlighted", height=300)
    )
    coffees_highlight = mo.vstack([mo.md(selected_note), highlight_chart])
    return (coffees_highlight,)


@app.cell
def _(country_df, df, mo, pd, stats):
    # One-way ANOVA across countries with at least 25 observations.
    country_groups = [
        group["total_cup_points"].dropna().to_numpy()
        for _, group in country_df.groupby("country_of_origin")
    ]
    anova_result = stats.f_oneway(*country_groups)
    anova_table = pd.DataFrame(
        {
            "Test": ["One-way ANOVA: total points by country"],
            "Groups": [country_df["country_of_origin"].nunique()],
            "F statistic": [anova_result.statistic],
            "p-value": [anova_result.pvalue],
        }
    )

    # Independent Welch t-test: Washed vs Natural only.
    washed = df.loc[df["processing"].eq("Washed"), "total_cup_points"].dropna()
    natural = df.loc[df["processing"].eq("Natural"), "total_cup_points"].dropna()
    t_result = stats.ttest_ind(washed, natural, equal_var=False)
    ttest_table = pd.DataFrame(
        {
            "Group": ["Washed", "Natural"],
            "Number of coffees": [len(washed), len(natural)],
            "Mean points": [washed.mean(), natural.mean()],
        }
    )
    test_results = pd.DataFrame(
        {
            "Test": ["Welch independent-samples t-test: Washed vs Natural"],
            "t statistic": [t_result.statistic],
            "p-value": [t_result.pvalue],
            "Mean difference (Washed − Natural)": [washed.mean() - natural.mean()],
        }
    )
    coffees_tests = mo.vstack(
        [
            mo.md("# Statistical tests"),
            mo.md("# 1. ANOVA — do average points differ by country?"),
            mo.ui.table(anova_table),
            mo.md(
                "**Interpretation:** "
                + (
                    "The p-value is below 0.05, so at least one qualifying country's mean score differs."
                    if anova_result.pvalue < 0.05
                    else "The p-value is not below 0.05, so this test does not provide evidence of different country means."
                )
            ),
            mo.md("# 2. Welch t-test — Washed vs Natural"),
            mo.ui.table(ttest_table),
            mo.ui.table(test_results),
            mo.md(
                "**Interpretation:** "
                + (
                    "The difference is statistically significant at the 5% level."
                    if t_result.pvalue < 0.05
                    else "The difference is not statistically significant at the 5% level; the average scores are close."
                )
            ),
            mo.md(
                "These are observational comparisons, not proof that country or processing method causes a score difference."
            ),
        ]
    )
    return (coffees_tests,)


@app.cell
def _(mo):
    ### Written entirely by AI
    taste_intro = mo.md(r"""
    ## Tab 2 — Taste profiles (PCA)

    Every coffee gets **10 tasting scores** (0–10 points each). Their sum is the total cup score.
    Here we ask: **what is "taste" made of?** Do the 10 scores measure 10 different things,
    or only a few? And how do the countries differ in their taste profile?
    """)
    return (taste_intro,)


@app.cell
def _(alt, df, mo):
    taste_cols = [
        "aroma", "flavor", "aftertaste", "acidity", "body",
        "balance", "uniformity", "clean_cup", "sweetness", "cupper_points",
    ]
    taste_corr = df[taste_cols].corr().round(2)
    taste_corr_long = (
        taste_corr.reset_index()
        .rename(columns={"index": "score_1"})
        .melt(id_vars="score_1", var_name="score_2", value_name="r")
    )
    _base = alt.Chart(taste_corr_long).encode(
        x=alt.X("score_1:N", sort=taste_cols, title=None),
        y=alt.Y("score_2:N", sort=taste_cols, title=None),
    )
    taste_heatmap = (
        _base.mark_rect().encode(
            color=alt.Color("r:Q", scale=alt.Scale(scheme="blues", domain=[0, 1]), title="r"),
            tooltip=["score_1:N", "score_2:N", "r:Q"],
        )
        + _base.mark_text(fontSize=10).encode(
            text=alt.Text("r:Q", format=".2f"),
            color=alt.condition("datum.r > 0.6", alt.value("white"), alt.value("black")),
        )
    ).properties(title="Correlation of the 10 tasting scores", width=420, height=420)

    _six = ["aroma", "flavor", "aftertaste", "acidity", "body", "balance"]
    _six_corr = taste_corr.loc[_six, _six].where(lambda m: m < 1).stack()
    taste_section_1 = mo.vstack([
        mo.md("### 1. The tasting scores move together"),
        taste_heatmap,
        mo.md(
            f"Aroma, flavor, aftertaste, acidity, body, balance (and cupper points) are strongly correlated: "
            f"between **r = {_six_corr.min():.2f}** and **r = {_six_corr.max():.2f}**. "
            f"A coffee that tastes good in one of them usually tastes good in all of them. "
            f"Uniformity, clean cup and sweetness form a second, smaller group. "
            f"Because the scores overlap so much, we use **PCA** to summarise them in a few components."
        ),
    ])
    return taste_cols, taste_section_1


@app.cell
def _(alt, df, mo, np, pd, taste_cols):
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA

    # Standardise: every score gets mean 0 and standard deviation 1
    taste_scaled = StandardScaler().fit_transform(df[taste_cols])
    taste_pca = PCA().fit(taste_scaled)

    # The sign of a component is arbitrary. We flip it so that a HIGH score means a BETTER coffee.
    taste_signs = np.where(taste_pca.components_.sum(axis=1) < 0, -1, 1)
    taste_components = taste_pca.components_ * taste_signs[:, None]

    taste_explained = pd.DataFrame({
        "component": [f"PC{i + 1}" for i in range(len(taste_cols))],
        "eigenvalue": taste_pca.explained_variance_.round(2),
        "explained_%": (taste_pca.explained_variance_ratio_ * 100).round(1),
    })
    taste_explained["cumulative_%"] = taste_explained["explained_%"].cumsum().round(1)

    _bars = alt.Chart(taste_explained).mark_bar(color="#4c78a8").encode(
        x=alt.X("component:N", sort=None, title="Component"),
        y=alt.Y("explained_%:Q", title="Variance explained (%)", scale=alt.Scale(domain=[0, 100])),
        tooltip=["component", "eigenvalue", "explained_%", "cumulative_%"],
    )
    _line = alt.Chart(taste_explained).mark_line(point=True, color="#d95f02").encode(
        x=alt.X("component:N", sort=None),
        y="cumulative_%:Q",
    )
    _rule = alt.Chart().mark_rule(strokeDash=[4, 4], color="grey").encode(y=alt.datum(80))
    taste_scree = (_bars + _line + _rule).properties(
        title="Scree plot: bars = each component, orange line = cumulative (dashed = 80%)",
        width=520, height=300,
    )

    _two = taste_explained.loc[1, "cumulative_%"]
    _four = taste_explained.loc[3, "cumulative_%"]
    taste_section_2 = mo.vstack([
        mo.md("### 2. How many components do we need?"),
        mo.hstack([taste_scree, mo.ui.table(taste_explained, selection=None)]),
        mo.md(
            f"PC1 alone explains **{taste_explained.loc[0, 'explained_%']}%**, PC1 + PC2 explain **{_two}%** "
            f"(about two-thirds), and 4 components are needed to reach **{_four}%**.\n\n"
            f"**We keep 2 components.** Only PC1 and PC2 have an eigenvalue above 1 "
            f"(they explain more than one original score), and the scree plot has a clear elbow after PC2. "
            f"PC3 and PC4 add only about 6% each, and each of them is mostly a single score "
            f"(sweetness or uniformity), so they don't add a new idea."
        ),
    ])
    return taste_components, taste_scaled, taste_section_2


@app.cell
def _(alt, mo, pd, taste_cols, taste_components):
    taste_pc_names = {"PC1": "PC1, Overall taste", "PC2": "PC2 - No faults"}
    taste_loadings = pd.DataFrame(
        taste_components[:2].T, columns=["PC1", "PC2"], index=taste_cols
    ).round(2)
    taste_loadings_long = (
        taste_loadings.reset_index()
        .rename(columns={"index": "score"})
        .melt(id_vars="score", var_name="component", value_name="loading")
    )
    taste_loadings_long["component"] = taste_loadings_long["component"].map(taste_pc_names)

    taste_loadings_chart = (
        alt.Chart(taste_loadings_long)
        .mark_bar()
        .encode(
            x=alt.X("loading:Q", title="Loading", scale=alt.Scale(domain=[-0.2, 0.7])),
            y=alt.Y("score:N", sort=taste_cols, title=None),
            color=alt.condition("datum.loading > 0.3", alt.value("#d95f02"), alt.value("#b8c2cc")),
            column=alt.Column("component:N", title=None),
            tooltip=["component", "score", "loading"],
        )
        .properties(width=260, height=260, title="Which scores build each component?")
    )
    taste_section_3 = mo.vstack([
        mo.md("### 3. What do the components mean?"),
        taste_loadings_chart,
        mo.md(
            "**PC1. Overall taste.** Aroma, flavor, aftertaste, acidity, body, balance and cupper points "
            "all load about equally (0.34–0.40). A coffee with a high PC1 simply tastes better in every way.\n\n"
            "**PC2. No faults.** Uniformity, clean cup and sweetness load highly (about 0.55 each), "
            "the taste scores are close to 0. These three scores check that all cups are **clean, sweet and even**. "
            "Most coffees get the full 10 points here, so PC2 mainly separates coffees with a defect in some cups "
            "from coffees without one."
        ),
    ])
    return taste_pc_names, taste_section_3


@app.cell
def _(df, mo):
    _counts = df["country_of_origin"].value_counts()
    taste_countries = sorted(_counts[_counts >= 25].index.tolist())
    taste_country_dropdown = mo.ui.dropdown(
        options=taste_countries, value="Ethiopia", label="Choose a country"
    )
    return (taste_country_dropdown,)


@app.cell
def _(
    alt,
    df,
    mo,
    pd,
    taste_components,
    taste_country_dropdown,
    taste_pc_names,
    taste_scaled,
):
    taste_chosen = taste_country_dropdown.value
    taste_scores = pd.DataFrame({
        "overall_taste": taste_scaled @ taste_components[0],
        "no_faults": taste_scaled @ taste_components[1],
        "country": df["country_of_origin"].fillna("Unknown").to_numpy(),
        "points": df["total_cup_points"].to_numpy(),
    })
    taste_scores["group"] = taste_scores["country"].eq(taste_chosen).map(
        {True: taste_chosen, False: "Other countries"}
    )
    taste_scores = taste_scores.sort_values("group", key=lambda s: s.eq(taste_chosen))

    taste_score_plot = (
        alt.Chart(taste_scores)
        .mark_circle(size=40)
        .encode(
            x=alt.X("overall_taste:Q", title=taste_pc_names["PC1"]),
            y=alt.Y("no_faults:Q", title=taste_pc_names["PC2"]),
            color=alt.Color(
                "group:N",
                scale=alt.Scale(domain=[taste_chosen, "Other countries"], range=["#d95f02", "#d0d6dc"]),
                title=None,
            ),
            opacity=alt.condition(
                alt.datum.group == taste_chosen, alt.value(0.9), alt.value(0.4)
            ),
            tooltip=[
                "country:N",
                alt.Tooltip("points:Q", format=".2f"),
                alt.Tooltip("overall_taste:Q", format=".2f"),
                alt.Tooltip("no_faults:Q", format=".2f"),
            ],
        )
        .properties(title=f"Score plot: every coffee, {taste_chosen} highlighted", width=560, height=380)
    )

    _country_means = (
        taste_scores.groupby("country")[["overall_taste", "no_faults"]].mean()
        .loc[lambda d: d.index.isin(taste_country_dropdown.options.keys())]
        .sort_values("overall_taste", ascending=False)
    )
    _rank = _country_means.index.get_loc(taste_chosen) + 1
    taste_section_4 = mo.vstack([
        mo.md("### 4. Where are the countries on the taste map?"),
        taste_country_dropdown,
        taste_score_plot,
        mo.md(
            f"Each dot is one coffee. Right = better overall taste, up = fewer faults. "
            f"Most coffees sit in a dense cloud; the dots far down are coffees with a fault in some cups.\n\n"
            f"**{taste_chosen}** has an average overall-taste score of "
            f"**{_country_means.loc[taste_chosen, 'overall_taste']:.2f}** "
            f"(rank **{_rank} of {len(_country_means)}** countries with at least 25 coffees). "
            f"Best: **{_country_means.index[0]}**, lowest: **{_country_means.index[-1]}**."
        ),
    ])
    return (taste_section_4,)


@app.cell
def _(alt, df, mo, pd, taste_cols, taste_country_dropdown):
    _chosen = taste_country_dropdown.value
    _all_mean = df[taste_cols].mean()
    _country_mean = df.loc[df["country_of_origin"].eq(_chosen), taste_cols].mean()
    taste_profile = pd.DataFrame({
        "score": taste_cols * 2,
        "group": [_chosen] * len(taste_cols) + ["All coffees"] * len(taste_cols),
        "mean": list(_country_mean) + list(_all_mean),
    })
    taste_profile_chart = (
        alt.Chart(taste_profile)
        .mark_point(filled=True, size=90)
        .encode(
            x=alt.X("mean:Q", title="Average score (0–10)", scale=alt.Scale(zero=False)),
            y=alt.Y("score:N", sort=taste_cols, title=None),
            color=alt.Color(
                "group:N",
                scale=alt.Scale(domain=[_chosen, "All coffees"], range=["#d95f02", "#4c78a8"]),
                title=None,
            ),
            shape="group:N",
            tooltip=["group", "score", alt.Tooltip("mean:Q", format=".2f")],
        )
        .properties(title=f"Taste profile: {_chosen} vs all coffees", width=520, height=300)
    )
    _diff = (_country_mean - _all_mean).loc[
        ["aroma", "flavor", "aftertaste", "acidity", "body", "balance", "cupper_points"]
    ]
    taste_section_5 = mo.vstack([
        mo.md(f"### 5. Taste profile of {_chosen}"),
        taste_profile_chart,
        mo.md(
            f"Compared with all coffees, {_chosen} is closest to the average in **{_diff.abs().idxmin()}** "
            f"({_diff[_diff.abs().idxmin()]:+.2f} points) and furthest from it in **{_diff.abs().idxmax()}** "
            f"({_diff[_diff.abs().idxmax()]:+.2f} points). "
            f"Uniformity, clean cup and sweetness are close to 10 for almost every country, "
            f"so the real differences between countries are in the taste scores (PC1)."
        ),
    ])
    return (taste_section_5,)


@app.cell
def _(df, mo, quality_effects, raw_df):
    #Frame: title, members, how to read the dashboard

    _odds = quality_effects[quality_effects["target"].eq("excellent")].set_index("factor")["multiplier"]
    _excellent = int((df["total_cup_points"] >= 85).sum())
    mo.vstack(
        [
            mo.md(
                """
    # Group 7 - What makes a great coffee?

    **Erla Hoxha, Rajan Mukeshbhai Vamja, Saddam Khan**

    Professional tasters give every coffee up to 100 points, and **85 or more** counts as *excellent*.
    Which coffees reach it, and why?
    """
            ),
            mo.hstack(
                [
                    mo.stat(value=f"{len(df):,}", label="Arabica coffees", caption="graded 2010–2018", bordered=True),
                    mo.stat(
                        value=f"{_excellent / len(df):.0%}",
                        label="are excellent",
                        caption=f"{_excellent} coffees with 85 points or more",
                        bordered=True,
                    ),
                    mo.stat(
                        value=f"+{(_odds['Altitude +100 m'] - 1) * 100:.0f}%",
                        label="odds for every 100 m higher",
                        caption="of an excellent coffee",
                        bordered=True,
                    ),
                    mo.stat(
                        value=f"×{_odds['Africa vs Central America']:.1f}",
                        label="odds for African coffees",
                        caption="compared with Central American ones",
                        bordered=True,
                    ),
                ],
                widths="equal",
                gap=1,
            ),
            mo.callout(
                mo.md(
                    """
    **Short answer:** where a coffee grows matters most. Coffees from higher farms and from Africa are
    excellent much more often. Natural processing helps too, but it brings more defects.

    **Try it yourself:** in **Tab 3** you choose a coffee, and two models predict its chance of being excellent.
    In **Tab 4** you filter the coffees and select them in a chart.
    """
                ),
                kind="info",
            ),
            mo.md(
                f"""
    <small>Data: {len(raw_df):,} coffees reviewed by the Coffee Quality Institute and graded 2010–2018,
    collected by James LeDoux and published by
    [TidyTuesday (7 July 2020)](https://github.com/rfordatascience/tidytuesday/blob/main/data/2020/2020-07-07/readme.md).</small>
    """
            ),
        ],
        gap=1,
    )


@app.cell
def _(mo, tab_coffees, tab_explore, tab_quality, tab_taste):
    # Frame: one tab per part
    mo.ui.tabs(
        {
            "1 The coffees": tab_coffees,
            "2 Taste profiles": tab_taste,
            "3 What makes a great coffee?": tab_quality,
            "4 Explore the coffees": tab_explore,
        }
    )


@app.cell
def _(
    coffees_cleaning,
    coffees_countries,
    coffees_highlight,
    coffees_intro,
    coffees_points,
    coffees_tests,
    coffees_variables,
    mo,
):
    # Frame: Part 1's sections together in Tab 1
    tab_coffees = mo.vstack(
        [
            coffees_intro,
            coffees_cleaning,
            coffees_variables,
            coffees_points,
            coffees_countries,
            coffees_highlight,
            coffees_tests,
        ],
        gap=2,
    )
    return (tab_coffees,)


@app.cell
def _(
    mo,
    taste_intro,
    taste_section_1,
    taste_section_2,
    taste_section_3,
    taste_section_4,
    taste_section_5,
):
    # Frame: Part 2's sections together in Tab 2
    tab_taste = mo.vstack(
        [taste_intro, taste_section_1, taste_section_2, taste_section_3, taste_section_4, taste_section_5],
        gap=2,
    )
    return (tab_taste,)


@app.cell
def _():
    # Part 3: statsmodels for the two GLMs
    import statsmodels.api as sm

    return (sm,)


@app.cell
def _(df, pd, sm):
    #Part 3: the coffees for the models
    #Most countries have too few excellent coffees for a model so I grouped the countries into 4 regions.
    quality_region_countries = {
        "Africa": [
            "Ethiopia", "Kenya", "Tanzania, United Republic Of", "Uganda", "Rwanda",
            "Burundi", "Malawi", "Zambia", "Mauritius", "Cote d?Ivoire",
        ],
        "Asia & Pacific": [
            "Taiwan", "Thailand", "China", "Indonesia", "Philippines", "Myanmar", "Laos",
            "Vietnam", "India", "Japan", "Papua New Guinea", "United States (Hawaii)",
        ],
        "Central America": [
            "Mexico", "Guatemala", "Honduras", "Costa Rica", "Nicaragua", "El Salvador",
            "Panama", "Haiti", "United States (Puerto Rico)",
        ],
        "South America": ["Colombia", "Brazil", "Peru", "Ecuador"],
    }
    _region_of = {
        _country: _region for _region, _countries in quality_region_countries.items() for _country in _countries
    }
    quality_df = df.copy()
    quality_df["origin"] = quality_df["country_of_origin"].map(_region_of)

    ##The 8 coffees labelled "United States" were not grown there: their `region` column says
    ##Antioquia (Colombia), Berastagi (Sumatra, Indonesia) and "central america"
    _true_origin = {"antioquia": "South America", "berastagi": "Asia & Pacific", "central america": "Central America"}
    _usa = quality_df["country_of_origin"].eq("United States")
    quality_df.loc[_usa, "origin"] = quality_df.loc[_usa, "region"].str.lower().map(_true_origin)

    #Semi-washed, honey and "other" are small groups, so they become one group
    quality_df["method"] = quality_df["processing"].replace(
        {"Semi-washed": "Other methods", "Honey": "Other methods", "Other": "Other methods"}
    )

    #I keept the coffees whose altitude and processing method are known
    quality_df = quality_df.loc[
        quality_df["altitude_m"].notna() & quality_df["method"].ne("Unknown") & quality_df["origin"].notna()
    ].copy()
    quality_df["excellent"] = (quality_df["total_cup_points"] >= 85).astype(int)
    quality_df["altitude_100m"] = quality_df["altitude_m"] / 100

    #Dummies: the first level is the reference (washed, Central America: the largest groups)
    quality_df["method"] = pd.Categorical(quality_df["method"], ["Washed", "Natural", "Other methods"])
    quality_df["origin"] = pd.Categorical(
        quality_df["origin"], ["Central America", "Africa", "Asia & Pacific", "South America"]
    )
    quality_X = sm.add_constant(
        pd.concat(
            [
                quality_df[["altitude_100m"]],
                pd.get_dummies(quality_df[["method", "origin"]], drop_first=True, dtype=int),
            ],
            axis=1,
        )
    )
    return quality_X, quality_df, quality_region_countries


@app.cell
def _(quality_X, quality_df, sm):
    #two GLMs with the same factors
    #Excellent or not is a yes/no answer; GLM with the Binomial family (logistic regression)
    excellent_model = sm.GLM(quality_df["excellent"], quality_X, family=sm.families.Binomial()).fit()

    #The number of defects is a count, so Poisson first, then the negative binomial
    quality_poisson = sm.GLM(
        quality_df["category_two_defects"], quality_X, family=sm.families.Poisson()
    ).fit()
    quality_alpha = (
        sm.NegativeBinomial(quality_df["category_two_defects"], quality_X).fit(maxiter=500, disp=0).params["alpha"]
    )
    defects_model = sm.GLM(
        quality_df["category_two_defects"], quality_X, family=sm.families.NegativeBinomial(alpha=quality_alpha)
    ).fit()
    return defects_model, excellent_model, quality_alpha, quality_poisson


@app.cell
def _(alt, defects_model, excellent_model, np, pd):
    quality_factor_names = {
        "altitude_100m": "Altitude +100 m",
        "method_Natural": "Natural vs washed",
        "method_Other methods": "Other methods vs washed",
        "origin_Africa": "Africa vs Central America",
        "origin_Asia & Pacific": "Asia & Pacific vs Central America",
        "origin_South America": "South America vs Central America",
    }
    _rows = []
    for _target, _model in [("excellent", excellent_model), ("defects", defects_model)]:
        _ranges = np.exp(_model.conf_int())
        for _column, _factor in quality_factor_names.items():
            _rows.append(
                {
                    "target": _target,
                    "factor": _factor,
                    "multiplier": float(np.exp(_model.params[_column])),
                    "low": float(_ranges.loc[_column, 0]),
                    "high": float(_ranges.loc[_column, 1]),
                    "p_value": float(_model.pvalues[_column]),
                }
            )
    quality_effects = pd.DataFrame(_rows)
    quality_effects["clear"] = np.where(
        (quality_effects["low"] > 1) | (quality_effects["high"] < 1), "Clear effect", "Not clear: could be chance"
    )

    def _panel(target, title, show_labels):
        _data = quality_effects[quality_effects["target"].eq(target)]
        _low = 2.0 ** np.floor(np.log2(_data["low"].min()))
        _high = 2.0 ** np.ceil(np.log2(_data["high"].max()))
        _ticks = [2.0**_k for _k in range(int(np.log2(_low)), int(np.log2(_high)) + 1)]
        _x_scale = alt.Scale(type="log", domain=[_low, _high])
        _x_axis = alt.Axis(values=_ticks, labelExpr="'×' + datum.value", grid=True)
        _y = alt.Y(
            "factor:N",
            sort=list(quality_factor_names.values()),
            title=None,
            axis=alt.Axis(labelLimit=260, labelFontSize=12) if show_labels else None,
        )
        _color = alt.Color(
            "clear:N",
            scale=alt.Scale(domain=["Clear effect", "Not clear: could be chance"], range=["#4c78a8", "#b8c2cc"]),
            title=None,
        )
        _no_change = (
            alt.Chart(pd.DataFrame({"x": [1.0]}))
            .mark_rule(strokeDash=[4, 4], color="#666666")
            .encode(x=alt.X("x:Q", scale=_x_scale, axis=_x_axis, title=title))
        )
        _range = (
            alt.Chart(_data)
            .mark_rule(strokeWidth=3)
            .encode(x=alt.X("low:Q", scale=_x_scale, axis=_x_axis, title=title), x2="high:Q", y=_y, color=_color)
        )
        _dot = (
            alt.Chart(_data)
            .mark_circle(size=110, opacity=1)
            .encode(
                x=alt.X("multiplier:Q", scale=_x_scale, axis=_x_axis, title=title),
                y=_y,
                color=_color,
                tooltip=[
                    alt.Tooltip("factor:N", title="Factor"),
                    alt.Tooltip("multiplier:Q", title="Multiplier", format=".2f"),
                    alt.Tooltip("low:Q", title="95% range from", format=".2f"),
                    alt.Tooltip("high:Q", title="95% range to", format=".2f"),
                    alt.Tooltip("p_value:Q", title="p-value", format=".3f"),
                ],
            )
        )
        return (_no_change + _range + _dot).properties(width=270, height=230)

    quality_effects_chart = alt.hconcat(
        _panel("excellent", "Odds of an excellent coffee (×)", True),
        _panel("defects", "Expected number of defects (×)", False),
        spacing=30,
    ).configure_legend(orient="bottom", labelFontSize=12)
    return quality_effects, quality_effects_chart


@app.cell
def _(
    defects_model,
    excellent_model,
    np,
    pd,
    quality_X,
    quality_alpha,
    quality_df,
    quality_poisson,
    sm,
):
    #Are the models any good? same coffees in every model, so the AIC can be compared
    _no_altitude = sm.GLM(
        quality_df["excellent"], quality_X.drop(columns="altitude_100m"), family=sm.families.Binomial()
    ).fit()
    _no_factors = sm.GLM(quality_df["excellent"], quality_X[["const"]], family=sm.families.Binomial()).fit()

    def _dispersion(model):
        #Pearson chi-square / degrees of freedom: about 1 when the model allows the right spread
        return model.pearson_chi2 / model.df_resid

    quality_checks = pd.DataFrame(
        {
            "Model": [
                "Excellent: altitude + processing + region (logistic)",
                "Excellent: without altitude",
                "Excellent: no factors at all",
                "Defects: Poisson",
                f"Defects: negative binomial (alpha = {quality_alpha:.2f})",
            ],
            "AIC": [excellent_model.aic, _no_altitude.aic, _no_factors.aic, quality_poisson.aic, defects_model.aic],
            "Dispersion": [np.nan, np.nan, np.nan, _dispersion(quality_poisson), _dispersion(defects_model)],
        }
    ).round(2)

    ##how well does the logistic model rank the coffees? Look at the 50 with the highest predicted chance
    quality_top50 = int(
        quality_df.assign(chance=excellent_model.fittedvalues).nlargest(50, "chance")["excellent"].sum()
    )

    #Moisture was tried too, on the coffees that have a moisture value
    _known = quality_df["moisture"].notna()
    _without = sm.GLM(quality_df.loc[_known, "excellent"], quality_X[_known], family=sm.families.Binomial()).fit()
    _with = sm.GLM(
        quality_df.loc[_known, "excellent"],
        quality_X[_known].assign(moisture_pct=quality_df.loc[_known, "moisture"] * 100),
        family=sm.families.Binomial(),
    ).fit()
    quality_moisture_note = (
        f"We also tried **moisture**. It is missing for {(~_known).sum()} of these coffees, and on the "
        f"{_known.sum()} that have it, it lowers the AIC only from {_without.aic:.0f} to {_with.aic:.0f}. "
        f"So we leave it out and keep all {len(quality_df)} coffees."
    )
    return quality_checks, quality_moisture_note, quality_top50


@app.cell
def _(mo, pd, quality_df, quality_region_countries):
    #the question, the two models and our data choices

    _countries = set(quality_df["country_of_origin"])
    _by_region = (
        quality_df.groupby("origin", observed=True)
        .agg(coffees=("excellent", "size"), excellent=("excellent", "sum"), defects=("category_two_defects", "mean"))
        .reset_index()
    )
    _region_table = pd.DataFrame(
        {
            "Region": _by_region["origin"].astype(str),
            "Coffees": _by_region["coffees"],
            "Excellent": [f"{e} ({e / c:.0%})" for e, c in zip(_by_region["excellent"], _by_region["coffees"])],
            "Mean defects": _by_region["defects"].round(1),
            "Countries": [
                ", ".join(c for c in quality_region_countries[str(r)] if c in _countries) for r in _by_region["origin"]
            ],
        }
    )
    quality_intro = mo.vstack(
        [
            mo.md(
                f"""
    ## Tab 3 — What makes a great coffee?

    Only **{quality_df['excellent'].sum()} of the {len(quality_df)} coffees** in our models are *excellent* (85 points or more).
    Two models look at three factors, **altitude**, **processing method** and **region**:

    1. What raises the **chance of an excellent coffee**? The answer is yes or no, so we use a
       **logistic regression**: the GLM of weeks 8–9 with the **Binomial** family.
    2. What brings **more defects**? The number of category-two defects in the graded sample is a count,
       so we use a **negative binomial GLM** (week 8).

    **Try the tool first.** Below it you see why it predicts what it predicts.
    """
            ),
            mo.accordion(
                {
                    "For researchers: our data choices": mo.md(
                        f"""
    We use the {len(quality_df)} coffees whose altitude and processing method are known.
    Most countries have too few excellent coffees for a model (Tanzania and Nicaragua have none),
    so we group the countries into 4 regions. The 8 coffees labelled "United States" were not grown there:
    their region column says Antioquia (Colombia), Sumatra and Central America, so we use those regions.
    Semi-washed, honey and "other" coffees form one group, *Other methods*.
    """
                    ),
                    "Which countries are in which region?": mo.ui.table(
                        _region_table, selection=None, show_download=False
                    ),
                }
            ),
        ],
        gap=1,
    )
    return (quality_intro,)


@app.cell
def _(
    df,
    mo,
    pd,
    quality_checks,
    quality_df,
    quality_effects,
    quality_effects_chart,
    quality_moisture_note,
    quality_top50,
):
    #the results in plain words
    _e = quality_effects.set_index(["target", "factor"])

    def _times(target, factor):
        return f"{_e.loc[(target, factor), 'multiplier']:.1f} times"

    def _change(target, factor):
        _row = _e.loc[(target, factor)]
        _percent = (_row["multiplier"] - 1) * 100
        if abs(_percent) < 0.5:
            return "no change"
        _text = f"{_percent:+.0f}%"
        return f"**{_text}**" if _row["clear"] == "Clear effect" else f"{_text} (not clear)"

    _aic = quality_checks.set_index("Model")["AIC"].to_list()
    _dispersion = quality_checks["Dispersion"].to_list()
    _points = df.groupby("processing")["total_cup_points"].mean()
    _effects_table = pd.DataFrame(
        {
            "Model": quality_effects["target"].map(
                {"excellent": "Excellent (logistic)", "defects": "Defects (negative binomial)"}
            ),
            "Factor": quality_effects["factor"],
            "Multiplier": quality_effects["multiplier"].round(2),
            "95% range": [f"{lo:.2f} – {hi:.2f}" for lo, hi in zip(quality_effects["low"], quality_effects["high"])],
            "Change": [f"{(m - 1) * 100:+.0f}%" for m in quality_effects["multiplier"]],
            "p-value": quality_effects["p_value"].round(3),
        }
    )
    quality_results = mo.vstack(
        [
            mo.md(
                """
    ### 2. What raises the chance of an excellent coffee, and what brings defects?

    Each dot shows how much a factor **multiplies** the odds of an excellent coffee (left) or the expected
    number of defects (right), compared with a **washed** coffee from **Central America** at the same altitude.
    The line is the 95% range: right of the dashed line (×1) means more, left means less, grey means it could be chance.
    *Odds* = chance of excellent ÷ chance of not excellent. Excellent coffees are rare, so ×2 odds is about ×2 chance.
    """
            ),
            quality_effects_chart,
            mo.md(
                f"""
    - **Altitude.** Every 100 m higher: odds of an excellent coffee {_change('excellent', 'Altitude +100 m')},
      defects {_change('defects', 'Altitude +100 m')}.
    - **Region.** African coffees have **{_times('excellent', 'Africa vs Central America')}** the odds of
      Central American ones (Asia & Pacific {_change('excellent', 'Asia & Pacific vs Central America')},
      South America {_change('excellent', 'South America vs Central America')}).
      Central America has the most defects: South America {_change('defects', 'South America vs Central America')},
      Asia & Pacific {_change('defects', 'Asia & Pacific vs Central America')},
      Africa {_change('defects', 'Africa vs Central America')}.
    - **Processing.** Natural coffees have **{_times('excellent', 'Natural vs washed')}** the odds of washed ones,
      but also {_change('defects', 'Natural vs washed')} defects. On average they score only
      {_points['Natural'] - _points['Washed']:.1f} points more (t-test in Tab 1), but they reach 85 points
      much more often. Other methods: odds {_change('excellent', 'Other methods vs washed')},
      defects {_change('defects', 'Other methods vs washed')}.

    **Are the models any good?** Of the 50 coffees the logistic model rates most likely to be excellent,
    **{quality_top50} are excellent ({quality_top50 / 50:.0%})**, against {quality_df['excellent'].mean():.1%} of all coffees.
    Without altitude, the AIC rises from {_aic[0]:.0f} to {_aic[1]:.0f}, so altitude really helps.
    For the defects, a Poisson does not fit: the counts spread **{_dispersion[3]:.1f} times** more than it allows
    (dispersion). The negative binomial allows that spread (dispersion {_dispersion[4]:.2f}) and lowers the AIC
    from {_aic[3]:,.0f} to {_aic[4]:,.0f}.
    """
            ),
            mo.accordion(
                {
                    "Model details: AIC, dispersion and all effects": mo.vstack(
                        [
                            mo.ui.table(quality_checks, selection=None, show_download=False),
                            mo.ui.table(_effects_table, selection=None, show_download=False, page_size=12),
                            mo.md(quality_moisture_note),
                        ]
                    )
                }
            ),
        ],
        gap=1,
    )
    return (quality_results,)


@app.cell
def _(mo, np, quality_df):
    #the inputs of the tool (altitudes where 90% of the coffees grow)
    _low = int(np.floor(quality_df["altitude_m"].quantile(0.05) / 100) * 100)
    _high = int(np.ceil(quality_df["altitude_m"].quantile(0.95) / 100) * 100)
    quality_altitude = mo.ui.slider(
        start=_low,
        stop=_high,
        step=50,
        value=int(round(quality_df["altitude_m"].median() / 100) * 100),
        label="Altitude (m)",
        show_value=True,
        debounce=True,
    )
    quality_method = mo.ui.dropdown(
        options=list(quality_df["method"].cat.categories), value="Washed", label="Processing"
    )
    quality_origin = mo.ui.dropdown(
        options=list(quality_df["origin"].cat.categories), value="Central America", label="Region"
    )
    return quality_altitude, quality_method, quality_origin


@app.cell
def _(
    alt,
    defects_model,
    excellent_model,
    mo,
    np,
    pd,
    quality_X,
    quality_altitude,
    quality_df,
    quality_method,
    quality_origin,
):
    #the tool predicts the chosen coffee with both models
    def _design(coffees):
        ##The same columns as X: constant, altitude in 100 m and the 0/1 dummies
        _X = pd.DataFrame({"const": 1.0, "altitude_100m": coffees["altitude_m"] / 100}, index=coffees.index)
        for _column in quality_X.columns[2:]:
            _kind, _level = _column.split("_", 1)
            _X[_column] = (coffees[_kind] == _level).astype(int)
        return _X[quality_X.columns]

    _chosen = pd.DataFrame(
        {"altitude_m": [quality_altitude.value], "method": [quality_method.value], "origin": [quality_origin.value]}
    )
    _chance = excellent_model.get_prediction(_design(_chosen)).summary_frame().iloc[0] * 100
    _defects = float(np.asarray(defects_model.predict(_design(_chosen)))[0])



    _similar = quality_df[
        quality_df["method"].eq(quality_method.value)
        & quality_df["origin"].eq(quality_origin.value)
        & quality_df["altitude_m"].between(quality_altitude.value - 200, quality_altitude.value + 200)
    ]

    def _percent(value):
        return f"{value:.0f}%" if value >= 10 else f"{value:.1f}%"

    _stats = mo.hstack(
        [
            mo.stat(
                value=_percent(_chance["mean"]),
                label="Chance of an excellent coffee",
                caption=f"95% range {_percent(_chance['mean_ci_lower'])} to {_percent(_chance['mean_ci_upper'])} - "
                f"all coffees: {_percent(quality_df['excellent'].mean() * 100)}",
                bordered=True,
            ),
            mo.stat(
                value=f"{_defects:.1f}",
                label="Expected defects per sample",
                caption=f"all coffees: {quality_df['category_two_defects'].mean():.1f}",
                bordered=True,
            ),
            mo.stat(
                value=f"{len(_similar)}",
                label="Similar coffees in the data",
                caption=f"{int(_similar['excellent'].sum())} excellent, same processing and region, ±200 m",
                bordered=True,
            ),
        ],
        justify="start",
        gap=1,
    )

    #one line per region for the chosen processing method; the chosen region in orange
    _altitudes = np.arange(quality_altitude.start, quality_altitude.stop + 1, 50)
    _curves = pd.DataFrame(
        [(a, quality_method.value, o) for o in quality_df["origin"].cat.categories for a in _altitudes],
        columns=["altitude_m", "method", "origin"],
    )
    _curves["chance"] = np.asarray(excellent_model.predict(_design(_curves))) * 100
    _x = alt.X(
        "altitude_m:Q", title="Altitude (m)", scale=alt.Scale(domain=[float(_altitudes.min()), float(_altitudes.max())])
    )
    _y = alt.Y("chance:Q", title="Chance of an excellent coffee (%)")
    _tooltip = [
        alt.Tooltip("origin:N", title="Region"),
        alt.Tooltip("altitude_m:Q", title="Altitude (m)"),
        alt.Tooltip("chance:Q", title="Chance (%)", format=".1f"),
    ]
    _others = (
        alt.Chart(_curves[_curves["origin"].ne(quality_origin.value)])
        .mark_line(strokeWidth=2, color="#c7cfd6")
        .encode(x=_x, y=_y, detail="origin:N", tooltip=_tooltip)
    )
    _mine = (
        alt.Chart(_curves[_curves["origin"].eq(quality_origin.value)])
        .mark_line(strokeWidth=3, color="#d95f02")
        .encode(x=_x, y=_y, tooltip=_tooltip)
    )
    _labels = (
        alt.Chart(_curves[_curves["altitude_m"].eq(_altitudes.max())])
        .mark_text(align="left", dx=6, fontSize=11)
        .encode(
            x=_x,
            y=_y,
            text="origin:N",
            color=alt.condition(alt.datum.origin == quality_origin.value, alt.value("#d95f02"), alt.value("#8a96a3")),
        )
    )
    _dot = (
        alt.Chart(pd.DataFrame({"altitude_m": [quality_altitude.value], "chance": [_chance["mean"]]}))
        .mark_circle(size=170, color="#d95f02", stroke="white", strokeWidth=2, opacity=1)
        .encode(x=_x, y=_y)
    )
    _chart = (_others + _mine + _labels + _dot).properties(
        width=470,
        height=280,
        title=f"Chance of an excellent coffee by altitude ({quality_method.value.lower()} coffees)",
    )

    quality_tool = mo.vstack(
        [
            mo.md("### 1. Try it: choose a coffee"),
            mo.md(
                "Choose an altitude, a processing method and a region. The two models predict how likely "
                "such a coffee is to be excellent and how many defects it has."
            ),
            mo.hstack([quality_altitude, quality_method, quality_origin], justify="start", gap=2),
            _stats,
            _chart,
            mo.md(
                f"<small>The slider covers {quality_altitude.start:,} to {quality_altitude.stop:,} m, where 90% "
                "of the coffees grow. Grey lines: the other regions. The 95% range shows how sure the model is: "
                "it is wide when there are few similar coffees.</small>"
            ),
        ],
        gap=1,
    )
    return (quality_tool,)


@app.cell
def _(df, mo, quality_df, quality_effects):
    #the answer to our question, and its limits
    _e = quality_effects.set_index(["target", "factor"])["multiplier"]
    _fewer = sorted(
        [
            (1 - _e[("defects", "South America vs Central America")]) * 100,
            (1 - _e[("defects", "Asia & Pacific vs Central America")]) * 100,
        ]
    )
    quality_conclusion = mo.vstack(
        [
            mo.md("### 3. So, what makes a great coffee?"),
            mo.callout(
                mo.md(
                    f"""
    - **Where it grows matters most.** Every 100 m of altitude raises the odds of an excellent coffee by
      {(_e[('excellent', 'Altitude +100 m')] - 1) * 100:.0f}%, and African coffees have
      {_e[('excellent', 'Africa vs Central America')]:.1f} times the odds of Central American ones.
    - **Processing is a trade-off.** Natural coffees have {_e[('excellent', 'Natural vs washed')]:.1f} times
      the odds of being excellent, but also {(_e[('defects', 'Natural vs washed')] - 1) * 100:.0f}% more defects
      than washed ones.
    - **Defects are a different story.** Altitude does not change them; region and processing do.
      South American and Asian coffees have {_fewer[0]:.0f}–{_fewer[1]:.0f}% fewer defects than Central American ones.
    """
                ),
                kind="success",
            ),
            mo.md(
                f"""
    **Limits.** These are specialty coffees sent to the Coffee Quality Institute
    ({(df['total_cup_points'] >= 80).mean():.0%} score 80 points or more), graded 2010–2018, not all the coffee in the world.
    The models use the {len(quality_df)} coffees with a known altitude and processing method, and some regions have
    few coffees, so their ranges are wide. And the data shows links, not causes: African coffees may score higher
    because of their coffee varieties, not because of the region itself.
    """
            ),
        ],
        gap=1,
    )
    return (quality_conclusion,)


@app.cell
def _(mo, quality_conclusion, quality_intro, quality_results, quality_tool):
    #Part 3: all sections together in Tab 3
    tab_quality = mo.vstack(
        [
            quality_intro,
            quality_tool.style({"border": "1px solid #d0d7de", "border-radius": "12px", "padding": "16px 20px"}),
            quality_results,
            quality_conclusion,
        ],
        gap=2,
    )
    return (tab_quality,)


@app.cell
def _(df, mo, pd):
    #The coffees to explore, and the three filters
    explore_df = pd.DataFrame(
        {
            "country": df["country_of_origin"].fillna("Unknown"),
            "variety": df["variety"].fillna("Unknown"),
            "processing": df["processing"],
            "altitude_m": df["altitude_m"],
            "points": df["total_cup_points"],
            "year": df["grading_year"].astype(int),
        }
    ).reset_index(drop=True)
    explore_df["quality"] = (explore_df["points"] >= 85).map({True: "Excellent (85+)", False: "Below 85"})
    explore_countries = mo.ui.multiselect(options=sorted(explore_df["country"].unique()), label="Countries")
    explore_methods = mo.ui.multiselect(options=sorted(explore_df["processing"].unique()), label="Processing")
    explore_varieties = mo.ui.multiselect(options=sorted(explore_df["variety"].unique()), label="Varieties")
    return explore_countries, explore_df, explore_methods, explore_varieties


@app.cell
def _(
    alt,
    explore_countries,
    explore_df,
    explore_methods,
    explore_varieties,
    mo,
):
    _rows = explore_df
    for _choice, _column in [
        (explore_countries, "country"),
        (explore_methods, "processing"),
        (explore_varieties, "variety"),
    ]:
        if _choice.value:
            _rows = _rows[_rows[_column].isin(_choice.value)]
    explore_rows = _rows
    explore_chart = mo.ui.altair_chart(
        alt.Chart(_rows.dropna(subset=["altitude_m"]))
        .mark_circle(size=60, opacity=0.75)
        .encode(
            x=alt.X("altitude_m:Q", title="Altitude (m)", scale=alt.Scale(zero=False)),
            y=alt.Y("points:Q", title="Total cup points", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "quality:N",
                scale=alt.Scale(domain=["Below 85", "Excellent (85+)"], range=["#9db4cc", "#d95f02"]),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[
                alt.Tooltip("country:N", title="Country"),
                alt.Tooltip("variety:N", title="Variety"),
                alt.Tooltip("processing:N", title="Processing"),
                alt.Tooltip("altitude_m:Q", title="Altitude (m)", format=",.0f"),
                alt.Tooltip("points:Q", title="Points", format=".2f"),
                alt.Tooltip("year:Q", title="Graded in", format="d"),
            ],
        )
        .properties(width=560, height=340, title="Every dot is one coffee: the higher, the better its score"),
        chart_selection="interval",
        legend_selection=False,
    )
    return explore_chart, explore_rows


@app.cell
def _(
    explore_chart,
    explore_countries,
    explore_df,
    explore_methods,
    explore_rows,
    explore_varieties,
    mo,
    pd,
):
    #Numbers and a table for the coffees you chose, all together in Tab 4
    _picked = explore_chart.value
    if len(_picked) > 0:
        _shown, _what = _picked, "in your box"
    elif len(explore_rows) < len(explore_df):
        _shown, _what = explore_rows, "matching your filters"
    else:
        _shown, _what = explore_rows, "in the data"
    _any = len(_shown) > 0
    _any_altitude = bool(_shown["altitude_m"].notna().any())

    def _value(text, ok):
        return text if ok else "–"

    _numbers = mo.vstack(
        [
            mo.stat(value=f"{len(_shown):,}", label="Coffees", caption=_what, bordered=True),
            mo.stat(
                value=_value(f"{_shown['points'].mean():.1f}", _any),
                label="Average score",
                caption=f"all coffees: {explore_df['points'].mean():.1f}",
                bordered=True,
            ),
            mo.stat(
                value=_value(f"{(_shown['points'] >= 85).mean():.0%}", _any),
                label="Excellent (85+)",
                caption=f"all coffees: {(explore_df['points'] >= 85).mean():.0%}",
                bordered=True,
            ),
            mo.stat(
                value=_value(f"{_shown['altitude_m'].median():,.0f} m", _any_altitude),
                label="Median altitude",
                caption=f"all coffees: {explore_df['altitude_m'].median():,.0f} m",
                bordered=True,
            ),
        ],
        gap=0.75,
    )
    _table = (
        _shown.sort_values("points", ascending=False)[["country", "variety", "processing", "altitude_m", "points", "year"]]
        .rename(
            columns={
                "country": "Country",
                "variety": "Variety",
                "processing": "Processing",
                "altitude_m": "Altitude (m)",
                "points": "Points",
                "year": "Graded in",
            }
        )
        .reset_index(drop=True)
    )
    _no_altitude = int(explore_rows["altitude_m"].isna().sum())
    _note = (
        f"<small>{_no_altitude} of these coffees have no known altitude: they are not in the chart, "
        "but they are in the table as long as you have not drawn a box.</small>"
        if _no_altitude
        else ""
    )
    tab_explore = mo.vstack(
        [
            mo.md(
                """
    ## Tab 4 — Explore the coffees

    Choose countries, processing methods or varieties (leave a field empty to keep all of them).
    Then **drag a box over the chart** to select coffees: the numbers and the table show only those.
    Hover over a dot to see the coffee, and double-click the chart to remove your box.
    """
            ),
            mo.hstack([explore_countries, explore_methods, explore_varieties], justify="start", gap=1, wrap=True),
            mo.hstack([explore_chart, _numbers], justify="start", align="start", gap=2),
            mo.md(f"**The coffees {_what}**, the best first. You can search the table or download it."),
            mo.ui.table(
                _table,
                selection=None,
                page_size=10,
                format_mapping={
                    "Altitude (m)": lambda v: "" if pd.isna(v) else f"{v:,.0f}",
                    "Graded in": "{:d}",
                },
            ),
            mo.md(_note),
        ],
        gap=1,
    )
    return (tab_explore,)


if __name__ == "__main__":
    app.run()
